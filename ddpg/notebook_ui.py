"""Jupyter controls, measured learning curves, and actual MuJoCo rollouts."""
import asyncio
import csv
import io
import json
import threading
from datetime import datetime
from pathlib import Path

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import display, clear_output
from PIL import Image

from .agent import DDPG
from .experiment import Experiment, train_experiment
from .tasks import CartesianTask


def read_history(directory):
    with (Path(directory) / "evaluation.csv").open() as file:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(file)]


def learning_figure(history, x_axis="step"):
    x = [row[x_axis] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), layout="constrained")
    axes[0].plot(x, [r["mean_return"] for r in history], "o-", color="#247ba0")
    axes[0].set_ylabel("Mean evaluation return")
    axes[1].plot(x, [r["success_rate"] for r in history], "o-", color="#238b45")
    axes[1].axhline(0.9, ls="--", color="gray", label="90% criterion")
    axes[1].set_ylim(-0.03, 1.05)
    axes[1].set_ylabel("Evaluation success fraction")
    axes[1].legend()
    label = {"step": "Training interactions", "training_seconds": "Training time (seconds)",
             "wall_seconds": "Elapsed wall time (seconds)"}[x_axis]
    for axis in axes:
        axis.set_xlabel(label)
        axis.grid(alpha=0.25)
    return fig


def rollout(agent, task, seed=100_000):
    """Record frames from a noise-free policy; door motion comes from physics."""
    env = CartesianTask(task, render_mode="rgb_array")
    frames, telemetry = [], []
    try:
        obs, info = env.reset(seed=seed)
        for step in range(env.horizon + 1):
            stream = io.BytesIO()
            Image.fromarray(env.render()).save(stream, format="PNG")
            frames.append(stream.getvalue())
            telemetry.append(dict(step=step, time=step * env.dt, distance=info["distance"],
                                  angle=info["door_angle"], success=info["is_success"]))
            if step == env.horizon or info["is_success"]:
                break
            obs, _, terminated, truncated, info = env.step(agent.act(obs))
            if truncated:
                # Include the final physical state on the next loop iteration.
                continue
        return frames, telemetry
    finally:
        env.close()


def episode_viewer(root="results"):
    root = Path(root)
    choices = sorted(str(path.parent) for path in root.glob("*/summary.json"))
    if not choices:
        return widgets.HTML("Train an agent first, then rerun this cell to load its rollout.")
    run = widgets.Dropdown(options=choices, description="Run:", layout=widgets.Layout(width="550px"))
    policy = widgets.Dropdown(options=["Trained", "Untrained"], description="Policy:")
    seed = widgets.BoundedIntText(value=100_000, min=0, max=2**31 - 1, description="Target seed:")
    load = widgets.Button(description="Load episode", button_style="primary")
    image = widgets.Image(format="png", layout=widgets.Layout(max_width="640px", width="100%"))
    play = widgets.Play(min=0, max=0, interval=40, description="Play")
    frame = widgets.IntSlider(min=0, max=0, description="Frame:", continuous_update=True)
    widgets.jslink((play, "value"), (frame, "value"))
    status = widgets.HTML()
    error = widgets.Output()
    state = {}

    def show_frame(change=None):
        if not state:
            return
        i = frame.value
        image.value = state["frames"][i]
        row = state["telemetry"][i]
        status.value = (f"<b>{state['task']}</b> | t={row['time']:.2f} simulated seconds | "
                        f"distance={row['distance']:.3f} m | door={np.degrees(row['angle']):.1f}&deg; | "
                        f"success={row['success']}")

    def load_episode(button=None):
        load.disabled = True
        play.playing = False
        with error:
            clear_output(wait=True)
            try:
                directory = Path(run.value)
                task = json.loads((directory / "summary.json").read_text())["task"]
                trained = DDPG.load(directory / "checkpoint.pt")
                if policy.value == "Untrained":
                    trained = DDPG(trained.obs_dim, trained.low, trained.high, trained.config)
                frames, telemetry = rollout(trained, task, seed.value)
                state.update(frames=frames, telemetry=telemetry, task=task)
                frame.max = play.max = len(frames) - 1
                frame.value = 0
                show_frame()
            except Exception as exception:
                print(f"Could not render rollout: {exception}. A desktop OpenGL driver is required.")
            finally:
                load.disabled = False

    frame.observe(show_frame, names="value")
    load.on_click(load_episode)
    load_episode()
    return widgets.VBox([run, widgets.HBox([policy, seed]), load, image,
                         widgets.HBox([play, frame]), status, error])


def results_explorer(root="results"):
    root = Path(root)
    choices = sorted(str(path.parent) for path in root.glob("*/summary.json"))
    if not choices:
        return widgets.HTML("No completed experiments yet.")
    run = widgets.Dropdown(options=choices, description="Run:", layout=widgets.Layout(width="550px"))
    x_axis = widgets.Dropdown(options=[("Interactions", "step"), ("Training seconds", "training_seconds"),
                                      ("Wall seconds", "wall_seconds")], description="X axis:")
    chart, summary = widgets.Output(), widgets.Output()

    def refresh(change=None):
        directory = Path(run.value)
        with chart:
            clear_output(wait=True)
            fig = learning_figure(read_history(directory), x_axis.value)
            display(fig)
            plt.close(fig)
        with summary:
            clear_output(wait=True)
            result = json.loads((directory / "summary.json").read_text())
            for label, key in [("First success during exploration", "first_training_success"),
                               ("First noise-free evaluation success", "first_evaluation_success"),
                               ("90% success on two consecutive evaluations", "reliable_success")]:
                value = result[key]
                print(f"{label}: " + (f"{value['training_seconds']:.2f} training s; {value['step']:,} interactions"
                                        if value else "not reached within budget"))
            print(f"Fresh held-out success: {result['held_out_success_rate']:.0%} / {result['held_out_episodes']} episodes")
            print(f"Status: {result['status']} | one agent | seed {result['seed']}")

    run.observe(refresh, names="value")
    x_axis.observe(refresh, names="value")
    refresh()
    return widgets.VBox([widgets.HBox([run, x_axis]), chart, summary])


def training_dashboard(root="results"):
    """Train on a worker thread; keep the kernel responsive to the stop button."""
    task = widgets.Dropdown(options=[("Random 3D target", "reach3d"), ("Push door open", "door")], description="Task:")
    seed = widgets.BoundedIntText(value=0, min=0, max=1000, description="Train seed:")
    budget = widgets.IntSlider(value=40_000, min=2000, max=100_000, step=2000, description="Max steps:")
    start = widgets.Button(description="Train one agent", button_style="success")
    stop = widgets.Button(description="Stop and save", disabled=True)
    progress = widgets.IntProgress(min=0, max=budget.value, description="Interactions:")
    status, chart, error = widgets.HTML("Ready. Training starts only when you click the button."), widgets.Output(), widgets.Output()
    stop_event = threading.Event()
    state = {"job": None}

    def render_progress(history):
        row = history[-1]
        progress.value = int(row["step"])
        status.value = (f"Step {row['step']:,} | success {row['success_rate']:.0%} | "
                        f"training {row['training_seconds']:.1f} s | wall {row['wall_seconds']:.1f} s")
        with chart:
            clear_output(wait=True)
            fig = learning_figure(history)
            display(fig)
            plt.close(fig)

    async def run_training():
        start.disabled = task.disabled = seed.disabled = budget.disabled = True
        stop.disabled = False
        progress.max = budget.value
        stop_event.clear()
        directory = Path(root) / f"{task.value}-seed{seed.value}-{datetime.now():%Y%m%d-%H%M%S-%f}"
        loop = asyncio.get_running_loop()

        def callback(history, agent):
            loop.call_soon_threadsafe(render_progress, [dict(row) for row in history])

        try:
            settings = Experiment(task=task.value, seed=seed.value, steps=budget.value)
            _, _, result = await asyncio.to_thread(train_experiment, settings, directory, callback, stop_event.is_set)
            status.value = (f"Saved {directory} | {result['status']} | "
                            f"held-out success {result['held_out_success_rate']:.0%}. "
                            "Rerun the result and playback cells to load this run.")
        except Exception as exception:
            with error:
                print(f"Training failed: {exception}")
        finally:
            start.disabled = task.disabled = seed.disabled = budget.disabled = False
            stop.disabled = True

    def launch(button):
        if state["job"] is None or state["job"].done():
            state["job"] = asyncio.create_task(run_training())

    def request_stop(button):
        stop_event.set()
        stop.disabled = True
        status.value = "Stopping after the current update; evaluating and saving the policy."

    start.on_click(launch)
    stop.on_click(request_stop)
    return widgets.VBox([widgets.HBox([task, seed]), budget, widgets.HBox([start, stop]),
                         progress, status, chart, error])


def parallel_results_explorer(root="results/worker-comparison"):
    """Inspect all seeds of the matched asynchronous worker comparison."""
    from .comparison import load_runs, aggregate, comparison_figure, format_stat
    root = Path(root)
    try:
        runs = load_runs(root)
    except FileNotFoundError:
        return widgets.HTML("Run the complete worker benchmark first, then rerun this cell.")
    groups = aggregate(runs)
    axis = widgets.Dropdown(options=[("Interactions", "step"), ("Wall seconds", "wall_seconds")], description="X axis:")
    output, table = widgets.Output(), widgets.Output()

    def refresh(change=None):
        with output:
            clear_output(wait=True)
            figure = comparison_figure(runs, axis.value)
            display(figure)
            plt.close(figure)

    with table:
        from IPython.display import Markdown
        rows = ["| Workers | Fresh-target success | Full-budget wall seconds | Criterion reached |",
                "|---:|---:|---:|---:|"]
        for workers, group in groups.items():
            rows.append(f"| {workers} | {format_stat(group['metrics']['held_out_success_rate'], True, 1)} | "
                        f"{format_stat(group['metrics']['training_wall_seconds'])} | {group['reached']}/{group['seeds']} |")
        display(Markdown("\n".join(rows)))
    axis.observe(refresh, names="value")
    refresh()
    return widgets.VBox([axis, output, table])
