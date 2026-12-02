"""Audit a completed multi-seed study and export data, learning curves and notebook.

No training hyperparameters are changed here. Uncertainty is computed by
resampling independent training seeds, not individual evaluation episodes.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .comparison import load_runs


TRAINING_TYPE = "asynchronous collectors; centralized DDPG learner"
COLORS = {1: "#2266aa", 2: "#da7c13", 4: "#238b45"}
METRICS = ("mean_return", "success_rate", "training_mean_return", "training_success_rate")


def estimate(values, samples=10_000, seed=20261201):
    values = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if not len(values):
        return None
    indices = np.random.default_rng(seed).integers(len(values), size=(samples, len(values)))
    means = values[indices].mean(axis=1)
    return dict(n=len(values), mean=float(values.mean()),
                std=float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                median=float(np.median(values)), ci95_low=float(np.quantile(means, 0.025)),
                ci95_high=float(np.quantile(means, 0.975)))


def audited_runs(root):
    root = Path(root)
    protocol = json.loads((root / "protocol.json").read_text())
    runs = load_runs(root)  # Fails rather than quietly plotting a partial study.
    expected = {(w, seed) for w in protocol["worker_counts"] for seed in protocol["seeds"]}
    actual = {(run["summary"]["workers"], run["summary"]["seed"]) for run in runs}
    if actual != expected or len(runs) != len(expected):
        raise ValueError("The manifest must contain exactly one complete run per worker count and seed")
    workspace = Path(__file__).resolve().parents[1]
    for filename, digest in protocol["source_sha256"].items():
        if hashlib.sha256((workspace / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Training source changed during the study: {filename}")
    for run in runs:
        config = json.loads((run["directory"] / "config.json").read_text())
        settings = {k: v for k, v in config["experiment"].items() if k not in ("workers", "seed")}
        if config["agent"] != protocol["agent"] or settings != protocol["experiment_except_workers_seed"]:
            raise ValueError(f"Hyperparameters differ from the comparison report: {run['directory']}")
    return sorted(runs, key=lambda r: (r["summary"]["workers"], r["summary"]["seed"])), protocol


def curve_data(runs, x_axis="step", samples=10_000):
    result = {}
    for workers in (1, 2, 4):
        group = [r for r in runs if r["summary"]["workers"] == workers]
        result[workers] = {}
        for metric in METRICS:
            observed = []
            for run in group:
                rows = [r for r in run["history"] if np.isfinite(r[metric])]
                observed.append((np.array([r[x_axis] for r in rows]), np.array([r[metric] for r in rows])))
            if x_axis == "step":
                grid = observed[0][0]
                if not all(np.array_equal(x, grid) for x, _ in observed):
                    raise ValueError("Evaluation interaction grids do not match")
            else:
                # Never extrapolate to times not observed for every seed.
                grid = np.linspace(max(x[0] for x, _ in observed), min(x[-1] for x, _ in observed), 100)
            values = np.array([np.interp(grid, x, y) for x, y in observed])
            indices = np.random.default_rng(20261201).integers(len(group), size=(samples, len(group)))
            bootstrap = values[indices].mean(axis=1)
            result[workers][metric] = dict(x=grid, values=values, mean=values.mean(axis=0),
                std=values.std(axis=0, ddof=1) if len(group) > 1 else np.zeros(len(grid)),
                low=np.quantile(bootstrap, 0.025, axis=0), high=np.quantile(bootstrap, 0.975, axis=0))
    return result


def learning_figure(runs, x_axis="step", samples=10_000):
    data = curve_data(runs, x_axis, samples)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    caption = "Mean and 95% pointwise seed-bootstrap CI; faint lines show individual seeds"
    if x_axis == "wall_seconds":
        caption += "\nMean curves stop at the time observed in every seed; individual curves continue"
    fig.suptitle(caption, fontsize=10)
    labels = ["Noise-free evaluation reward", "Noise-free evaluation success rate",
              "Training episode reward (interval mean)", "Training success rate (interval mean)"]
    for ax, metric, label in zip(axes.flat, METRICS, labels):
        for workers in (1, 2, 4):
            row = data[workers][metric]
            if x_axis == "wall_seconds":
                for run in runs:
                    if run["summary"]["workers"] == workers:
                        points = [p for p in run["history"] if np.isfinite(p[metric])]
                        ax.plot([p[x_axis] for p in points], [p[metric] for p in points],
                                color=COLORS[workers], alpha=0.04, lw=0.6)
            else:
                ax.plot(row["x"], row["values"].T, color=COLORS[workers], alpha=0.04, lw=0.6)
            ax.plot(row["x"], row["mean"], color=COLORS[workers], lw=2,
                    label=f"{workers} worker{'s' if workers > 1 else ''}")
            ax.fill_between(row["x"], row["low"], row["high"], color=COLORS[workers], alpha=0.18)
        ax.set(xlabel="Aggregate training interactions" if x_axis == "step" else "Elapsed training wall time (s)",
               ylabel=label)
        ax.grid(alpha=0.2)
        if "success" in metric:
            ax.set_ylim(-0.02, 1.02)
            ax.axhline(0.9, color="gray", linestyle="--", lw=0.8)
        ax.legend(loc="best")
    return fig


def timing_figure(runs):
    fig, ax = plt.subplots(figsize=(7.5, 4), layout="constrained")
    groups = [[r["summary"]["training_wall_seconds"] for r in runs if r["summary"]["workers"] == w]
              for w in (1, 2, 4)]
    ax.boxplot(groups, tick_labels=["1 worker", "2 workers", "4 workers"], showfliers=False)
    for position, workers, values in zip((1, 2, 3), (1, 2, 4), groups):
        jitter = np.random.default_rng(20261201).uniform(-0.15, 0.15, len(values))
        ax.scatter(position + jitter, values, color=COLORS[workers], s=16, alpha=0.65)
        mean = estimate(values)
        ax.errorbar(position + 0.25, mean["mean"], yerr=[[mean["mean"] - mean["ci95_low"]],
            [mean["ci95_high"] - mean["mean"]]], fmt="D", color=COLORS[workers], capsize=4)
    ax.set(ylabel="Full-budget training wall time (s)", xlabel="Asynchronous environment collectors",
           title="Each dot is one training seed; diamonds show mean and 95% CI")
    ax.grid(axis="y", alpha=0.2)
    return fig


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export_study(root, notebook=None):
    root = Path(root)
    runs, protocol = audited_runs(root)
    records, histories = [], []
    for run in runs:
        row = run["summary"]
        training_type = f"asynchronous_ddpg_{row['workers']}_workers"
        record = {"training_type": training_type, **{key: row[key] for key in (
            "workers", "seed", "steps", "updates", "average_training_episodic_reward", "training_success_rate",
            "final_evaluation_return", "final_evaluation_success_rate", "held_out_mean_return", "held_out_success_rate",
            "training_wall_seconds", "total_wall_seconds", "startup_seconds", "last_2000_mean_critic_loss")},
            "criterion_reached": row["threshold"] is not None,
            "criterion_interactions": row["threshold"]["step"] if row["threshold"] else None,
            "criterion_wall_seconds": row["threshold"]["wall_seconds"] if row["threshold"] else None}
        records.append(record)
        histories.extend(dict(training_type=training_type, workers=row["workers"], seed=row["seed"], **point)
                         for point in run["history"])
    write_csv(root / "training-results.csv", records)
    write_csv(root / "evaluation-history.csv", histories)
    metrics = ("average_training_episodic_reward", "training_success_rate", "final_evaluation_return",
               "final_evaluation_success_rate", "held_out_mean_return", "held_out_success_rate",
               "training_wall_seconds", "total_wall_seconds", "last_2000_mean_critic_loss")
    groups = {}
    for workers in (1, 2, 4):
        group = [r for r in records if r["workers"] == workers]
        reached = [r for r in group if r["criterion_reached"]]
        groups[workers] = dict(seeds=len(group), criterion_reached=len(reached),
            metrics={key: estimate([r[key] for r in group]) for key in metrics},
            criterion_interactions_reached_only=estimate([r["criterion_interactions"] for r in reached]),
            criterion_wall_seconds_reached_only=estimate([r["criterion_wall_seconds"] for r in reached]))
    paired = {}
    baseline = [r for r in records if r["workers"] == 1]
    for workers in (2, 4):
        group = [r for r in records if r["workers"] == workers]
        paired[workers] = {key: estimate([r[key] - b[key] for r, b in zip(group, baseline)]) for key in
                           ("held_out_success_rate", "held_out_mean_return", "training_wall_seconds")}
    summary = dict(training_type=TRAINING_TYPE, seeds=protocol["seeds"], runs=len(runs),
        total_training_interactions=sum(r["steps"] for r in records),
        total_training_updates=sum(r["updates"] for r in records),
        total_training_wall_seconds=sum(r["training_wall_seconds"] for r in records),
        hyperparameters_match_reference=True, groups=groups, paired_differences_vs_one_worker=paired,
        uncertainty="95% percentile bootstrap CI across training seeds; 10000 resamples; RNG seed 20261201. "
                    "Learning-curve intervals are pointwise, not simultaneous. SD is also recorded.",
        timing="Training wall time includes model setup, worker startup, collection, updates, monitoring, I/O and shutdown; "
               "fresh-target testing is included only in total_wall_seconds. Interpreter import is excluded.",
        censoring="Missing criterion times are right-censored at 20000 interactions; reached-only means exclude them.")
    (root / "study-summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    curves = curve_data(runs)
    curve_rows = []
    for workers, series in curves.items():
        for metric, values in series.items():
            for i, step in enumerate(values["x"]):
                curve_rows.append(dict(workers=workers, metric=metric, step=int(step), seeds=len(values["values"]),
                    mean=values["mean"][i], std=values["std"][i], ci95_low=values["low"][i], ci95_high=values["high"][i]))
    write_csv(root / "learning-curves.csv", curve_rows)
    for x_axis, name in (("step", "learning-curves-interactions"), ("wall_seconds", "learning-curves-time")):
        figure = learning_figure(runs, x_axis)
        for extension in ("png", "svg"):
            figure.savefig(root / f"{name}.{extension}", dpi=170)
        plt.close(figure)
    figure = timing_figure(runs)
    for extension in ("png", "svg"):
        figure.savefig(root / f"training-times.{extension}", dpi=170)
    plt.close(figure)
    if notebook:
        write_notebook(root, notebook)
    return summary


def write_notebook(root, path):
    import nbformat as nbf
    root, path = Path(root).resolve(), Path(path)
    relative = root.relative_to(Path(__file__).resolve().parents[1]).as_posix()
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    notebook = nbf.v4.new_notebook(cells=[
        md("# Asynchronous DDPG: 30 seeds per worker configuration\n\n"
           "This notebook inspects **90 fresh runs**, seeds 0-29 for each of 1, 2 and 4 collectors. "
           "Every run uses 20,000 aggregate training interactions and 19,000 learner updates, with the "
           "comparison report's unchanged network, optimizer, replay, exploration and evaluation settings. "
           "The task is the existing simplified MuJoCo 3D Cartesian reaching task. "
           "Success means staying within 2.5 cm for five consecutive control steps. "
           "Each configuration has one centralized actor/critic learner and replay buffer. "
           "All results below are read from saved measurements; running these cells does not retrain agents."),
        code("from pathlib import Path\nimport sys, json\n"
             "ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'ddpg' / 'agent.py').exists())\n"
             "if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))\n"
             "import matplotlib.pyplot as plt\nimport ipywidgets as widgets\n"
             "from IPython.display import display, Markdown, clear_output\n"
             "from ddpg.seed_study import audited_runs, learning_figure, timing_figure\n"
             f"RESULTS = ROOT / '{relative}'\n"
             "runs, protocol = audited_runs(RESULTS)\n"
             "summary = json.loads((RESULTS / 'study-summary.json').read_text())\n"
             "print(len(runs), 'verified runs; seeds:', protocol['seeds'])"),
        md("## Reward, success and training time\n\n"
           "Means give equal weight to each training seed. Fresh-target success uses 100 new "
           "targets per seed. Training reward includes exploration; evaluation reward is noise-free. "
           "Training wall time includes model/worker setup, collection, learning, monitoring, I/O and "
           "shutdown. The final fresh-target test is separate. Collector scheduling is nondeterministic."),
        code("rows = ['| Workers | Mean training reward | Fresh-target success (mean +/- SD) | Training wall seconds (mean +/- SD) | Criterion reached |',\n"
             "        '|---:|---:|---:|---:|---:|']\n"
             "for workers, group in summary['groups'].items():\n"
             "    m = group['metrics']; reward = m['average_training_episodic_reward']; success = m['held_out_success_rate']; time = m['training_wall_seconds']\n"
             "    rows.append(f\"| {workers} | {reward['mean']:.2f} | {100*success['mean']:.1f}% +/- {100*success['std']:.1f} pp | {time['mean']:.2f} +/- {time['std']:.2f} | {group['criterion_reached']}/30 |\")\n"
             "display(Markdown('\\n'.join(rows)))"),
        md("## Learning curves\n\n"
           "Thin lines are individual seeds. Thick lines are means, with **95% pointwise bootstrap "
           "confidence intervals**, resampling the 30 training seeds 10,000 times. They describe uncertainty "
           "in the seed mean, not the spread of individual runs. The CSV also records sample standard deviations. "
           "The time view interpolates within the time range observed for every seed; it does not extrapolate. "
           "The dashed line marks 90% success. The stopping criterion requires two consecutive monitoring "
           "evaluations at or above this rate, but every run continues to the common full budget."),
        code("axis = widgets.Dropdown(options=[('Interactions', 'step'), ('Wall seconds', 'wall_seconds')], description='X axis:')\n"
             "output = widgets.Output()\n"
             "def refresh(change=None):\n"
             "    with output:\n"
             "        clear_output(wait=True)\n"
             "        fig = learning_figure(runs, axis.value)\n"
             "        display(fig)\n"
             "        plt.close(fig)\n"
             "axis.observe(refresh, names='value')\nrefresh()\ndisplay(widgets.VBox([axis, output]))"),
        code("fig = timing_figure(runs)\ndisplay(fig)\nplt.close(fig)"),
        code("lines = ['### Paired comparisons with one worker', '',\n"
             "         'Differences below match the same training seed across configurations. A confidence interval containing zero does not distinguish a mean difference at this interval level.', '']\n"
             "for workers, metrics in summary['paired_differences_vs_one_worker'].items():\n"
             "    success = metrics['held_out_success_rate']; time = metrics['training_wall_seconds']\n"
             "    lines.append(f\"- {workers} workers: fresh-target success difference {100*success['mean']:+.2f} percentage points (95% CI {100*success['ci95_low']:+.2f} to {100*success['ci95_high']:+.2f}); training-time difference {time['mean']:+.2f} s (95% CI {time['ci95_low']:+.2f} to {time['ci95_high']:+.2f}).\")\n"
             "display(Markdown('\\n'.join(lines)))"),
        md("## Saved evidence and interpretation\n\n"
           "`training-results.csv` records each run's training type, rewards, success rates, criterion "
           "crossing and elapsed times. `evaluation-history.csv` records every evaluation. "
           "`learning-curves.csv` contains means, standard deviations and confidence intervals. "
           "Each run directory retains episode logs, every actor/critic update, worker transitions, "
           "fresh-target outcomes and final/threshold checkpoints. `protocol.json` records the exact "
           "hyperparameters and source hashes, verified by the analysis.\n\n"
           "Missing criterion crossings are censored at 20,000 interactions and remain missing; "
           "reached-only averages must be read alongside the crossing fraction. Performance on fixed "
           "monitoring targets does not guarantee the same performance on fresh targets. "
           "These measurements apply to this simulator, budget and machine. The earlier three-seed "
           "comparison is preserved separately.\n\n"
           "To reproduce: `python -m ddpg.benchmark --output results/another-study --steps 20000 --seeds 0 1 ... 29` "
           "(in PowerShell, use `--seeds (0..29)`)."),
    ])
    notebook.metadata = dict(kernelspec=dict(display_name="Python (project .venv)", name="python3", language="python"))
    path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="results/worker-comparison-30-seeds")
    parser.add_argument("--notebook", default="notebooks/ddpg_30_seed_comparison.ipynb")
    args = parser.parse_args()
    summary = export_study(args.input, args.notebook)
    print(json.dumps(summary["groups"], indent=2))


if __name__ == "__main__":
    main()
