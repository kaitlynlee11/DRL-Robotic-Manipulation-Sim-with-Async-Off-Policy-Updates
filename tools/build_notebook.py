"""Regenerate the notebook source; execution is a separate verification step."""
from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb.cells = [
    md("""# DDPG: reaching, door opening, and asynchronous workers

Explore an untrained policy, inspect measured learning curves, replay the trained agent, or train a fresh agent with live progress.

**Task scope:** this is a small MuJoCo teaching environment with a three-axis Cartesian end effector. It pushes a freely hinged door open by physical contact. There is no latch, grasping hand, articulated arm, expert controller, or demonstration data. The door has no actuator. It is a stepping stone toward the paper's more demanding 7-DoF manipulation tasks, not a reproduction. The original planar Reacher baseline remains available separately.

**Success:** reaching within **2.5 cm for five consecutive steps**, or holding the door above **45 degrees for five steps**. One control step is 0.04 simulated seconds; episodes last at most 100 steps. Targets are sampled in all three dimensions. The two tasks train **separate single-agent policies** from random initialization.

Select the repository's `.venv` kernel in VS Code, or launch JupyterLab with `.venv/Scripts/python.exe -m jupyterlab` after installing `requirements-notebook.txt`. Run all cells in order. Training starts only when you click **Train one agent**. Saved output is useful without retraining; interactive controls need a live kernel."""),
    code("""from pathlib import Path
import sys

ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'ddpg' / 'agent.py').exists()), None)
if ROOT is None:
    raise RuntimeError('Start Jupyter from this repository or its notebooks directory.')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json
import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as widgets
from IPython.display import display, Markdown
from ddpg.agent import DDPG
from ddpg.experiment import Experiment, train_experiment
from ddpg.notebook_ui import training_dashboard, results_explorer, episode_viewer, rollout, read_history, learning_figure

RESULTS = ROOT / 'results'
print('Project:', ROOT)
print('Python:', sys.executable)
print('Single-environment controls below; matched asynchronous comparison at the end.')"""),
    md("""## Robot used in these experiments

The views below show the **three sliding joint linkages** as a Cartesian gantry: **orange X guide and carriage**, **green Y guide and carriage**, and **blue telescoping Z linkage** ending at the red spherical end effector. The X carriage carries the Y guide; the Y carriage carries the Z linkage. Each actor action commands one of the three slide velocities, up to 0.4 m/s per axis.

The colored linkages are a **render-only mechanical schematic driven by the actual XYZ joint positions**. The training model represents all three slides on the end-effector body; the added rails and carriages have no collision geometry, mass or effect on the trained policy. Toggle **Show XYZ sliding linkages** to compare with the original scene. During policy playback, all three linkages follow the learned motion frame by frame.

For reaching, the green sphere marks the sampled target. For door pushing, the blue panel is the passive hinged door and the gold point marks its contact location. The gray vertical post is scene geometry, not a robot link. The saved overview is visible without a running kernel; use the scene selector below to inspect other reset seeds. To watch the trained robot move, use **Replay the policy** later in this notebook."""),
    code("""# Reload helpers if this kernel was opened before the robot visuals were added.
import importlib
import ddpg.robot_visual as robot_visual
import ddpg.notebook_ui as notebook_ui

importlib.invalidate_caches()
importlib.reload(robot_visual)
notebook_ui = importlib.reload(notebook_ui)
from ddpg.notebook_ui import robot_model_figure, robot_model_viewer, episode_viewer, rollout

robot_overview = robot_model_figure(seed=0)
display(robot_overview)
plt.close(robot_overview)
display(robot_model_viewer())"""),
    md("""## How the agent learns

The actor predicts XYZ velocity commands in [-1, 1]. MuJoCo scales these to velocity-servo setpoints of ±0.4 m/s. A critic learns from replayed transitions and the actor follows the critic's action gradient. Slowly updated target networks provide Bellman targets. This is DDPG, with no demonstrations or scripted policy.

Both networks use two 128-unit ReLU layers, batch size 128, gamma 0.98, tau 0.005, and Adam at 0.001. The first 1,000 interactions use random actions. Gaussian exploration then decays from 0.2 toward 0.05. Target/door observations are available directly; there is no image perception. Reaching rewards negative distance and control effort; door rewards contact proximity, opening angle and progress, with a success bonus. Reward shaping specifies the goal, not the robot's actions.

The trainer evaluates 20 fixed random seeds every 2,000 interactions without noise. It stops after at least 90% success on **two consecutive evaluations** or when the budget is exhausted. It then tests on 100 new seeds. A single successful random target and reliability across many targets are separate measurements."""),
    md("""## Recorded timing

These results are from actual runs on this computer, not estimates. The first noise-free successful rollout is the primary time-to-first-reach measurement. Evaluations are periodic, so it is the **first observed successful checkpoint**, not the exact instant the network acquired the skill. A success during noisy training is shown separately and can occur by chance.

`training_seconds` excludes monitoring evaluation and synchronous visualization callback time; `wall_seconds` includes monitoring overhead up to the checkpoint. Timing starts immediately before reset and initial evaluation, after model setup. It includes exploration, learning and checkpoint/log I/O. Final fresh-seed testing and later video rendering are outside this timer. Live notebook plots can compete for CPU even though callback dispatch is subtracted. Each result is one seed, not a hardware-independent benchmark."""),
    code("""rows = []
for task in ('reach3d', 'door'):
    path = RESULTS / f'{task}-seed0' / 'summary.json'
    if not path.exists():
        continue
    result = json.loads(path.read_text())
    first, reliable = result['first_evaluation_success'], result['reliable_success']
    first_text = f\"{first['training_seconds']:.2f} s / {first['step']:,} steps\" if first else 'not reached'
    reliable_text = f\"{reliable['training_seconds']:.2f} s / {reliable['step']:,} steps\" if reliable else 'not reached'
    rows.append(f\"| {task} | {first_text} | {reliable_text} | {result['held_out_success_rate']:.0%} / 100 |\")
display(Markdown('| Task | First noise-free success | Monitoring criterion met | Fresh-seed test |\\n'
                 '|---|---|---|---|\\n' + '\\n'.join(rows)))"""),
    md("""## Explore the learning curves

Choose the task and switch the horizontal axis between interactions, training seconds and elapsed wall seconds. Monitoring uses the same evaluation targets at every checkpoint. The fresh-seed score is the more useful generalization check."""),
    code("display(results_explorer(RESULTS))"),
    md("""## Replay the policy

Select a saved run, choose **Trained** or **Untrained**, change the target/reset seed, then click **Load episode**. Press play or scrub the frame slider. Frames come from MuJoCo; the red sphere is the end effector, green marks the reaching target, and the gold point marks the door contact location. The orange X, green Y and blue Z sliding linkages follow the joint coordinates; these are render-only schematic links. Toggle **Show XYZ sliding linkages** before loading an episode to show or hide them. Frame time is simulated time, not training time.

On a headless machine, configure a supported MuJoCo rendering backend before starting Python. Rendering requires an OpenGL context; headless training itself does not."""),
    code("display(episode_viewer(RESULTS))"),
    md("""## Train a fresh agent

Select **Random 3D target** or **Push door open**, a seed and a maximum interaction budget. Click **Train one agent** for a new run. The dashboard updates after each evaluation; **Stop and save** ends after the current update and runs a final evaluation. Output directories are unique and existing runs are preserved. Rerun the curve/playback cells afterward to see the new run.

Training runs in a background thread so the kernel can respond to stop requests. Keep this kernel open until it finishes. If the process is killed, the most recently evaluated checkpoint and CSV remain, but a final summary may be absent. Checkpoints support evaluation, not exact training resumption."""),
    code("display(training_dashboard(RESULTS))"),
    md("""## Programmatic training (optional)

Use this API for repeatable runs without widget overhead. Every call starts a new agent. Leave the cell commented unless you want another experiment."""),
    code("""# agent, history, summary = train_experiment(
#     Experiment(task='door', seed=1, steps=40_000),
#     output=RESULTS / 'door-seed1',
#     on_evaluation=lambda history, agent: print(history[-1]),
# )
# print(json.dumps(summary, indent=2))"""),
    md("""## References and interpretation

- Gu, Holly, Lillicrap and Levine (2017), [Deep Reinforcement Learning for Robotic Manipulation with Asynchronous Off-Policy Updates](https://arxiv.org/abs/1610.00633), particularly Sections III-IV. Its primary asynchronous contribution uses NAF; these runs use DDPG with one collector.
- Lillicrap et al., [Continuous Control with Deep Reinforcement Learning](https://arxiv.org/abs/1509.02971), for the actor-critic algorithm.
- [MuJoCo actuator reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html#actuator-velocity), for physical velocity servos.
- [Project background](../docs/background.md) and [measured experiment report](../docs/notebook-experiments.md).

Door and reaching times should not be compared as equivalent problem difficulty. The door starts near the contact location, has no latch or restoring spring, and uses a shaped reward. The random targets lie in a bounded reachable box. Success here does not establish that DDPG can open a real door or solve the paper's benchmark."""),
    md("""## Compare 1, 2 and 4 asynchronous environment workers

The extension uses independent environment processes contributing transitions to **one shared replay buffer**, with **one centralized actor/critic learner**. Workers use inference-only actor copies refreshed from locked, versioned shared-memory snapshots. They do not update gradients. Every comparison run uses the same **20,000 total interactions**, 1,000 aggregate warmup actions, and **19,000 learner updates**, with three training seeds per worker count. The 1-worker reference uses this same asynchronous architecture; the older early-stopped runs above are not included.

The panels show noise-free episodic reward, success, noisy training reward, and critic MSE. Thin lines show seeds, thick lines show means, and bands show one sample standard deviation. Losses are logged every update and averaged within the 2,000-interaction evaluation intervals. The criterion is 90% success on two consecutive monitoring evaluations; runs that never meet it are censored at 20,000 interactions. Training continues after a crossing for fair final-budget comparisons.

Switch the X axis to distinguish sample efficiency from elapsed time. Timings include worker startup, monitoring and shutdown; fresh-target testing is reported separately. See the [measured report](../docs/worker-comparison.md) for all requested metrics, per-seed outcomes, limitations and commands."""),
    code("""from ddpg.notebook_ui import parallel_results_explorer
display(parallel_results_explorer(RESULTS / 'worker-comparison'))"""),
    md("""### Replay the shared learned policy

Each selected checkpoint is the centralized learner's final actor, not a separate policy trained by one worker. Change the saved worker count/seed below and load an episode to inspect the same reaching task."""),
    code("display(episode_viewer(RESULTS / 'worker-comparison'))"),
    md("""### Launch another matched comparison

Use the CLI from a terminal so the Windows spawn entry point is protected correctly. This trains all nine runs sequentially; it preserves the completed comparison. Raw files include every critic update and every worker's contribution, policy lag and queue delay.

```powershell
.\\.venv\\Scripts\\python.exe -m ddpg.benchmark --output results/worker-comparison-new --steps 20000 --seeds 0 1 2
.\\.venv\\Scripts\\python.exe -m ddpg.comparison --input results/worker-comparison-new --report docs/worker-comparison-new.md
```

For an individual run use `python -m ddpg.parallel --workers 4 --steps 20000 --seed 3 --output results/parallel-w4-seed3`. The worker count can be 1, 2 or 4. All collectors contribute to one actor and critic. The experiment report uses the simplified 3D reaching task, not the door task or a full articulated arm."""),
]
nb.metadata = dict(kernelspec=dict(display_name="Python (project .venv)", language="python", name="python3"),
                   language_info=dict(name="python", version="3.13"))
directory = ROOT / "notebooks"
directory.mkdir(exist_ok=True)
nbf.write(nb, directory / "ddpg_interactive.ipynb")

if __name__ == "__main__":
    print(directory / "ddpg_interactive.ipynb")
