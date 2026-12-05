# DRL-Robotic-Manipulation-Sim-with-Async-Off-Policy-Updates
Research Project for EN.525.637.81: Foundations of Reinforcement Learning based on Deep Reinforcement Learning for Robotic Manipulation with Asynchronous Off-Policy Updates by  Gu et al. (2017)

See the [project proposal](docs/DRL-project-proposal.md) and [DDPG and asynchronous learning background](docs/background.md).

## Setup

Use Python 3.11 or newer. From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

The `gymnasium[mujoco]` extra installs the modern MuJoCo bindings; no `mujoco-py` setup or separate MuJoCo license is needed. Headless training uses no viewer. `--render` requires a working desktop/OpenGL context.

`requirements-lock.txt` records the exact packages validated on Windows/Python 3.13. Install it instead of `requirements-dev.txt` to recreate that environment; use the broader requirements for other supported Python versions.

## Train and evaluate

```powershell
# Short integration run; this does not establish convergence.
.\.venv\Scripts\python.exe -m ddpg.train --steps 300 --warmup 64 --batch-size 32 --hidden 64 --eval-every 150 --eval-episodes 2 --output runs/smoke

# Full baseline, with a separate output directory for each seed.
.\.venv\Scripts\python.exe -m ddpg.train --steps 100000 --seed 0 --output runs/ddpg-seed0

# Deterministic evaluation; add --render to watch the arm.
.\.venv\Scripts\python.exe -m ddpg.train --checkpoint runs/ddpg-seed0/checkpoint.pt --eval-episodes 20 --seed 100

.\.venv\Scripts\python.exe -m pytest -q
```

Use `python -m ddpg.train --help` for options. The baseline is CPU by default; `--device cuda` requires a compatible PyTorch installation. Existing output directories are rejected to protect experiment results.

Each run writes `config.json` (settings and library versions), `episodes.csv` (training returns, lengths, any-step success and final distance), `evaluation.csv` (noise-free return, success rate, distance, aggregate training steps, updates and elapsed time), and `checkpoint.pt` (networks and optimizers). Evaluation uses a separate environment with fixed seeds and does not add data to replay. Wall-clock logs include evaluation overhead. Checkpoints support evaluation, not exact training resumption: replay and random-generator state are not saved. Training defaults are a starting point and have not been tuned or shown to solve the task.

`ddpg/agent.py` implements uniform replay, bounded actor actions, a critic, detached Bellman targets and soft target updates. `ddpg/env.py` adds a configurable success metric to standard MuJoCo `Reacher-v5` without changing rewards or episode limits. True terminations stop bootstrapping; time-limit truncations retain it.

This command runs the proposal's **single-worker DDPG baseline**. The asynchronous extension below implements centralized learning with 1, 2, or 4 collectors. The background explains its relationship to Gu et al.'s asynchronous NAF algorithm.

## Interactive notebook: 3D reaching and door opening

The [Jupyter notebook](notebooks/ddpg_interactive.ipynb) adds interactive learning curves, a MuJoCo episode player, trained/untrained comparisons, and start/stop controls for fresh single-agent training. It includes actual measured runs and saved policies. Install notebook dependencies and launch it from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-notebook.txt
.\.venv\Scripts\python.exe -m jupyterlab notebooks/ddpg_interactive.ipynb
```

In VS Code, open the notebook and select `.venv/Scripts/python.exe` as its kernel, then run all cells. The training button starts a new run; existing experiments are preserved. Widget controls require a live kernel and MuJoCo rendering requires an OpenGL context.

These new tasks use a simplified three-axis Cartesian end effector, including passive-door contact physics, rather than the paper's full articulated robot and latch. The reaching agent's first observed noise-free success occurred after **8.58 training seconds / 4,000 interactions**. It met the monitoring criterion after **36.90 seconds / 14,000 interactions** and scored **83% on 100 fresh targets**. The door agent met its criterion after **8.50 seconds / 4,000 interactions**, with **100% fresh-start success**. These are single-seed measurements on this machine. See the [experiment report](docs/notebook-experiments.md) for success definitions, timing boundaries, limitations and evidence.

## Asynchronous collection: 1, 2 and 4 workers

`ddpg.parallel` runs independent MuJoCo environment processes feeding one learner-owned shared replay buffer. One centralized learner updates the actor, critic and targets; collectors receive versioned actor snapshots through locked shared memory. A bounded transition queue limits lag, and atomic interaction tickets enforce one aggregate budget across all workers. There is no per-step collection barrier and workers never update the critic or optimizers.

Report plotting and notebook controls require `requirements-notebook.txt`; the headless parallel trainer uses the base requirements.

```powershell
# One run, using the current random 3D reaching task.
.\.venv\Scripts\python.exe -m ddpg.parallel --workers 4 --steps 20000 --seed 3 --output results/parallel-w4-seed3

# Matched 1/2/4-worker study, three seeds each; choose a fresh output directory.
.\.venv\Scripts\python.exe -m ddpg.benchmark --output results/worker-comparison-new --steps 20000 --seeds 0 1 2
.\.venv\Scripts\python.exe -m ddpg.comparison --input results/worker-comparison-new --report docs/worker-comparison-new.md
```

Use the module entry points from a terminal; custom Python scripts that start workers must call them under `if __name__ == '__main__':` for Windows spawn compatibility. The recorded [worker comparison report](docs/worker-comparison.md) and the final notebook section compare all requested metrics. Every run records training episode rewards/success, noise-free evaluations, per-update actor and critic loss, per-transition policy lag and queue delay, per-worker contributions, threshold interactions/time, full-budget training wall time, fresh-target test scores, and final/threshold checkpoints.

The matched study uses **20,000 total interactions and 19,000 learner updates per run**, three seeds, and the same network/replay/noise settings for every worker count. The 90% target requires two consecutive fixed-target evaluations. Training continues to the common budget; unsuccessful threshold runs remain censored. Wall time includes model/worker setup, learning, monitoring, I/O and shutdown; fresh-target test time is separate. Asynchronous scheduling is nondeterministic. Saved policies support evaluation, not exact resumption.

## Thirty-seed study

The [30-seed results summary](docs/30-seed-results-summary.md) compares rewards, success, sample efficiency, training time, critic loss, and uncertainty across all three configurations.

The expanded [30-seed notebook](notebooks/ddpg_30_seed_comparison.ipynb) examines 90 fresh runs: seeds 0-29 for each of 1, 2 and 4 asynchronous workers, using the comparison report's unchanged hyperparameters. The earlier three-seed results remain separate.

Saved outputs include [per-run rewards, success rates, training types and times](results/worker-comparison-30-seeds/training-results.csv), [all evaluation checkpoints](results/worker-comparison-30-seeds/evaluation-history.csv), [learning-curve data](results/worker-comparison-30-seeds/learning-curves.csv), and [summary statistics](results/worker-comparison-30-seeds/study-summary.json). PNG and SVG figures show reward/success versus interactions and wall time, plus the distribution of full-budget training times. Curve bands are 95% pointwise bootstrap confidence intervals across training seeds; individual seed curves and sample standard deviations are also retained. The final fresh-target test uses 100 episodes per seed.

```powershell
# Reproduce training in a fresh directory (90 sequential runs).
.\.venv\Scripts\python.exe -m ddpg.benchmark --output results/another-30-seed-study --steps 20000 --seeds (0..29)

# Audit and regenerate the recorded study's analysis and separate notebook.
.\.venv\Scripts\python.exe tools/verify_worker_results.py results/worker-comparison-30-seeds
.\.venv\Scripts\python.exe -m ddpg.seed_study --input results/worker-comparison-30-seeds
.\.venv\Scripts\python.exe tools/execute_notebook.py notebooks/ddpg_30_seed_comparison.ipynb
```

`protocol.json` records the reference hyperparameters and training-source hashes; the analysis rejects incomplete runs or changed settings/source. The 30-seed notebook reads saved results without launching new training. Timing includes model and worker setup, collection, learning, monitoring, I/O and shutdown; fresh-target testing is included only in the separate total-run time.

## Asynchronous NAF

The [NAF door-pushing study](docs/naf-door-10-seed-results.md) and [NAF reaching study](docs/naf-reach3d-10-seed-results.md) use seeds 0–9, 1/2/4 environment collectors, one centralized learner and shared uniform replay. Each run retains DDPG's 20,000 aggregate-interaction budget and 19,000 updates. NAF jointly learns its value, greedy-mean and quadratic-advantage branches with one Bellman-regression optimizer. There is no separate actor objective or HER.

Run or resume the study with `./.venv/Scripts/python.exe -m ddpg.naf_study run`. Outputs and live status are in `results/naf-10-seeds`; the Markdown reports and learning curves generate after training and audits complete. The manifest records settings, source snapshots and the definition of success versus cumulative learner updates per 1,000 wall-clock seconds. Saved NAF checkpoints load with `ddpg.naf.NAF.load(path)`.
