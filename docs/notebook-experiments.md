# Interactive DDPG experiments and measured training time

Open [the notebook](../notebooks/ddpg_interactive.ipynb) and select the project's `.venv` Python kernel. It includes saved results, interactive learning curves, a MuJoCo episode player with frame scrubbing, untrained/trained policy comparison, and a live training dashboard with a stop-and-save button. Running all cells displays existing results; it does not launch another long training job.

## What was trained

Two independent DDPG agents were trained from random initialization, each with one environment and one learner on CPU. Neither uses demonstrations or a scripted policy. The new environments use Gymnasium's API and MuJoCo physics, with a three-axis velocity-controlled spherical end effector. They are deliberately simpler than Gu et al.'s articulated arms:

- **reach3d:** reach a uniformly sampled XYZ target in the box [0.12, -0.05, 0.15] to [0.40, 0.32, 0.42] meters. Start position is [0.25, -0.12, 0.27]. Success requires distance <= 0.025 m for five consecutive control steps.
- **door:** push a passive hinged panel beyond 45 degrees for five consecutive steps. The end effector starts near the contact location with a randomized XYZ position. Only the end effector is actuated; door motion results from contact. There is no latch, gripper, spring, articulated arm, or automatic opening action.

One control step is 0.04 simulated seconds; the episode limit is 100 steps. Successful episodes terminate. Time-limit truncations bootstrap from the final observation. These environments are separate from the original planar Gymnasium Reacher, whose behavior is unchanged.

Both use two 128-unit networks, actor/critic learning rates 0.001, gamma 0.98, tau 0.005, minibatches of 128, replay capacity 100,000, and one update per interaction after a 1,000-step random warmup. Exploration noise decays from approximately 0.2 to 0.05. Reward equations and dynamics are in [tasks.py](../ddpg/tasks.py); settings and package versions are saved in each run's `config.json`.

## Measured results

These runs were performed on November 5, 2026, on Windows 11, Python 3.13.12, CPU PyTorch 2.15.0, Gymnasium 1.2.3, MuJoCo 3.17.0, using one PyTorch thread. Both use training seed 0. Results are measurements from this machine and seed, not expected times on other hardware.

| Measurement | Random 3D reaching | Door opening |
|---|---:|---:|
| First success during noisy training | 6.72 s / 3,325 interactions | 0.77 s / 1,248 interactions |
| First observed noise-free evaluation success | **8.58 s / 4,000 interactions** | 2.76 s / 2,000 interactions |
| Two consecutive monitoring evaluations >= 90% | **36.90 s / 14,000 interactions** | **8.50 s / 4,000 interactions** |
| Elapsed wall time at that checkpoint | 38.42 s | 8.99 s |
| Final success on 100 fresh test seeds | **83/100** | **100/100** |

For the first successful noise-free reaching checkpoint, the successful target was **[0.3550, 0.0617, 0.2741] m**, evaluation seed 10004. It reached and held the tolerance in **34 control steps (1.36 simulated seconds)**. This rollout duration differs from the time spent training the network. The corresponding checkpoint is saved as `results/reach3d-seed0/first_success.pt`.

Monitoring evaluated 20 fixed seeds every 2,000 training interactions; the first observed success is therefore a checkpoint measurement, not the exact time the policy first became capable. The monitoring criterion was >= 90% success on two consecutive evaluations. The reaching agent scored 100% and then 90% on those monitoring seeds, but only 83% on fresh seeds: the result does **not** establish 90% generalization. A first success during exploratory training can occur by chance and is not evidence of a learned, reliable policy.

The door task is easier because the initial effector is near the contact point, its action space is Cartesian, and opening is rewarded densely. Its speed is not comparable to training a full robot to turn a handle and pull a latched door. These single-seed runs are an interactive baseline, not a statistical comparison or replication of the paper.

## Timing and saved evidence

`training_seconds` starts immediately before initial reset/evaluation, after model and replay setup. It includes environment interaction, learning, random exploration, and checkpoint/log I/O, and subtracts monitoring evaluation time and synchronous visualization callback time. `wall_seconds` includes monitoring overhead before the measured checkpoint. Final fresh-seed testing and video rendering happen afterward and are outside these times. Concurrent notebook visualization can still affect available CPU resources. The recorded runs used the CLI without live charts.

Each results directory includes:

- `config.json`, `episodes.csv`, and `evaluation.csv` for settings and learning history.
- `summary.json` for first exploratory success, first evaluation success, criterion time, and fresh-seed score.
- `test_episodes.json` for all 100 fresh test targets/starts and outcomes.
- `checkpoint.pt` for the final policy and `first_success.pt` for the first successful evaluated policy. These support evaluation, not exact training resumption.
- `learning-curve.png` and `rollout-final.png` as static inspection snapshots. The notebook re-renders actual simulated rollouts using the checkpoints.

See [reaching summary](../results/reach3d-seed0/summary.json) and [door summary](../results/door-seed0/summary.json) for full precision. The notebook's result table reads these files directly.

## Run a new experiment

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-notebook.txt
.\.venv\Scripts\python.exe -m jupyterlab notebooks/ddpg_interactive.ipynb

# Alternatively, train without the notebook. Choose a new output directory.
.\.venv\Scripts\python.exe -m ddpg.experiment --task reach3d --seed 1 --steps 40000 --output results/reach3d-seed1
.\.venv\Scripts\python.exe -m ddpg.experiment --task door --seed 1 --steps 40000 --output results/door-seed1
```

The widget dashboard saves new runs to unique timestamped directories. Stop requests preserve the current policy and perform final monitoring and fresh-seed testing. Exhausting a budget without meeting the criterion records `budget_exhausted` and null criterion time. Source errors record `failure.json` and propagate rather than reporting training success. Restarting the process starts a new agent.

## References

Gu, S., Holly, E., Lillicrap, T., and Levine, S. (2017), [Deep Reinforcement Learning for Robotic Manipulation with Asynchronous Off-Policy Updates](https://arxiv.org/abs/1610.00633). The paper's primary asynchronous algorithm is NAF; these measured runs are single-worker DDPG. MuJoCo's [velocity actuator reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html#actuator-velocity) describes the servo primitive used in this simplified environment.
