# Measured comparison: 1, 2, and 4 asynchronous DDPG workers

## Experiment and architecture

This report summarizes 9 actual runs: 3 training seeds per worker count, each with **20,000 aggregate environment interactions**. All runs use the same new centralized-learner implementation, including the 1-worker reference. Earlier synchronous notebook runs stopped at a success threshold and are excluded from this comparison.

Each collector is an independent spawned process with its own MuJoCo environment, random stream, and inference-only actor. Collectors send transitions to a bounded queue. A single centralized learner inserts all received transitions into one replay buffer and owns the shared actor, critic, optimizers, and target networks. Workers copy a versioned shared-memory actor snapshot under a lock. Replay is logically shared by all collectors but physically owned by the learner; workers never write its NumPy arrays concurrently. Collection proceeds independently of optimization, without a per-step vector-environment barrier.

Snapshots are published every 64 learner updates and refreshed at the start of each 16-transition collector chunk. The aggregate transition queue holds eight chunks for every worker count. Additional workers can still add in-flight chunks. Atomic global ticket reservations limit the entire run to the exact interaction budget; all reserved actions are ingested before completion. Transitions arrive in scheduling-dependent order. A final next observation is stored before resetting, and only true terminations disable bootstrapping.

## Controlled settings and measurements

The task is the existing simplified **random 3D Cartesian reaching** environment, not the paper's articulated robot or the original planar Reacher. Targets are uniformly sampled between [0.12, -0.05, 0.15] and [0.40, 0.32, 0.42] m. Success requires remaining within 2.5 cm for five consecutive 0.04 s control steps. Episodes end on success or truncate at 100 steps. The reward penalizes distance and control effort and adds a success bonus.

Fixed settings: two 128-unit ReLU layers per network, Adam learning rates 0.001, gamma 0.98, tau 0.005, replay capacity 100,000, batch size 128, 1,000 total random warmup actions, then **one learner update per accepted interaction after warmup**. Every run performs 19,000 updates. Gaussian exploration decays according to the global interaction ticket, not separately per worker. Network/replay initialization uses the training seed; collector seeds are seed + 1,000,003 * worker ID.

Evaluation uses 20 fixed targets every 2,000 accepted interactions, without exploration or replay insertion. For each training seed, these evaluation targets are identical across worker counts. **Target criterion: at least 90% success on 2 consecutive evaluations.** Training continues to the full common budget after crossing the criterion. Final policies are also tested on 100 fresh targets per training seed. Monitoring targets start at seed 10,000 + 1,000 * training seed; test targets start at 100,000 + 1,000 * training seed.

Training rewards include exploration and are averaged over completed episodes. Interval means cover episodes ending since the preceding evaluation; unfinished episodes are excluded. Evaluation return/success are measured on noise-free episodes. Critic loss is Bellman-target minibatch MSE, logged **at every learner update**; plotted values average updates within each evaluation interval. The reported final loss averages the last 2,000 updates.

**Wall time** starts on entering the training function and includes model setup, worker startup, collection, learning, monitoring evaluation, logging/checkpoint I/O, and worker shutdown. Fresh-target testing is excluded from training wall time and included in the separate total run time. Threshold time is recorded after the confirming monitoring evaluation. Collectors can fill the bounded queue while the learner evaluates. Throughput uses the full training wall time. Runs execute sequentially, rotating worker-count order across seeds to reduce order effects.

Measured on Windows/Python 3.13.12, Intel64 Family 6 Model 141 Stepping 1, GenuineIntel, 16 logical CPUs; PyTorch 2.15.0+cpu, Gymnasium 1.2.3, MuJoCo 3.17.0. All models run on CPU with one PyTorch thread per process. Timings exclude interpreter/module import before the training call. No artificial simulation delay is added.

## Learning performance

Values are **mean +/- sample standard deviation across training seeds**, giving each seed equal weight. They are descriptive summaries, not confidence intervals.

| Workers | Training episode reward, whole run | Final evaluation reward | Final evaluation success | Fresh-target success |
|---:|---:|---:|---:|---:|
| 1 | -25.53 +/- 5.99 | -9.16 +/- 4.55 | 86.7 +/- 23.1% | 83.7 +/- 16.0% |
| 2 | -19.42 +/- 7.07 | -7.56 +/- 3.09 | 95.0 +/- 8.7% | 87.0 +/- 21.7% |
| 4 | -16.64 +/- 2.42 | -6.31 +/- 2.61 | 100.0 +/- 0.0% | 100.0 +/- 0.0% |

## Sample efficiency and elapsed time

A missing threshold is **right-censored at the budget**, not assigned zero or assumed to occur at the final step. Threshold means below are conditional on successful runs and must be interpreted alongside the reached count. Crossings are only observed on the evaluation grid.

| Workers | Runs reaching criterion | Interactions to criterion, reached runs only | Wall seconds to criterion, reached runs only | Full-budget training seconds | Throughput, interactions/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 2/3 | 17000 +/- 1414 | 50.33 +/- 5.49 | 59.99 +/- 1.54 | 333.5 +/- 8.6 |
| 2 | 2/3 | 14000 +/- 5657 | 40.89 +/- 16.24 | 58.17 +/- 0.43 | 343.8 +/- 2.6 |
| 4 | 3/3 | 15333 +/- 1155 | 45.61 +/- 3.80 | 59.61 +/- 1.44 | 335.6 +/- 8.0 |

## Critic loss and runtime diagnostics

| Workers | Final 2,000-update critic MSE | Average policy lag, learner updates | Startup seconds | Optimization seconds | Learner queue-wait seconds | Total run seconds, including fresh test |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.0204 +/- 0.0105 | 173.5 +/- 0.0 | 2.80 +/- 0.99 | 53.47 +/- 0.94 | 0.32 +/- 0.00 | 60.61 +/- 1.76 |
| 2 | 0.0197 +/- 0.0213 | 188.5 +/- 0.0 | 2.38 +/- 0.05 | 52.56 +/- 0.14 | 0.26 +/- 0.00 | 58.73 +/- 0.71 |
| 4 | 0.0091 +/- 0.0035 | 218.6 +/- 0.0 | 2.74 +/- 0.07 | 53.45 +/- 1.21 | 0.24 +/- 0.01 | 60.04 +/- 1.45 |

Policy lag is learner update count at replay insertion minus the actor snapshot version used for collection. It includes snapshot age, collection and queue delay; it is not gradient staleness, since there is only one optimizer. Lag summaries include warmup transitions, whose snapshot version is logged even though their actions are random. Queue wait is time the learner spends requesting transition chunks, not the time collectors spend blocked on a full queue. Per-transition queue delay and per-worker contribution counts are also saved.

## Learning curves

![Reward, success and critic loss versus interactions](../results/worker-comparison/learning-by-interactions.png)

![Reward, success and critic loss versus elapsed time](../results/worker-comparison/learning-by-time.png)

Thin lines show seeds; thick lines show means; bands show one sample standard deviation. For wall-time plots, each group's mean uses linear interpolation only over the time range observed in every seed; individual lines show their complete ranges. The critic axis is logarithmic.

## Interpretation

- **2 workers versus 1:** full-budget wall-time speedup is 1.03x (baseline mean time divided by this group's mean time); fresh-target success changes by +3.3 percentage points. 2/3 runs reach the monitoring criterion, compared with 2/3 for the 1-worker reference.
- **4 workers versus 1:** full-budget wall-time speedup is 1.01x (baseline mean time divided by this group's mean time); fresh-target success changes by +16.3 percentage points. 3/3 runs reach the monitoring criterion, compared with 2/3 for the 1-worker reference.

At the common interaction budget, **4 workers have the highest measured mean fresh-target success** (100.0%). Across runs, optimization consumes about **90% of training wall time**. This supports limited runtime scaling here: the central optimizer dominates and the learner already rarely waits for more experience. It does not establish that this worker count will remain best with additional seeds, a longer budget, or different snapshot/queue settings.

Sample efficiency must be judged against aggregate interactions and all threshold outcomes, rather than collector count or a single best seed. More collectors change experience diversity, ordering and actor age even with a fixed update ratio. An increase in throughput therefore need not improve return per interaction or final success. Since the 1-worker reference already overlaps collection with learning, extra collectors mainly help when one collector cannot keep the learner fed.

The runtime diagnostics and very cheap environment make learner optimization, process startup, serialization, and actor lag plausible limits on scaling. This is an interpretation of the measured timings, not a controlled causal decomposition. A low queue-wait time is consistent with a learner that usually has experience available. Critic loss is not a direct task-performance metric: replay composition, bootstrapped targets and the learned policy all change, so a smaller loss does not necessarily imply a better policy.

Limitations: only 3 seeds per group, a 20,000-interaction budget, small fixed monitoring target sets, and one machine. Scheduling makes asynchronous runs nondeterministic even with fixed seeds. The monitoring criterion does not establish the same success rate on fresh targets. These results do not demonstrate a statistically reliable ordering of worker counts or predict scaling for physical robots, expensive environments, or a GPU learner. The reward and early success termination also make episode return sensitive to episode length.

## Per-seed outcomes

| Workers | Seed | Final evaluation reward | Fresh success | Criterion interactions | Full-budget training seconds | Final critic MSE |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | -13.40 | 68% | > 20,000 (censored) | 61.35 | 0.0325 |
| 1 | 1 | -4.36 | 100% | 16,000 | 58.32 | 0.0144 |
| 1 | 2 | -9.71 | 83% | 18,000 | 60.30 | 0.0142 |
| 2 | 0 | -9.50 | 62% | > 20,000 (censored) | 58.49 | 0.0442 |
| 2 | 1 | -4.00 | 100% | 10,000 | 57.68 | 0.0062 |
| 2 | 2 | -9.19 | 99% | 18,000 | 58.33 | 0.0086 |
| 4 | 0 | -5.67 | 100% | 16,000 | 58.67 | 0.0083 |
| 4 | 1 | -4.08 | 100% | 14,000 | 58.90 | 0.0061 |
| 4 | 2 | -9.17 | 100% | 16,000 | 61.27 | 0.0129 |

## Reproduction and evidence

```powershell
.\.venv\Scripts\python.exe -m ddpg.benchmark --output results/worker-comparison-new --steps 20000 --seeds 0 1 2
.\.venv\Scripts\python.exe -m ddpg.comparison --input results/worker-comparison-new --report docs/worker-comparison-new.md
```

Saved evidence: [run summaries](../results/worker-comparison/run-summary.csv), [aggregate statistics](../results/worker-comparison/aggregate.json), and [manifest](../results/worker-comparison/manifest.json). Each run directory contains `config.json` (including collector process IDs/seeds), `episodes.csv`, `evaluation.csv`, `updates.csv` (every actor/critic loss), `transitions.csv` (unique tickets, worker IDs, policy versions, lag, queue delay and termination/truncation flags), `test_episodes.json`, `summary.json`, and the final checkpoint. Successful threshold crossings also save `threshold.pt`. Existing output directories are protected from overwrites. The benchmark's `--resume` skips completed runs with a matching manifest; an incomplete run must be moved to a different directory before retrying. Checkpoints are for evaluation, not exact training resumption.

The comparison is also available interactively at the end of the existing Jupyter notebook.

## References

Gu, Holly, Lillicrap, and Levine (2017), [Deep Reinforcement Learning for Robotic Manipulation with Asynchronous Off-Policy Updates](https://arxiv.org/abs/1610.00633), Section IV-A, motivates separating collectors from one trainer. The paper's asynchronous method is NAF; this project uses DDPG. [Python multiprocessing documentation](https://docs.python.org/3/library/multiprocessing.html) describes the spawn and queue primitives used for portable parallel collection.
