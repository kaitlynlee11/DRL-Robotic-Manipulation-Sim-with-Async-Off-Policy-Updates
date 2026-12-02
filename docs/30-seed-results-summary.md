# Results summary: 30 seeds across 1, 2, and 4 asynchronous workers

## Main findings

All three configurations learned the reaching task well. Across 30 seeds, mean success on fresh test targets was **96.93% with 1 worker, 98.23% with 2 workers, and 97.73% with 4 workers**. Two workers had the highest observed mean test success and reached the monitoring criterion in every run. Four workers had the highest average reward during exploratory training, but this did not translate into the highest fresh-target success.

The paired 95% confidence intervals for fresh-target success differences relative to one worker include zero. These measurements therefore do not clearly distinguish a final-success advantage for either additional-worker configuration, and they do not establish equivalence. Increasing the worker count also provided no wall-clock training speedup in this experiment; four workers were modestly slower.

## Experimental setup

The study contains **90 fresh training runs**, using seeds **0-29 for each worker count**. It is separate from the earlier three-seed comparison. Each run used independent asynchronous environment collectors contributing transitions to one centralized replay buffer. One learner updated the shared actor, critic, and target networks; collectors received versioned actor snapshots and performed inference only.

The environment was the existing simplified MuJoCo **3D Cartesian reaching task**. Success required remaining within **2.5 cm** of a randomly sampled target for **five consecutive control steps**. Episodes ended on success or truncated after 100 steps. These results concern this simplified reaching environment, rather than the door-opening task or the reference paper's articulated robot.

The following settings were identical across configurations:

| Setting | Value |
|---|---|
| Actor and critic hidden layers | Two 128-unit ReLU layers each |
| Actor output | Tanh, scaled to action bounds |
| Actor / critic learning rates | 0.001 / 0.001, using Adam |
| Discount factor / target update rate | Gamma = 0.98; tau = 0.005 |
| Shared replay capacity / batch size | 100,000 transitions / 128 |
| Aggregate random warmup | 1,000 interactions per run |
| Exploration | Gaussian noise on normalized actions; common global-interaction schedule with a 0.05 standard-deviation floor |
| Total training interactions | 20,000 per run, summed across all workers |
| Learner updates | 19,000 per run |
| Actor publication / collector refresh | Every 64 learner updates / every 16-transition collector chunk |

In total, the study recorded **1,800,000 training interactions** and **1,710,000 learner updates**. Runs executed sequentially, rotating worker-count order across seeds. Hyperparameters and training-source hashes were checked against the saved protocol.

Noise-free monitoring evaluated 20 fixed targets every 2,000 interactions. Final policies were tested on 100 fresh targets per seed, giving **3,000 fresh test episodes per configuration**. Target seeds were matched across worker counts for each training seed. Evaluation transitions did not enter replay or count toward the training budget.

## Rewards and success rates

The table reports **mean +/- sample standard deviation across 30 training seeds**, with equal weight per seed. Rate standard deviations are in percentage points. Larger, less-negative rewards indicate better performance under the task's reward function.

| Workers | Training episode reward, whole run | Final monitoring reward | Final monitoring success | Fresh-target success |
|---:|---:|---:|---:|---:|
| 1 | -20.44 +/- 3.03 | -9.79 +/- 2.64 | 96.83% +/- 7.93 pp | 96.93% +/- 6.86 pp |
| 2 | -19.81 +/- 2.58 | -9.65 +/- 2.54 | 97.67% +/- 5.83 pp | 98.23% +/- 4.45 pp |
| 4 | -19.13 +/- 2.59 | -9.61 +/- 2.97 | 97.83% +/- 5.52 pp | 97.73% +/- 5.64 pp |

Training rewards include exploration and average all completed episodes throughout learning. Monitoring rewards describe the final noise-free policy on the fixed monitoring targets. They should not be interpreted as the same measurement. Final mean rewards on fresh targets were **-9.46, -9.21, and -9.28** for 1, 2, and 4 workers, respectively.

The 95% bootstrap confidence intervals for mean fresh-target success were **94.20-99.00%**, **96.40-99.43%**, and **95.53-99.40%**, respectively. These intervals describe uncertainty in the mean across training seeds, rather than the range of individual runs.

## Interactions needed to reach the success criterion

The monitoring criterion required **at least 90% success on two consecutive evaluations**. Training continued to the full 20,000-interaction budget after a crossing, preserving a common budget for final-policy comparisons.

| Workers | Runs reaching criterion | Interactions to criterion, reached runs only | Wall seconds to criterion, reached runs only |
|---:|---:|---:|---:|
| 1 | 28/30 (93.3%) | 16,286 +/- 2,917 | 61.65 +/- 12.48 |
| 2 | 30/30 (100%) | 15,200 +/- 2,759 | 57.24 +/- 11.55 |
| 4 | 29/30 (96.7%) | 15,448 +/- 2,923 | 59.82 +/- 13.13 |

Two workers had the best observed criterion-reaching fraction and the lowest conditional mean interaction count. However, these interaction/time averages include only runs that reached the criterion: two one-worker runs and one four-worker run were **right-censored at 20,000 interactions**. The conditional means are not unconditional estimates of time to success. Crossings are also only observed on the 2,000-interaction evaluation grid. Meeting the criterion on monitoring targets does not guarantee the same success rate on fresh targets or prevent later performance fluctuations.

## Training time and critic loss

| Workers | Full-budget training wall time (s) | Total run time including fresh test (s) | Critic MSE, final 2,000 updates |
|---:|---:|---:|---:|
| 1 | 75.33 +/- 6.65 | 75.92 +/- 6.67 | 0.01517 +/- 0.00551 |
| 2 | 75.58 +/- 6.97 | 76.14 +/- 7.03 | 0.01538 +/- 0.00975 |
| 4 | 77.20 +/- 6.49 | 77.78 +/- 6.57 | 0.01637 +/- 0.01359 |

Training wall time includes model setup, worker startup, collection, optimization, monitoring evaluation, logging/checkpoint I/O, and worker shutdown. Fresh-target testing is included only in total run time. Interpreter/module import before the training call is excluded. Summed training wall time across all 90 runs was **6,843.62 seconds, or 114.06 minutes**.

Every learner update's critic loss was recorded. The table first averages each run's final 2,000 losses, then summarizes those averages across seeds. Critic MSE measures agreement with bootstrapped Bellman targets; it is not a direct measure of task success, and a smaller loss need not imply a better policy.

## Paired comparisons and uncertainty

These differences match the same training seed across configurations. Positive success/reward differences favor the additional-worker configuration; positive time differences indicate slower training. Confidence intervals use **10,000 percentile-bootstrap resamples of the 30 seed pairs**, with analysis RNG seed 20261201.

| Comparison | Fresh-target success difference (pp), 95% CI | Fresh-target reward difference, 95% CI | Training-time difference (s), 95% CI |
|---|---:|---:|---:|
| 2 versus 1 worker | +1.30 [-1.70, +4.47] | +0.25 [-0.41, +0.91] | +0.25 [-0.72, +1.47] |
| 4 versus 1 worker | +0.80 [-2.33, +4.20] | +0.18 [-0.44, +0.85] | +1.87 [+0.38, +3.87] |

Neither added-worker configuration has a clearly separated final success or fresh-target reward advantage over one worker under these intervals. Two-worker training time is also not clearly distinguishable from one worker. Four workers incurred a small positive time difference, approximately **2.5% of the one-worker mean**. These are estimates for this machine and workload, not a universal ranking of worker counts.

## Learning curves

![Reward and success versus aggregate interactions](../results/worker-comparison-30-seeds/learning-curves-interactions.png)

![Reward and success versus elapsed training time](../results/worker-comparison-30-seeds/learning-curves-time.png)

![Training-time distributions across seeds](../results/worker-comparison-30-seeds/training-times.png)

Thin lines show individual seeds; thick lines show means. Shaded bands are **95% pointwise bootstrap confidence intervals**, not simultaneous confidence bands or individual-run variability bounds. The learning curves show broadly similar reward improvement across worker counts, with substantial individual-seed fluctuations in success. The wall-time mean curves stop at the time observed in every seed; individual curves continue through each run's final evaluation. No extrapolation is used for the mean curves.

## Interpretation and limitations

Increasing workers slightly improved the observed average training rewards and criterion-reaching outcomes, but did not produce a clearly distinguishable final-policy advantage over one worker. The larger study therefore does not support treating the earlier three-seed result, in which four workers appeared substantially better, as a stable general ranking. These are fresh asynchronous runs; scheduling-dependent experience ordering can also change outcomes for repeated seed identifiers.

Additional collectors can increase experience diversity, but the fixed update ratio also fixes the central learner's optimization workload. For this inexpensive simulator, extra collectors did not reduce measured training time. A learner bottleneck and communication/snapshot overhead are plausible explanations; this study does not isolate those causes experimentally.

The conclusions are limited to this simplified reaching task, a 20,000-interaction budget, and one CPU-based Windows machine. Runs used Python 3.13.12, PyTorch 2.15.0+cpu, Gymnasium 1.2.3, MuJoCo 3.17.0, and one PyTorch thread per process. Runtime variation across the sequential batch is visible in the timing plot; rotating order reduces order confounding but does not remove all system-load effects. There are only 20 monitoring targets per seed, success is close to its ceiling at the final budget, and the reward depends on episode length because successful episodes terminate early. Results do not establish scaling for expensive simulators, GPUs, physical robots, or the paper's full manipulation tasks.

## Saved evidence

- [Per-run rewards, success rates, training types, and times](../results/worker-comparison-30-seeds/training-results.csv)
- [All 990 monitoring checkpoints](../results/worker-comparison-30-seeds/evaluation-history.csv)
- [Learning-curve means, standard deviations, and confidence intervals](../results/worker-comparison-30-seeds/learning-curves.csv)
- [Full aggregate statistics and paired comparisons](../results/worker-comparison-30-seeds/study-summary.json)
- [Protocol, reference hyperparameters, and training-source hashes](../results/worker-comparison-30-seeds/protocol.json)
- [Interactive results notebook](../notebooks/ddpg_30_seed_comparison.ipynb)

Each run directory also contains episode records, every actor/critic update, collector transitions, fresh-test outcomes, and final/threshold checkpoints. All 90 runs passed the raw-log audit for exact budgets, unique interaction tickets, worker contributions, finite losses, criterion crossings, and matched test targets. The analysis test suite passed 19 tests, and the results notebook executed without cell errors.
