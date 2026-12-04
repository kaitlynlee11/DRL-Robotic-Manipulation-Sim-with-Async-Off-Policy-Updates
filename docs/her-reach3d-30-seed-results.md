# reach3d: asynchronous DDPG with HER versus uniform replay

This is a historical-baseline comparison with 30 seeds (0-29), each of 1, 2 and 4 collectors, and both replay strategies. Each run has 20,000 REAL interactions, 1,000 random warmup interactions and 19,000 optimizer updates. Synthetic goals do not increase either budget. There are 90 new HER runs and 90 pre-existing uniform runs for this task; no fresh uniform controls were trained for the final comparison.

## Representation and fairness

HER uses goal-conditioned observations: 15 inputs for reaching (including dwell), and 16 for door pushing (including desired angle and dwell). The pre-existing uniform policies used 14 inputs. Hidden layers, learning hyperparameters, task rewards, evaluation seeds and real-interaction/update budgets match the reference protocols, but the input representations differ. This comparison therefore does not isolate the causal effect of replay alone. Timing is also from separate batches on the same machine. Fresh uniform trials collected before the user's plan change are excluded from analysis.

Historical uniform source: `results/worker-comparison-30-seeds`.

## HER semantics

The future strategy draws achieved positions (reach) or achieved opening angles (door) from the same worker's same episode, using future states already received by the learner. At sampling time 80% of transitions are candidates for relabeling. Goal-dependent observations, both dwell-counter observations, rewards and true-terminal flags are recomputed. A relabel is rejected if its goal would already have terminated the episode before the sampled transition, or the door goal is below 0.05 rad. Rejections retain the original transition; the realized ratio is logged. Original-goal terminal flags are not copied to hindsight samples. Time-limit/collection cutoffs continue to bootstrap. Replay retains real transitions and episode context; hindsight is generated during minibatch sampling, without expanding the replay capacity.

This adapts [Hindsight Experience Replay](https://arxiv.org/abs/1707.01495) to the existing dense rewards and five-step success rules. It is not a replication of the paper's sparse-reward benchmarks. Evaluation always uses original goals without relabeling or exploration.

## Final results

Values are mean +/- sample SD across 30 seeds. Success is fresh-test percent (SD in percentage points).

| Workers | Replay | Evaluation reward | Fresh success | Training seconds | Criterion reached | Actual HER fraction |
|---:|---|---:|---:|---:|---:|---:|
| 1 | uniform | -9.79 +/- 2.64 | 96.93 +/- 6.86 | 75.33 +/- 6.65 | 28/30 | 0.0% |
| 1 | her | -9.13 +/- 2.38 | 99.67 +/- 1.21 | 146.76 +/- 11.84 | 30/30 | 66.1% |
| 2 | uniform | -9.65 +/- 2.54 | 98.23 +/- 4.45 | 75.58 +/- 6.97 | 30/30 | 0.0% |
| 2 | her | -9.11 +/- 2.36 | 99.33 +/- 3.47 | 145.89 +/- 8.05 | 29/30 | 66.1% |
| 4 | uniform | -9.61 +/- 2.97 | 97.73 +/- 5.64 | 77.20 +/- 6.49 | 29/30 | 0.0% |
| 4 | her | -9.18 +/- 2.88 | 99.30 +/- 3.48 | 149.38 +/- 9.30 | 29/30 | 65.4% |

## Seed-paired HER minus uniform differences

Intervals are 95% percentile seed-bootstrap intervals (10,000 resamples). An interval containing zero does not clearly distinguish a mean difference or prove equivalence.

- 1 workers, pp fresh success: +2.73, 95% CI [+0.60, +5.50].
- 1 workers, s training time: +71.43, 95% CI [+67.04, +76.57].
- 2 workers, pp fresh success: +1.10, 95% CI [-0.90, +3.30].
- 2 workers, s training time: +70.30, 95% CI [+66.89, +73.87].
- 4 workers, pp fresh success: +1.57, 95% CI [-0.70, +4.07].
- 4 workers, s training time: +72.18, 95% CI [+68.30, +76.26].

## Learning curves

![HER versus uniform against real interactions](../results/her-vs-uniform-30-seeds/reach3d-her-vs-uniform-step.png)

![HER versus uniform against wall time](../results/her-vs-uniform-30-seeds/reach3d-her-vs-uniform-wall_seconds.png)

Time curves use the common observed time range within each group; they do not extrapolate. Bands are pointwise confidence intervals, not individual-run spread or simultaneous bands. The 90% monitoring criterion requires two consecutive evaluations; missed crossings are censored at 20,000 interactions and reached-only means in the JSON must be interpreted with reached counts. Success near its ceiling, dense rewards, one machine and a fixed budget limit conclusions. HER reward/terminal computations add real runtime overhead; more replay computation is not free.

[Per-run data](../results/her-vs-uniform-30-seeds/reach3d-run-results.csv). The historical source above and new subdirectory `reach3d-her` contain all original episode/transition/update logs, monitoring curves, test outcomes, protocols, source hashes, summaries and checkpoints. Both new HER task substudies passed the exact-real-budget raw-log audit before this report was generated.
