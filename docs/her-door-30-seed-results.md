# door: asynchronous DDPG with HER versus uniform replay

This is a historical-baseline comparison with 30 seeds (0-29), each of 1, 2 and 4 collectors, and both replay strategies. Each run has 20,000 REAL interactions, 1,000 random warmup interactions and 19,000 optimizer updates. Synthetic goals do not increase either budget. There are 90 new HER runs and 90 pre-existing uniform runs for this task; no fresh uniform controls were trained for the final comparison.

## Representation and fairness

HER uses goal-conditioned observations: 15 inputs for reaching (including dwell), and 16 for door pushing (including desired angle and dwell). The pre-existing uniform policies used 14 inputs. Hidden layers, learning hyperparameters, task rewards, evaluation seeds and real-interaction/update budgets match the reference protocols, but the input representations differ. This comparison therefore does not isolate the causal effect of replay alone. Timing is also from separate batches on the same machine. Fresh uniform trials collected before the user's plan change are excluded from analysis.

Historical uniform source: `results/door-pushing-progress-v2-30-seeds`.

## HER semantics

The future strategy draws achieved positions (reach) or achieved opening angles (door) from the same worker's same episode, using future states already received by the learner. At sampling time 80% of transitions are candidates for relabeling. Goal-dependent observations, both dwell-counter observations, rewards and true-terminal flags are recomputed. A relabel is rejected if its goal would already have terminated the episode before the sampled transition, or the door goal is below 0.05 rad. Rejections retain the original transition; the realized ratio is logged. Original-goal terminal flags are not copied to hindsight samples. Time-limit/collection cutoffs continue to bootstrap. Replay retains real transitions and episode context; hindsight is generated during minibatch sampling, without expanding the replay capacity.

This adapts [Hindsight Experience Replay](https://arxiv.org/abs/1707.01495) to the existing dense rewards and five-step success rules. It is not a replication of the paper's sparse-reward benchmarks. Evaluation always uses original goals without relabeling or exploration.

## Final results

Values are mean +/- sample SD across 30 seeds. Success is fresh-test percent (SD in percentage points).

| Workers | Replay | Evaluation reward | Fresh success | Training seconds | Criterion reached | Actual HER fraction |
|---:|---|---:|---:|---:|---:|---:|
| 1 | uniform | 42.72 +/- 10.63 | 96.67 +/- 18.26 | 59.88 +/- 3.39 | 30/30 | 0.0% |
| 1 | her | 40.77 +/- 14.55 | 93.33 +/- 25.37 | 138.87 +/- 15.22 | 29/30 | 53.9% |
| 2 | uniform | 42.76 +/- 10.53 | 96.67 +/- 18.26 | 61.66 +/- 5.62 | 30/30 | 0.0% |
| 2 | her | 34.99 +/- 21.94 | 83.33 +/- 37.90 | 140.74 +/- 20.28 | 28/30 | 50.2% |
| 4 | uniform | 44.64 +/- 0.12 | 100.00 +/- 0.00 | 61.85 +/- 4.30 | 30/30 | 0.0% |
| 4 | her | 38.77 +/- 17.83 | 90.00 +/- 30.51 | 142.19 +/- 22.23 | 27/30 | 52.1% |

## Seed-paired HER minus uniform differences

Intervals are 95% percentile seed-bootstrap intervals (10,000 resamples). An interval containing zero does not clearly distinguish a mean difference or prove equivalence.

- 1 workers, pp fresh success: -3.33, 95% CI [-13.33, +6.67].
- 1 workers, s training time: +78.99, 95% CI [+73.25, +83.77].
- 2 workers, pp fresh success: -13.33, 95% CI [-30.00, +0.00].
- 2 workers, s training time: +79.08, 95% CI [+71.61, +87.20].
- 4 workers, pp fresh success: -10.00, 95% CI [-23.33, +0.00].
- 4 workers, s training time: +80.34, 95% CI [+72.26, +88.68].

## Learning curves

![HER versus uniform against real interactions](../results/her-vs-uniform-30-seeds/door-her-vs-uniform-step.png)

![HER versus uniform against wall time](../results/her-vs-uniform-30-seeds/door-her-vs-uniform-wall_seconds.png)

Time curves use the common observed time range within each group; they do not extrapolate. Bands are pointwise confidence intervals, not individual-run spread or simultaneous bands. The 90% monitoring criterion requires two consecutive evaluations; missed crossings are censored at 20,000 interactions and reached-only means in the JSON must be interpreted with reached counts. Success near its ceiling, dense rewards, one machine and a fixed budget limit conclusions. HER reward/terminal computations add real runtime overhead; more replay computation is not free.

[Per-run data](../results/her-vs-uniform-30-seeds/door-run-results.csv). The historical source above and new subdirectory `door-her` contain all original episode/transition/update logs, monitoring curves, test outcomes, protocols, source hashes, summaries and checkpoints. Both new HER task substudies passed the exact-real-budget raw-log audit before this report was generated.
