# reach3d: asynchronous DDPG with HER versus uniform replay

This is a matched comparison with 30 seeds (0-29), each of 1, 2 and 4 collectors, and both replay strategies. Each run has 20,000 REAL interactions, 1,000 random warmup interactions and 19,000 optimizer updates. Synthetic goals do not increase either budget. All 180 runs for this task are included.

## Representation and fairness

Both new arms use the same goal-conditioned representation: reaching appends a five-step dwell counter (15 inputs total); door appends the desired angle and dwell counter (16 inputs). The hidden architecture remains two 128-unit ReLU layers; Adam rates are 0.001/0.001, gamma 0.98, tau 0.005, capacity 100,000 real transitions, batch size 128. Exploration, snapshot intervals, evaluation seeds and all physical task parameters match the reference protocols. The original reaching reward and corrected progress_v2 door reward are retained. The old 14-input studies are historical references, not the controls used for replay-effect inference.

## HER semantics

The future strategy draws achieved positions (reach) or achieved opening angles (door) from the same worker's same episode, using future states already received by the learner. At sampling time 80% of transitions are candidates for relabeling. Goal-dependent observations, both dwell-counter observations, rewards and true-terminal flags are recomputed. A relabel is rejected if its goal would already have terminated the episode before the sampled transition, or the door goal is below 0.05 rad. Rejections retain the original transition; the realized ratio is logged. Original-goal terminal flags are not copied to hindsight samples. Time-limit/collection cutoffs continue to bootstrap. Replay retains real transitions and episode context; hindsight is generated during minibatch sampling, without expanding the replay capacity.

This adapts [Hindsight Experience Replay](https://arxiv.org/abs/1707.01495) to the existing dense rewards and five-step success rules. It is not a replication of the paper's sparse-reward benchmarks. Evaluation always uses original goals without relabeling or exploration.

## Final results

Values are mean +/- sample SD across 30 seeds. Success is fresh-test percent (SD in percentage points).

| Workers | Replay | Evaluation reward | Fresh success | Training seconds | Criterion reached | Actual HER fraction |
|---:|---|---:|---:|---:|---:|---:|
| 1 | uniform | -9.69 +/- 2.46 | 96.80 +/- 6.24 | 55.66 +/- 1.27 | 27/30 | 0.0% |
| 1 | her | -9.13 +/- 2.38 | 99.67 +/- 1.21 | 146.76 +/- 11.84 | 30/30 | 66.1% |
| 2 | uniform | -9.39 +/- 2.42 | 99.17 +/- 1.39 | 55.72 +/- 0.92 | 29/30 | 0.0% |
| 2 | her | -9.11 +/- 2.36 | 99.33 +/- 3.47 | 145.89 +/- 8.05 | 29/30 | 66.1% |
| 4 | uniform | -9.58 +/- 2.45 | 98.00 +/- 7.05 | 56.30 +/- 1.21 | 29/30 | 0.0% |
| 4 | her | -9.18 +/- 2.88 | 99.30 +/- 3.48 | 149.38 +/- 9.30 | 29/30 | 65.4% |

## Seed-paired HER minus uniform differences

Intervals are 95% percentile seed-bootstrap intervals (10,000 resamples). An interval containing zero does not clearly distinguish a mean difference or prove equivalence.

- 1 workers, pp fresh success: +2.87, 95% CI [+0.83, +5.27].
- 1 workers, s training time: +91.10, 95% CI [+87.48, +95.76].
- 2 workers, pp fresh success: +0.17, 95% CI [-1.40, +1.23].
- 2 workers, s training time: +90.16, 95% CI [+87.55, +93.19].
- 4 workers, pp fresh success: +1.30, 95% CI [-1.17, +4.40].
- 4 workers, s training time: +93.08, 95% CI [+89.98, +96.62].

## Learning curves

![HER versus uniform against real interactions](../results/her-vs-uniform-30-seeds/reach3d-her-vs-uniform-matched-inputs-step.png)

![HER versus uniform against wall time](../results/her-vs-uniform-30-seeds/reach3d-her-vs-uniform-matched-inputs-wall_seconds.png)

Time curves use the common observed time range within each group; they do not extrapolate. Bands are pointwise confidence intervals, not individual-run spread or simultaneous bands. The 90% monitoring criterion requires two consecutive evaluations; missed crossings are censored at 20,000 interactions and reached-only means in the JSON must be interpreted with reached counts. Success near its ceiling, dense rewards, one machine and a fixed budget limit conclusions. HER reward/terminal computations add real runtime overhead; more replay computation is not free.

[Per-run data](../results/her-vs-uniform-30-seeds/reach3d-matched-inputs-run-results.csv). Uniform source `results/goal-conditioned-uniform-controls-30-seeds/reach3d-uniform` and HER source `results/her-vs-uniform-30-seeds/reach3d-her` contain all original episode/transition/update logs, monitoring curves, test outcomes, protocols, source hashes, summaries and checkpoints. All four task/replay substudies passed the exact-real-budget raw-log audit before this report was generated.

Uniform controls were started only after all 180 HER runs, their audits and historical reports completed. Earlier setup uniform trials are excluded. Separate timing batches and machine load remain limitations.
