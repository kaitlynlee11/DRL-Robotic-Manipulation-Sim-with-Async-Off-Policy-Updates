# reach3d: asynchronous NAF, 10 training seeds

Completed seeds 0-9 with 1, 2 and 4 independent environment collectors: 30 runs for this task. Each run has one centralized learner, one shared uniform replay buffer, 20,000 aggregate real interactions, 1,000 random warmup interactions and 19,000 Q-regression updates. Collector inference never updates parameters. All runs passed raw transition, unique-ticket, per-worker contribution, update-count, loss, criterion and held-out-test audits.

## Algorithm and fixed protocol

NAF uses `Q(s,a) = V(s) - 0.5 * (a-mu(s))^T L(s)L(s)^T (a-mu(s))`, with analytic greedy action `mu(s)`. Three independent two-128-ReLU branches produce bounded mu, scalar V and packed lower-triangular L. One Adam optimizer (lr 0.001) jointly minimizes Bellman MSE; there is no actor-gradient objective. Targets use `r + 0.98 * (1-terminated) * V_target(next)`, and Polyak tau is 0.005. Replay capacity is 100,000 and batch size 128. The diagonal log entries are clipped to [-5,5] before exponentiation; L starts at identity and the global gradient norm is clipped at 10. These stabilization choices are declared before the study. This is model-free NAF, with no HER, demonstrations or imagination rollouts, not an exact replication of the paper.

Collectors receive locked greedy-mean snapshots every 64 learner updates and refresh at 16-transition boundaries. The queue capacity is eight chunks. Exploration matches DDPG's global schedule: Gaussian std max(0.05, 0.2*(1-step/20000)). Observations match the goal-conditioned uniform controls: 15 inputs for reaching and 16 for door, including dwell state. Reaching succeeds within 0.025 m for five steps; door uses corrected progress_v2 rewards and requires >=45 degrees for five steps. Each episode has a 100-step limit. Evaluation uses 20 fixed starts every 2,000 interactions and 100 fresh final starts. Evaluation transitions never enter replay. Timeouts bootstrap; genuine success terminals do not. The learner and all collectors use one CPU thread each; run order rotates worker counts and alternates task order by seed.

## Results

Mean +/- sample SD across ten seeds. Success is fresh-test percent; success SD is in percentage points.

| Workers | Training type | Training reward | Fresh reward | Fresh success (%) | Wall seconds | Criterion reached |
|---:|---|---:|---:|---:|---:|---:|
| 1 | NAF / async / uniform | -40.91 +/- 25.80 | -18.33 +/- 11.71 | 58.60 +/- 47.39 | 129.11 +/- 99.87 | 4/10 |
| 2 | NAF / async / uniform | -57.01 +/- 26.73 | -23.24 +/- 11.23 | 36.20 +/- 41.07 | 122.43 +/- 89.05 | 3/10 |
| 4 | NAF / async / uniform | -54.40 +/- 44.08 | -27.43 +/- 34.82 | 50.10 +/- 50.86 | 125.64 +/- 89.15 | 5/10 |

The monitoring criterion is >=90% success at two consecutive evaluations. Missing crossings are censored at 20,000 interactions. A crossing does not guarantee final or sustained reliability. Full-budget training continues after crossing.

## Learning curves

![Reward and success versus interactions](../results/naf-10-seeds/reach3d-learning-curves-step.png)

![Reward and success versus wall time](../results/naf-10-seeds/reach3d-learning-curves-wall_seconds.png)

Bands are +/- one seed SD, not confidence intervals, and may extend beyond the valid success range. Time curves use the interval observed in every seed of each worker group; they do not extrapolate.

## Success versus updates per 1,000 seconds

![Success versus cumulative learner throughput, all worker counts](../results/naf-10-seeds/reach3d-success-vs-updates-per-1000-seconds.png)

The x-axis is `1000 * cumulative learner updates / elapsed training wall seconds`. At each matched interaction checkpoint, per-seed throughput ratios and success rates are averaged equally across ten seeds. Lines connect checkpoints in training order, not increasing throughput order; throughput can decrease. The '20k' annotation marks the final interaction checkpoint. This is a throughput/performance plot, not a count of updates or a direct measurement of sample efficiency. Timing includes startup, collection, optimization, monitoring and I/O; fresh final tests are outside training wall time.

![Q loss versus updates](../results/naf-10-seeds/reach3d-critic-loss.png)

## Evidence and interpretation

[Per-run metrics and training types](../results/naf-10-seeds/training-results.csv) · [Every evaluation checkpoint](../results/naf-10-seeds/evaluation-history.csv) · [Throughput plot data](../results/naf-10-seeds/reach3d-success-vs-updates-per-1000-seconds.csv) · [Protocol](../results/naf-10-seeds/manifest.json). Raw run directories also contain episodes.csv, updates.csv, transitions.csv, test_episodes.json and NAF checkpoints. actor_loss is blank because NAF does not optimize a separate actor loss. Q loss is a fit to bootstrapped targets, not task success. Ten seeds, simple tasks, one machine and asynchronous scheduling limit conclusions about algorithm superiority or general scaling.

References: [Gu et al., Continuous Deep Q-Learning with Model-based Acceleration, Section 4](https://arxiv.org/abs/1603.00748); [Gu et al., Deep Reinforcement Learning for Robotic Manipulation with Asynchronous Off-Policy Updates](https://arxiv.org/abs/1610.00633).
