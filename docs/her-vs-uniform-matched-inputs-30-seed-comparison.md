# HER versus uniform replay: identical-input reruns

This comparison uses the 180 HER-only runs followed by **180 fresh uniform controls**. Uniform training began only after the HER-only batch, its raw-log audits and historical-baseline reports completed. Earlier setup uniform runs and the original 14-input uniform baselines are excluded.

Both arms use identical goal-conditioned inputs: 15 for reaching, 16 for corrected-reward door pushing. The hidden networks (two 128-unit ReLU layers), learning rates (0.001/0.001), gamma (0.98), tau (0.005), batch size (128), 100,000-real-transition replay capacity, seeds 0-29, action noise, 1,000-step warmup, 20,000 aggregate interactions and 19,000 updates per run match. The physical tasks, original goals, success rules and rewards are unchanged. HER attempts future-goal relabeling for 80% of samples; uniform never relabels. Evaluation uses the same original-goal monitoring and fresh-test seeds.

## Final performance and learning speed

Values are mean +/- sample SD across 30 training seeds. Success SD is in percentage points. Episode lengths below describe noise-free fresh tests; shorter is not necessarily better when failures are mixed in, so read lengths with success. Raw reward comparisons are valid within each task because the goal-conditioned arms use the same reward.

| Task | Workers | Replay | Fresh reward | Fresh success (%) | Training seconds | Fresh episode length | Criterion reached |
|---|---:|---|---:|---:|---:|---:|---:|
| reach3d | 1 | HER | -8.76 +/- 0.89 | 99.67 +/- 1.21 | 146.76 +/- 11.84 | 20.69 +/- 1.03 | 30/30 |
| reach3d | 1 | UNIFORM | -9.42 +/- 1.54 | 96.80 +/- 6.24 | 55.66 +/- 1.27 | 23.35 +/- 5.12 | 27/30 |
| reach3d | 2 | HER | -8.79 +/- 0.95 | 99.33 +/- 3.47 | 145.89 +/- 8.05 | 21.01 +/- 2.91 | 29/30 |
| reach3d | 2 | UNIFORM | -9.04 +/- 0.94 | 99.17 +/- 1.39 | 55.72 +/- 0.92 | 21.55 +/- 1.60 | 29/30 |
| reach3d | 4 | HER | -8.84 +/- 1.27 | 99.30 +/- 3.48 | 149.38 +/- 9.30 | 20.95 +/- 2.85 | 29/30 |
| reach3d | 4 | UNIFORM | -9.17 +/- 1.72 | 98.00 +/- 7.05 | 56.30 +/- 1.21 | 22.18 +/- 5.64 | 29/30 |
| door | 1 | HER | 40.77 +/- 14.57 | 93.33 +/- 25.37 | 138.87 +/- 15.22 | 30.73 +/- 18.83 | 29/30 |
| door | 1 | UNIFORM | 44.64 +/- 0.27 | 100.00 +/- 0.00 | 56.16 +/- 0.90 | 25.82 +/- 1.09 | 30/30 |
| door | 2 | HER | 35.00 +/- 21.94 | 83.33 +/- 37.90 | 140.74 +/- 20.28 | 38.10 +/- 28.16 | 28/30 |
| door | 2 | UNIFORM | 44.68 +/- 0.06 | 100.00 +/- 0.00 | 56.34 +/- 0.99 | 25.64 +/- 0.15 | 30/30 |
| door | 4 | HER | 38.78 +/- 17.82 | 90.00 +/- 30.51 | 142.19 +/- 22.23 | 33.17 +/- 22.66 | 27/30 |
| door | 4 | UNIFORM | 44.67 +/- 0.07 | 100.00 +/- 0.00 | 57.06 +/- 0.71 | 25.67 +/- 0.29 | 30/30 |

## Seed-paired HER minus uniform differences

95% percentile-bootstrap intervals use 10,000 resamples of training-seed pairs. Positive success/reward differences favor HER; positive time differences mean HER is slower. Intervals containing zero do not clearly distinguish a mean difference and do not prove equivalence.

| Task | Workers | Success difference (pp), 95% CI | Reward difference, 95% CI | Time difference (s), 95% CI |
|---|---:|---:|---:|---:|
| reach3d | 1 | +2.87 [+0.83, +5.27] | +0.67 [+0.27, +1.14] | +91.10 [+87.48, +95.76] |
| reach3d | 2 | +0.17 [-1.40, +1.23] | +0.25 [-0.06, +0.52] | +90.16 [+87.55, +93.19] |
| reach3d | 4 | +1.30 [-1.17, +4.40] | +0.33 [-0.21, +0.94] | +93.08 [+89.98, +96.62] |
| door | 1 | -6.67 [-16.67, +0.00] | -3.87 [-9.54, -0.08] | +82.72 [+76.86, +87.47] |
| door | 2 | -16.67 [-30.00, -3.33] | -9.68 [-17.65, -1.96] | +84.39 [+77.53, +91.86] |
| door | 4 | -10.00 [-23.33, +0.00] | -5.89 [-13.57, -0.05] | +85.13 [+77.33, +93.12] |

## Learning curves and detailed task reports

### reach3d

![Reward and success against real interactions](../results/her-vs-uniform-30-seeds/reach3d-her-vs-uniform-matched-inputs-step.png)

![Reward and success against wall time](../results/her-vs-uniform-30-seeds/reach3d-her-vs-uniform-matched-inputs-wall_seconds.png)

[Detailed reach3d matched-input report](her-reach3d-matched-inputs-30-seed-results.md).

### door

![Reward and success against real interactions](../results/her-vs-uniform-30-seeds/door-her-vs-uniform-matched-inputs-step.png)

![Reward and success against wall time](../results/her-vs-uniform-30-seeds/door-her-vs-uniform-matched-inputs-wall_seconds.png)

[Detailed door matched-input report](her-door-matched-inputs-30-seed-results.md).

## Interpretation and limitations

Compare return/success versus real interactions for sample efficiency and versus measured wall time for computational efficiency. The dense rewards and high final success can limit observable HER gains. HER computation is included in its timing. A 90% success criterion requires two consecutive monitoring checks; missing crossings remain censored at 20,000 interactions. Critic loss is recorded per update in the raw logs and does not directly measure task performance.

The input representations are now matched, unlike the separate historical comparison. However, all uniform controls were intentionally run AFTER HER, so machine load and temporal/batch effects remain timing confounders. Asynchronous schedules are nondeterministic. This one-machine, fixed-budget comparison does not establish a universal ranking or scaling to physical robots.

HER raw data: `results/her-vs-uniform-30-seeds`. Uniform raw data: `results/goal-conditioned-uniform-controls-30-seeds`. Each task/replay group retains manifests, configuration/source hashes, episode and transition logs, per-update critic/actor losses, evaluations, fresh tests and checkpoints. All four 90-run groups passed the raw-log audit. The original reports and historical-baseline comparisons are preserved.
