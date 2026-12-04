# Door pushing: 10-seed HER goal-angle ablation

Completed 90 fresh runs: seeds 0-9, 1/2/4 workers, HER candidate probabilities 0.8, 0.4, 0.2. Each run uses 20,000 real interactions, 1,000 warmup interactions and 19,000 updates. All other settings match the prior goal-conditioned door study: two 128-unit ReLU hidden layers, Adam actor/critic rates 0.001, gamma 0.98, tau 0.005, capacity 100,000, batch 128, progress_v2 reward, 16 inputs, the same exploration schedule, collector synchronization and evaluation seeds. Evaluation requires opening to 45 degrees for five consecutive steps. All runs passed budget and angle-log audits.

## Paired results

Each difference is the lower HER fraction minus the higher fraction listed in the comparison column. Intervals are 95% percentile seed-bootstrap intervals (10,000 resamples); 10 seeds provide limited precision. For the original 0.4-versus-0.8 comparison, the primary endpoint was specified before training: change in evaluation reward from 6k to 8k interactions. The 0.2 fraction was requested after the 60 initial runs finished; its contrasts are follow-up analyses. Intervals are pointwise, without correction for multiple comparisons. A positive difference means the lower fraction improved that change, which can include recovery or less decline. AUC is divided by its 8,000-interaction window to retain reward units.

| Workers | Comparison | Reward-change difference, 6k-8k [CI] | Mean reward difference, 4k-12k [CI] | Fresh success difference, pp [CI] |
|---:|---|---:|---:|---:|
| 1 | 0.4 minus 0.8 | -6.28 [-18.63, +0.35] | +2.77 [-10.95, +15.61] | +0.00 [-30.00, +30.00] |
| 1 | 0.2 minus 0.8 | -5.82 [-17.30, +0.13] | +1.56 [-13.47, +16.74] | -0.40 [-30.00, +28.80] |
| 1 | 0.2 minus 0.4 | +0.46 [-17.34, +18.42] | -1.21 [-10.78, +6.24] | -0.40 [-30.00, +29.60] |
| 2 | 0.4 minus 0.8 | +3.54 [-9.76, +19.19] | +13.84 [-1.13, +29.67] | +20.00 [+0.00, +50.00] |
| 2 | 0.2 minus 0.8 | -4.85 [-24.21, +14.18] | +11.79 [-5.83, +29.56] | +20.00 [+0.00, +50.00] |
| 2 | 0.2 minus 0.4 | -8.39 [-26.85, +7.64] | -2.06 [-13.80, +8.16] | +0.00 [+0.00, +0.00] |
| 4 | 0.4 minus 0.8 | -8.24 [-26.57, +5.84] | +5.89 [-2.97, +14.89] | +0.00 [-30.00, +30.00] |
| 4 | 0.2 minus 0.8 | +3.97 [+0.24, +8.59] | +7.66 [-3.59, +21.38] | +10.00 [+0.00, +30.00] |
| 4 | 0.2 minus 0.4 | +12.21 [+0.25, +29.18] | +1.77 [-13.64, +17.73] | +10.00 [+0.00, +30.00] |

## Goal sampling

| Workers | Candidate probability | Realized HER fraction | Accepted angles below 45 degrees | Fresh success |
|---:|---:|---:|---:|---:|
| 1 | 0.8 | 57.1% | 58.6% | 90.0% |
| 1 | 0.4 | 29.0% | 58.5% | 90.0% |
| 1 | 0.2 | 14.2% | 59.7% | 89.6% |
| 2 | 0.8 | 47.4% | 69.9% | 80.0% |
| 2 | 0.4 | 26.3% | 62.7% | 100.0% |
| 2 | 0.2 | 13.6% | 62.7% | 100.0% |
| 4 | 0.8 | 48.3% | 71.8% | 90.0% |
| 4 | 0.4 | 26.6% | 63.3% | 90.0% |
| 4 | 0.2 | 14.6% | 61.8% | 100.0% |

## Interpretation limits

This intervention tests sensitivity to the hindsight mixture; it cannot alone establish that critic error or goal interference caused a policy collapse. Lower HER also changes goal diversity and reward/terminal distributions. A small critic TD loss is not a direct measurement of Q-value accuracy. Asynchronous scheduling and logging overhead can affect policy staleness even with fixed settings. A benefit confined to some worker counts or wide intervals should be treated as mixed or inconclusive evidence, rather than confirmation. Hyperparameters remained fixed when five additional seeds were requested during the initial batch. Historical uniform runs were not rerun for this ablation.

## Learning curves

![Reward, success and critic loss versus interactions](../results/door-her-angle-ablation-5-seeds/learning-curves-step.png)

![Reward, success and critic loss versus time](../results/door-her-angle-ablation-5-seeds/learning-curves-wall_seconds.png)

Shading is +/- one seed standard deviation, not a confidence interval. Time curves use the common observed time range.

![Accepted goal angles](../results/door-her-angle-ablation-5-seeds/goal-angles.png)

## Reproducibility and exact logs

[Run metrics](../results/door-her-angle-ablation-5-seeds/run-results.csv), [angle summaries by 2k interactions](../results/door-her-angle-ablation-5-seeds/goal-angle-summary.csv), [manifest and binary schema](../results/door-her-angle-ablation-5-seeds/manifest.json). Each run also contains evaluation.csv, episodes.csv, updates.csv, transitions.csv, config.json, test_episodes.json and checkpoints. sampled-goals.bin contains one little-endian structured record per sampled minibatch row: update u4, candidate_angle f4, used_angle f4, status u1. Angles are radians. Status 0=not attempted, 1=accepted, 2=too small, 3=earlier virtual terminal; NaN candidate means not attempted. Read with numpy.fromfile(path, dtype=HERReplayBuffer.goal_log_dtype). The real learner interaction count is update+1000. Read-only memory mapping avoids loading complete logs. Logging uses no random draws, and fresh 0.8 controls receive identical instrumentation.

## Evidence from this rerun

- 1 workers, 0.4 minus 0.8: lower HER improved the 6k-8k reward change in 4/10 seeds; the average change difference was -6.28, and the wider-window reward difference was +2.77. This is inconclusive on this endpoint because its paired interval includes zero.
- 1 workers, 0.2 minus 0.8: lower HER improved the 6k-8k reward change in 6/10 seeds; the average change difference was -5.82, and the wider-window reward difference was +1.56. This is inconclusive on this endpoint because its paired interval includes zero.
- 1 workers, 0.2 minus 0.4: lower HER improved the 6k-8k reward change in 6/10 seeds; the average change difference was +0.46, and the wider-window reward difference was -1.21. This is inconclusive on this endpoint because its paired interval includes zero.
- 2 workers, 0.4 minus 0.8: lower HER improved the 6k-8k reward change in 8/10 seeds; the average change difference was +3.54, and the wider-window reward difference was +13.84. This is inconclusive on this endpoint because its paired interval includes zero.
- 2 workers, 0.2 minus 0.8: lower HER improved the 6k-8k reward change in 6/10 seeds; the average change difference was -4.85, and the wider-window reward difference was +11.79. This is inconclusive on this endpoint because its paired interval includes zero.
- 2 workers, 0.2 minus 0.4: lower HER improved the 6k-8k reward change in 4/10 seeds; the average change difference was -8.39, and the wider-window reward difference was -2.06. This is inconclusive on this endpoint because its paired interval includes zero.
- 4 workers, 0.4 minus 0.8: lower HER improved the 6k-8k reward change in 7/10 seeds; the average change difference was -8.24, and the wider-window reward difference was +5.89. This is inconclusive on this endpoint because its paired interval includes zero.
- 4 workers, 0.2 minus 0.8: lower HER improved the 6k-8k reward change in 7/10 seeds; the average change difference was +3.97, and the wider-window reward difference was +7.66. This supports a benefit from lower HER around the decline and over the wider window, consistent with mixture interference.
- 4 workers, 0.2 minus 0.4: lower HER improved the 6k-8k reward change in 7/10 seeds; the average change difference was +12.21, and the wider-window reward difference was +1.77. This supports a benefit from lower HER around the decline and over the wider window, consistent with mixture interference.

Even a positive mixture result would support sensitivity to hindsight-goal training, rather than uniquely proving critic instability. Compare per-seed outcomes and angle distributions alongside aggregate curves; individual failures can move the mean substantially.
