# Door pushing: HER candidate fraction 0.2 versus uniform replay

Completed 30 training seeds (0-29) for each of 1, 2 and 4 asynchronous workers and both replay strategies: 90 HER policies and 90 existing uniform policies. HER seeds 0-9 reuse the completed angle ablation; only HER seeds 10-29 were newly trained. Uniform controls are the pre-existing identical-input reruns, not the older 14-input baseline. All runs passed configuration, raw interaction/update, held-out test and (for HER) exact goal-angle log audits.

Both arms use 16 goal-conditioned inputs, progress_v2 rewards, a 45-degree/five-step success rule, two 128-unit ReLU hidden layers, Adam actor/critic rates 0.001, gamma 0.98, tau 0.005, 100,000-transition capacity, batch 128, identical noise and synchronization settings, 20,000 aggregate real interactions, 1,000 warmup steps and 19,000 learner updates. HER attempts relabeling for 20% of minibatch rows; rejected candidates retain their original goals. No synthetic samples add interactions or updates.

The 0.2 fraction was selected after examining the ten-seed fraction study. This is a follow-up comparison; the full 30-seed aggregate is not an independent confirmation. Seeds 10-29 are also reported separately. Training batches ran at different times; HER includes angle-log overhead. Wall-clock differences therefore include implementation overhead and possible machine-load effects.

## Final fresh-test results

Mean +/- sample SD across training seeds; success and its SD are percentage points. Each final policy has 100 noise-free test episodes. Criterion means >=90% monitoring success at two consecutive checkpoints.

| Workers | Replay | Reward | Success (%) | Training seconds | Criterion reached | Criterion interactions, reached only | Actual HER fraction |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | HER 0.2 | 38.74 +/- 17.60 | 89.87 +/- 30.48 | 91.67 +/- 9.71 | 29/30 | 5103 | 14.3% |
| 1 | uniform | 44.64 +/- 0.27 | 100.00 +/- 0.00 | 56.16 +/- 0.90 | 30/30 | 4400 | 0.0% |
| 2 | HER 0.2 | 42.63 +/- 10.61 | 96.67 +/- 18.26 | 92.01 +/- 9.39 | 29/30 | 5172 | 14.4% |
| 2 | uniform | 44.68 +/- 0.06 | 100.00 +/- 0.00 | 56.34 +/- 0.99 | 30/30 | 4467 | 0.0% |
| 4 | HER 0.2 | 44.63 +/- 0.05 | 100.00 +/- 0.00 | 93.26 +/- 9.83 | 30/30 | 4933 | 15.1% |
| 4 | uniform | 44.67 +/- 0.07 | 100.00 +/- 0.00 | 57.06 +/- 0.71 | 30/30 | 4600 | 0.0% |

Unreached criteria are censored at 20,000 interactions; reached-only means exclude those runs and are not unbiased sample-efficiency comparisons.

## Paired differences: All seeds 0-29

HER minus uniform, with 95% percentile seed-bootstrap intervals (10,000 resamples). Intervals are pointwise and unadjusted for multiple comparisons. Positive reward/success favors HER; positive time means slower HER. Intervals containing zero do not establish equivalence.

| Workers | Reward difference [CI] | Success difference, pp [CI] | Time difference, seconds [CI] | 6k-8k reward-change difference [CI] |
|---:|---:|---:|---:|---:|
| 1 | -5.90 [-13.45, -0.13] | -10.13 [-23.33, -0.13] | +35.51 [+32.19, +38.95] | +0.18 [-12.40, +14.59] |
| 2 | -2.05 [-5.97, -0.07] | -3.33 [-10.00, +0.00] | +35.66 [+32.32, +39.13] | +6.70 [-6.75, +20.79] |
| 4 | -0.04 [-0.06, -0.01] | +0.00 [+0.00, +0.00] | +36.20 [+32.92, +39.85] | +6.30 [-3.58, +16.64] |

## Paired differences: Follow-up seeds 10-29

HER minus uniform, with 95% percentile seed-bootstrap intervals (10,000 resamples). Intervals are pointwise and unadjusted for multiple comparisons. Positive reward/success favors HER; positive time means slower HER. Intervals containing zero do not establish equivalence.

| Workers | Reward difference [CI] | Success difference, pp [CI] | Time difference, seconds [CI] | 6k-8k reward-change difference [CI] |
|---:|---:|---:|---:|---:|
| 1 | -5.83 [-14.45, -0.07] | -10.00 [-25.00, +0.00] | +38.96 [+35.24, +43.02] | -1.64 [-19.12, +16.94] |
| 2 | -3.01 [-8.84, -0.07] | -5.00 [-15.00, +0.00] | +39.58 [+36.06, +43.50] | +13.09 [-4.02, +31.10] |
| 4 | -0.05 [-0.08, -0.02] | +0.00 [+0.00, +0.00] | +39.80 [+35.69, +44.37] | +6.54 [-4.51, +18.56] |

## Learning curves

![Reward, success and critic loss versus interactions](../results/door-her-p02-vs-uniform-30-seeds/learning-curves-step.png)

![Reward, success and critic loss versus wall time](../results/door-her-p02-vs-uniform-30-seeds/learning-curves-wall_seconds.png)

Shading is +/- one standard deviation across 30 seeds, not a confidence interval, and can extend outside the 0-100% success range. Each time curve uses its group's common observed time interval; comparisons do not extrapolate.

[Per-run metrics and source paths](../results/door-her-p02-vs-uniform-30-seeds/run-results.csv) · [Paired statistics](../results/door-her-p02-vs-uniform-30-seeds/paired-statistics.json) · [Manifest](../results/door-her-p02-vs-uniform-30-seeds/manifest.json)
