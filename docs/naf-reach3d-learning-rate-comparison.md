# Reaching: NAF learning-rate comparison

Ten seeds (0-9) with 1, 2 and 4 asynchronous workers compare fixed Adam rates 0.01, 0.001 and 0.0001 with **linear decay from 0.03 to 0.01**. The 90 fixed-rate policies are reused; only 30 decay policies were newly trained after the fixed-rate sweep and its reports finished. There are 120 planned reaching policies across four settings and three worker configurations. Numerical failures are retained as failures, not successful full-budget policies.

## Protocol

The decay schedule is `lr(k) = 0.03 + (0.01 - 0.03)*(k-1)/(19000-1)`, for optimizer updates k=1 through 19,000. It starts after 1,000 random warmup interactions, uses exactly 0.03 for the first update and 0.01 for the last, and applies to the single Adam optimizer for all NAF branches. Each completed run uses 20,000 aggregate real interactions, 19,000 updates, 15 observations, three two-128-ReLU branches, one centralized learner and shared uniform replay. Gamma 0.98, tau 0.005, replay capacity 100,000, batch 128, gradient norm clip 10, precision initialization and diagonal clipping, exploration and worker synchronization remain fixed. Only learning-rate behavior changes. No new door runs were trained.

Fresh success uses 100 noise-free test episodes per final policy. Means and sample SDs summarize training seeds, not independent test episodes. The new schedule was requested after inspecting earlier results, so this is a follow-up comparison. Batches ran at different times, and asynchronous scheduling is nondeterministic.

## Mean fresh success

| Workers | Learning-rate setting | Completed / planned | Mean fresh success (%) +/- SD | Mean fresh reward +/- SD |
|---:|---|---:|---:|---:|
| 1 | Fixed 0.01 | 10/10 | 96.50 +/- 9.00 | -10.03 +/- 1.97 |
| 1 | Fixed 0.001 | 10/10 | 58.60 +/- 47.39 | -18.33 +/- 11.71 |
| 1 | Fixed 0.0001 | 10/10 | 26.10 +/- 37.06 | -47.91 +/- 46.54 |
| 1 | Linear 0.03 to 0.01 | 10/10 | 41.90 +/- 49.56 | -32.14 +/- 40.32 |
| 2 | Fixed 0.01 | 10/10 | 75.40 +/- 40.41 | -14.01 +/- 7.49 |
| 2 | Fixed 0.001 | 10/10 | 36.20 +/- 41.07 | -23.24 +/- 11.23 |
| 2 | Fixed 0.0001 | 10/10 | 14.30 +/- 26.39 | -37.42 +/- 13.98 |
| 2 | Linear 0.03 to 0.01 | 10/10 | 42.50 +/- 49.79 | -22.45 +/- 12.34 |
| 4 | Fixed 0.01 | 10/10 | 84.10 +/- 32.02 | -11.92 +/- 5.76 |
| 4 | Fixed 0.001 | 10/10 | 50.10 +/- 50.86 | -27.43 +/- 34.82 |
| 4 | Fixed 0.0001 | 10/10 | 0.00 +/- 0.00 | -70.49 +/- 32.74 |
| 4 | Linear 0.03 to 0.01 | 10/10 | 49.60 +/- 52.29 | -29.21 +/- 25.62 |

Means include completed runs only. Read completion counts alongside means: numerical failures are not imputed as zero success, and excluding them can favor unstable settings. All completed policies are retained regardless of their score.

## Paired differences in fresh success

Differences are the first setting minus the reference, in percentage points. Intervals are 95% percentile seed-bootstrap intervals (10,000 resamples), unadjusted for multiple comparisons. Only complete seed pairs are included.

| Workers | Comparison | Complete pairs | Mean difference, pp [95% CI] |
|---:|---|---:|---:|
| 1 | Fixed 0.01 minus Fixed 0.001 | 10 | +37.90 [+8.00, +68.00] |
| 1 | Fixed 0.0001 minus Fixed 0.001 | 10 | -32.50 [-71.40, +9.90] |
| 1 | Linear 0.03 to 0.01 minus Fixed 0.001 | 10 | -16.70 [-60.00, +29.70] |
| 1 | Linear 0.03 to 0.01 minus Fixed 0.01 | 10 | -54.60 [-85.20, -22.20] |
| 2 | Fixed 0.01 minus Fixed 0.001 | 10 | +39.20 [-0.30, +73.60] |
| 2 | Fixed 0.0001 minus Fixed 0.001 | 10 | -21.90 [-46.10, -1.10] |
| 2 | Linear 0.03 to 0.01 minus Fixed 0.001 | 10 | +6.30 [-38.30, +52.60] |
| 2 | Linear 0.03 to 0.01 minus Fixed 0.01 | 10 | -32.90 [-66.41, +0.20] |
| 4 | Fixed 0.01 minus Fixed 0.001 | 10 | +34.00 [+2.20, +67.60] |
| 4 | Fixed 0.0001 minus Fixed 0.001 | 10 | -50.10 [-80.00, -20.10] |
| 4 | Linear 0.03 to 0.01 minus Fixed 0.001 | 10 | -0.50 [-39.10, +39.40] |
| 4 | Linear 0.03 to 0.01 minus Fixed 0.01 | 10 | -34.50 [-74.50, +9.40] |

## Comparison figure

![Fresh success across fixed and decaying rates](../results/naf-reach3d-decay-10-seeds/fresh-success-all-settings.png)

Error bars show one seed SD, not confidence intervals, and can extend outside the valid percentage range.

## Learning curves

The panels compare **fixed rates 0.01, 0.001 and 0.0001** and **linear decay 0.03 to 0.01**, separately for 1, 2 and 4 workers. The top row shows noise-free evaluation reward; the bottom row shows evaluation success. Lines are means across completed training seeds and shading is +/- one seed SD, not a confidence interval. Read the completion counts above if any runs failed numerically. Every curve retains the same seeds throughout its displayed range.

### Versus aggregate environment interactions

![NAF reward and success learning curves versus interactions](../results/naf-reach3d-decay-10-seeds/learning-curves-step.png)

### Versus training wall time

![NAF reward and success learning curves versus time](../results/naf-reach3d-decay-10-seeds/learning-curves-wall_seconds.png)

Time panels use the common observed interval across all completed seeds and all four settings within each worker count. Linear interpolation connects recorded checkpoints; there is no extrapolation. Wall time includes startup, collection, optimization, monitoring, checkpoint and log I/O. Different batches and extra schedule logging can affect runtime. Monitoring curves use the same 20 fixed targets every 2,000 interactions; they are distinct from the final 100-episode fresh-success measurements. Success bands can extend beyond 0-100%; the plotted vertical range is limited for readability.

[Per-seed curve data](../results/naf-reach3d-decay-10-seeds/comparison-evaluation-history.csv) · [Interaction-curve SVG](../results/naf-reach3d-decay-10-seeds/learning-curves-step.svg) · [Time-curve SVG](../results/naf-reach3d-decay-10-seeds/learning-curves-wall_seconds.svg).

## Evidence

[All 120 planned policy outcomes](../results/naf-reach3d-decay-10-seeds/comparison-run-results.csv) · [Paired statistics](../results/naf-reach3d-decay-10-seeds/paired-statistics.json) · [Decay protocol](../results/naf-reach3d-decay-10-seeds/manifest.json) · [Archived fixed-rate comparison](../results/naf-reach3d-decay-10-seeds/fixed-rate-comparison-before-decay.md). Each decay run contains learning-rates.csv with the exact rate used on every optimizer update, plus evaluation, transition, episode and Q-loss logs. Failed numerical runs are explicitly recorded. This sweep does not establish a globally optimal schedule.
