# Both tasks: NAF 0.01, DDPG HER 0.2 and uniform DDPG

Thirty seeds (0-29), 1/2/4 asynchronous workers and three methods per task: 540 planned policies across reaching and door pushing. Only 90 NAF door policies were newly trained for this extension, after the reaching comparison completed. All reaching policies and both door DDPG groups are reused. No HER 0.8 results or cross-task return pooling is used.

Each completed policy has 20,000 aggregate real interactions, 1,000 warmup interactions and 19,000 learner updates. A centralized learner owns shared replay; collectors interact independently. Observations are 15-dimensional for reaching and 16-dimensional for door, including dwell state. Door uses progress_v2 rewards. Shared settings include gamma 0.98, tau 0.005, batch 128, capacity 100,000, exploration and synchronization. NAF uses one Adam optimizer at 0.01; DDPG actor/critic rates are 0.001/0.001. Architectures and NAF stabilization differ, so this is a tuned-method comparison. Fresh success uses 100 noise-free tests per policy; training seed is the statistical unit. The NAF rate was selected using reaching seeds 0-9, so the aggregate reaching comparison is a follow-up rather than independent confirmation. Batches ran sequentially at different times.

## reach3d: final fresh tests

Mean +/- sample SD across completed seeds. Success and SD are percent/percentage points. Numerical failures are excluded from means and shown in completion counts; they are not assigned fabricated scores.

| Workers | Method | Completed / planned | Fresh success (%) +/- SD | Fresh reward +/- SD | Training seconds +/- SD |
|---:|---|---:|---:|---:|---:|
| 1 | NAF 0.01 | 30/30 | 88.60 +/- 30.51 | -14.15 +/- 20.90 | 81.01 +/- 6.51 |
| 1 | DDPG HER 0.2 | 30/30 | 99.97 +/- 0.18 | -8.65 +/- 0.97 | 84.57 +/- 1.90 |
| 1 | DDPG uniform | 30/30 | 96.80 +/- 6.24 | -9.42 +/- 1.54 | 55.66 +/- 1.27 |
| 2 | NAF 0.01 | 30/30 | 86.20 +/- 31.43 | -11.54 +/- 5.89 | 80.11 +/- 4.37 |
| 2 | DDPG HER 0.2 | 30/30 | 99.90 +/- 0.55 | -8.67 +/- 0.91 | 85.06 +/- 3.25 |
| 2 | DDPG uniform | 30/30 | 99.17 +/- 1.39 | -9.04 +/- 0.94 | 55.72 +/- 0.92 |
| 4 | NAF 0.01 | 30/30 | 86.07 +/- 30.77 | -12.00 +/- 7.19 | 81.47 +/- 4.92 |
| 4 | DDPG HER 0.2 | 30/30 | 99.57 +/- 1.65 | -8.74 +/- 1.07 | 86.18 +/- 1.99 |
| 4 | DDPG uniform | 30/30 | 98.00 +/- 7.05 | -9.17 +/- 1.72 | 56.30 +/- 1.21 |

### Paired fresh-success differences

NAF minus DDPG, in percentage points, with 95% percentile seed-bootstrap intervals (10,000 resamples; complete pairs only; unadjusted for multiple comparisons).

| Workers | DDPG reference | Complete pairs | Difference [95% CI] |
|---:|---|---:|---:|
| 1 | DDPG HER 0.2 | 30 | -11.37 [-23.53, -1.47] |
| 1 | DDPG uniform | 30 | -8.20 [-20.63, +1.87] |
| 2 | DDPG HER 0.2 | 30 | -13.70 [-25.73, -3.77] |
| 2 | DDPG uniform | 30 | -12.97 [-24.93, -3.10] |
| 4 | DDPG HER 0.2 | 30 | -13.50 [-25.17, -3.70] |
| 4 | DDPG uniform | 30 | -11.93 [-24.07, -1.47] |

<!-- worker-success-curves:reach3d:start -->
### Success curves by training type

Each graph holds the training type fixed and overlays 1, 2 and 4 asynchronous workers. Lines show means across the completed training seeds; shaded bands show one sample standard deviation across seeds, clipped to 0–100%, not confidence intervals. Each group below has 30 seeds. The x-axis counts aggregate real environment interactions across all workers, in thousands. Success is measured without exploration on 20 fixed monitoring starts every 2,000 interactions, including the untrained checkpoint. These are monitoring learning curves, distinct from the final fresh tests. Points are connected directly without smoothing.

#### NAF 0.01

![3D reaching: NAF 0.01, success versus interactions for 1, 2 and 4 workers](../results/naf-door-001-30-seeds/reach3d-naf-001-success-vs-interactions-workers.png)

#### DDPG HER 0.2

![3D reaching: DDPG HER 0.2, success versus interactions for 1, 2 and 4 workers](../results/naf-door-001-30-seeds/reach3d-ddpg-her-p02-success-vs-interactions-workers.png)

#### DDPG uniform

![3D reaching: DDPG uniform, success versus interactions for 1, 2 and 4 workers](../results/naf-door-001-30-seeds/reach3d-ddpg-uniform-success-vs-interactions-workers.png)

### Learning curves comparing training types

<!-- worker-success-curves:reach3d:end -->

![reach3d learning curves versus step](../results/naf-door-001-30-seeds/reach3d-learning-curves-step.png)


![reach3d learning curves versus wall_seconds](../results/naf-door-001-30-seeds/reach3d-learning-curves-wall_seconds.png)

## door: final fresh tests

Mean +/- sample SD across completed seeds. Success and SD are percent/percentage points. Numerical failures are excluded from means and shown in completion counts; they are not assigned fabricated scores.

| Workers | Method | Completed / planned | Fresh success (%) +/- SD | Fresh reward +/- SD | Training seconds +/- SD |
|---:|---|---:|---:|---:|---:|
| 1 | NAF 0.01 | 30/30 | 90.00 +/- 30.51 | 38.74 +/- 17.75 | 79.27 +/- 2.99 |
| 1 | DDPG HER 0.2 | 30/30 | 89.87 +/- 30.48 | 38.74 +/- 17.60 | 91.67 +/- 9.71 |
| 1 | DDPG uniform | 30/30 | 100.00 +/- 0.00 | 44.64 +/- 0.27 | 56.16 +/- 0.90 |
| 2 | NAF 0.01 | 30/30 | 83.33 +/- 37.90 | 35.17 +/- 21.47 | 78.73 +/- 2.67 |
| 2 | DDPG HER 0.2 | 30/30 | 96.67 +/- 18.26 | 42.63 +/- 10.61 | 92.01 +/- 9.39 |
| 2 | DDPG uniform | 30/30 | 100.00 +/- 0.00 | 44.68 +/- 0.06 | 56.34 +/- 0.99 |
| 4 | NAF 0.01 | 30/30 | 87.57 +/- 32.53 | 37.23 +/- 19.27 | 79.91 +/- 3.48 |
| 4 | DDPG HER 0.2 | 30/30 | 100.00 +/- 0.00 | 44.63 +/- 0.05 | 93.26 +/- 9.83 |
| 4 | DDPG uniform | 30/30 | 100.00 +/- 0.00 | 44.67 +/- 0.07 | 57.06 +/- 0.71 |

### Paired fresh-success differences

NAF minus DDPG, in percentage points, with 95% percentile seed-bootstrap intervals (10,000 resamples; complete pairs only; unadjusted for multiple comparisons).

| Workers | DDPG reference | Complete pairs | Difference [95% CI] |
|---:|---|---:|---:|
| 1 | DDPG HER 0.2 | 30 | +0.13 [-13.20, +13.47] |
| 1 | DDPG uniform | 30 | -10.00 [-23.33, +0.00] |
| 2 | DDPG HER 0.2 | 30 | -13.33 [-30.00, +0.00] |
| 2 | DDPG uniform | 30 | -16.67 [-30.00, -3.33] |
| 4 | DDPG HER 0.2 | 30 | -12.43 [-24.87, -2.43] |
| 4 | DDPG uniform | 30 | -12.43 [-24.87, -2.43] |

<!-- worker-success-curves:door:start -->
### Success curves by training type

Each graph holds the training type fixed and overlays 1, 2 and 4 asynchronous workers. Lines show means across the completed training seeds; shaded bands show one sample standard deviation across seeds, clipped to 0–100%, not confidence intervals. Each group below has 30 seeds. The x-axis counts aggregate real environment interactions across all workers, in thousands. Success is measured without exploration on 20 fixed monitoring starts every 2,000 interactions, including the untrained checkpoint. These are monitoring learning curves, distinct from the final fresh tests. Points are connected directly without smoothing.

#### NAF 0.01

![Door pushing: NAF 0.01, success versus interactions for 1, 2 and 4 workers](../results/naf-door-001-30-seeds/door-naf-001-success-vs-interactions-workers.png)

#### DDPG HER 0.2

![Door pushing: DDPG HER 0.2, success versus interactions for 1, 2 and 4 workers](../results/naf-door-001-30-seeds/door-ddpg-her-p02-success-vs-interactions-workers.png)

#### DDPG uniform

![Door pushing: DDPG uniform, success versus interactions for 1, 2 and 4 workers](../results/naf-door-001-30-seeds/door-ddpg-uniform-success-vs-interactions-workers.png)

### Learning curves comparing training types

<!-- worker-success-curves:door:end -->

![door learning curves versus step](../results/naf-door-001-30-seeds/door-learning-curves-step.png)


![door learning curves versus wall_seconds](../results/naf-door-001-30-seeds/door-learning-curves-wall_seconds.png)


Bands show seed SD, not confidence intervals. Time panels share the common observed interval across settings and seeds within a worker count; there is no extrapolation. Monitoring curves use 20 fixed starts, distinct from fresh tests. Compare rewards within tasks only.

[All policy outcomes](../results/naf-door-001-30-seeds/comparison-run-results.csv) · [Evaluation histories](../results/naf-door-001-30-seeds/evaluation-history.csv) · [Protocol](../results/naf-door-001-30-seeds/manifest.json).
