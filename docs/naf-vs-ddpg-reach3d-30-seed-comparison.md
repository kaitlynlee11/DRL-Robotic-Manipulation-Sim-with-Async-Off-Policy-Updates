# Reaching: NAF 0.01 versus DDPG HER and uniform replay, 30 seeds

Seeds 0-29 are matched across 1, 2 and 4 asynchronous-worker configurations and three methods: NAF with fixed Adam rate 0.01, DDPG with HER candidate fraction 0.2, and DDPG with uniform replay. The 90 planned NAF policies and 90 uniform DDPG policies are reused; 90 matching HER 0.2 reaching policies were newly trained after the NAF expansion finished. Door-pushing results and HER 0.8 results are not included in this comparison.

## Controlled settings and differences

All methods use the same reaching task, 15 goal-conditioned observations including dwell state, 20,000 aggregate real interactions, 1,000 warmup interactions and 19,000 learner updates. A centralized learner owns the shared replay and updates; collectors perform inference independently and receive locked snapshots every 64 updates, refreshed at 16-transition chunk boundaries. Gamma is 0.98, tau 0.005, capacity 100,000 and batch 128. Exploration, monitoring seeds and fresh test targets are matched. Success requires staying within 0.025 m for five consecutive steps; episodes truncate at 100 steps. Monitoring uses 20 fixed targets every 2,000 interactions, with 100 fresh final targets per policy. Evaluation transitions never enter replay.

**Optimizer settings differ intentionally:** NAF jointly trains three two-128-ReLU branches by one Adam optimizer at 0.01, with precision/gradient stabilization unchanged from the NAF sweep. DDPG uses separate actor and critic networks, each with two 128-unit hidden layers, and Adam rates 0.001/0.001. HER changes goals at sampling time for accepted candidates, without adding interactions or updates. This compares tuned method configurations, not algorithm identity with every hyperparameter identical. The DDPG references are the matched-input controls, not the older 14-input worker studies.

NAF rate 0.01 was selected after the ten-seed sweep. The 30-seed aggregate reuses those seeds; the follow-up subset 10-29 is reported separately. Timing batches ran at different times, HER has relabeling overhead, and asynchronous scheduling is nondeterministic.

## Final fresh-test results

Mean +/- sample SD across completed training seeds; success and its SD are percent/percentage points. Numerical failures are recorded separately and excluded from completed-run means, not assigned invented success scores.

| Workers | Method | Completed / planned | Fresh success (%) +/- SD | Fresh reward +/- SD | Training seconds +/- SD | Criterion reached |
|---:|---|---:|---:|---:|---:|---:|
| 1 | NAF 0.01 | 30/30 | 88.60 +/- 30.51 | -14.15 +/- 20.90 | 81.01 +/- 6.51 | 24/30 |
| 1 | DDPG HER 0.2 | 30/30 | 99.97 +/- 0.18 | -8.65 +/- 0.97 | 84.57 +/- 1.90 | 30/30 |
| 1 | DDPG uniform | 30/30 | 96.80 +/- 6.24 | -9.42 +/- 1.54 | 55.66 +/- 1.27 | 27/30 |
| 2 | NAF 0.01 | 30/30 | 86.20 +/- 31.43 | -11.54 +/- 5.89 | 80.11 +/- 4.37 | 24/30 |
| 2 | DDPG HER 0.2 | 30/30 | 99.90 +/- 0.55 | -8.67 +/- 0.91 | 85.06 +/- 3.25 | 30/30 |
| 2 | DDPG uniform | 30/30 | 99.17 +/- 1.39 | -9.04 +/- 0.94 | 55.72 +/- 0.92 | 29/30 |
| 4 | NAF 0.01 | 30/30 | 86.07 +/- 30.77 | -12.00 +/- 7.19 | 81.47 +/- 4.92 | 25/30 |
| 4 | DDPG HER 0.2 | 30/30 | 99.57 +/- 1.65 | -8.74 +/- 1.07 | 86.18 +/- 1.99 | 30/30 |
| 4 | DDPG uniform | 30/30 | 98.00 +/- 7.05 | -9.17 +/- 1.72 | 56.30 +/- 1.21 | 29/30 |

The criterion is >=90% monitoring success on two consecutive evaluations. Missing crossings are censored at 20,000 interactions; training continues after crossing. Critic loss is a bootstrapped fit, not task success, and its scale differs between methods.

## All seeds 0-29: seed-paired comparisons

NAF minus the DDPG reference; 95% percentile bootstrap intervals use 10,000 resamples of complete seed pairs. Success differences are percentage points. Intervals are pointwise and unadjusted for multiple comparisons; including zero does not establish equivalence. Positive time differences mean slower NAF.

| Workers | DDPG reference | Complete pairs | Fresh-success difference, pp [CI] | Fresh-reward difference [CI] | Time difference, s [CI] |
|---:|---|---:|---:|---:|---:|
| 1 | DDPG HER 0.2 | 30 | -11.37 [-23.53, -1.47] | -5.49 [-13.74, -0.72] | -3.56 [-5.63, -0.96] |
| 1 | DDPG uniform | 30 | -8.20 [-20.63, +1.87] | -4.72 [-12.99, +0.14] | +25.35 [+23.39, +27.91] |
| 2 | DDPG HER 0.2 | 30 | -13.70 [-25.73, -3.77] | -2.87 [-5.06, -1.02] | -4.95 [-6.96, -2.91] |
| 2 | DDPG uniform | 30 | -12.97 [-24.93, -3.10] | -2.50 [-4.65, -0.67] | +24.39 [+22.95, +26.10] |
| 4 | DDPG HER 0.2 | 30 | -13.50 [-25.17, -3.70] | -3.25 [-5.87, -1.07] | -4.70 [-6.53, -2.71] |
| 4 | DDPG uniform | 30 | -11.93 [-24.07, -1.47] | -2.83 [-5.54, -0.54] | +25.17 [+23.70, +26.88] |

## Follow-up seeds 10-29: seed-paired comparisons

NAF minus the DDPG reference; 95% percentile bootstrap intervals use 10,000 resamples of complete seed pairs. Success differences are percentage points. Intervals are pointwise and unadjusted for multiple comparisons; including zero does not establish equivalence. Positive time differences mean slower NAF.

| Workers | DDPG reference | Complete pairs | Fresh-success difference, pp [CI] | Fresh-reward difference [CI] | Time difference, s [CI] |
|---:|---|---:|---:|---:|---:|
| 1 | DDPG HER 0.2 | 20 | -15.30 [-30.70, -0.35] | -7.69 [-19.66, -0.53] | -3.76 [-6.46, -0.04] |
| 1 | DDPG uniform | 20 | -11.45 [-28.50, +3.50] | -6.79 [-18.83, +0.43] | +25.39 [+23.00, +28.89] |
| 2 | DDPG HER 0.2 | 20 | -8.25 [-20.90, -0.05] | -1.77 [-3.93, -0.30] | -4.29 [-6.22, -1.87] |
| 2 | DDPG uniform | 20 | -7.55 [-20.10, +0.70] | -1.39 [-3.51, +0.10] | +24.86 [+22.97, +27.20] |
| 4 | DDPG HER 0.2 | 20 | -12.65 [-27.35, -0.25] | -3.46 [-7.12, -0.51] | -5.80 [-7.56, -4.05] |
| 4 | DDPG uniform | 20 | -12.30 [-27.10, +0.00] | -3.28 [-6.96, -0.35] | +24.43 [+23.38, +25.85] |

## Learning curves

![Evaluation reward and success versus interactions](../results/naf-vs-ddpg-her-p02-reach3d-30-seeds/learning-curves-step.png)

![Evaluation reward and success versus wall time](../results/naf-vs-ddpg-her-p02-reach3d-30-seeds/learning-curves-wall_seconds.png)

Bands show +/- one training-seed SD, not confidence intervals. Time panels use the common observed interval across all completed seeds and methods within a worker count, with checkpoint interpolation and no extrapolation. Curves use completed runs only; read the completion counts above. Monitoring success is distinct from the final fresh test.

## Evidence

[Per-policy results and training types](../results/naf-vs-ddpg-her-p02-reach3d-30-seeds/run-results.csv) · [Every evaluation checkpoint](../results/naf-vs-ddpg-her-p02-reach3d-30-seeds/evaluation-history.csv) · [Paired statistics](../results/naf-vs-ddpg-her-p02-reach3d-30-seeds/paired-statistics.json) · [Protocol and reused source paths](../results/naf-vs-ddpg-her-p02-reach3d-30-seeds/manifest.json). Raw transition/update logs, per-worker contributions, fresh test targets and NAF fixed-rate configuration were audited. This is a follow-up comparison on a simplified task and one machine, not a general ranking of NAF and DDPG.
