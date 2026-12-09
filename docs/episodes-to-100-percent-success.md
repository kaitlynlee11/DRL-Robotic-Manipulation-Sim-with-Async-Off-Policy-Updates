# Door pushing and reaching: episodes until the first 100% evaluation checkpoint

**Definition:** For each trained policy, find the first noise-free monitoring evaluation with 20/20 successful episodes. Record the number of completed training episodes at that checkpoint, then summarize equally across training seeds. Evaluation episodes are excluded from the training-episode count.

Training episodes are counted across all workers in learner-receipt order, not separately per worker. Evaluations occur every 2,000 aggregate interactions, so these are first observed checkpoint counts, not the exact episode when the policy first acquired the behavior.

Door pushing requires at least 45 degrees open for five consecutive steps, using the corrected progress_v2 reward and matched 16-input goal-conditioned observations. Reaching requires staying within 0.025 m of the target for five steps, using matched 15-input observations. Every run has 20,000 aggregate real interactions and 19,000 learner updates. NAF uses uniform replay and one Adam optimizer at 0.01; DDPG uses actor/critic Adam rates 0.001/0.001. Architectures differ between algorithms, so these are tuned-method comparisons.

## Door pushing: same ten seeds across methods and fractions (0-9)

Each entry is mean +/- sample SD in completed training episodes. Means include only seeds that reach the threshold; the reached column exposes the excluded, censored runs.

| Workers | Policy training | Mean episodes +/- SD | Seeds reaching 100% |
|---:|---|---:|---:|
| 1 | NAF 0.01 | 38.11 +/- 18.51 | 9/10 |
| 1 | Uniform | 32.60 +/- 4.17 | 10/10 |
| 1 | HER 0.8 | 41.20 +/- 17.74 | 10/10 |
| 1 | HER 0.4 | 45.40 +/- 30.20 | 10/10 |
| 1 | HER 0.2 | 55.50 +/- 62.45 | 10/10 |
| 2 | NAF 0.01 | 48.90 +/- 27.92 | 10/10 |
| 2 | Uniform | 34.10 +/- 5.20 | 10/10 |
| 2 | HER 0.8 | 51.33 +/- 47.54 | 9/10 |
| 2 | HER 0.4 | 60.30 +/- 59.69 | 10/10 |
| 2 | HER 0.2 | 58.80 +/- 64.99 | 10/10 |
| 4 | NAF 0.01 | 43.40 +/- 27.58 | 10/10 |
| 4 | Uniform | 47.20 +/- 26.17 | 10/10 |
| 4 | HER 0.8 | 57.44 +/- 63.37 | 9/10 |
| 4 | HER 0.4 | 69.00 +/- 57.83 | 10/10 |
| 4 | HER 0.2 | 52.20 +/- 48.89 | 10/10 |

## Door pushing: thirty-seed comparison (0-29)

NAF 0.01, uniform DDPG and DDPG HER 0.2 have completed matched 30-seed comparisons. These rows reuse seeds 0-9 from the table above and add seeds 10-29; they are not an independent replication. HER 0.4 and the logged HER 0.8 fraction ablation contain only ten seeds, so they are not extended or pooled here.

| Workers | Policy training | Mean episodes +/- SD | Seeds reaching 100% |
|---:|---|---:|---:|
| 1 | NAF 0.01 | 52.32 +/- 41.90 | 28/30 |
| 1 | Uniform | 40.17 +/- 21.02 | 30/30 |
| 1 | HER 0.2 | 47.33 +/- 40.06 | 30/30 |
| 2 | NAF 0.01 | 60.96 +/- 44.74 | 28/30 |
| 2 | Uniform | 42.63 +/- 24.16 | 30/30 |
| 2 | HER 0.2 | 50.37 +/- 43.27 | 30/30 |
| 4 | NAF 0.01 | 42.34 +/- 24.02 | 29/30 |
| 4 | Uniform | 44.13 +/- 25.09 | 30/30 |
| 4 | HER 0.2 | 44.00 +/- 33.12 | 30/30 |

## Reaching: thirty-seed comparison (0-29)

Matched seeds 0-29 compare NAF 0.01, DDPG HER candidate fraction 0.2 and uniform DDPG. Means +/- sample SD include only seeds that reached a 20/20 monitoring checkpoint. Unreached seeds remain censored at the interaction budget and are shown in the last column. The NAF rate was selected using reaching seeds 0-9; the 30-seed aggregate reuses those seeds.

| Workers | Policy training | Mean episodes +/- SD | Seeds reaching 100% |
|---:|---|---:|---:|
| 1 | NAF 0.01 | 193.37 +/- 69.10 | 27/30 |
| 1 | DDPG HER 0.2 | 134.50 +/- 44.16 | 30/30 |
| 1 | DDPG uniform | 286.07 +/- 91.93 | 28/30 |
| 2 | NAF 0.01 | 198.96 +/- 81.84 | 24/30 |
| 2 | DDPG HER 0.2 | 121.87 +/- 46.75 | 30/30 |
| 2 | DDPG uniform | 250.18 +/- 93.45 | 28/30 |
| 4 | NAF 0.01 | 213.41 +/- 74.51 | 27/30 |
| 4 | DDPG HER 0.2 | 143.67 +/- 75.05 | 30/30 |
| 4 | DDPG uniform | 218.77 +/- 83.54 | 30/30 |

## Interpretation

- A 100% checkpoint means success on the 20 monitoring episodes, not proven 100% success on all possible initial states. It differs from the final 100-episode fresh-start test.
- This is a first-crossing metric, not sustained 100% success. Some policies subsequently lose performance; it does not replace the report's >=90% criterion on two consecutive evaluations.
- Unreached seeds are censored at 20,000 interactions and omitted from the reached-only mean. Their episode counts are not imputed as successful crossings.
- Episode lengths vary with behavior and termination. Fewer completed episodes need not mean fewer interactions or less training time. Use the interaction/time curves alongside this table.
- Raw completed-episode counts at crossings were checked against episodes.csv rows at or before each checkpoint.

## Sources

- NAF door: `results/naf-door-001-30-seeds/naf/w{workers}-seed{seed}/evaluation.csv`.
- Reaching and matched policy source paths: [combined run index](../results/naf-door-001-30-seeds/comparison-run-results.csv). Each path supplies `evaluation.csv` and `episodes.csv`.

- Uniform: `results/goal-conditioned-uniform-controls-30-seeds/door-uniform/w{workers}-seed{seed}/evaluation.csv`.
- HER 0.8/0.4 and HER 0.2 seeds 0-9: `results/door-her-angle-ablation-5-seeds/p{fraction}/w{workers}-seed{seed}/evaluation.csv`.
- HER 0.2 seeds 10-29: `results/door-her-p02-vs-uniform-30-seeds/p0.2/w{workers}-seed{seed}/evaluation.csv`.
- [Per-seed crossing records](episodes-to-100-percent-success.json). The 0-9 records appear in both subsets deliberately; do not pool subsets. The `matched_policy_comparison` section contains the added NAF and reaching summaries and per-seed records; unreached crossings use null values.
