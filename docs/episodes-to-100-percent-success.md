# Door pushing: episodes until the first 100% evaluation checkpoint

**Definition:** For each trained policy, find the first noise-free monitoring evaluation with 20/20 successful episodes. Record the number of completed training episodes at that checkpoint, then summarize equally across training seeds. Evaluation episodes are excluded from the training-episode count.

Training episodes are counted across all workers in learner-receipt order, not separately per worker. Evaluations occur every 2,000 aggregate interactions, so these are first observed checkpoint counts, not the exact episode when the policy first acquired the behavior.

The success criterion is the corrected door task: at least 45 degrees open for five consecutive steps. All arms use matched 16-input goal-conditioned observations and the same hyperparameters and 20,000-interaction budget.

## Same ten seeds across all fractions (0-9)

Each entry is mean +/- sample SD in completed training episodes. Means include only seeds that reach the threshold; the reached column exposes the excluded, censored runs.

| Workers | Replay | Mean episodes +/- SD | Seeds reaching 100% |
|---:|---|---:|---:|
| 1 | Uniform | 32.60 +/- 4.17 | 10/10 |
| 1 | HER 0.8 | 41.20 +/- 17.74 | 10/10 |
| 1 | HER 0.4 | 45.40 +/- 30.20 | 10/10 |
| 1 | HER 0.2 | 55.50 +/- 62.45 | 10/10 |
| 2 | Uniform | 34.10 +/- 5.20 | 10/10 |
| 2 | HER 0.8 | 51.33 +/- 47.54 | 9/10 |
| 2 | HER 0.4 | 60.30 +/- 59.69 | 10/10 |
| 2 | HER 0.2 | 58.80 +/- 64.99 | 10/10 |
| 4 | Uniform | 47.20 +/- 26.17 | 10/10 |
| 4 | HER 0.8 | 57.44 +/- 63.37 | 9/10 |
| 4 | HER 0.4 | 69.00 +/- 57.83 | 10/10 |
| 4 | HER 0.2 | 52.20 +/- 48.89 | 10/10 |

## Available thirty-seed comparison (0-29)

Uniform and HER 0.2 have a completed matched 30-seed comparison. These rows reuse seeds 0-9 from the table above and add seeds 10-29; they are not an independent replication. HER 0.4 and the logged HER 0.8 fraction ablation contain only ten seeds, so they are not extended or pooled here.

| Workers | Replay | Mean episodes +/- SD | Seeds reaching 100% |
|---:|---|---:|---:|
| 1 | Uniform | 40.17 +/- 21.02 | 30/30 |
| 1 | HER 0.2 | 47.33 +/- 40.06 | 30/30 |
| 2 | Uniform | 42.63 +/- 24.16 | 30/30 |
| 2 | HER 0.2 | 50.37 +/- 43.27 | 30/30 |
| 4 | Uniform | 44.13 +/- 25.09 | 30/30 |
| 4 | HER 0.2 | 44.00 +/- 33.12 | 30/30 |

## Interpretation

- A 100% checkpoint means success on the 20 monitoring episodes, not proven 100% success on all possible initial states. It differs from the final 100-episode fresh-start test.
- This is a first-crossing metric, not sustained 100% success. Some policies subsequently lose performance; it does not replace the report's >=90% criterion on two consecutive evaluations.
- Unreached seeds are censored at 20,000 interactions and omitted from the reached-only mean. Their episode counts are not imputed as successful crossings.
- Episode lengths vary with behavior and termination. Fewer completed episodes need not mean fewer interactions or less training time. Use the interaction/time curves alongside this table.
- Raw completed-episode counts at crossings were checked against episodes.csv rows at or before each checkpoint.

## Sources

- Uniform: `results/goal-conditioned-uniform-controls-30-seeds/door-uniform/w{workers}-seed{seed}/evaluation.csv`.
- HER 0.8/0.4 and HER 0.2 seeds 0-9: `results/door-her-angle-ablation-5-seeds/p{fraction}/w{workers}-seed{seed}/evaluation.csv`.
- HER 0.2 seeds 10-29: `results/door-her-p02-vs-uniform-30-seeds/p0.2/w{workers}-seed{seed}/evaluation.csv`.
- [Per-seed crossing records](episodes-to-100-percent-success.json). The 0-9 records appear in both subsets deliberately; do not pool subsets.
