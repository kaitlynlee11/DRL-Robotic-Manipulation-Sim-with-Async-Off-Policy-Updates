# NAF HER 0.2 versus matched controls: reaching and door pushing

Research question: do 2 or 4 independent collectors improve learning over 1, within each policy training type? A second question is whether future HER at candidate fraction 0.2 changes NAF performance relative to uniform replay. We train 180 new NAF HER policies and reuse 540 existing controls, seeds 0-29. Each completed policy uses 20,000 aggregate real interactions, 1,000 warmup actions and 19,000 learner updates. NAF uses Adam 0.01 with one Bellman objective; DDPG actor/critic use Adam 0.001 each. Goal inputs, corrected door rewards, dwell success, gamma 0.98, tau 0.005, capacity 100,000, batch 128, exploration and synchronization match the existing protocol. HER relabels same-worker episode prefixes at sampling time with dwell-correct rewards and terminations; accepted relabeling can be below 0.2. Door angle logging is enabled for both HER algorithms. Training seeds are the statistical unit. Historical controls ran at different times, so timing comparisons can include machine-load differences. Numerical failures are reported and excluded from completed-policy averages, without fabricated scores.

## reach3d: fresh final tests

| Workers | Policy | Completed | Success (%) mean +/- SD | Reward mean +/- SD | Training seconds mean +/- SD |
|---:|---|---:|---:|---:|---:|
| 1 | NAF HER 0.2 | 30/30 | 95.73 +/- 12.20 | -9.71 +/- 2.58 | 104.00 +/- 7.72 |
| 1 | NAF uniform | 30/30 | 88.60 +/- 30.51 | -14.15 +/- 20.90 | 81.01 +/- 6.51 |
| 1 | DDPG HER 0.2 | 30/30 | 99.97 +/- 0.18 | -8.65 +/- 0.97 | 84.57 +/- 1.90 |
| 1 | DDPG uniform | 30/30 | 96.80 +/- 6.24 | -9.42 +/- 1.54 | 55.66 +/- 1.27 |
| 2 | NAF HER 0.2 | 30/30 | 96.90 +/- 14.45 | -9.44 +/- 2.49 | 104.16 +/- 7.22 |
| 2 | NAF uniform | 30/30 | 86.20 +/- 31.43 | -11.54 +/- 5.89 | 80.11 +/- 4.37 |
| 2 | DDPG HER 0.2 | 30/30 | 99.90 +/- 0.55 | -8.67 +/- 0.91 | 85.06 +/- 3.25 |
| 2 | DDPG uniform | 30/30 | 99.17 +/- 1.39 | -9.04 +/- 0.94 | 55.72 +/- 0.92 |
| 4 | NAF HER 0.2 | 30/30 | 90.87 +/- 27.10 | -17.92 +/- 32.20 | 106.78 +/- 9.51 |
| 4 | NAF uniform | 30/30 | 86.07 +/- 30.77 | -12.00 +/- 7.19 | 81.47 +/- 4.92 |
| 4 | DDPG HER 0.2 | 30/30 | 99.57 +/- 1.65 | -8.74 +/- 1.07 | 86.18 +/- 1.99 |
| 4 | DDPG uniform | 30/30 | 98.00 +/- 7.05 | -9.17 +/- 1.72 | 56.30 +/- 1.21 |

### First 100% monitoring checkpoint

Mean +/- sample SD episodes among reached seeds only. Monitoring is 20 noise-free fixed starts, evaluated every 2,000 interactions. Unreached seeds are censored. This is neither sustained success nor the fresh 100-episode final test.

| Workers | Policy | Episodes mean +/- SD | Reached / planned |
|---:|---|---:|---:|
| 1 | NAF HER 0.2 | 83.90 +/- 37.15 | 30/30 |
| 1 | NAF uniform | 193.37 +/- 69.10 | 27/30 |
| 1 | DDPG HER 0.2 | 134.50 +/- 44.16 | 30/30 |
| 1 | DDPG uniform | 286.07 +/- 91.93 | 28/30 |
| 2 | NAF HER 0.2 | 108.80 +/- 94.26 | 30/30 |
| 2 | NAF uniform | 198.96 +/- 81.84 | 24/30 |
| 2 | DDPG HER 0.2 | 121.87 +/- 46.75 | 30/30 |
| 2 | DDPG uniform | 250.18 +/- 93.45 | 28/30 |
| 4 | NAF HER 0.2 | 132.96 +/- 104.70 | 27/30 |
| 4 | NAF uniform | 213.41 +/- 74.51 | 27/30 |
| 4 | DDPG HER 0.2 | 143.67 +/- 75.05 | 30/30 |
| 4 | DDPG uniform | 218.77 +/- 83.54 | 30/30 |

![reach3d, NAF HER 0.2, success versus step](../results/naf-her-p02-both-tasks-30-seeds/reach3d-naf-her-02-step.png)


![reach3d, NAF HER 0.2, success versus wall_seconds](../results/naf-her-p02-both-tasks-30-seeds/reach3d-naf-her-02-wall_seconds.png)


![reach3d, NAF uniform, success versus step](../results/naf-her-p02-both-tasks-30-seeds/reach3d-naf-uniform-step.png)


![reach3d, NAF uniform, success versus wall_seconds](../results/naf-her-p02-both-tasks-30-seeds/reach3d-naf-uniform-wall_seconds.png)


![reach3d, DDPG HER 0.2, success versus step](../results/naf-her-p02-both-tasks-30-seeds/reach3d-ddpg-her-02-step.png)


![reach3d, DDPG HER 0.2, success versus wall_seconds](../results/naf-her-p02-both-tasks-30-seeds/reach3d-ddpg-her-02-wall_seconds.png)


![reach3d, DDPG uniform, success versus step](../results/naf-her-p02-both-tasks-30-seeds/reach3d-ddpg-uniform-step.png)


![reach3d, DDPG uniform, success versus wall_seconds](../results/naf-her-p02-both-tasks-30-seeds/reach3d-ddpg-uniform-wall_seconds.png)


### Collector effects and NAF replay effects

Paired differences use matched training seeds. Positive success differences favor the first setting; negative time differences indicate faster full-budget training. Intervals are 95% percentile bootstrap intervals over complete seed pairs, unadjusted for multiple comparisons.

| Policy / contrast | Metric | Pairs | Mean difference [95% CI] |
|---|---|---:|---:|
| NAF HER 0.2, 2 vs 1 | fresh success (pp) | 30 | +1.17 [-6.40, +7.77] |
| NAF HER 0.2, 2 vs 1 | full-budget seconds | 30 | +0.17 [-0.73, +1.04] |
| NAF HER 0.2, 4 vs 1 | fresh success (pp) | 30 | -4.87 [-16.50, +5.10] |
| NAF HER 0.2, 4 vs 1 | full-budget seconds | 30 | +2.78 [+0.76, +5.10] |
| NAF uniform, 2 vs 1 | fresh success (pp) | 30 | -2.40 [-19.03, +14.17] |
| NAF uniform, 2 vs 1 | full-budget seconds | 30 | -0.90 [-2.19, +0.23] |
| NAF uniform, 4 vs 1 | fresh success (pp) | 30 | -2.53 [-16.10, +11.27] |
| NAF uniform, 4 vs 1 | full-budget seconds | 30 | +0.47 [-2.24, +2.80] |
| DDPG HER 0.2, 2 vs 1 | fresh success (pp) | 30 | -0.07 [-0.30, +0.10] |
| DDPG HER 0.2, 2 vs 1 | full-budget seconds | 30 | +0.49 [-0.61, +1.80] |
| DDPG HER 0.2, 4 vs 1 | fresh success (pp) | 30 | -0.40 [-1.07, +0.07] |
| DDPG HER 0.2, 4 vs 1 | full-budget seconds | 30 | +1.61 [+0.59, +2.67] |
| DDPG uniform, 2 vs 1 | fresh success (pp) | 30 | +2.37 [+0.30, +4.83] |
| DDPG uniform, 2 vs 1 | full-budget seconds | 30 | +0.06 [-0.25, +0.38] |
| DDPG uniform, 4 vs 1 | fresh success (pp) | 30 | +1.20 [-2.57, +4.57] |
| DDPG uniform, 4 vs 1 | full-budget seconds | 30 | +0.64 [+0.34, +0.96] |
| NAF HER minus uniform, 1 workers | fresh success (pp) | 30 | +7.13 [-3.73, +20.07] |
| NAF HER minus uniform, 2 workers | fresh success (pp) | 30 | +10.70 [-1.17, +23.70] |
| NAF HER minus uniform, 4 workers | fresh success (pp) | 30 | +4.80 [-9.17, +18.50] |
## door: fresh final tests

| Workers | Policy | Completed | Success (%) mean +/- SD | Reward mean +/- SD | Training seconds mean +/- SD |
|---:|---|---:|---:|---:|---:|
| 1 | NAF HER 0.2 | 30/30 | 90.00 +/- 30.51 | 38.87 +/- 17.30 | 104.76 +/- 8.04 |
| 1 | NAF uniform | 30/30 | 90.00 +/- 30.51 | 38.74 +/- 17.75 | 79.27 +/- 2.99 |
| 1 | DDPG HER 0.2 | 30/30 | 89.87 +/- 30.48 | 38.74 +/- 17.60 | 91.67 +/- 9.71 |
| 1 | DDPG uniform | 30/30 | 100.00 +/- 0.00 | 44.64 +/- 0.27 | 56.16 +/- 0.90 |
| 2 | NAF HER 0.2 | 30/30 | 93.33 +/- 25.37 | 40.68 +/- 14.56 | 104.48 +/- 7.59 |
| 2 | NAF uniform | 30/30 | 83.33 +/- 37.90 | 35.17 +/- 21.47 | 78.73 +/- 2.67 |
| 2 | DDPG HER 0.2 | 30/30 | 96.67 +/- 18.26 | 42.63 +/- 10.61 | 92.01 +/- 9.39 |
| 2 | DDPG uniform | 30/30 | 100.00 +/- 0.00 | 44.68 +/- 0.06 | 56.34 +/- 0.99 |
| 4 | NAF HER 0.2 | 30/30 | 80.10 +/- 40.48 | 33.11 +/- 23.40 | 106.00 +/- 6.51 |
| 4 | NAF uniform | 30/30 | 87.57 +/- 32.53 | 37.23 +/- 19.27 | 79.91 +/- 3.48 |
| 4 | DDPG HER 0.2 | 30/30 | 100.00 +/- 0.00 | 44.63 +/- 0.05 | 93.26 +/- 9.83 |
| 4 | DDPG uniform | 30/30 | 100.00 +/- 0.00 | 44.67 +/- 0.07 | 57.06 +/- 0.71 |

### First 100% monitoring checkpoint

Mean +/- sample SD episodes among reached seeds only. Monitoring is 20 noise-free fixed starts, evaluated every 2,000 interactions. Unreached seeds are censored. This is neither sustained success nor the fresh 100-episode final test.

| Workers | Policy | Episodes mean +/- SD | Reached / planned |
|---:|---|---:|---:|
| 1 | NAF HER 0.2 | 56.43 +/- 48.45 | 28/30 |
| 1 | NAF uniform | 52.32 +/- 41.90 | 28/30 |
| 1 | DDPG HER 0.2 | 47.33 +/- 40.06 | 30/30 |
| 1 | DDPG uniform | 40.17 +/- 21.02 | 30/30 |
| 2 | NAF HER 0.2 | 54.29 +/- 46.39 | 28/30 |
| 2 | NAF uniform | 60.96 +/- 44.74 | 28/30 |
| 2 | DDPG HER 0.2 | 50.37 +/- 43.27 | 30/30 |
| 2 | DDPG uniform | 42.63 +/- 24.16 | 30/30 |
| 4 | NAF HER 0.2 | 42.81 +/- 27.81 | 27/30 |
| 4 | NAF uniform | 42.34 +/- 24.02 | 29/30 |
| 4 | DDPG HER 0.2 | 44.00 +/- 33.12 | 30/30 |
| 4 | DDPG uniform | 44.13 +/- 25.09 | 30/30 |

![door, NAF HER 0.2, success versus step](../results/naf-her-p02-both-tasks-30-seeds/door-naf-her-02-step.png)


![door, NAF HER 0.2, success versus wall_seconds](../results/naf-her-p02-both-tasks-30-seeds/door-naf-her-02-wall_seconds.png)


![door, NAF uniform, success versus step](../results/naf-her-p02-both-tasks-30-seeds/door-naf-uniform-step.png)


![door, NAF uniform, success versus wall_seconds](../results/naf-her-p02-both-tasks-30-seeds/door-naf-uniform-wall_seconds.png)


![door, DDPG HER 0.2, success versus step](../results/naf-her-p02-both-tasks-30-seeds/door-ddpg-her-02-step.png)


![door, DDPG HER 0.2, success versus wall_seconds](../results/naf-her-p02-both-tasks-30-seeds/door-ddpg-her-02-wall_seconds.png)


![door, DDPG uniform, success versus step](../results/naf-her-p02-both-tasks-30-seeds/door-ddpg-uniform-step.png)


![door, DDPG uniform, success versus wall_seconds](../results/naf-her-p02-both-tasks-30-seeds/door-ddpg-uniform-wall_seconds.png)


### Collector effects and NAF replay effects

Paired differences use matched training seeds. Positive success differences favor the first setting; negative time differences indicate faster full-budget training. Intervals are 95% percentile bootstrap intervals over complete seed pairs, unadjusted for multiple comparisons.

| Policy / contrast | Metric | Pairs | Mean difference [95% CI] |
|---|---|---:|---:|
| NAF HER 0.2, 2 vs 1 | fresh success (pp) | 30 | +3.33 [-10.00, +16.67] |
| NAF HER 0.2, 2 vs 1 | full-budget seconds | 30 | -0.28 [-2.31, +1.71] |
| NAF HER 0.2, 4 vs 1 | fresh success (pp) | 30 | -9.90 [-29.80, +10.00] |
| NAF HER 0.2, 4 vs 1 | full-budget seconds | 30 | +1.25 [-0.74, +3.26] |
| NAF uniform, 2 vs 1 | fresh success (pp) | 30 | -6.67 [-20.00, +6.67] |
| NAF uniform, 2 vs 1 | full-budget seconds | 30 | -0.54 [-1.34, +0.23] |
| NAF uniform, 4 vs 1 | fresh success (pp) | 30 | -2.43 [-19.10, +14.23] |
| NAF uniform, 4 vs 1 | full-budget seconds | 30 | +0.64 [-0.68, +1.96] |
| DDPG HER 0.2, 2 vs 1 | fresh success (pp) | 30 | +6.80 [-6.53, +20.13] |
| DDPG HER 0.2, 2 vs 1 | full-budget seconds | 30 | +0.34 [-2.52, +3.04] |
| DDPG HER 0.2, 4 vs 1 | fresh success (pp) | 30 | +10.13 [+0.13, +23.33] |
| DDPG HER 0.2, 4 vs 1 | full-budget seconds | 30 | +1.60 [-0.23, +3.50] |
| DDPG uniform, 2 vs 1 | fresh success (pp) | 30 | +0.00 [+0.00, +0.00] |
| DDPG uniform, 2 vs 1 | full-budget seconds | 30 | +0.19 [-0.07, +0.44] |
| DDPG uniform, 4 vs 1 | fresh success (pp) | 30 | +0.00 [+0.00, +0.00] |
| DDPG uniform, 4 vs 1 | full-budget seconds | 30 | +0.90 [+0.66, +1.13] |
| NAF HER minus uniform, 1 workers | fresh success (pp) | 30 | +0.00 [-16.67, +16.67] |
| NAF HER minus uniform, 2 workers | fresh success (pp) | 30 | +10.00 [-3.33, +23.33] |
| NAF HER minus uniform, 4 workers | fresh success (pp) | 30 | -7.47 [-27.37, +12.43] |

## Learning-rate selection and HER follow-up

Only NAF 0.01 with HER is newly tested. The figure uses matching seeds 0-9 for every arm; it does not test other NAF rates with HER. The historical uniform learning-rate sweep selected 0.01, and the 30-seed comparison reuses those seeds. This is follow-up evidence, not independent confirmation. Error bars show seed SD and may extend outside 0-100%.

![Historical learning rates and HER follow-up](../results/naf-her-p02-both-tasks-30-seeds/naf-learning-rate-plus-her.png)

Curve bands show one seed SD, not confidence intervals. Time curves use the common observed interval across collector counts and seeds within each policy, with linear interpolation and no extrapolation. Full-budget runtime includes setup, learning, monitoring, logging and shutdown. First-crossing episode counts can favor longer episodes and exclude failures to cross; compare interaction/time curves and reached counts jointly.

[Run data](../results/naf-her-p02-both-tasks-30-seeds/comparison-run-results.csv) · [Evaluation histories](../results/naf-her-p02-both-tasks-30-seeds/evaluation-history.csv) · [Protocol](../results/naf-her-p02-both-tasks-30-seeds/manifest.json).

<!-- research-question-analysis -->
## Analysis organized by the research questions

1. Does increasing the number of asynchronous workers improve the sample efficiency of off-policy deep reinforcement learning?

2. How does the number of workers affect learning stability and final policy performance?

3. Does changing the replay type to hindsight replay help the same goal-conditioned policy?

These analyses use the completed matched policy runs. Worker comparisons pair seeds within a training type. Replay comparisons pair HER and uniform within the same algorithm, architecture, goal-conditioned inputs and task. They compare policy training procedures, not identical learned parameter values.

**Sample efficiency:** first checkpoint completing two consecutive monitoring evaluations at >=90% success. The budget-capped interaction count is min(first observed attainment, 20,000), averaged over completed seeds. An unreached completed run contributes the cap to this restricted measure, rather than an invented successful crossing. Reached counts must be read alongside it. Numerical failures remain excluded and are reported in the main completion table.

**Stability:** maximum drawdown is the largest earlier monitoring-success peak minus a later checkpoint. Tail SD is each run's population SD over its last five monitoring checkpoints. Collapse counts a checkpoint below 50% after sustained >=90% attainment, with criterion-reaching runs as its denominator. These descriptive metrics were selected before completing the new study, after prior baseline inspection. Twenty monitoring starts give 5-percentage-point resolution; 2,000-interaction spacing can miss transient changes. Seed SD in final fresh success measures between-run variability, rather than within-run stability.

| Task | Workers | Policy | Completed | Reached sustained 90% | Capped mean interactions | Max drawdown mean (pp) | Tail SD mean (pp) | Collapses / criterion reached |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| reach3d | 1 | NAF HER 0.2 | 30/30 | 30 | 7200.00 | 15.00 | 3.33 | 1/30 |
| reach3d | 1 | NAF uniform | 30/30 | 24 | 14200.00 | 29.50 | 9.87 | 1/24 |
| reach3d | 1 | DDPG HER 0.2 | 30/30 | 30 | 9800.00 | 2.17 | 0.23 | 0/30 |
| reach3d | 1 | DDPG uniform | 30/30 | 27 | 16400.00 | 26.33 | 13.85 | 1/27 |
| reach3d | 2 | NAF HER 0.2 | 30/30 | 30 | 7933.33 | 19.83 | 3.79 | 3/30 |
| reach3d | 2 | NAF uniform | 30/30 | 24 | 15066.67 | 16.83 | 11.86 | 1/24 |
| reach3d | 2 | DDPG HER 0.2 | 30/30 | 30 | 9200.00 | 8.33 | 0.35 | 0/30 |
| reach3d | 2 | DDPG uniform | 30/30 | 29 | 16266.67 | 21.17 | 14.71 | 0/29 |
| reach3d | 4 | NAF HER 0.2 | 30/30 | 27 | 10400.00 | 16.33 | 7.76 | 0/27 |
| reach3d | 4 | NAF uniform | 30/30 | 25 | 15000.00 | 15.50 | 12.47 | 0/25 |
| reach3d | 4 | DDPG HER 0.2 | 30/30 | 30 | 10133.33 | 10.50 | 2.49 | 1/30 |
| reach3d | 4 | DDPG uniform | 30/30 | 29 | 14600.00 | 25.17 | 12.62 | 1/29 |
| door | 1 | NAF HER 0.2 | 30/30 | 27 | 7666.67 | 16.67 | 4.17 | 1/27 |
| door | 1 | NAF uniform | 30/30 | 27 | 7133.33 | 15.00 | 0.67 | 3/27 |
| door | 1 | DDPG HER 0.2 | 30/30 | 29 | 5600.00 | 36.00 | 9.65 | 10/29 |
| door | 1 | DDPG uniform | 30/30 | 30 | 4400.00 | 21.83 | 0.33 | 6/30 |
| door | 2 | NAF HER 0.2 | 30/30 | 27 | 7133.33 | 17.50 | 5.29 | 4/27 |
| door | 2 | NAF uniform | 30/30 | 27 | 7466.67 | 20.17 | 5.37 | 5/27 |
| door | 2 | DDPG HER 0.2 | 30/30 | 29 | 5666.67 | 23.83 | 9.83 | 6/29 |
| door | 2 | DDPG uniform | 30/30 | 30 | 4466.67 | 24.33 | 1.77 | 6/30 |
| door | 4 | NAF HER 0.2 | 30/30 | 24 | 8200.00 | 13.17 | 2.63 | 0/24 |
| door | 4 | NAF uniform | 30/30 | 29 | 5933.33 | 22.00 | 4.77 | 6/29 |
| door | 4 | DDPG HER 0.2 | 30/30 | 30 | 4933.33 | 16.67 | 5.70 | 5/30 |
| door | 4 | DDPG uniform | 30/30 | 30 | 4600.00 | 30.67 | 4.00 | 9/30 |

### Paired sample-efficiency, stability and replay comparisons

Mean differences and 95% seed-bootstrap intervals over complete pairs, unadjusted for multiple comparisons. Lower capped interactions, drawdown and tail SD favor the first setting; higher fresh success favors it. Differences in seed count or failure exclusion can affect interpretation.

| Task | Policy / contrast | Metric | Pairs | Difference [95% CI] |
|---|---|---|---:|---:|
| reach3d | NAF HER 0.2, 2 vs 1 | capped_interactions | 30 | +733.33 [-600.00, +2000.00] |
| reach3d | NAF HER 0.2, 2 vs 1 | max_drawdown_pp | 30 | +4.83 [-9.50, +19.17] |
| reach3d | NAF HER 0.2, 2 vs 1 | tail_sd_pp | 30 | +0.47 [-4.28, +5.21] |
| reach3d | NAF HER 0.2, 4 vs 1 | capped_interactions | 30 | +3200.00 [+1600.00, +4866.67] |
| reach3d | NAF HER 0.2, 4 vs 1 | max_drawdown_pp | 30 | +1.33 [-10.83, +13.50] |
| reach3d | NAF HER 0.2, 4 vs 1 | tail_sd_pp | 30 | +4.43 [-1.47, +10.57] |
| reach3d | NAF uniform, 2 vs 1 | capped_interactions | 30 | +866.67 [-933.33, +2733.33] |
| reach3d | NAF uniform, 2 vs 1 | max_drawdown_pp | 30 | -12.67 [-28.33, +3.67] |
| reach3d | NAF uniform, 2 vs 1 | tail_sd_pp | 30 | +1.99 [-3.39, +7.26] |
| reach3d | NAF uniform, 4 vs 1 | capped_interactions | 30 | +800.00 [-866.67, +2466.67] |
| reach3d | NAF uniform, 4 vs 1 | max_drawdown_pp | 30 | -14.00 [-27.17, -0.50] |
| reach3d | NAF uniform, 4 vs 1 | tail_sd_pp | 30 | +2.60 [-3.80, +9.18] |
| reach3d | DDPG HER 0.2, 2 vs 1 | capped_interactions | 30 | -600.00 [-1333.33, +66.67] |
| reach3d | DDPG HER 0.2, 2 vs 1 | max_drawdown_pp | 30 | +6.17 [-1.67, +16.50] |
| reach3d | DDPG HER 0.2, 2 vs 1 | tail_sd_pp | 30 | +0.12 [-0.21, +0.46] |
| reach3d | DDPG HER 0.2, 4 vs 1 | capped_interactions | 30 | +333.33 [-533.33, +1266.67] |
| reach3d | DDPG HER 0.2, 4 vs 1 | max_drawdown_pp | 30 | +8.33 [+1.00, +16.83] |
| reach3d | DDPG HER 0.2, 4 vs 1 | tail_sd_pp | 30 | +2.26 [+0.12, +5.18] |
| reach3d | DDPG uniform, 2 vs 1 | capped_interactions | 30 | -133.33 [-1666.67, +1466.67] |
| reach3d | DDPG uniform, 2 vs 1 | max_drawdown_pp | 30 | -5.17 [-13.33, +3.50] |
| reach3d | DDPG uniform, 2 vs 1 | tail_sd_pp | 30 | +0.85 [-4.59, +6.66] |
| reach3d | DDPG uniform, 4 vs 1 | capped_interactions | 30 | -1800.00 [-3266.67, -266.67] |
| reach3d | DDPG uniform, 4 vs 1 | max_drawdown_pp | 30 | -1.17 [-11.83, +10.17] |
| reach3d | DDPG uniform, 4 vs 1 | tail_sd_pp | 30 | -1.23 [-7.21, +5.12] |
| reach3d | NAF HER 0.2 minus uniform, 1 workers | fresh_success | 30 | +7.13 [-3.73, +20.07] |
| reach3d | NAF HER 0.2 minus uniform, 1 workers | capped_interactions | 30 | -7000.00 [-8466.67, -5533.33] |
| reach3d | NAF HER 0.2 minus uniform, 1 workers | max_drawdown_pp | 30 | -14.50 [-29.33, +0.17] |
| reach3d | NAF HER 0.2 minus uniform, 1 workers | tail_sd_pp | 30 | -6.54 [-11.99, -1.29] |
| reach3d | NAF HER 0.2 minus uniform, 2 workers | fresh_success | 30 | +10.70 [-1.17, +23.70] |
| reach3d | NAF HER 0.2 minus uniform, 2 workers | capped_interactions | 30 | -7133.33 [-8733.33, -5600.00] |
| reach3d | NAF HER 0.2 minus uniform, 2 workers | max_drawdown_pp | 30 | +3.00 [-10.33, +15.17] |
| reach3d | NAF HER 0.2 minus uniform, 2 workers | tail_sd_pp | 30 | -8.07 [-14.53, -1.80] |
| reach3d | NAF HER 0.2 minus uniform, 4 workers | fresh_success | 30 | +4.80 [-9.17, +18.50] |
| reach3d | NAF HER 0.2 minus uniform, 4 workers | capped_interactions | 30 | -4600.00 [-7000.00, -2066.67] |
| reach3d | NAF HER 0.2 minus uniform, 4 workers | max_drawdown_pp | 30 | +0.83 [-10.00, +11.17] |
| reach3d | NAF HER 0.2 minus uniform, 4 workers | tail_sd_pp | 30 | -4.71 [-11.47, +1.90] |
| reach3d | DDPG HER 0.2 minus uniform, 1 workers | fresh_success | 30 | +3.17 [+1.17, +5.60] |
| reach3d | DDPG HER 0.2 minus uniform, 1 workers | capped_interactions | 30 | -6600.00 [-7466.67, -5666.67] |
| reach3d | DDPG HER 0.2 minus uniform, 1 workers | max_drawdown_pp | 30 | -24.17 [-31.67, -17.17] |
| reach3d | DDPG HER 0.2 minus uniform, 1 workers | tail_sd_pp | 30 | -13.62 [-17.05, -10.33] |
| reach3d | DDPG HER 0.2 minus uniform, 2 workers | fresh_success | 30 | +0.73 [+0.30, +1.23] |
| reach3d | DDPG HER 0.2 minus uniform, 2 workers | capped_interactions | 30 | -7066.67 [-8266.67, -5866.67] |
| reach3d | DDPG HER 0.2 minus uniform, 2 workers | max_drawdown_pp | 30 | -12.83 [-22.50, -1.17] |
| reach3d | DDPG HER 0.2 minus uniform, 2 workers | tail_sd_pp | 30 | -14.36 [-19.38, -9.75] |
| reach3d | DDPG HER 0.2 minus uniform, 4 workers | fresh_success | 30 | +1.57 [-0.47, +4.60] |
| reach3d | DDPG HER 0.2 minus uniform, 4 workers | capped_interactions | 30 | -4466.67 [-5866.67, -3066.67] |
| reach3d | DDPG HER 0.2 minus uniform, 4 workers | max_drawdown_pp | 30 | -14.67 [-26.33, -2.50] |
| reach3d | DDPG HER 0.2 minus uniform, 4 workers | tail_sd_pp | 30 | -10.13 [-15.62, -4.59] |
| door | NAF HER 0.2, 2 vs 1 | capped_interactions | 30 | -533.33 [-2666.67, +1533.33] |
| door | NAF HER 0.2, 2 vs 1 | max_drawdown_pp | 30 | +0.83 [-19.17, +20.83] |
| door | NAF HER 0.2, 2 vs 1 | tail_sd_pp | 30 | +1.12 [-5.72, +7.96] |
| door | NAF HER 0.2, 4 vs 1 | capped_interactions | 30 | +533.33 [-2333.33, +3533.33] |
| door | NAF HER 0.2, 4 vs 1 | max_drawdown_pp | 30 | -3.50 [-23.33, +16.33] |
| door | NAF HER 0.2, 4 vs 1 | tail_sd_pp | 30 | -1.54 [-7.44, +4.00] |
| door | NAF uniform, 2 vs 1 | capped_interactions | 30 | +333.33 [-2133.33, +2733.33] |
| door | NAF uniform, 2 vs 1 | max_drawdown_pp | 30 | +5.17 [-12.50, +23.33] |
| door | NAF uniform, 2 vs 1 | tail_sd_pp | 30 | +4.71 [+0.27, +10.04] |
| door | NAF uniform, 4 vs 1 | capped_interactions | 30 | -1200.00 [-3466.67, +1000.00] |
| door | NAF uniform, 4 vs 1 | max_drawdown_pp | 30 | +7.00 [-13.17, +27.67] |
| door | NAF uniform, 4 vs 1 | tail_sd_pp | 30 | +4.10 [-0.07, +9.33] |
| door | DDPG HER 0.2, 2 vs 1 | capped_interactions | 30 | +66.67 [-1466.67, +1666.67] |
| door | DDPG HER 0.2, 2 vs 1 | max_drawdown_pp | 30 | -12.17 [-33.33, +10.00] |
| door | DDPG HER 0.2, 2 vs 1 | tail_sd_pp | 30 | +0.18 [-7.75, +8.20] |
| door | DDPG HER 0.2, 4 vs 1 | capped_interactions | 30 | -666.67 [-1933.33, +266.67] |
| door | DDPG HER 0.2, 4 vs 1 | max_drawdown_pp | 30 | -19.33 [-39.67, +1.50] |
| door | DDPG HER 0.2, 4 vs 1 | tail_sd_pp | 30 | -3.95 [-11.90, +3.83] |
| door | DDPG uniform, 2 vs 1 | capped_interactions | 30 | +66.67 [-400.00, +466.67] |
| door | DDPG uniform, 2 vs 1 | max_drawdown_pp | 30 | +2.50 [-17.33, +22.17] |
| door | DDPG uniform, 2 vs 1 | tail_sd_pp | 30 | +1.43 [-0.80, +4.90] |
| door | DDPG uniform, 4 vs 1 | capped_interactions | 30 | +200.00 [-333.33, +733.33] |
| door | DDPG uniform, 4 vs 1 | max_drawdown_pp | 30 | +8.83 [-5.83, +24.17] |
| door | DDPG uniform, 4 vs 1 | tail_sd_pp | 30 | +3.67 [-0.33, +8.67] |
| door | NAF HER 0.2 minus uniform, 1 workers | fresh_success | 30 | +0.00 [-16.67, +16.67] |
| door | NAF HER 0.2 minus uniform, 1 workers | capped_interactions | 30 | +533.33 [-1866.67, +3000.00] |
| door | NAF HER 0.2 minus uniform, 1 workers | max_drawdown_pp | 30 | +1.67 [-11.33, +15.67] |
| door | NAF HER 0.2 minus uniform, 1 workers | tail_sd_pp | 30 | +3.51 [-0.67, +8.71] |
| door | NAF HER 0.2 minus uniform, 2 workers | fresh_success | 30 | +10.00 [-3.33, +23.33] |
| door | NAF HER 0.2 minus uniform, 2 workers | capped_interactions | 30 | -333.33 [-3000.00, +2333.33] |
| door | NAF HER 0.2 minus uniform, 2 workers | max_drawdown_pp | 30 | -2.67 [-23.84, +18.50] |
| door | NAF HER 0.2 minus uniform, 2 workers | tail_sd_pp | 30 | -0.08 [-6.95, +7.76] |
| door | NAF HER 0.2 minus uniform, 4 workers | fresh_success | 30 | -7.47 [-27.37, +12.43] |
| door | NAF HER 0.2 minus uniform, 4 workers | capped_interactions | 30 | +2266.67 [-133.33, +4800.00] |
| door | NAF HER 0.2 minus uniform, 4 workers | max_drawdown_pp | 30 | -8.83 [-28.83, +11.17] |
| door | NAF HER 0.2 minus uniform, 4 workers | tail_sd_pp | 30 | -2.14 [-8.20, +3.66] |
| door | DDPG HER 0.2 minus uniform, 1 workers | fresh_success | 30 | -10.13 [-23.33, -0.13] |
| door | DDPG HER 0.2 minus uniform, 1 workers | capped_interactions | 30 | +1200.00 [-66.67, +2866.67] |
| door | DDPG HER 0.2 minus uniform, 1 workers | max_drawdown_pp | 30 | +14.17 [-7.17, +35.00] |
| door | DDPG HER 0.2 minus uniform, 1 workers | tail_sd_pp | 30 | +9.32 [+3.30, +16.03] |
| door | DDPG HER 0.2 minus uniform, 2 workers | fresh_success | 30 | -3.33 [-10.00, +0.00] |
| door | DDPG HER 0.2 minus uniform, 2 workers | capped_interactions | 30 | +1200.00 [-66.67, +2800.00] |
| door | DDPG HER 0.2 minus uniform, 2 workers | max_drawdown_pp | 30 | -0.50 [-20.83, +20.00] |
| door | DDPG HER 0.2 minus uniform, 2 workers | tail_sd_pp | 30 | +8.07 [+2.30, +14.67] |
| door | DDPG HER 0.2 minus uniform, 4 workers | fresh_success | 30 | +0.00 [+0.00, +0.00] |
| door | DDPG HER 0.2 minus uniform, 4 workers | capped_interactions | 30 | +333.33 [-400.00, +1333.33] |
| door | DDPG HER 0.2 minus uniform, 4 workers | max_drawdown_pp | 30 | -14.00 [-36.67, +8.33] |
| door | DDPG HER 0.2 minus uniform, 4 workers | tail_sd_pp | 30 | +1.70 [-5.13, +8.70] |

[Per-seed sample-efficiency and stability metrics](../results/naf-her-p02-both-tasks-30-seeds/sample-efficiency-and-stability.csv).

### Learning-rate follow-up completion counts

Each arm attempts the same reaching seeds 0-9. Only the fixed 0.01 HER arm is new; the uniform-rate and decay arms are historical controls. Means and sample SD exclude numerical failures.

| Setting | Workers | Completed /10 | Fresh success mean +/- SD (%) |
|---|---:|---:|---:|
| Fixed 0.01 | 1 | 10/10 | 96.50 +/- 9.00 |
| Fixed 0.01 | 2 | 10/10 | 75.40 +/- 40.41 |
| Fixed 0.01 | 4 | 10/10 | 84.10 +/- 32.02 |
| Fixed 0.001 | 1 | 10/10 | 58.60 +/- 47.39 |
| Fixed 0.001 | 2 | 10/10 | 36.20 +/- 41.07 |
| Fixed 0.001 | 4 | 10/10 | 50.10 +/- 50.86 |
| Fixed 0.0001 | 1 | 10/10 | 26.10 +/- 37.06 |
| Fixed 0.0001 | 2 | 10/10 | 14.30 +/- 26.39 |
| Fixed 0.0001 | 4 | 10/10 | 0.00 +/- 0.00 |
| Linear 0.03 to 0.01 | 1 | 10/10 | 41.90 +/- 49.56 |
| Linear 0.03 to 0.01 | 2 | 10/10 | 42.50 +/- 49.79 |
| Linear 0.03 to 0.01 | 4 | 10/10 | 49.60 +/- 52.29 |
| Fixed 0.01 + HER 0.2 | 1 | 10/10 | 97.60 +/- 7.59 |
| Fixed 0.01 + HER 0.2 | 2 | 10/10 | 98.70 +/- 3.13 |
| Fixed 0.01 + HER 0.2 | 4 | 10/10 | 89.40 +/- 31.45 |

Timing provenance: report/slide-layout validation overlapped the beginning of the new batch. Historical controls were collected in other batches. See [setup overlap](../results/naf-her-p02-both-tasks-30-seeds/setup-overlap.json); elapsed-time differences can include system-load effects.

## Presentation wall-clock aggregation correction

The combined HER/uniform time plots on slides 24-25 use mean checkpoint trajectories: mean recorded evaluation time versus mean monitoring success at each matching interaction checkpoint, with all 30 seeds retained in every group. They differ from the time-aligned common-window averages in the earlier report figures. Those earlier averages stop at the earliest final evaluation and therefore do not show mean full-budget runtime. For the door, that restriction stopped HER at 86.86 seconds for NAF and 66.95 seconds for DDPG.

The corrected plots include an explicitly labeled final completion point at mean full-budget training time, with the final evaluation score. The trained parameters do not change between final evaluation and shutdown; this point is not an extra evaluation. Mean final-evaluation and full-training timestamps remain separate in the exported data. No performance values or raw timestamps were changed.

[Exact slide plotting values](../results/naf-her-p02-both-tasks-30-seeds/combined-wall-clock-checkpoint-means.csv). The `checkpoint_kind` column distinguishes evaluation points from training completion. These are average progress trajectories, not estimates of mean success at one identical elapsed time.
