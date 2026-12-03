# Door pushing: 30-seed asynchronous DDPG results

This separate door-pushing study contains **90 fresh runs**, seeds 0-29 for each of 1, 2 and 4 asynchronous collectors. All collectors contribute to one learner-owned replay buffer; one centralized learner updates the actor, critic and targets. The earlier reaching study is preserved separately.

## Task and controlled settings

The task uses the existing MuJoCo Cartesian end effector to push an unactuated hinged panel. Success requires a hinge angle of at least **45 degrees for five consecutive control steps**. There is no latch, gripper, articulated arm, expert policy, or demonstration data. Starts are randomized near the contact point. Episodes end on success or truncate at 100 steps.

Hyperparameters match the comparison report: two 128-unit ReLU hidden layers per actor/critic, Adam learning rates 0.001/0.001, gamma 0.98, tau 0.005, replay capacity 100,000, batch size 128, 1,000 aggregate random warmup actions, the same global Gaussian noise schedule (floor 0.05), 20,000 aggregate interactions and 19,000 learner updates per run. Snapshots are published every 64 updates and refreshed every 16 collector transitions. Only the environment task changes.

Each policy is monitored without noise on 20 fixed starts every 2,000 interactions, then tested on 100 fresh starts. Seeds are matched across worker counts. Runs execute sequentially in rotated worker-count order. Training continues to the common budget after reaching the monitoring criterion.

## Measured results

Values are mean +/- sample standard deviation across 30 training seeds; success is in percent with standard deviations in percentage points. Training reward covers completed exploratory episodes throughout the run; evaluation reward describes the final noise-free policy.

| Workers | Training reward | Final evaluation reward | Fresh-start success (%) | Training wall time (s) | Criterion reached |
|---:|---:|---:|---:|---:|---:|
| 1 | 39.80 +/- 9.74 | 74.36 +/- 23.88 | 24.17 +/- 39.72 | 63.17 +/- 3.62 | 30/30 |
| 2 | 42.05 +/- 6.58 | 78.91 +/- 20.32 | 16.70 +/- 34.74 | 64.16 +/- 4.03 | 29/30 |
| 4 | 39.73 +/- 7.76 | 75.40 +/- 19.98 | 13.80 +/- 31.79 | 63.36 +/- 3.15 | 29/30 |

The criterion requires at least 90% success on two consecutive monitoring evaluations. Missing crossings are censored at 20,000 interactions. A monitoring crossing does not guarantee the same fresh-start score or later stability. Training wall time includes setup, startup, collection, optimization, monitoring, I/O and shutdown; final fresh-start testing is separate.

## Success rate versus learning speed

![Success rate versus learning speed for all three configurations](../results/door-pushing-30-seeds/success-vs-learning-speed.png)

The y-axis is noise-free success rate. The x-axis defines computational learning speed as **learner updates completed / elapsed training wall seconds**, measured in updates per second. This measures optimization throughput, not how quickly task performance improves or how many interactions are needed to learn. Each point averages matched evaluation checkpoints over 30 seeds; lines connect checkpoints in chronological order. The companion CSV records cumulative learner updates. Throughput need not increase monotonically, so this is a speed/performance plot rather than a conventional learning curve. The training data and budget are unchanged.

## Learning curves

### Success rate versus completed training episodes

![Door-pushing success rate versus episode number for 1, 2, and 4 workers](../results/door-pushing-30-seeds/success-vs-episodes.png)

The x-axis counts completed training episodes across all workers in learner-receipt order, starting at episode 1; worker-local episode IDs are not used. Each seed's success rate is calculated over the previous **20 completed episodes**, then averaged equally across the **30 seeds**. Shaded bands show **one sample standard deviation across seeds**, rather than confidence intervals. Exploration remains enabled, so this measures training episode outcomes rather than noise-free evaluation performance.

The plot uses the first **296 completed episodes**, reached by every run in all three configurations. Longer runs are deliberately excluded beyond that common range, avoiding averages that would retain only seeds with more episodes. Episodes unfinished at the interaction-budget boundary are excluded. The data are available in [the episode-curve CSV](../results/door-pushing-30-seeds/success-vs-episodes.csv), with [coverage and calculation metadata](../results/door-pushing-30-seeds/success-vs-episodes-metadata.json). The first plotted point is episode 20, when a full rolling window is available.

### Reward and success versus interactions and time

![Reward and success versus interactions](../results/door-pushing-30-seeds/learning-curves-interactions.png)

![Reward and success versus wall time](../results/door-pushing-30-seeds/learning-curves-time.png)

![Full-budget training times](../results/door-pushing-30-seeds/training-times.png)

Faint lines show seeds, thick lines means, and bands 95% pointwise seed-bootstrap confidence intervals (10,000 resamples). Time means use only the range observed in every seed; individual curves continue through their final checkpoints. Intervals are not simultaneous confidence bands.

## Paired comparisons and limitations

- 2 versus 1 worker: fresh success difference -7.47 pp (95% CI -27.63 to +12.83); training-time difference +0.99 s (95% CI -0.58 to +2.73).
- 4 versus 1 worker: fresh success difference -10.37 pp (95% CI -26.90 to +5.53); training-time difference +0.19 s (95% CI -1.09 to +1.40).

These are seed-paired bootstrap intervals; an interval containing zero does not clearly distinguish a mean difference, and does not prove equivalence. The simplified task, shaped reward, near-contact starts and success ceiling limit generalization. One-machine CPU timings do not establish scaling on GPUs or physical robots. Asynchronous scheduling remains nondeterministic.

## Evidence

- [Per-run rewards, success, training types and times](../results/door-pushing-30-seeds/training-results.csv)
- [All evaluation checkpoints](../results/door-pushing-30-seeds/evaluation-history.csv)
- [Learning-speed graph data](../results/door-pushing-30-seeds/success-vs-learning-speed.csv)
- [Full statistics](../results/door-pushing-30-seeds/study-summary.json)
- [Protocol and source hashes](../results/door-pushing-30-seeds/protocol.json)

All raw episode, update, transition and fresh-test logs and checkpoints remain in each run directory. The completion status is published only after training, the raw-log audit and artifact generation succeed.
