# Door pushing: 30-seed asynchronous DDPG results

This separate door-pushing study contains **90 fresh runs**, seeds 0-29 for each of 1, 2 and 4 asynchronous collectors. All collectors contribute to one learner-owned replay buffer; one centralized learner updates the actor, critic and targets. The earlier reaching study is preserved separately.

## Task and controlled settings

The task uses the existing MuJoCo Cartesian end effector to push an unactuated hinged panel. Success requires a hinge angle of at least **45 degrees for five consecutive control steps**. There is no latch, gripper, articulated arm, expert policy, or demonstration data. Starts are randomized near the contact point. Episodes end on success or truncate at 100 steps.

Hyperparameters match the comparison report: two 128-unit ReLU hidden layers per actor/critic, Adam learning rates 0.001/0.001, gamma 0.98, tau 0.005, replay capacity 100,000, batch size 128, 1,000 aggregate random warmup actions, the same global Gaussian noise schedule (floor 0.05), 20,000 aggregate interactions and 19,000 learner updates per run. Snapshots are published every 64 updates and refreshed every 16 collector transitions. Learning hyperparameters and the success criterion are unchanged; the door reward has been corrected.

## Corrected reward (progress_v2)

The reward is `0.98 * Phi(next) - Phi(current) - 0.1 - 0.01 * ||action||^2 + 50 * success`, where `Phi = 10 * clip(angle / (pi/4), 0, 1) - 2 * clip(distance, 0, 1)`. The terminal potential is zero on successful completion. The shaping discount matches the learner's gamma. Partial opening no longer earns a positive reward for each extra step; each step costs 0.1, and the completion bonus is increased from 5 to 50. Negative progress is penalized, and discount-consistent shaping avoids rewarding repeated open-close cycles. Earlier successful completion incurs fewer step costs and discounts the completion bonus less. Returns under this reward must not be compared numerically to legacy returns.

Each policy is monitored without noise on 20 fixed starts every 2,000 interactions, then tested on 100 fresh starts. Seeds are matched across worker counts. Runs execute sequentially in rotated worker-count order. Training continues to the common budget after reaching the monitoring criterion.

## Measured results

Values are mean +/- sample standard deviation across 30 training seeds; success is in percent with standard deviations in percentage points. Training reward covers completed exploratory episodes throughout the run; evaluation reward describes the final noise-free policy.

| Workers | Training reward | Final evaluation reward | Fresh-start success (%) | Training wall time (s) | Criterion reached |
|---:|---:|---:|---:|---:|---:|
| 1 | 41.25 +/- 3.36 | 42.72 +/- 10.63 | 96.67 +/- 18.26 | 59.88 +/- 3.39 | 30/30 |
| 2 | 42.24 +/- 1.50 | 42.76 +/- 10.53 | 96.67 +/- 18.26 | 61.66 +/- 5.62 | 30/30 |
| 4 | 41.56 +/- 2.51 | 44.64 +/- 0.12 | 100.00 +/- 0.00 | 61.85 +/- 4.30 | 30/30 |

The criterion requires at least 90% success on two consecutive monitoring evaluations. Missing crossings are censored at 20,000 interactions. A monitoring crossing does not guarantee the same fresh-start score or later stability. Training wall time includes setup, startup, collection, optimization, monitoring, I/O and shutdown; final fresh-start testing is separate.

## Success rate versus learning speed

![Success rate versus learning speed for all three configurations](../results/door-pushing-progress-v2-30-seeds/success-vs-learning-speed.png)

The y-axis is noise-free success rate. The x-axis defines computational learning speed as **learner updates completed / elapsed training wall seconds**, measured in updates per second. This measures optimization throughput, not how quickly task performance improves or how many interactions are needed to learn. Each point averages matched evaluation checkpoints over 30 seeds; lines connect checkpoints in chronological order. The companion CSV records cumulative learner updates. Throughput need not increase monotonically, so this is a speed/performance plot rather than a conventional learning curve. The training data and budget are unchanged.

## Learning curves

### Success versus completed training episodes

![Door-pushing success versus episode number](../results/door-pushing-progress-v2-30-seeds/success-vs-episodes.png)

Episode number counts completed episodes across all workers in learner-receipt order, not worker-local episode IDs. Each seed uses a rolling 20-episode training success rate, averaged equally across 30 seeds. Bands show one sample standard deviation across seeds, not confidence intervals. Exploration is enabled. Only the first 410 episodes, reached by every run, are displayed; no survivor-only tail or padding is used. The first plotted point is episode 20. Unfinished episodes at the interaction boundary are excluded. [Episode curve data](../results/door-pushing-progress-v2-30-seeds/success-vs-episodes.csv).

### Reward and success versus interactions and time

![Reward and success versus interactions](../results/door-pushing-progress-v2-30-seeds/learning-curves-interactions.png)

![Reward and success versus wall time](../results/door-pushing-progress-v2-30-seeds/learning-curves-time.png)

![Full-budget training times](../results/door-pushing-progress-v2-30-seeds/training-times.png)

Faint lines show seeds, thick lines means, and bands 95% pointwise seed-bootstrap confidence intervals (10,000 resamples). Time means use only the range observed in every seed; individual curves continue through their final checkpoints. Intervals are not simultaneous confidence bands.

## Paired comparisons and limitations

- 2 versus 1 worker: fresh success difference +0.00 pp (95% CI -10.00 to +10.00); training-time difference +1.77 s (95% CI -0.32 to +4.16).
- 4 versus 1 worker: fresh success difference +3.33 pp (95% CI +0.00 to +10.00); training-time difference +1.97 s (95% CI +0.74 to +3.22).

These are seed-paired bootstrap intervals; an interval containing zero does not clearly distinguish a mean difference, and does not prove equivalence. The simplified task, shaped reward, near-contact starts and success ceiling limit generalization. One-machine CPU timings do not establish scaling on GPUs or physical robots. Asynchronous scheduling remains nondeterministic.

## Evidence

- [Per-run rewards, success, training types and times](../results/door-pushing-progress-v2-30-seeds/training-results.csv)
- [All evaluation checkpoints](../results/door-pushing-progress-v2-30-seeds/evaluation-history.csv)
- [Learning-speed graph data](../results/door-pushing-progress-v2-30-seeds/success-vs-learning-speed.csv)
- [Full statistics](../results/door-pushing-progress-v2-30-seeds/study-summary.json)
- [Protocol and source hashes](../results/door-pushing-progress-v2-30-seeds/protocol.json)

All raw episode, update, transition and fresh-test logs and checkpoints remain in each run directory. The completion status is published only after training, the raw-log audit and artifact generation succeed.

## Comparison with the original reward

The original results are preserved. Compare task success rather than raw returns, because the reward scale and objective changed. Fresh tests use the same seed identifiers.

| Workers | Original fresh-start success | Corrected fresh-start success |
|---:|---:|---:|
| 1 | 24.17% | 96.67% |
| 2 | 16.70% | 96.67% |
| 4 | 13.80% | 100.00% |