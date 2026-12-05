# Reaching: NAF learning-rate decay, 0.03 to 0.01

**Queued:** 30 new runs, using seeds **0–9** and **1, 2 and 4 asynchronous workers**. The queue waits until the fixed-rate learning-rate sweep and its reports finish. No current training runs are interrupted or changed.

## Schedule

Use linear decay over the **19,000 learner updates**, after the **1,000-interaction random warmup**:

`lr(k) = 0.03 + (0.01 - 0.03) * (k - 1) / (19000 - 1)`

- Update 1 uses **0.03**.
- Update 19,000 uses **0.01**.
- The single Adam optimizer applies this rate jointly to all NAF branches.
- Every completed run retains **20,000 real interactions aggregated across workers**.

No other learning settings change: two 128-unit ReLU layers in each NAF branch, gamma 0.98, tau 0.005, replay capacity 100,000, batch size 128, gradient norm limit 10, precision initialization and diagonal clipping, 15-input reaching observations, the same exploration schedule, and the same actor-snapshot publication/collector refresh intervals. Each run has one centralized learner and shared uniform replay. There is no HER or additional synthetic experience.

Every optimizer update's actual learning rate is recorded in `learning-rates.csv`; checkpoints also store schedule parameters and the completed-update count. Audits verify all 19,000 rates against the specified linear sequence. Checkpoints support evaluation, not exact replay/RNG training resumption.

## Comparison

The [existing learning-rate comparison](naf-reach3d-learning-rate-comparison.md) will be extended automatically to show mean fresh success for:

| Setting | Seeds per worker configuration | Policies |
|---|---:|---:|
| Fixed 0.01 | 10 | 30 reused |
| Fixed 0.001 | 10 | 30 reused |
| Fixed 0.0001 | 10 | 30 reused |
| Linear 0.03 to 0.01 | 10 | 30 new |

Fresh success is measured on 100 noise-free test episodes per final policy. The expanded report will include mean +/- seed SD, paired differences against the 0.001 baseline, and decay-versus-fixed-0.01 differences. Completed-run counts and numerical failures are explicit; failed partial runs are not assigned invented fresh-success scores. This is a follow-up selected after earlier results, with sequential batches and nondeterministic asynchronous scheduling.

## Progress

- [Decay dashboard](http://127.0.0.1:65169).
- [Queue status](../results/naf-reach3d-decay-10-seeds/job-status.json).
- [Manifest and staged source hashes](../results/naf-reach3d-decay-10-seeds/manifest.json).
- [Training log](../results/naf-reach3d-decay-10-seeds/training.stdout.log) and [error log](../results/naf-reach3d-decay-10-seeds/training.stderr.log).

To resume after an interruption: `./.venv/Scripts/python.exe -m ddpg.naf_decay_study run`. Complete runs are audited and skipped. Partial directories and recorded numerical failures are retained for review. The staged source hook is activated only after its prerequisite sweep completes, and unrelated source edits are protected by hash checks.
