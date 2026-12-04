# Asynchronous DDPG: HER versus uniform replay

**Status: training in progress. No final HER results are available yet.**

Following the requested plan change, this study trains **180 HER experiments only**: two tasks (reaching and corrected-reward door pushing), three collector counts (1, 2 and 4), and seeds **0-29**. Uniform comparisons reuse the pre-existing [reaching study](reaching-30-seed-results.md) and [progress_v2 door study](door-pushing-progress-v2-30-seeds-results.md). No further fresh uniform controls will run. Eight fresh uniform trials collected before the change remain archived in the study directory but are excluded from analysis. The original 360-run manifest is retained as `superseded-360-run-manifest.json`.

## Matched controls and hyperparameters

HER needs explicit desired goals and the five-step dwell state for consistent relabeling. Its observations contain the original reaching inputs plus dwell (15 inputs), or original door inputs plus desired angle and dwell (16 inputs). The historical uniform policies used 14 inputs. Hidden-layer widths and learning settings remain matched, but this comparison includes an input-representation difference and separate timing batches; it does not isolate a causal replay-only effect. This limitation will appear in both final reports.

Each run retains two 128-unit ReLU hidden layers per actor/critic, Adam learning rates 0.001/0.001, gamma 0.98, tau 0.005, minibatches of 128 and a 100,000-real-transition replay capacity. There are 20,000 aggregate real interactions, 1,000 random warmup interactions and 19,000 learner updates. HER adds neither simulator interactions nor optimizer updates. Exploration, snapshots (64 updates), collector chunks (16 transitions), physical dynamics, original-goal distributions and success criteria match the referenced task protocols. The original reaching reward and corrected progress_v2 door reward remain in use.

The HER-only batch executes sequentially with rotated worker-count order and alternating task order across seeds. This remains an overnight-scale workload because hindsight calculations add CPU overhead. Completed HER runs are reused; interrupted partial trials are archived and restart from initialization without entering the final comparison. The dashboard counts only the 180 HER runs and estimates remaining time from HER runs.

## Hindsight relabeling

The future-goal strategy selects a future achieved position for reaching, or a future achieved hinge angle for door pushing, from the same worker's same episode. Only future states already received by the learner are eligible; the online sampler can use received prefixes of unfinished episodes. This is an explicit adaptation of [Hindsight Experience Replay](https://arxiv.org/abs/1707.01495) to these existing dense rewards and five-step success criteria, rather than a sparse-reward replication.

For 80% of minibatch transitions, the sampler attempts hindsight relabeling. It recomputes:

- Desired-goal observations and reaching displacement vectors.
- Current and next five-step dwell counters from the episode prefix.
- Rewards, including goal-dependent distance/progress, completion bonuses and terminal potential.
- True termination under the substituted goal.

A transition is rejected for hindsight if the substituted goal would have already terminated the episode before that transition. Door goals below 0.05 rad are also rejected. Rejected candidates retain their original transition, so the realized HER fraction may be below 80%; it is logged at every evaluation and in final summaries. Original-goal termination flags are not copied into hindsight samples. Time-limit or collection cutoffs bootstrap if the substituted goal is not terminal.

Replay capacity counts **real transitions**. Hindsight samples are created during minibatch sampling and do not enlarge the replay buffer or change the update ratio. Episode contexts remain isolated across workers and resets. Collectors own their environments and actor copies; one centralized learner owns replay, actor/critic optimizers and target updates.

## Evaluation and evidence

HER monitoring uses the same 20 original-goal seeds every 2,000 real interactions as the historical uniform studies. Final testing uses the same 100 fresh original-goal seeds per training seed. Evaluation data do not enter replay. The monitoring criterion remains 90% success on two consecutive checks; training continues to the full common budget. Missing crossings are censored, not treated as successes.

The results will include rewards, success rates, interaction counts to criterion, full training times, critic losses, actual relabeling fractions, seed-paired HER-minus-uniform differences and learning curves against real interactions and wall time. The reports use 95% pointwise seed-bootstrap intervals and retain per-seed results. Computational overhead is included in HER timing.

- [Live dashboard address](../results/her-vs-uniform-30-seeds/dashboard-address.json)
- [Job status](../results/her-vs-uniform-30-seeds/job-status.json)
- [180-run HER-only manifest](../results/her-vs-uniform-30-seeds/manifest.json)
- [Console log](../results/her-vs-uniform-30-seeds/console.log)

The batch automatically audits both new 90-run HER task studies, loads the preserved uniform data, and writes `her-reach3d-30-seed-results.md` and `her-door-30-seed-results.md`. Historical source-code hashes are retained as provenance rather than required to match the current HER code. No original uniform data are overwritten. The dashboard is marked complete only after both reports succeed. Failures are reported explicitly. The computer must remain awake; closing the dashboard does not stop training.

## Pre-run validation

The full suite passed 33 tests, and the new dashboard test passed separately. HER tests verify original-goal reward equivalence, five-step terminal reconstruction, rejecting transitions after earlier virtual termination, goal-dependent door shaping, cross-worker/reset isolation, ring-buffer capacity, replacement of original terminal flags, and parallel smoke runs for both replay strategies on both tasks.

A benefit from HER is not assumed: these rewards are dense, original-goal success may already approach a ceiling, hindsight goals alter the replay distribution, and relabeling incurs runtime cost. Results will be interpreted for this task, budget and machine rather than as a general ranking.
