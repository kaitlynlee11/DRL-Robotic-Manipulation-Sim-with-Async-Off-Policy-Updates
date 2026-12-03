"""Durable door-study runner: train, audit, export, and write the measured report."""
import argparse
import hashlib
import json
import subprocess
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

from .parallel import ParallelExperiment

WORKSPACE = Path(__file__).resolve().parents[1]


def report_path(root):
    name = "door-pushing-30-seed-results.md" if root.name == "door-pushing-30-seeds" else f"{root.name}-results.md"
    return WORKSPACE / "docs" / name


def write_state(root, **fields):
    path = root / "job-status.json"
    previous = json.loads(path.read_text()) if path.exists() else {}
    temporary = root / "job-status.tmp"
    temporary.write_text(json.dumps(dict(previous, **fields), indent=2), encoding="utf-8")
    temporary.replace(path)


def prepare(root):
    root.mkdir(parents=True, exist_ok=False)
    reference = json.loads((WORKSPACE / "results/worker-comparison/w1-seed0/config.json").read_text())
    settings = [ParallelExperiment(task="door", workers=w, seed=seed)
                for seed in range(30) for w in ([1, 2, 4][seed % 3:] + [1, 2, 4][:seed % 3])]
    manifest = dict(runs=[asdict(s) for s in settings], schedule="sequential, cyclic worker-count order per seed")
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    fixed = {k: v for k, v in asdict(settings[0]).items() if k not in ("workers", "seed")}
    expected = {k: v for k, v in reference["experiment"].items() if k not in ("workers", "seed")}
    assert {**fixed, "task": "reach3d"} == expected
    protocol = dict(study="30-seed door pushing", task="door", seeds=list(range(30)), worker_counts=[1, 2, 4],
        reference="results/worker-comparison/w1-seed0/config.json", agent=reference["agent"],
        experiment_except_workers_seed=fixed, training_type="asynchronous collectors; centralized DDPG learner",
        reward_version="progress_v2", reward_gamma=0.98, completion_bonus=50.0, step_cost=-0.1,
        source_sha256={f: hashlib.sha256((WORKSPACE / f).read_bytes()).hexdigest() for f in
                       ("ddpg/parallel.py", "ddpg/agent.py", "ddpg/tasks.py", "ddpg/experiment.py")})
    (root / "protocol.json").write_text(json.dumps(protocol, indent=2))
    write_state(root, phase="ready", started_epoch=time.time(), planned_runs=90,
                report=report_path(root).relative_to(WORKSPACE).as_posix())


def report(root):
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from .seed_study import audited_runs, export_study, COLORS
    summary = export_study(root)
    runs, _ = audited_runs(root)
    from .episode_curves import plot_episodes
    episode_metadata = plot_episodes(root)
    figure, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    records = []
    for workers in (1, 2, 4):
        group = [r for r in runs if r["summary"]["workers"] == workers]
        for index in range(len(group[0]["history"])):
            points = [r["history"][index] for r in group]
            rates = [p["updates"] / p["wall_seconds"] for p in points]
            successes = [p["success_rate"] for p in points]
            records.append(dict(workers=workers, step=points[0]["step"], updates=points[0]["updates"],
                mean_learning_speed_updates_per_second=float(np.mean(rates)), mean_success_rate=float(np.mean(successes)),
                sd_success_rate=float(np.std(successes, ddof=1))))
        selected = [r for r in records if r["workers"] == workers]
        ax.plot([r["mean_learning_speed_updates_per_second"] for r in selected],
                [r["mean_success_rate"] for r in selected], "o-", color=COLORS[workers],
                label=f"{workers} worker{'s' if workers > 1 else ''}")
    ax.set(xlabel="Learning speed (learner updates per wall-clock second)",
           ylabel="Mean noise-free door-opening success rate", ylim=(-0.02, 1.08),
           title="Door pushing: success versus learning speed (30 seeds per configuration)")
    ax.grid(alpha=0.2)
    ax.legend()
    for extension in ("png", "svg"):
        figure.savefig(root / f"success-vs-learning-speed.{extension}", dpi=170)
    plt.close(figure)
    with (root / "success-vs-learning-speed.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    def value(metric, percentage=False):
        factor = 100 if percentage else 1
        return f"{metric['mean']*factor:.2f} +/- {metric['std']*factor:.2f}"
    relative = "../results/" + root.name
    lines = ["# Door pushing: 30-seed asynchronous DDPG results", "",
        "This separate door-pushing study contains **90 fresh runs**, seeds 0-29 for each of 1, 2 and 4 "
        "asynchronous collectors. All collectors contribute to one learner-owned replay buffer; one centralized "
        "learner updates the actor, critic and targets. The earlier reaching study is preserved separately.", "",
        "## Task and controlled settings", "",
        "The task uses the existing MuJoCo Cartesian end effector to push an unactuated hinged panel. "
        "Success requires a hinge angle of at least **45 degrees for five consecutive control steps**. "
        "There is no latch, gripper, articulated arm, expert policy, or demonstration data. Starts are "
        "randomized near the contact point. Episodes end on success or truncate at 100 steps.", "",
        "Hyperparameters match the comparison report: two 128-unit ReLU hidden layers per actor/critic, "
        "Adam learning rates 0.001/0.001, gamma 0.98, tau 0.005, replay capacity 100,000, batch size 128, "
        "1,000 aggregate random warmup actions, the same global Gaussian noise schedule (floor 0.05), "
        "20,000 aggregate interactions and 19,000 learner updates per run. Snapshots are published every "
        "64 updates and refreshed every 16 collector transitions. Learning hyperparameters and the "
        "success criterion are unchanged; the door reward has been corrected.", "",
        "## Corrected reward (progress_v2)", "",
        "The reward is `0.98 * Phi(next) - Phi(current) - 0.1 - 0.01 * ||action||^2 + 50 * success`, "
        "where `Phi = 10 * clip(angle / (pi/4), 0, 1) - 2 * clip(distance, 0, 1)`. "
        "The terminal potential is zero on successful completion. The shaping discount matches the "
        "learner's gamma. Partial opening no longer earns a positive reward for each extra step; "
        "each step costs 0.1, and the completion bonus is increased from 5 to 50. Negative progress "
        "is penalized, and discount-consistent shaping avoids rewarding repeated open-close cycles. "
        "Earlier successful completion incurs fewer step costs and discounts the completion bonus less. "
        "Returns under this reward must not be compared numerically to legacy returns.", "",
        "Each policy is monitored without noise on 20 fixed starts every 2,000 interactions, then tested "
        "on 100 fresh starts. Seeds are matched across worker counts. Runs execute sequentially in rotated "
        "worker-count order. Training continues to the common budget after reaching the monitoring criterion.", "",
        "## Measured results", "",
        "Values are mean +/- sample standard deviation across 30 training seeds; success is in percent "
        "with standard deviations in percentage points. Training reward covers completed exploratory "
        "episodes throughout the run; evaluation reward describes the final noise-free policy.", "",
        "| Workers | Training reward | Final evaluation reward | Fresh-start success (%) | Training wall time (s) | Criterion reached |",
        "|---:|---:|---:|---:|---:|---:|"]
    for w, group in summary["groups"].items():
        m = group["metrics"]
        lines.append(f"| {w} | {value(m['average_training_episodic_reward'])} | {value(m['final_evaluation_return'])} | "
                     f"{value(m['held_out_success_rate'], True)} | {value(m['training_wall_seconds'])} | {group['criterion_reached']}/30 |")
    lines += ["", "The criterion requires at least 90% success on two consecutive monitoring evaluations. "
        "Missing crossings are censored at 20,000 interactions. A monitoring crossing does not guarantee "
        "the same fresh-start score or later stability. Training wall time includes setup, startup, "
        "collection, optimization, monitoring, I/O and shutdown; final fresh-start testing is separate.", "",
        "## Success rate versus learning speed", "",
        f"![Success rate versus learning speed for all three configurations]({relative}/success-vs-learning-speed.png)", "",
        "The y-axis is noise-free success rate. The x-axis defines computational learning speed as "
        "**learner updates completed / elapsed training wall seconds**, measured in updates per second. "
        "This measures optimization throughput, not how quickly task performance improves or how many "
        "interactions are needed to learn. Each point "
        "averages matched evaluation checkpoints over 30 seeds; lines connect checkpoints in chronological "
        "order. The companion CSV records cumulative learner updates. Throughput need not increase monotonically, "
        "so this is a speed/performance plot rather than a conventional learning curve. "
        "The training data and budget are unchanged.", "",
        "## Learning curves", "",
        "### Success versus completed training episodes", "",
        f"![Door-pushing success versus episode number]({relative}/success-vs-episodes.png)", "",
        "Episode number counts completed episodes across all workers in learner-receipt order, not "
        "worker-local episode IDs. Each seed uses a rolling 20-episode training success rate, averaged "
        "equally across 30 seeds. Bands show one sample standard deviation across seeds, not confidence "
        "intervals. Exploration is enabled. Only the first "
        f"{episode_metadata['common_completed_episodes']} episodes, reached by every run, are displayed; "
        "no survivor-only tail or padding is used. The first plotted point is episode 20. Unfinished "
        "episodes at the interaction boundary are excluded. "
        f"[Episode curve data]({relative}/success-vs-episodes.csv).", "",
        "### Reward and success versus interactions and time", "",
        f"![Reward and success versus interactions]({relative}/learning-curves-interactions.png)", "",
        f"![Reward and success versus wall time]({relative}/learning-curves-time.png)", "",
        f"![Full-budget training times]({relative}/training-times.png)", "",
        "Faint lines show seeds, thick lines means, and bands 95% pointwise seed-bootstrap confidence "
        "intervals (10,000 resamples). Time means use only the range observed in every seed; individual "
        "curves continue through their final checkpoints. Intervals are not simultaneous confidence bands.", "",
        "## Paired comparisons and limitations", ""]
    for w, differences in summary["paired_differences_vs_one_worker"].items():
        success, elapsed = differences["held_out_success_rate"], differences["training_wall_seconds"]
        lines.append(f"- {w} versus 1 worker: fresh success difference {100*success['mean']:+.2f} pp "
            f"(95% CI {100*success['ci95_low']:+.2f} to {100*success['ci95_high']:+.2f}); "
            f"training-time difference {elapsed['mean']:+.2f} s "
            f"(95% CI {elapsed['ci95_low']:+.2f} to {elapsed['ci95_high']:+.2f}).")
    lines += ["", "These are seed-paired bootstrap intervals; an interval containing zero does not clearly "
        "distinguish a mean difference, and does not prove equivalence. The simplified task, shaped reward, "
        "near-contact starts and success ceiling limit generalization. One-machine CPU timings do not "
        "establish scaling on GPUs or physical robots. Asynchronous scheduling remains nondeterministic.", "",
        "## Evidence", "",
        f"- [Per-run rewards, success, training types and times]({relative}/training-results.csv)",
        f"- [All evaluation checkpoints]({relative}/evaluation-history.csv)",
        f"- [Learning-speed graph data]({relative}/success-vs-learning-speed.csv)",
        f"- [Full statistics]({relative}/study-summary.json)",
        f"- [Protocol and source hashes]({relative}/protocol.json)", "",
        "All raw episode, update, transition and fresh-test logs and checkpoints remain in each run directory. "
        "The completion status is published only after training, the raw-log audit and artifact generation succeed.", ""]
    baseline_path = WORKSPACE / "results/door-pushing-30-seeds/study-summary.json"
    if root.name != "door-pushing-30-seeds" and baseline_path.exists():
        baseline = json.loads(baseline_path.read_text())
        lines += ["## Comparison with the original reward", "",
            "The original results are preserved. Compare task success rather than raw returns, "
            "because the reward scale and objective changed. Fresh tests use the same seed identifiers.", "",
            "| Workers | Original fresh-start success | Corrected fresh-start success |",
            "|---:|---:|---:|"]
        for w, group in summary["groups"].items():
            lines.append(f"| {w} | {baseline['groups'][str(w)]['metrics']['held_out_success_rate']['mean']:.2%} | "
                         f"{group['metrics']['held_out_success_rate']['mean']:.2%} |")
    path = report_path(root)
    path.write_text("\n".join(lines), encoding="utf-8")


def run(root):
    write_state(root, phase="training")
    try:
        with (root / "console.log").open("a", encoding="utf-8") as log:
            subprocess.run([sys.executable, "-m", "ddpg.benchmark", "--task", "door", "--output", str(root),
                "--steps", "20000", "--seeds", *map(str, range(30)), "--resume"], cwd=WORKSPACE,
                stdout=log, stderr=subprocess.STDOUT, check=True)
            write_state(root, phase="auditing")
            subprocess.run([sys.executable, "tools/verify_worker_results.py", str(root)], cwd=WORKSPACE,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        write_state(root, phase="generating_report")
        report(root)
        write_state(root, phase="completed", finished_epoch=time.time())
    except BaseException:
        write_state(root, phase="failed", error=traceback.format_exc(), finished_epoch=time.time())
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/door-pushing-30-seeds")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    root = Path(args.output).resolve()
    if args.prepare_only:
        prepare(root)
    else:
        run(root)
