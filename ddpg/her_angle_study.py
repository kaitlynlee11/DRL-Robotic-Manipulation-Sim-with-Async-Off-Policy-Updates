"""Door HER fraction ablation; exact angle logs and automatic report.

Run with: python -m ddpg.her_angle_study run
Resume skips audited complete runs; partial runs are retained and require review.
"""
import argparse
import csv
import hashlib
import json
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .agent import Config
from .her import HERExperiment, HERReplayBuffer
from .parallel import train_parallel

WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = WORKSPACE / "results/door-her-angle-ablation-5-seeds"
REPORT = WORKSPACE / "docs/door-her-angle-ablation-5-seeds.md"


def directory(root, spec):
    return root / f"p{spec['her_probability']:.1f}" / f"w{spec['workers']}-seed{spec['seed']}"


def write_status(root, **fields):
    path = root / "job-status.json"
    state = json.loads(path.read_text()) if path.exists() else {}
    state.update(fields)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2))
    temporary.replace(path)


def prepare(root):
    root.mkdir(parents=True, exist_ok=False)
    specs = []
    for seed in range(5):
        workers = [1, 2, 4]
        workers = workers[seed % 3:] + workers[:seed % 3]
        for w in workers:
            for probability in ((0.8, 0.4) if seed % 2 == 0 else (0.4, 0.8)):
                specs.append(asdict(HERExperiment(task="door", workers=w, seed=seed,
                    her_probability=probability, log_sampled_goals=True)))
    snapshot = root / "source-snapshot"
    snapshot.mkdir()
    hashes = {}
    for name in ("agent", "tasks", "parallel", "her", "experiment", "her_angle_study"):
        source = WORKSPACE / "ddpg" / f"{name}.py"
        (snapshot / source.name).write_bytes(source.read_bytes())
        hashes[source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
    reference = json.loads((WORKSPACE / "results/her-vs-uniform-30-seeds/door-her/w1-seed0/config.json").read_text())
    for spec in specs:
        for key, value in reference["experiment"].items():
            if key not in ("workers", "seed", "her_probability"):
                assert spec[key] == value, key
    assert asdict(Config(hidden=128, actor_lr=1e-3, gamma=0.98)) == reference["agent"]
    protocol = dict(runs=specs, agent=reference["agent"], source_sha256=hashes,
        seeds=list(range(5)), fractions=[0.8, 0.4], worker_counts=[1, 2, 4],
        primary_endpoint="Within-seed difference in evaluation-return change from 6000 to 8000 interactions (0.4 minus 0.8)",
        secondary_endpoints=["Evaluation reward AUC / 8000 over 4000-12000 interactions", "Fresh final success", "Actual accepted HER fraction and fraction of accepted angles below 45 degrees"],
        angle_log=dict(file="sampled-goals.bin", dtype=HERReplayBuffer.goal_log_dtype.descr,
            angle_unit="radians", status={0:"original, not attempted", 1:"accepted hindsight", 2:"candidate below 0.05 rad", 3:"already terminated under hindsight goal"},
            step="update + 1000; one record for every minibatch row; NaN candidate means no HER attempt"),
        notes="Same 30-seed-study settings except candidate probability; fixed seeds chosen without outcome selection. Logging makes no RNG draws. Fresh 0.8 controls receive identical logging. Asynchronous scheduling need not reproduce historical trajectories.")
    (root / "manifest.json").write_text(json.dumps(protocol, indent=2))
    write_status(root, phase="ready", completed=0, planned_runs=len(specs), started_epoch=time.time())


def audit(path):
    summary = json.loads((path / "summary.json").read_text())
    assert summary["steps"] == summary["reserved_interactions"] == 20000
    assert sum(summary["worker_interactions"]) == 20000
    assert summary["updates"] == 19000
    data = np.memmap(path / "sampled-goals.bin", dtype=HERReplayBuffer.goal_log_dtype, mode="r")
    assert len(data) == summary["her_sampled"] == 19000 * 128
    assert np.all(data["update"].reshape(-1, 128)[:, 0] == np.arange(1, 19001))
    assert np.all(data["update"].reshape(-1, 128) == data["update"].reshape(-1, 128)[:, :1])
    accepted = data["status"] == 1
    assert int(accepted.sum()) == summary["her_relabeled"]
    assert int(np.isin(data["status"], [2, 3]).sum()) == summary["her_rejected"]
    assert np.all(np.isfinite(data["used_angle"]))
    assert np.allclose(data["used_angle"][~accepted], np.pi / 4)
    return summary, data


def run(root):
    if not root.exists():
        prepare(root)
    specs = json.loads((root / "manifest.json").read_text())["runs"]
    completed = 0
    write_status(root, phase="training", error=None, finished_epoch=None, planned_runs=len(specs))
    try:
        for spec in specs:
            path = directory(root, spec)
            if (path / "summary.json").exists():
                audit(path)
            else:
                write_status(root, active=spec, completed=completed, latest=None)
                def progress(history, agent):
                    write_status(root, latest=history[-1])
                    print(json.dumps(dict(workers=spec["workers"], seed=spec["seed"], probability=spec["her_probability"], **history[-1])), flush=True)
                train_parallel(HERExperiment(**spec), path, progress)
                audit(path)
            completed += 1
            write_status(root, completed=completed)
        write_status(root, phase="generating_report", active=None)
        report(root)
        write_status(root, phase="completed", finished_epoch=time.time(), active=None)
    except BaseException:
        write_status(root, phase="failed", error=traceback.format_exc(), finished_epoch=time.time())
        raise


def queue_extension(root, additional_seeds=5):
    """Plan additional seeds without mutating a running runner's manifest."""
    path = root / "extension-status.json"
    if path.exists():
        raise FileExistsError("An extension is already queued; inspect extension-status.json")
    manifest = json.loads((root / "manifest.json").read_text())
    original = sorted({s["seed"] for s in manifest["runs"]})
    seeds = list(range(max(original) + 1, max(original) + 1 + additional_seeds))
    if additional_seeds < 1:
        raise ValueError("additional_seeds must be positive")
    extension = dict(phase="waiting_for_current_batch", seeds=seeds, all_seeds=original+seeds,
        original_runs=len(manifest["runs"]), planned_runs=len(manifest["runs"])+len(seeds)*6,
        queued_epoch=time.time())
    path.write_text(json.dumps(extension, indent=2))
    write_status(root, planned_runs=extension["planned_runs"])
    return extension


def extend(root):
    """Wait for the original process to finish, then append and execute new seeds."""
    path = root / "extension-status.json"
    extension = json.loads(path.read_text()) if path.exists() else queue_extension(root)
    if extension["phase"] == "completed":
        return
    try:
        while extension["phase"] == "waiting_for_current_batch":
            state = json.loads((root / "job-status.json").read_text())
            if state["phase"] == "failed":
                raise RuntimeError("Original batch failed; extension retained for review")
            if state["phase"] == "completed":
                break
            time.sleep(5)
        manifest_path = root / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        existing = {(s["seed"], s["workers"], s["her_probability"]) for s in manifest["runs"]}
        template = manifest["runs"][0]
        for seed in extension["seeds"]:
            workers = [1, 2, 4]
            workers = workers[seed % 3:] + workers[:seed % 3]
            for w in workers:
                for probability in ((.8, .4) if seed % 2 == 0 else (.4, .8)):
                    if (seed, w, probability) not in existing:
                        manifest["runs"].append(dict(template, seed=seed, workers=w, her_probability=probability))
        manifest["seeds"] = extension["all_seeds"]
        manifest["extension"] = extension
        # Verify the learning implementation is unchanged before adding runs.
        for name in ("agent.py", "tasks.py", "parallel.py", "her.py", "experiment.py"):
            assert hashlib.sha256((WORKSPACE / "ddpg" / name).read_bytes()).hexdigest() == manifest["source_sha256"][name], name
        temporary = manifest_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(manifest, indent=2))
        temporary.replace(manifest_path)
        (root / "extension-runner-snapshot.py").write_bytes(Path(__file__).read_bytes())
        extension["phase"] = "training"
        path.write_text(json.dumps(extension, indent=2))
        run(root)
        extension.update(phase="completed", finished_epoch=time.time())
        path.write_text(json.dumps(extension, indent=2))
    except BaseException:
        extension.update(phase="failed", error=traceback.format_exc())
        path.write_text(json.dumps(extension, indent=2))
        raise


def paired_interval(values):
    values = np.asarray(values)
    bootstrap = np.random.default_rng(20261203).choice(values, (10000, len(values))).mean(axis=1)
    low, high = np.quantile(bootstrap, [.025, .975])
    return f"{values.mean():+.2f} [{low:+.2f}, {high:+.2f}]"


def add_fraction(root, probability=.2):
    """Add a fraction after completed runs, retaining the same seeds/settings."""
    state = json.loads((root / "job-status.json").read_text())
    if state["phase"] != "completed":
        raise RuntimeError("Finish the current batch before adding a fraction")
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if any(s["her_probability"] == probability for s in manifest["runs"]):
        raise ValueError("This fraction is already in the manifest")
    for name in ("agent.py", "tasks.py", "parallel.py", "her.py", "experiment.py"):
        assert hashlib.sha256((WORKSPACE / "ddpg" / name).read_bytes()).hexdigest() == manifest["source_sha256"][name], name
    seeds = sorted({s["seed"] for s in manifest["runs"]})
    workers = sorted({s["workers"] for s in manifest["runs"]})
    template = manifest["runs"][0]
    HERExperiment(**dict(template, her_probability=probability)).validate()
    # Preserve the completed comparison before any new results are appended.
    archive = root / f"comparison-before-p{probability:.1f}"
    archive.mkdir()
    for name in ("manifest.json", "run-results.csv", "goal-angle-summary.csv", "learning-curves-step.png",
                 "learning-curves-wall_seconds.png", "goal-angles.png", "job-status.json"):
        source = root / name
        if source.exists():
            (archive / name).write_bytes(source.read_bytes())
    if REPORT.exists():
        (archive / REPORT.name).write_bytes(REPORT.read_bytes())
    original_runs = len(manifest["runs"])
    for seed in seeds:
        order = workers[seed % len(workers):] + workers[:seed % len(workers)]
        for w in order:
            manifest["runs"].append(dict(template, seed=seed, workers=w, her_probability=probability))
    manifest["fractions"] = sorted({s["her_probability"] for s in manifest["runs"]}, reverse=True)
    manifest.setdefault("fraction_additions", []).append(dict(probability=probability, seeds=seeds,
        added_runs=len(manifest["runs"])-original_runs, requested_epoch=time.time(),
        analysis="Additional fraction requested after the original 60-run comparison completed; comparisons involving it are follow-up analyses."))
    temporary = manifest_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2))
    temporary.replace(manifest_path)
    (root / f"p{probability:.1f}-runner-snapshot.py").write_bytes(Path(__file__).read_bytes())
    write_status(root, phase="ready", planned_runs=len(manifest["runs"]), finished_epoch=None,
                 active=None, latest=None, error=None)


def report(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    specs = json.loads((root / "manifest.json").read_text())["runs"]
    seeds = sorted({s["seed"] for s in specs})
    seed_count = len(seeds)
    probabilities = sorted({s["her_probability"] for s in specs}, reverse=True)
    comparisons = [(low, high) for i, high in enumerate(probabilities) for low in probabilities[i+1:]]
    colors = {.8: "tab:orange", .4: "tab:blue", .2: "tab:green"}
    assert len(specs) == seed_count * 3 * len(probabilities), "Incomplete comparison design"
    runs, angle_rows, result_rows = {}, [], []
    for spec in specs:
        path = directory(root, spec)
        summary, data = audit(path)
        config = json.loads((path / "config.json").read_text())
        assert config["experiment"] == spec
        assert config["agent"] == json.loads((root / "manifest.json").read_text())["agent"]
        with (path / "evaluation.csv").open() as file:
            evaluations = [{k: float(v) if v not in ("", "None") else np.nan for k, v in row.items()} for row in csv.DictReader(file)]
        assert [r["step"] for r in evaluations] == list(range(0, 20001, 2000))
        key = spec["workers"], spec["her_probability"], spec["seed"]
        runs[key] = evaluations
        accepted = data["status"] == 1
        angles = data["used_angle"][accepted]
        result_rows.append(dict(workers=key[0], probability=key[1], seed=key[2],
            reward_change_6k_8k=evaluations[4]["mean_return"]-evaluations[3]["mean_return"],
            reward_auc_4k_12k=np.trapezoid([e["mean_return"] for e in evaluations[2:7]], dx=2000)/8000,
            held_out_success=summary["held_out_success_rate"], held_out_reward=summary["held_out_mean_return"],
            actual_her_fraction=accepted.mean(), accepted_below_45=float(np.mean(angles < np.pi/4)),
            training_seconds=summary["training_wall_seconds"]))
        for upper in range(2000, 20001, 2000):
            mask = (data["update"] + 1000 > upper-2000) & (data["update"] + 1000 <= upper)
            part = data[mask]
            chosen = part["used_angle"][part["status"] == 1]
            candidates = part["candidate_angle"][np.isfinite(part["candidate_angle"])]
            angle_rows.append(dict(workers=key[0], probability=key[1], seed=key[2], step=upper,
                sampled=len(part), attempted=len(candidates), accepted=len(chosen),
                actual_her_fraction=float(np.mean(part["status"] == 1)),
                accepted_mean_degrees=float(np.degrees(chosen).mean()) if len(chosen) else np.nan,
                accepted_below_45=float(np.mean(chosen < np.pi/4)) if len(chosen) else np.nan,
                accepted_below_15=float(np.mean(chosen < np.pi/12)) if len(chosen) else np.nan))
        del data
    for name, rows in (("run-results.csv", result_rows), ("goal-angle-summary.csv", angle_rows)):
        with (root / name).open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    for axis in ("step", "wall_seconds"):
        fig, axes = plt.subplots(3, 3, figsize=(14, 10), layout="constrained")
        for column, w in enumerate((1, 2, 4)):
            for probability in probabilities:
                color = colors.get(probability)
                for row, metric in enumerate(("mean_return", "success_rate", "mean_critic_loss")):
                    group = [runs[w, probability, seed] for seed in seeds]
                    if axis == "step":
                        x = np.array([e[axis] for e in group[0]])
                    else:
                        x = np.linspace(max(g[1][axis] for g in group), min(g[-1][axis] for g in group), 100)
                    values = np.array([np.interp(x, [e[axis] for e in g], [e[metric] for e in g]) for g in group])
                    valid = np.isfinite(values).all(axis=0)
                    values, plot_x = values[:, valid], x[valid]
                    mean, sd = values.mean(axis=0), values.std(axis=0, ddof=1)
                    ax = axes[row, column]
                    ax.plot(plot_x, mean, color=color, label=f"HER candidate p={probability}")
                    ax.fill_between(plot_x, mean-sd, mean+sd, alpha=.15, color=color)
                    ax.set(title=f"{w} workers" if row == 0 else "", ylabel=metric,
                        xlabel="Real interactions" if axis == "step" else "Training seconds")
                    ax.grid(alpha=.2)
                    if row == 1:
                        ax.set_ylim(-.03, 1.03)
                    if row == 2:
                        ax.set_yscale("log")
            axes[0, column].legend(fontsize=8)
        fig.suptitle(f"Door pushing: {seed_count} seeds per worker count; mean +/- seed SD")
        fig.savefig(root / f"learning-curves-{axis}.png", dpi=160)
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for ax, w in zip(axes, (1, 2, 4)):
        for p in probabilities:
            group = [r for r in angle_rows if r["workers"] == w and r["probability"] == p]
            means = [np.nanmean([r["accepted_mean_degrees"] for r in group if r["step"] == step]) for step in range(2000,20001,2000)]
            ax.plot(range(2000,20001,2000), means, label=f"p={p}")
        ax.axhline(45, color="black", linestyle=":", label="Evaluation goal")
        ax.set(title=f"{w} workers", xlabel="Real interactions", ylabel="Accepted hindsight angle (degrees)")
        ax.legend()
    fig.savefig(root / "goal-angles.png", dpi=160)
    plt.close(fig)
    relative = f"../results/{root.name}"
    lines = [f"# Door pushing: {seed_count}-seed HER goal-angle ablation", "",
        f"Completed {len(specs)} fresh runs: seeds {seeds[0]}-{seeds[-1]}, 1/2/4 workers, HER candidate probabilities {', '.join(map(str, probabilities))}. "
        "Each run uses 20,000 real interactions, 1,000 warmup interactions and 19,000 updates. "
        "All other settings match the prior goal-conditioned door study: two 128-unit ReLU hidden layers, "
        "Adam actor/critic rates 0.001, gamma 0.98, tau 0.005, capacity 100,000, batch 128, "
        "progress_v2 reward, 16 inputs, the same exploration schedule, collector synchronization and evaluation seeds. "
        "Evaluation requires opening to 45 degrees for five consecutive steps. All runs passed budget and angle-log audits.", "",
        "## Paired results", "", "Each difference is the lower HER fraction minus the higher fraction listed in the comparison column. "
        f"Intervals are 95% percentile seed-bootstrap intervals (10,000 resamples); {seed_count} seeds provide limited precision. "
        "For the original 0.4-versus-0.8 comparison, the primary endpoint was specified before training: change in evaluation reward from 6k to 8k interactions. "
        "The 0.2 fraction was requested after the 60 initial runs finished; its contrasts are follow-up analyses. "
        "Intervals are pointwise, without correction for multiple comparisons. "
        "A positive difference means the lower fraction improved that change, which can include recovery or less decline. "
        "AUC is divided by its 8,000-interaction window to retain reward units.", "",
        "| Workers | Comparison | Reward-change difference, 6k-8k [CI] | Mean reward difference, 4k-12k [CI] | Fresh success difference, pp [CI] |",
        "|---:|---|---:|---:|---:|"]
    for w in (1, 2, 4):
        for low, high in comparisons:
            pairs = [(next(r for r in result_rows if r["workers"] == w and r["probability"] == low and r["seed"] == s),
                      next(r for r in result_rows if r["workers"] == w and r["probability"] == high and r["seed"] == s)) for s in seeds]
            stats = [paired_interval([scale*(a[k]-b[k]) for a,b in pairs]) for k,scale in
                (("reward_change_6k_8k",1), ("reward_auc_4k_12k",1), ("held_out_success",100))]
            lines.append(f"| {w} | {low} minus {high} | " + " | ".join(stats) + " |")
    lines += ["", "## Goal sampling", "", "| Workers | Candidate probability | Realized HER fraction | Accepted angles below 45 degrees | Fresh success |",
        "|---:|---:|---:|---:|---:|"]
    for w in (1,2,4):
        for p in probabilities:
            group = [r for r in result_rows if r["workers"] == w and r["probability"] == p]
            means = [np.mean([r[k] for r in group])*100 for k in ("actual_her_fraction", "accepted_below_45", "held_out_success")]
            lines.append(f"| {w} | {p} | {means[0]:.1f}% | {means[1]:.1f}% | {means[2]:.1f}% |")
    lines += ["", "## Interpretation limits", "",
        "This intervention tests sensitivity to the hindsight mixture; it cannot alone establish that critic error "
        "or goal interference caused a policy collapse. Lower HER also changes goal diversity and reward/terminal "
        "distributions. A small critic TD loss is not a direct measurement of Q-value accuracy. Asynchronous scheduling "
        "and logging overhead can affect policy staleness even with fixed settings. A benefit confined to some worker "
        "counts or wide intervals should be treated as mixed or inconclusive evidence, rather than confirmation. "
        "Hyperparameters remained fixed when five additional seeds were requested during the initial batch. "
        "Historical uniform runs were not rerun for this ablation.", "",
        "## Learning curves", "", f"![Reward, success and critic loss versus interactions]({relative}/learning-curves-step.png)", "",
        f"![Reward, success and critic loss versus time]({relative}/learning-curves-wall_seconds.png)", "",
        "Shading is +/- one seed standard deviation, not a confidence interval. Time curves use the common observed time range.", "",
        f"![Accepted goal angles]({relative}/goal-angles.png)", "",
        "## Reproducibility and exact logs", "",
        f"[Run metrics]({relative}/run-results.csv), [angle summaries by 2k interactions]({relative}/goal-angle-summary.csv), "
        f"[manifest and binary schema]({relative}/manifest.json). Each run also contains evaluation.csv, episodes.csv, "
        "updates.csv, transitions.csv, config.json, test_episodes.json and checkpoints. sampled-goals.bin contains "
        "one little-endian structured record per sampled minibatch row: update u4, candidate_angle f4, used_angle f4, "
        "status u1. Angles are radians. Status 0=not attempted, 1=accepted, 2=too small, 3=earlier virtual terminal; "
        "NaN candidate means not attempted. Read with numpy.fromfile(path, dtype=HERReplayBuffer.goal_log_dtype). "
        "The real learner interaction count is update+1000. Read-only memory mapping avoids loading complete logs. "
        "Logging uses no random draws, and fresh 0.8 controls receive identical instrumentation."]
    conclusions = []
    for w in (1, 2, 4):
        for low, high in comparisons:
            def differences(metric):
                return np.array([next(r[metric] for r in result_rows if r["workers"] == w and r["probability"] == low and r["seed"] == seed)
                    - next(r[metric] for r in result_rows if r["workers"] == w and r["probability"] == high and r["seed"] == seed) for seed in seeds])
            primary = differences("reward_change_6k_8k")
            auc = differences("reward_auc_4k_12k")
            bounds = np.quantile(np.random.default_rng(20261203).choice(primary, (10000, seed_count)).mean(axis=1), [.025, .975])
            if bounds[0] > 0 and auc.mean() > 0:
                interpretation = "supports a benefit from lower HER around the decline and over the wider window, consistent with mixture interference"
            elif bounds[1] < 0:
                interpretation = "does not support the proposed lower-HER benefit on this endpoint"
            else:
                interpretation = "is inconclusive on this endpoint because its paired interval includes zero"
            conclusions.append(f"- {w} workers, {low} minus {high}: lower HER improved the 6k-8k reward change in {int((primary > 0).sum())}/{seed_count} seeds; "
                f"the average change difference was {primary.mean():+.2f}, and the wider-window reward difference was {auc.mean():+.2f}. This {interpretation}.")
    lines += ["", "## Evidence from this rerun", ""] + conclusions
    lines += ["", "Even a positive mixture result would support sensitivity to hindsight-goal training, rather than uniquely proving critic instability. "
        "Compare per-seed outcomes and angle distributions alongside aggregate curves; individual failures can move the mean substantially."]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "report", "queue-extension", "extend", "add-fraction"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--probability", type=float, default=.2)
    args = parser.parse_args()
    if args.command == "add-fraction":
        add_fraction(args.root.resolve(), args.probability)
    else:
        {"prepare": prepare, "run": run, "report": report, "queue-extension": queue_extension,
         "extend": extend}[args.command](args.root.resolve())


if __name__ == "__main__":
    main()
