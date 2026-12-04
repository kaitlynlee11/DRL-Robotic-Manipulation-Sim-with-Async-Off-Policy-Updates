"""Thirty-seed door HER p=0.2 versus existing matched-input uniform replay."""
import argparse
import csv
import hashlib
import json
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .her import HERExperiment
from .her_angle_study import audit as audit_angles, write_status
from .parallel import train_parallel

WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = WORKSPACE / "results/door-her-p02-vs-uniform-30-seeds"
HER_SOURCE = WORKSPACE / "results/door-her-angle-ablation-5-seeds"
UNIFORM_SOURCE = WORKSPACE / "results/goal-conditioned-uniform-controls-30-seeds/door-uniform"
REPORT = WORKSPACE / "docs/door-her-p02-vs-uniform-30-seed-comparison.md"


def read_json(path):
    return json.loads(path.read_text())


def run_key(spec):
    return f"p0.2/w{spec['workers']}-seed{spec['seed']}"


def run_path(root, manifest, spec):
    key = run_key(spec)
    return (root / manifest["run_paths"].get(key, key)).resolve()


def check_matched_configs(her, uniform):
    assert her["agent"] == uniform["agent"]
    ignored = {"replay_strategy", "her_probability", "log_sampled_goals"}
    assert {k:v for k,v in her["experiment"].items() if k not in ignored} == {
        k:v for k,v in uniform["experiment"].items() if k not in ignored}
    for key in ("observation_dim", "door_reward_version", "monitoring_seed_start", "test_seed_start", "transition_queue_chunks"):
        assert her[key] == uniform[key], key
    assert her["experiment"]["her_probability"] == .2
    assert her["experiment"]["replay_strategy"] == "her"
    assert uniform["experiment"]["replay_strategy"] == "uniform"
    assert her["observation_dim"] == 16 and her["door_reward_version"] == "progress_v2"


def prepare(root):
    # Audit provenance before creating a new manifest or training any run.
    original = read_json(HER_SOURCE / "manifest.json")
    for name in ("agent.py", "tasks.py", "parallel.py", "her.py", "experiment.py"):
        assert hashlib.sha256((WORKSPACE / "ddpg" / name).read_bytes()).hexdigest() == original["source_sha256"][name], name
    specs, paths = [], {}
    agent = None
    for seed in range(30):
        order = [1,2,4]
        order = order[seed%3:] + order[:seed%3]
        for w in order:
            spec = asdict(HERExperiment(task="door", workers=w, seed=seed, her_probability=.2, log_sampled_goals=True))
            baseline = read_json(UNIFORM_SOURCE / f"w{w}-seed{seed}/config.json")
            check_matched_configs(dict(baseline, experiment=spec), baseline)
            agent = baseline["agent"] if agent is None else agent
            assert baseline["agent"] == agent
            specs.append(spec)
            if seed < 10:
                source = HER_SOURCE / run_key(spec)
                source_config = read_json(source / "config.json")
                assert source_config["experiment"] == spec
                check_matched_configs(source_config, baseline)
                audit_angles(source)
                paths[run_key(spec)] = str(source)
    root.mkdir(parents=True, exist_ok=False)
    snapshot = root / "source-snapshot"
    snapshot.mkdir()
    for name in ("agent", "tasks", "parallel", "her", "experiment", "her_p02_uniform_study", "her_angle_study"):
        source = WORKSPACE / "ddpg" / f"{name}.py"
        (snapshot / source.name).write_bytes(source.read_bytes())
    manifest = dict(runs=specs, run_paths=paths, seeds=list(range(30)), fractions=[.2], worker_counts=[1,2,4],
        agent=agent, uniform_root=str(UNIFORM_SOURCE), report=str(REPORT.relative_to(WORKSPACE)),
        source_sha256=original["source_sha256"], reused_runs=30, new_runs=60,
        comparison="HER 0.2 versus pre-existing goal-conditioned uniform replay; 30 paired seeds per worker count",
        selection_note="Candidate fraction selected after the ten-seed ablation; aggregate reuses those ten seeds. Report seeds 10-29 separately as a follow-up subset.")
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    write_status(root, phase="ready", completed=30, planned_runs=90, started_epoch=time.time(), error=None)


def load_run(path, her=False):
    summary = read_json(path / "summary.json")
    config = read_json(path / "config.json")
    assert summary["status"] == "completed"
    assert summary["steps"] == summary["reserved_interactions"] == 20000
    assert sum(summary["worker_interactions"]) == 20000 and all(summary["worker_interactions"])
    assert summary["updates"] == 19000
    with (path / "transitions.csv").open() as file:
        transitions = list(csv.DictReader(file))
    assert sorted(int(t["ticket"]) for t in transitions) == list(range(20000))
    assert [sum(int(t["worker"]) == w for t in transitions) for w in range(summary["workers"])] == summary["worker_interactions"]
    with (path / "updates.csv").open() as file:
        updates = list(csv.DictReader(file))
    assert len(updates) == 19000
    assert [int(r["update"]) for r in updates] == list(range(1,19001))
    losses = np.array([float(r["critic_loss"]) for r in updates])
    assert np.isfinite(losses).all()
    np.testing.assert_allclose(losses[-2000:].mean(), summary["last_2000_mean_critic_loss"])
    with (path / "evaluation.csv").open() as file:
        history = [{k:float(v) if v not in ("", "None") else np.nan for k,v in row.items()} for row in csv.DictReader(file)]
    assert [r["step"] for r in history] == list(range(0,20001,2000))
    streak, threshold = 0, None
    for row in history:
        streak = streak+1 if row["success_rate"] >= .9 else 0
        if threshold is None and streak >= 2:
            threshold = int(row["step"])
    assert threshold == (summary["threshold"]["step"] if summary["threshold"] else None)
    tests = read_json(path / "test_episodes.json")
    assert len(tests) == 100
    np.testing.assert_allclose(np.mean([r["success"] for r in tests]), summary["held_out_success_rate"])
    np.testing.assert_allclose(np.mean([r["return_"] for r in tests]), summary["held_out_mean_return"])
    if her:
        audit_angles(path)
    return dict(summary=summary, config=config, history=history, tests=tests, path=str(path))


def run(root):
    if not root.exists():
        prepare(root)
    manifest = read_json(root / "manifest.json")
    completed = 0
    write_status(root, phase="training", error=None, finished_epoch=None)
    try:
        for spec in manifest["runs"]:
            path = run_path(root, manifest, spec)
            if (path / "summary.json").exists():
                audit_angles(path)
            else:
                write_status(root, active=spec, completed=completed, latest=None)
                def progress(history, agent):
                    write_status(root, latest=history[-1])
                    print(json.dumps(dict(workers=spec["workers"], seed=spec["seed"], probability=.2, **history[-1])), flush=True)
                train_parallel(HERExperiment(**spec), path, progress)
                audit_angles(path)
            completed += 1
            write_status(root, completed=completed)
        write_status(root, phase="auditing_and_reporting", active=None)
        report(root)
        write_status(root, phase="completed", finished_epoch=time.time())
    except BaseException:
        write_status(root, phase="failed", error=traceback.format_exc(), finished_epoch=time.time())
        raise


def interval(values):
    values = np.asarray(values)
    samples = np.random.default_rng(20261203).choice(values, (10000,len(values))).mean(axis=1)
    low,high = np.quantile(samples,[.025,.975])
    return dict(mean=float(values.mean()), low=float(low), high=float(high))


def report(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    manifest = read_json(root / "manifest.json")
    runs, rows = {}, []
    for spec in manifest["runs"]:
        w,seed = spec["workers"],spec["seed"]
        her = load_run(run_path(root,manifest,spec), her=True)
        uniform = load_run(Path(manifest["uniform_root"]) / f"w{w}-seed{seed}")
        check_matched_configs(her["config"],uniform["config"])
        assert [t["target"] for t in her["tests"]] == [t["target"] for t in uniform["tests"]]
        for strategy,run_data in (("HER 0.2",her),("uniform",uniform)):
            runs[strategy,w,seed] = run_data
            summary = run_data["summary"]
            history = run_data["history"]
            rows.append(dict(strategy=strategy,workers=w,seed=seed,source=run_data["path"],
                reward=summary["held_out_mean_return"], success=summary["held_out_success_rate"]*100,
                training_seconds=summary["training_wall_seconds"],
                interactions_to_criterion=summary["threshold"]["step"] if summary["threshold"] else None,
                critic_loss=summary["last_2000_mean_critic_loss"],
                reward_6k_8k_change=history[4]["mean_return"]-history[3]["mean_return"],
                reward_4k_12k_auc=np.trapezoid([r["mean_return"] for r in history[2:7]],dx=2000)/8000,
                actual_her_fraction=summary.get("her_relabeled",0)/max(1,summary.get("her_sampled",0))))
    with (root / "run-results.csv").open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    relative=f"../results/{root.name}"
    lines=["# Door pushing: HER candidate fraction 0.2 versus uniform replay", "",
        "Completed 30 training seeds (0-29) for each of 1, 2 and 4 asynchronous workers and both replay strategies: "
        "90 HER policies and 90 existing uniform policies. HER seeds 0-9 reuse the completed angle ablation; "
        "only HER seeds 10-29 were newly trained. Uniform controls are the pre-existing identical-input reruns, "
        "not the older 14-input baseline. All runs passed configuration, raw interaction/update, held-out test "
        "and (for HER) exact goal-angle log audits.", "",
        "Both arms use 16 goal-conditioned inputs, progress_v2 rewards, a 45-degree/five-step success rule, "
        "two 128-unit ReLU hidden layers, Adam actor/critic rates 0.001, gamma 0.98, tau 0.005, "
        "100,000-transition capacity, batch 128, identical noise and synchronization settings, "
        "20,000 aggregate real interactions, 1,000 warmup steps and 19,000 learner updates. "
        "HER attempts relabeling for 20% of minibatch rows; rejected candidates retain their original goals. "
        "No synthetic samples add interactions or updates.", "",
        "The 0.2 fraction was selected after examining the ten-seed fraction study. This is a follow-up comparison; "
        "the full 30-seed aggregate is not an independent confirmation. Seeds 10-29 are also reported separately. "
        "Training batches ran at different times; HER includes angle-log overhead. Wall-clock differences therefore "
        "include implementation overhead and possible machine-load effects.", "",
        "## Final fresh-test results", "", "Mean +/- sample SD across training seeds; success and its SD are percentage points. "
        "Each final policy has 100 noise-free test episodes. Criterion means >=90% monitoring success at two consecutive checkpoints.", "",
        "| Workers | Replay | Reward | Success (%) | Training seconds | Criterion reached | Criterion interactions, reached only | Actual HER fraction |",
        "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for w in (1,2,4):
        for strategy in ("HER 0.2","uniform"):
            group=[r for r in rows if r["workers"]==w and r["strategy"]==strategy]
            def fmt(key):
                a=np.array([r[key] for r in group]); return f"{a.mean():.2f} +/- {a.std(ddof=1):.2f}"
            reached=[r["interactions_to_criterion"] for r in group if r["interactions_to_criterion"] is not None]
            crossing=f"{np.mean(reached):.0f}" if reached else "not reached"
            lines.append(f"| {w} | {strategy} | {fmt('reward')} | {fmt('success')} | {fmt('training_seconds')} | "
                f"{len(reached)}/30 | {crossing} | {np.mean([r['actual_her_fraction'] for r in group]):.1%} |")
    lines += ["", "Unreached criteria are censored at 20,000 interactions; reached-only means exclude those runs and are not unbiased sample-efficiency comparisons."]
    statistics=[]
    for label,seeds in (("All seeds 0-29",range(30)),("Follow-up seeds 10-29",range(10,30))):
        lines += ["",f"## Paired differences: {label}","", "HER minus uniform, with 95% percentile seed-bootstrap intervals (10,000 resamples). "
            "Intervals are pointwise and unadjusted for multiple comparisons. Positive reward/success favors HER; positive time means slower HER. "
            "Intervals containing zero do not establish equivalence.","",
            "| Workers | Reward difference [CI] | Success difference, pp [CI] | Time difference, seconds [CI] | 6k-8k reward-change difference [CI] |",
            "|---:|---:|---:|---:|---:|"]
        for w in (1,2,4):
            stats=[]
            for metric in ("reward","success","training_seconds","reward_6k_8k_change","reward_4k_12k_auc"):
                differences=[next(r[metric] for r in rows if r["workers"]==w and r["seed"]==s and r["strategy"]=="HER 0.2")
                    -next(r[metric] for r in rows if r["workers"]==w and r["seed"]==s and r["strategy"]=="uniform") for s in seeds]
                stat=interval(differences); statistics.append(dict(subset=label,workers=w,metric=metric,**stat))
                stats.append(f"{stat['mean']:+.2f} [{stat['low']:+.2f}, {stat['high']:+.2f}]")
            lines.append(f"| {w} | " + " | ".join(stats[:4]) + " |")
    (root / "paired-statistics.json").write_text(json.dumps(statistics,indent=2))
    for axis in ("step","wall_seconds"):
        fig,axes=plt.subplots(3,3,figsize=(14,10),layout="constrained")
        for col,w in enumerate((1,2,4)):
            for strategy,color in (("HER 0.2","tab:blue"),("uniform","tab:orange")):
                group=[runs[strategy,w,s]["history"] for s in range(30)]
                for row,metric in enumerate(("mean_return","success_rate","mean_critic_loss")):
                    x=np.array([r[axis] for r in group[0]]) if axis=="step" else np.linspace(max(g[1][axis] for g in group),min(g[-1][axis] for g in group),100)
                    values=np.array([np.interp(x,[r[axis] for r in g],[r[metric] for r in g]) for g in group])
                    valid=np.isfinite(values).all(axis=0); values=values[:,valid]; xx=x[valid]
                    mean,sd=values.mean(axis=0),values.std(axis=0,ddof=1)
                    ax=axes[row,col]; ax.plot(xx,mean,label=strategy,color=color)
                    ax.fill_between(xx,mean-sd,mean+sd,color=color,alpha=.15)
                    ax.set(title=f"{w} workers" if row==0 else "",ylabel=metric,xlabel="Real interactions" if axis=="step" else "Training seconds")
                    ax.grid(alpha=.2)
                    if row==1: ax.set_ylim(-.03,1.03)
                    if row==2: ax.set_yscale("log")
            axes[0,col].legend()
        fig.suptitle("Door pushing: HER 0.2 versus matched uniform replay; 30 seeds; mean +/- SD")
        fig.savefig(root/f"learning-curves-{axis}.png",dpi=160); plt.close(fig)
    lines += ["","## Learning curves","",f"![Reward, success and critic loss versus interactions]({relative}/learning-curves-step.png)","",
        f"![Reward, success and critic loss versus wall time]({relative}/learning-curves-wall_seconds.png)","",
        "Shading is +/- one standard deviation across 30 seeds, not a confidence interval, and can extend outside the 0-100% success range. "
        "Each time curve uses its group's common observed time interval; comparisons do not extrapolate.","",
        f"[Per-run metrics and source paths]({relative}/run-results.csv) · [Paired statistics]({relative}/paired-statistics.json) · [Manifest]({relative}/manifest.json)"]
    REPORT.write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("prepare","run","report"))
    parser.add_argument("--root",type=Path,default=DEFAULT_ROOT)
    args=parser.parse_args()
    {"prepare":prepare,"run":run,"report":report}[args.command](args.root.resolve())


if __name__ == "__main__":
    main()
