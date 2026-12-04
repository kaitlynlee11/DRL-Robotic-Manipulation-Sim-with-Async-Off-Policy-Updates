"""Run 180 fresh uniform controls only after the HER-only job completes."""
import argparse
import hashlib
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

from .her import HERExperiment
from .her_study import WORKSPACE, generate_reports, state
from .parallel import train_parallel


def verify_sources(protocol):
    for name, digest in protocol["source_sha256"].items():
        if hashlib.sha256((WORKSPACE / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Training source differs from HER: {name}")


def prepare(root, her_root):
    originals = json.loads((her_root / "manifest.json").read_text())["runs"]
    if len(originals) != 180 or any(s["replay_strategy"] != "her" for s in originals):
        raise ValueError("Expected the 180-run HER-only manifest")
    protocol = json.loads((her_root / "reach3d-her/protocol.json").read_text())
    verify_sources(protocol)
    root.mkdir(parents=True, exist_ok=False)
    specs = [{**s, "replay_strategy":"uniform"} for s in originals]
    (root / "manifest.json").write_text(json.dumps(dict(runs=specs), indent=2))
    for task in ("reach3d", "door"):
        directory = root / f"{task}-uniform"
        directory.mkdir()
        selected = [s for s in specs if s["task"] == task]
        source = json.loads((her_root / f"{task}-her/protocol.json").read_text())
        source["replay_strategy"] = "uniform"
        source["experiment_except_workers_seed"]["replay_strategy"] = "uniform"
        source["notes"] = "Fresh goal-conditioned uniform controls queued after all HER runs; no setup trials reused"
        source["future_strategy"] = "Not applicable: uniform replay never relabels goals"
        source["paired_her_source"] = str(her_root)
        (directory / "protocol.json").write_text(json.dumps(source, indent=2))
        (directory / "manifest.json").write_text(json.dumps(dict(runs=selected), indent=2))
    state(root, phase="waiting_for_her", planned_runs=180, comparison_mode="uniform_controls",
          started_epoch=time.time(), prerequisite_root=str(her_root),
          report="docs/her-vs-uniform-matched-inputs-30-seed-comparison.md")


def her_ready(her_root):
    status = json.loads((her_root / "job-status.json").read_text())
    if status["phase"] != "completed":
        return False
    for task in ("reach3d", "door"):
        summaries = list((her_root / f"{task}-her").glob("w*-seed*/summary.json"))
        if len(summaries) != 90:
            raise ValueError("HER job marked complete without all 180 runs")
        verify_sources(json.loads((her_root / f"{task}-her/protocol.json").read_text()))
    return True


def comparison_report(root, her_root):
    from .seed_study import estimate
    import numpy as np
    lines = ["# HER versus uniform replay: identical-input reruns", "",
        "This comparison uses the 180 HER-only runs followed by **180 fresh uniform controls**. "
        "Uniform training began only after the HER-only batch, its raw-log audits and historical-baseline "
        "reports completed. Earlier setup uniform runs and the original 14-input uniform baselines are excluded.", "",
        "Both arms use identical goal-conditioned inputs: 15 for reaching, 16 for corrected-reward door pushing. "
        "The hidden networks (two 128-unit ReLU layers), learning rates (0.001/0.001), gamma (0.98), tau "
        "(0.005), batch size (128), 100,000-real-transition replay capacity, seeds 0-29, action noise, "
        "1,000-step warmup, 20,000 aggregate interactions and 19,000 updates per run match. "
        "The physical tasks, original goals, success rules and rewards are unchanged. "
        "HER attempts future-goal relabeling for 80% of samples; uniform never relabels. "
        "Evaluation uses the same original-goal monitoring and fresh-test seeds.", "",
        "## Final performance and learning speed", "",
        "Values are mean +/- sample SD across 30 training seeds. Success SD is in percentage points. "
        "Episode lengths below describe noise-free fresh tests; shorter is not necessarily better when failures "
        "are mixed in, so read lengths with success. Raw reward comparisons are valid within each task "
        "because the goal-conditioned arms use the same reward.", "",
        "| Task | Workers | Replay | Fresh reward | Fresh success (%) | Training seconds | Fresh episode length | Criterion reached |",
        "|---|---:|---|---:|---:|---:|---:|---:|"]
    paired = {}
    for task in ("reach3d", "door"):
        paired[task] = {}
        for w in (1, 2, 4):
            arms = {}
            for strategy, directory in (("her", her_root / f"{task}-her"), ("uniform", root / f"{task}-uniform")):
                rows, lengths = [], []
                for seed in range(30):
                    path = directory / f"w{w}-seed{seed}"
                    rows.append(json.loads((path / "summary.json").read_text()))
                    trials = json.loads((path / "test_episodes.json").read_text())
                    lengths.append(float(np.mean([t["length"] for t in trials])))
                arms[strategy] = rows
                def fmt(values, scale=1):
                    values = np.asarray(values)*scale
                    return f"{values.mean():.2f} +/- {values.std(ddof=1):.2f}"
                lines.append(f"| {task} | {w} | {strategy.upper()} | "
                    f"{fmt([r['held_out_mean_return'] for r in rows])} | "
                    f"{fmt([r['held_out_success_rate'] for r in rows],100)} | "
                    f"{fmt([r['training_wall_seconds'] for r in rows])} | {fmt(lengths)} | "
                    f"{sum(r['threshold'] is not None for r in rows)}/30 |")
            paired[task][w] = {metric:estimate([h[metric]-u[metric] for h,u in zip(arms['her'],arms['uniform'])])
                for metric in ("held_out_mean_return","held_out_success_rate","training_wall_seconds")}
    lines += ["", "## Seed-paired HER minus uniform differences", "",
        "95% percentile-bootstrap intervals use 10,000 resamples of training-seed pairs. "
        "Positive success/reward differences favor HER; positive time differences mean HER is slower. "
        "Intervals containing zero do not clearly distinguish a mean difference and do not prove equivalence.", "",
        "| Task | Workers | Success difference (pp), 95% CI | Reward difference, 95% CI | Time difference (s), 95% CI |",
        "|---|---:|---:|---:|---:|"]
    for task, groups in paired.items():
        for w, metrics in groups.items():
            def diff(key, scale=1):
                v = metrics[key]
                return f"{v['mean']*scale:+.2f} [{v['ci95_low']*scale:+.2f}, {v['ci95_high']*scale:+.2f}]"
            lines.append(f"| {task} | {w} | {diff('held_out_success_rate',100)} | "
                         f"{diff('held_out_mean_return')} | {diff('training_wall_seconds')} |")
    lines += ["", "## Learning curves and detailed task reports", ""]
    for task in ("reach3d", "door"):
        rel = "../results/" + her_root.name
        lines += [f"### {task}", "",
            f"![Reward and success against real interactions]({rel}/{task}-her-vs-uniform-matched-inputs-step.png)", "",
            f"![Reward and success against wall time]({rel}/{task}-her-vs-uniform-matched-inputs-wall_seconds.png)", "",
            f"[Detailed {task} matched-input report](her-{task}-matched-inputs-30-seed-results.md).", ""]
    lines += ["## Interpretation and limitations", "",
        "Compare return/success versus real interactions for sample efficiency and versus measured wall time "
        "for computational efficiency. The dense rewards and high final success can limit observable HER gains. "
        "HER computation is included in its timing. A 90% success criterion requires two consecutive monitoring "
        "checks; missing crossings remain censored at 20,000 interactions. Critic loss is recorded per update "
        "in the raw logs and does not directly measure task performance.", "",
        "The input representations are now matched, unlike the separate historical comparison. However, "
        "all uniform controls were intentionally run AFTER HER, so machine load and temporal/batch effects "
        "remain timing confounders. Asynchronous schedules are nondeterministic. This one-machine, "
        "fixed-budget comparison does not establish a universal ranking or scaling to physical robots.", "",
        f"HER raw data: `results/{her_root.name}`. Uniform raw data: `results/{root.name}`. "
        "Each task/replay group retains manifests, configuration/source hashes, episode and transition logs, "
        "per-update critic/actor losses, evaluations, fresh tests and checkpoints. All four 90-run groups "
        "passed the raw-log audit. The original reports and historical-baseline comparisons are preserved.", ""]
    (root / "paired-matched-input-statistics.json").write_text(json.dumps(paired,indent=2))
    (WORKSPACE / "docs/her-vs-uniform-matched-inputs-30-seed-comparison.md").write_text("\n".join(lines),encoding="utf-8")


def run(root, her_root):
    try:
        while not her_ready(her_root):
            prerequisite = json.loads((her_root / "job-status.json").read_text())
            state(root,phase="waiting_for_her" if prerequisite["phase"] != "failed" else "waiting_her_failed",
                  error=prerequisite.get("error"), prerequisite_completed=sum(1 for _ in her_root.glob("*-her/w*-seed*/summary.json")))
            time.sleep(15)
        state(root,phase="training",error=None,controls_started_epoch=time.time(),her_completed_before_controls=True)
        specs = json.loads((root / "manifest.json").read_text())["runs"]
        for spec in specs:
            settings = HERExperiment(**spec)
            directory = root / f"{settings.task}-uniform" / f"w{settings.workers}-seed{settings.seed}"
            if (directory / "summary.json").exists():
                continue
            state(root,active=spec,latest=None)
            def progress(history,agent):
                state(root,latest=history[-1])
                print(json.dumps(dict(task=settings.task,workers=settings.workers,seed=settings.seed,**history[-1])),flush=True)
            train_parallel(settings,directory,progress)
        state(root,phase="auditing",active=None)
        for task in ("reach3d","door"):
            subprocess.run([sys.executable,"tools/verify_worker_results.py",str(root / f"{task}-uniform")],cwd=WORKSPACE,check=True)
        state(root,phase="generating_reports")
        generate_reports(her_root,uniform_root=root,report_tag="matched-inputs")
        comparison_report(root,her_root)
        state(root,phase="completed",finished_epoch=time.time())
    except BaseException:
        state(root,phase="failed",error=traceback.format_exc(),finished_epoch=time.time())
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","run"))
    parser.add_argument("--root",default="results/goal-conditioned-uniform-controls-30-seeds")
    parser.add_argument("--her-root",default="results/her-vs-uniform-30-seeds")
    args = parser.parse_args()
    {"prepare":prepare,"run":run}[args.action](Path(args.root).resolve(),Path(args.her_root).resolve())
