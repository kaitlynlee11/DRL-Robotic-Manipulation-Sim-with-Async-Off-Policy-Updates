"""Durable matched HER/uniform study for both tasks, with live progress."""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
import traceback
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .agent import Config
from .her import HERExperiment
from .parallel import train_parallel

WORKSPACE = Path(__file__).resolve().parents[1]
ROOT_DEFAULT = "results/her-vs-uniform-30-seeds"
HISTORICAL_BASELINES = {"reach3d": "results/worker-comparison-30-seeds",
                        "door": "results/door-pushing-progress-v2-30-seeds"}


def historical_mode(root):
    path = root / "job-status.json"
    return path.exists() and json.loads(path.read_text()).get("comparison_mode") == "historical_uniform"


def state(root, **fields):
    path = root / "job-status.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    temporary = root / "job-status.tmp"
    temporary.write_text(json.dumps(dict(data, **fields), indent=2))
    temporary.replace(path)


def prepare(root):
    root.mkdir(parents=True, exist_ok=False)
    source_files = ["ddpg/agent.py", "ddpg/tasks.py", "ddpg/parallel.py", "ddpg/her.py", "ddpg/experiment.py"]
    hashes = {f:hashlib.sha256((WORKSPACE / f).read_bytes()).hexdigest() for f in source_files}
    snapshot = root / "source-snapshot"
    snapshot.mkdir()
    for f in source_files:
        (snapshot / Path(f).name).write_bytes((WORKSPACE / f).read_bytes())
    manifest = []
    for seed in range(30):
        tasks = ["reach3d", "door"] if seed % 2 == 0 else ["door", "reach3d"]
        workers = [1, 2, 4][seed % 3:] + [1, 2, 4][:seed % 3]
        strategies = ["her"]
        for task in tasks:
            for w in workers:
                for strategy in strategies:
                    manifest.append(asdict(HERExperiment(task=task, workers=w, seed=seed, replay_strategy=strategy)))
    (root / "manifest.json").write_text(json.dumps(dict(runs=manifest), indent=2))
    for task in ("reach3d", "door"):
        for strategy in ("her",):
            directory = root / f"{task}-{strategy}"
            directory.mkdir()
            specs = [s for s in manifest if s["task"] == task and s["replay_strategy"] == strategy]
            (directory / "manifest.json").write_text(json.dumps(dict(runs=specs), indent=2))
            protocol = dict(seeds=list(range(30)), worker_counts=[1, 2, 4],
                agent=asdict(Config(hidden=128, actor_lr=1e-3, gamma=0.98)),
                experiment_except_workers_seed={k:v for k,v in specs[0].items() if k not in ("workers", "seed")},
                source_sha256=hashes, goal_conditioned=True, replay_strategy=strategy,
                goal_observation="reach: original14 + dwell; door: original14 + desired opening angle + dwell",
                future_strategy="received future achieved goal in same worker episode; 80% candidate fraction",
                notes="100000 REAL transition capacity; no synthetic interaction or extra update budget; invalid post-goal-terminal relabels rejected")
            (directory / "protocol.json").write_text(json.dumps(protocol, indent=2))
    state(root, phase="ready", started_epoch=time.time(), planned_runs=180, comparison_mode="historical_uniform")


def run(root):
    specs = json.loads((root / "manifest.json").read_text())["runs"]
    if historical_mode(root):
        specs = [s for s in specs if s["replay_strategy"] == "her"]
    state(root, phase="training", error=None)
    try:
        for spec in specs:
            settings = HERExperiment(**spec)
            directory = root / f"{settings.task}-{settings.replay_strategy}" / f"w{settings.workers}-seed{settings.seed}"
            if (directory / "summary.json").exists():
                continue
            state(root, active=spec, latest=None)
            def progress(history, agent):
                state(root, latest=history[-1])
                print(json.dumps(dict(task=settings.task, replay=settings.replay_strategy,
                                     workers=settings.workers, seed=settings.seed, **history[-1])), flush=True)
            train_parallel(settings, directory, progress)
        state(root, phase="auditing", active=None)
        for task in ("reach3d", "door"):
            for strategy in (("her",) if historical_mode(root) else ("uniform", "her")):
                subprocess.run([sys.executable, "tools/verify_worker_results.py", str(root / f"{task}-{strategy}")],
                               cwd=WORKSPACE, check=True)
        state(root, phase="generating_reports")
        subprocess.run([sys.executable, "-m", "ddpg.her_study", "report", "--root", str(root)],
                       cwd=WORKSPACE, check=True)
        state(root, phase="completed", finished_epoch=time.time())
    except BaseException:
        state(root, phase="failed", error=traceback.format_exc(), finished_epoch=time.time())
        raise


def generate_reports(root, uniform_root=None, report_tag=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from .seed_study import audited_runs, export_study, curve_data, COLORS, estimate
    from .comparison import load_runs
    historical = historical_mode(root) and uniform_root is None
    artifact_tag = f"-{report_tag}" if report_tag else ""
    for task in ("reach3d", "door"):
        summaries, runs = {}, {}
        for strategy in ("uniform", "her"):
            if strategy == "uniform" and historical:
                directory = WORKSPACE / HISTORICAL_BASELINES[task]
                summary = json.loads((directory / "study-summary.json").read_text())
                summary["groups"] = {int(w):g for w,g in summary["groups"].items()}
                summaries[strategy] = summary
                runs[strategy] = load_runs(directory)
                continue
            directory = (uniform_root if strategy == "uniform" and uniform_root is not None else root) / f"{task}-{strategy}"
            summaries[strategy] = export_study(directory)
            runs[strategy], _ = audited_runs(directory)
        for axis in ("step", "wall_seconds"):
            figure, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
            metrics = ["mean_return", "success_rate", "training_mean_return", "training_success_rate"]
            labels = ["Noise-free evaluation reward", "Noise-free evaluation success", "Training episode reward", "Training success"]
            for strategy in ("uniform", "her"):
                curves = curve_data(runs[strategy], axis)
                for ax, metric, label in zip(axes.flat, metrics, labels):
                    for w in (1, 2, 4):
                        row = curves[w][metric]
                        ax.plot(row["x"], row["mean"], color=COLORS[w],
                                linestyle="-" if strategy == "her" else "--", label=f"{strategy.upper()}, {w} workers")
                        ax.fill_between(row["x"], row["low"], row["high"], color=COLORS[w], alpha=0.08)
                    ax.set(ylabel=label, xlabel="Aggregate real interactions" if axis == "step" else "Training wall time (s)")
                    ax.grid(alpha=0.2)
                    if "success" in metric:
                        ax.set_ylim(-0.02, 1.02)
            axes[0, 0].legend(fontsize=8)
            design = "HER versus historical uniform" if historical else "matched goal-conditioned DDPG"
            figure.suptitle(f"{task}: {design}; 30 seeds; 95% pointwise seed-bootstrap CI")
            for ext in ("png", "svg"):
                figure.savefig(root / f"{task}-her-vs-uniform{artifact_tag}-{axis}.{ext}", dpi=160)
            plt.close(figure)
        rel = "../results/" + root.name
        lines = [f"# {task}: asynchronous DDPG with HER versus uniform replay", "",
            "This is a matched comparison with 30 seeds (0-29), each of 1, 2 and 4 collectors, and both replay strategies. "
            "Each run has 20,000 REAL interactions, 1,000 random warmup interactions and 19,000 optimizer updates. "
            "Synthetic goals do not increase either budget. All 180 runs for this task are included.", "",
            "## Representation and fairness", "",
            "Both new arms use the same goal-conditioned representation: reaching appends a five-step dwell "
            "counter (15 inputs total); door appends the desired angle and dwell counter (16 inputs). "
            "The hidden architecture remains two 128-unit ReLU layers; Adam rates are 0.001/0.001, gamma 0.98, "
            "tau 0.005, capacity 100,000 real transitions, batch size 128. Exploration, snapshot intervals, "
            "evaluation seeds and all physical task parameters match the reference protocols. "
            "The original reaching reward and corrected progress_v2 door reward are retained. "
            "The old 14-input studies are historical references, not the controls used for replay-effect inference.", "",
            "## HER semantics", "",
            "The future strategy draws achieved positions (reach) or achieved opening angles (door) from "
            "the same worker's same episode, using future states already received by the learner. "
            "At sampling time 80% of transitions are candidates for relabeling. Goal-dependent observations, "
            "both dwell-counter observations, rewards and true-terminal flags are recomputed. "
            "A relabel is rejected if its goal would already have terminated the episode before the sampled "
            "transition, or the door goal is below 0.05 rad. Rejections retain the original transition; "
            "the realized ratio is logged. Original-goal terminal flags are not copied to hindsight samples. "
            "Time-limit/collection cutoffs continue to bootstrap. Replay retains real transitions and episode "
            "context; hindsight is generated during minibatch sampling, without expanding the replay capacity.", "",
            "This adapts [Hindsight Experience Replay](https://arxiv.org/abs/1707.01495) to the existing dense "
            "rewards and five-step success rules. It is not a replication of the paper's sparse-reward benchmarks. "
            "Evaluation always uses original goals without relabeling or exploration.", "",
            "## Final results", "", "Values are mean +/- sample SD across 30 seeds. Success is fresh-test percent (SD in percentage points).", "",
            "| Workers | Replay | Evaluation reward | Fresh success | Training seconds | Criterion reached | Actual HER fraction |",
            "|---:|---|---:|---:|---:|---:|---:|"]
        table = []
        for w in (1, 2, 4):
            for strategy in ("uniform", "her"):
                group = summaries[strategy]["groups"][w]
                m = group["metrics"]
                raw = [r["summary"] for r in runs[strategy] if r["summary"]["workers"] == w]
                ratio = sum(r.get("her_relabeled",0) for r in raw) / max(1, sum(r.get("her_sampled",0) for r in raw))
                def fmt(key, scale=1):
                    return f"{scale*m[key]['mean']:.2f} +/- {scale*m[key]['std']:.2f}"
                lines.append(f"| {w} | {strategy} | {fmt('final_evaluation_return')} | {fmt('held_out_success_rate',100)} | "
                             f"{fmt('training_wall_seconds')} | {group['criterion_reached']}/30 | {ratio:.1%} |")
                table.extend({**r, "task":task, "replay":strategy} for r in raw)
        with (root / f"{task}{artifact_tag}-run-results.csv").open("w", newline="") as file:
            # Nested threshold/worker contributions retain their JSON representations in CSV.
            writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for row in table for k in row)))
            writer.writeheader()
            writer.writerows(table)
        lines += ["", "## Seed-paired HER minus uniform differences", "",
                  "Intervals are 95% percentile seed-bootstrap intervals (10,000 resamples). "
                  "An interval containing zero does not clearly distinguish a mean difference or prove equivalence.", ""]
        for w in (1, 2, 4):
            her = [r["summary"] for r in runs["her"] if r["summary"]["workers"] == w]
            uniform = [r["summary"] for r in runs["uniform"] if r["summary"]["workers"] == w]
            for metric, scale, unit in [("held_out_success_rate",100,"pp fresh success"), ("training_wall_seconds",1,"s training time")]:
                stat = estimate([scale*(h[metric]-u[metric]) for h,u in zip(her,uniform)])
                lines.append(f"- {w} workers, {unit}: {stat['mean']:+.2f}, 95% CI [{stat['ci95_low']:+.2f}, {stat['ci95_high']:+.2f}].")
        lines += ["", "## Learning curves", "",
            f"![HER versus uniform against real interactions]({rel}/{task}-her-vs-uniform{artifact_tag}-step.png)", "",
            f"![HER versus uniform against wall time]({rel}/{task}-her-vs-uniform{artifact_tag}-wall_seconds.png)", "",
            "Time curves use the common observed time range within each group; they do not extrapolate. "
            "Bands are pointwise confidence intervals, not individual-run spread or simultaneous bands. "
            "The 90% monitoring criterion requires two consecutive evaluations; missed crossings are censored "
            "at 20,000 interactions and reached-only means in the JSON must be interpreted with reached counts. "
            "Success near its ceiling, dense rewards, one machine and a fixed budget limit conclusions. "
            "HER reward/terminal computations add real runtime overhead; more replay computation is not free.", "",
            f"[Per-run data]({rel}/{task}{artifact_tag}-run-results.csv). Subdirectories `{task}-uniform` and `{task}-her` "
            "contain all original episode/transition/update logs, monitoring curves, test outcomes, "
            "protocols, source hashes, summaries and checkpoints. All four task/replay substudies passed "
            "the exact-real-budget raw-log audit before this report was generated.", ""]
        text = "\n".join(lines)
        if historical:
            text = text.replace("This is a matched comparison", "This is a historical-baseline comparison")
            text = text.replace("All 180 runs for this task are included.",
                "There are 90 new HER runs and 90 pre-existing uniform runs for this task; no fresh uniform controls were trained for the final comparison.")
            start = text.index("Both new arms use the same goal-conditioned representation:")
            end = text.index("## HER semantics", start)
            text = text[:start] + (
                "HER uses goal-conditioned observations: 15 inputs for reaching (including dwell), and 16 for door pushing "
                "(including desired angle and dwell). The pre-existing uniform policies used 14 inputs. Hidden layers, "
                "learning hyperparameters, task rewards, evaluation seeds and real-interaction/update budgets match the "
                "reference protocols, but the input representations differ. This comparison therefore does not isolate "
                "the causal effect of replay alone. Timing is also from separate batches on the same machine. "
                "Fresh uniform trials collected before the user's plan change are excluded from analysis.\n\n"
                f"Historical uniform source: `{HISTORICAL_BASELINES[task]}`.\n\n") + text[end:]
            text = text.replace("matched goal-conditioned DDPG", "HER versus historical uniform")
            text = text.replace("All four task/replay substudies passed", "Both new HER task substudies passed")
            text = text.replace(f"Subdirectories `{task}-uniform` and `{task}-her`",
                f"The historical source above and new subdirectory `{task}-her`")
        if uniform_root is not None:
            text = text.replace(f"Subdirectories `{task}-uniform` and `{task}-her`",
                f"Uniform source `{uniform_root.relative_to(WORKSPACE).as_posix()}/{task}-uniform` and HER source `{root.relative_to(WORKSPACE).as_posix()}/{task}-her`")
            text += "\nUniform controls were started only after all 180 HER runs, their audits and historical reports completed. Earlier setup uniform trials are excluded. Separate timing batches and machine load remain limitations.\n"
        (WORKSPACE / "docs" / f"her-{task}{artifact_tag}-30-seed-results.md").write_text(text, encoding="utf-8")


def status_snapshot(root):
    data = json.loads((root / "job-status.json").read_text())
    groups = []
    completed = 0
    for task in ("reach3d", "door"):
        strategies = ("her",) if historical_mode(root) else ("uniform",) if data.get("comparison_mode") == "uniform_controls" else ("uniform", "her")
        for replay in strategies:
            for w in (1, 2, 4):
                results = [json.loads(p.read_text()) for p in (root / f"{task}-{replay}").glob(f"w{w}-seed*/summary.json")]
                completed += len(results)
                groups.append(dict(task=task, replay=replay, workers=w, complete=len(results),
                    fresh_success=sum(r["held_out_success_rate"] for r in results)/len(results) if results else None,
                    mean_seconds=sum(r["training_wall_seconds"] for r in results)/len(results) if results else None))
    data.update(completed=completed, groups=groups, elapsed_seconds=(data.get("finished_epoch") or time.time())-data["started_epoch"])
    data["remaining_seconds"] = sum((30-g["complete"])*g["mean_seconds"] for g in groups) if all(g["mean_seconds"] is not None for g in groups) else None
    return data


HTML = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>HER versus uniform · live</title>
<style>body{font:16px system-ui;background:#111c2a;color:#e9f1fb;max-width:1050px;padding:30px;margin:auto}progress{width:100%;height:26px;accent-color:#58d4b2}td,th{text-align:left;padding:10px;border-bottom:1px solid #405066}table{width:100%}pre{white-space:pre-wrap;color:#ffc791}a{color:#75dcca}</style>
<h1>HER versus uniform replay</h1><p>30 seeds · reaching and corrected-reward door pushing · 1, 2 and 4 collectors</p>
<h2 id="status">Connecting…</h2><progress id="bar" max="360" value="0"></progress><p id="active" role="status" aria-live="polite"></p><p id="latest"></p>
<table><thead><tr><th>Task</th><th>Replay</th><th>Workers</th><th>Complete</th><th>Fresh success so far</th></tr></thead><tbody id="rows"></tbody></table><pre id="error"></pre><p id="reports">Reports are generated automatically after all training and audits finish.</p><p>Refreshes every 5 seconds. Training continues if this page closes. Keep the computer awake.</p>
<script>async function update(){try{let r=await fetch('/api/status',{cache:'no-store'});if(!r.ok)throw Error(r.status);let d=await r.json();document.getElementById('status').textContent=d.phase+' · '+d.completed+' / 360 runs · elapsed '+(d.elapsed_seconds/3600).toFixed(1)+' h';document.getElementById('bar').value=d.completed;let a=d.active;document.getElementById('active').textContent=a?`${a.task} · ${a.replay_strategy} · ${a.workers} workers · seed ${a.seed}`:'';let p=d.latest;document.getElementById('latest').textContent=p?`Latest checkpoint: ${p.step} interactions, ${p.updates} updates, ${(p.success_rate*100).toFixed(1)}% success, ${(p.her_fraction*100).toFixed(1)}% HER samples`:'';document.getElementById('rows').innerHTML=d.groups.map(g=>`<tr><td>${g.task}</td><td>${g.replay}</td><td>${g.workers}</td><td>${g.complete}/30</td><td>${g.fresh_success==null?'—':(g.fresh_success*100).toFixed(1)+'%'}</td></tr>`).join('');document.getElementById('error').textContent=d.error||'';if(d.phase==='completed')document.getElementById('reports').innerHTML='<a href="/report/reach3d">Reaching report</a> · <a href="/report/door">Door report</a>';}catch(e){document.getElementById('error').textContent='Dashboard unavailable: '+e.message;}}update();setInterval(update,5000);</script></html>'''


HTML = HTML.replace("</html>", '''<script>
const etaLine=document.createElement('p');document.getElementById('latest').after(etaLine);
async function etaRefresh(){try{let d=await(await fetch('/api/status',{cache:'no-store'})).json();etaLine.textContent=d.phase==='completed'?'Training and reports complete':d.remaining_seconds==null?'Training ETA: estimating after the first run in every task/replay/worker group':'Estimated remaining training: '+(d.remaining_seconds/3600).toFixed(1)+' hours';}catch(e){}}
etaRefresh();setInterval(etaRefresh,30000);
</script></html>''')


def serve(root, port=0):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            try:
                if self.path == "/":
                    page = HTML
                    if historical_mode(root):
                        page = page.replace('max="360"', 'max="180"').replace(' / 360 runs', ' / 180 runs')
                        page = page.replace('<h1>HER versus uniform replay</h1>', '<h1>HER versus historical uniform replay</h1><p>Training HER only. Uniform baselines reuse the pre-existing 30-seed studies.</p>')
                    elif json.loads((root / "job-status.json").read_text()).get("comparison_mode") == "uniform_controls":
                        page = page.replace('max="360"', 'max="180"').replace(' / 360 runs', ' / 180 runs')
                        page = page.replace('<h1>HER versus uniform replay</h1>', '<h1>Queued goal-conditioned uniform controls</h1><p>Waiting for all HER-only runs before starting fresh uniform training.</p>')
                    payload, mime = page.encode(), "text/html; charset=utf-8"
                elif self.path == "/api/status":
                    payload, mime = json.dumps(status_snapshot(root)).encode(), "application/json"
                elif self.path in ("/report/reach3d", "/report/door"):
                    task = self.path.rsplit("/",1)[-1]
                    payload, mime = (WORKSPACE / f"docs/her-{task}-30-seed-results.md").read_bytes(), "text/plain; charset=utf-8"
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type",mime)
                self.send_header("Cache-Control","no-store")
                self.send_header("Content-Length",str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            except Exception:
                self.send_error(503, "Progress temporarily unavailable")
        def log_message(self,*args):
            pass
    server = ThreadingHTTPServer(("127.0.0.1",port),Handler)
    (root / "dashboard-address.json").write_text(json.dumps(dict(url=f"http://127.0.0.1:{server.server_address[1]}")))
    server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare","run","serve","report"))
    parser.add_argument("--root",default=ROOT_DEFAULT)
    parser.add_argument("--port",type=int,default=0)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if args.action == "serve":
        serve(root,args.port)
    else:
        {"prepare":prepare,"run":run,"report":generate_reports}[args.action](root)
