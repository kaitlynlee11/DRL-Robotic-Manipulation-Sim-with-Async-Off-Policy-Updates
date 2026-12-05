"""Queued reach-only NAF learning-rate sweep after the current study completes."""
import argparse
import csv
import hashlib
import importlib
import json
import time
import traceback
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from . import parallel
from .her_angle_study import write_status
from .her_p02_uniform_study import load_run
from .naf import NAFConfig, NAFExperiment

WORKSPACE=Path(__file__).resolve().parents[1]
DEFAULT_ROOT=WORKSPACE/"results/naf-reach3d-learning-rates-10-seeds"
BASELINE=WORKSPACE/"results/naf-10-seeds"
REPORT=WORKSPACE/"docs/naf-reach3d-learning-rate-comparison.md"
ORIGINAL_FACTORY="        config = NAFConfig()"
RATE_FACTORY="        config = NAFConfig(learning_rate=getattr(s, \"learning_rate\", 0.001))"
RATES=(.01,.001,.0001)


@dataclass
class NAFRateExperiment(NAFExperiment):
    learning_rate: float = .001

    def validate(self):
        super().validate()
        if self.task!="reach3d" or not np.isfinite(self.learning_rate) or self.learning_rate<=0:
            raise ValueError("Learning-rate sweep requires reaching and a positive finite rate")


def read_json(path): return json.loads(path.read_text())


def directory(root,spec):
    return root/f"lr-{spec['learning_rate']:g}"/f"w{spec['workers']}-seed{spec['seed']}"


def prepare(root):
    original=read_json(BASELINE/"manifest.json")
    source=WORKSPACE/"ddpg/parallel.py"
    text=source.read_text(encoding="utf-8")
    if text.count(ORIGINAL_FACTORY)!=1:
        raise RuntimeError("Expected one NAF factory; review current implementation before queuing")
    for name,digest in original["source_sha256"].items():
        if name!="naf_study.py":
            assert hashlib.sha256((WORKSPACE/"ddpg"/name).read_bytes()).hexdigest()==digest,name
    root.mkdir(parents=True,exist_ok=False)
    # Do not edit training source while the original process/collectors are running.
    (root/"queued-parallel.py").write_text(text.replace(ORIGINAL_FACTORY,RATE_FACTORY),encoding="utf-8")
    specs=[]
    for seed in range(10):
        workers=[1,2,4];workers=workers[seed%3:]+workers[:seed%3]
        rates=(.01,.0001) if seed%2==0 else (.0001,.01)
        for w in workers:
            for rate in rates:
                specs.append(asdict(NAFRateExperiment(task="reach3d",seed=seed,workers=w,learning_rate=rate)))
    manifest=dict(runs=specs,seeds=list(range(10)),new_learning_rates=[.01,.0001],baseline_learning_rate=.001,
        worker_counts=[1,2,4],baseline_root=str(BASELINE),baseline_source_sha256=original["source_sha256"],
        original_parallel_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        queued_parallel_sha256=hashlib.sha256((root/"queued-parallel.py").read_bytes()).hexdigest(),
        agent_except_learning_rate={k:v for k,v in asdict(NAFConfig()).items() if k!="learning_rate"},
        report=str(REPORT.relative_to(WORKSPACE)),
        protocol="Wait for baseline phase completed (all 60 runs, audits and reports). Then install the reviewed one-line NAF learning-rate factory hook. Train only reach3d, seeds 0-9, 1/2/4 workers, 20000 aggregate interactions and 19000 updates per run. All other settings match. Reuse the 30 reaching policies at lr=0.001.",
        numerical_failures="Record nonfinite numerical failures and continue other runs; never report a partial run as a completed 20000-interaction result or impute its success as zero.")
    (root/"manifest.json").write_text(json.dumps(manifest,indent=2))
    (root/"queued-runner.py").write_bytes(Path(__file__).read_bytes())
    write_status(root,phase="waiting_for_baseline",completed=0,failed=0,planned_runs=60,
                 started_epoch=time.time(),error=None,active=None,latest=None)


def activate_rate_hook(root):
    """Apply only after the original study has completed, with hash protection."""
    manifest=read_json(root/"manifest.json")
    if read_json(Path(manifest["baseline_root"])/"job-status.json")["phase"]!="completed":
        raise RuntimeError("Baseline is not complete; refusing to change its training source")
    source=WORKSPACE/"ddpg/parallel.py"
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    for name,expected in manifest["baseline_source_sha256"].items():
        if name not in ("naf_study.py","parallel.py"):
            assert hashlib.sha256((WORKSPACE/"ddpg"/name).read_bytes()).hexdigest()==expected,name
    if digest==manifest["queued_parallel_sha256"]:
        return
    if digest!=manifest["original_parallel_sha256"]:
        raise RuntimeError("parallel.py changed after queuing; refusing to overwrite other edits")
    candidate=root/"queued-parallel.py"
    assert hashlib.sha256(candidate.read_bytes()).hexdigest()==manifest["queued_parallel_sha256"]
    source.write_bytes(candidate.read_bytes())


def audit(path,rate,spec=None):
    run=load_run(path)
    config=run["config"]
    assert config["agent"]==asdict(NAFConfig(learning_rate=rate))
    assert config["observation_dim"]==15 and config["experiment"]["task"]=="reach3d"
    assert run["summary"]["algorithm"]=="naf" and run["summary"]["her_sampled"]==0
    if spec is not None: assert config["experiment"]==spec
    return run


def run(root):
    if not root.exists(): prepare(root)
    manifest=read_json(root/"manifest.json")
    baseline=Path(manifest["baseline_root"])
    try:
        while True:
            status=read_json(baseline/"job-status.json")
            if status["phase"]=="completed": break
            if status["phase"]=="failed":
                raise RuntimeError("Baseline failed; queued sweep requires a completed baseline")
            write_status(root,phase="waiting_for_baseline",baseline_completed=status["completed"],baseline_planned=status["planned_runs"])
            time.sleep(5)
        # Validate all baseline reaching results before training new configurations.
        for seed in range(10):
            for w in (1,2,4): audit(baseline/"reach3d"/f"w{w}-seed{seed}",.001)
        activate_rate_hook(root)
        importlib.reload(parallel)
        snapshot=root/"source-snapshot";snapshot.mkdir(exist_ok=True)
        for name in ("naf.py","parallel.py","agent.py","tasks.py","her.py","experiment.py","naf_lr_study.py"):
            (snapshot/name).write_bytes((WORKSPACE/"ddpg"/name).read_bytes())
        write_status(root,phase="training",training_started_epoch=time.time(),finished_epoch=None,error=None)
        failures_path=root/"numerical-failures.json"
        failures=read_json(failures_path) if failures_path.exists() else {}
        completed=0
        for spec in manifest["runs"]:
            path=directory(root,spec);key=str(path.relative_to(root))
            if (path/"summary.json").exists():
                audit(path,spec["learning_rate"],spec);completed+=1
            elif key not in failures:
                write_status(root,active=spec,completed=completed,failed=len(failures),latest=None)
                def progress(history,agent):
                    write_status(root,latest=history[-1])
                    print(json.dumps(dict(learning_rate=spec["learning_rate"],workers=spec["workers"],seed=spec["seed"],**history[-1])),flush=True)
                try:
                    parallel.train_parallel(NAFRateExperiment(**spec),path,progress)
                    audit(path,spec["learning_rate"],spec);completed+=1
                except Exception as exception:
                    numerical=isinstance(exception,FloatingPointError) or (isinstance(exception,RuntimeError) and any(k in str(exception).lower() for k in ("non-finite","nonfinite")))
                    if not numerical: raise
                    failures[key]=dict(spec=spec,error=traceback.format_exc())
                    failures_path.write_text(json.dumps(failures,indent=2))
            write_status(root,completed=completed,failed=len(failures))
        write_status(root,phase="generating_report",active=None)
        report(root)
        write_status(root,phase="completed" if not failures else "completed_with_numerical_failures",finished_epoch=time.time())
    except BaseException:
        write_status(root,phase="failed",error=traceback.format_exc(),finished_epoch=time.time())
        raise


def interval(values):
    a=np.asarray(values)
    samples=np.random.default_rng(20261204).choice(a,(10000,len(a))).mean(axis=1)
    low,high=np.quantile(samples,[.025,.975])
    return dict(mean=float(a.mean()),low=float(low),high=float(high))


def report(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    manifest=read_json(root/"manifest.json");baseline=Path(manifest["baseline_root"])
    failures_path=root/"numerical-failures.json";failures=read_json(failures_path) if failures_path.exists() else {}
    rows=[];runs={};stats=[]
    template=manifest["runs"][0]
    for rate in RATES:
        for w in (1,2,4):
            for seed in range(10):
                spec=dict(template,learning_rate=rate,workers=w,seed=seed)
                path=baseline/"reach3d"/f"w{w}-seed{seed}" if rate==.001 else directory(root,spec)
                if not (path/"summary.json").exists():
                    assert str(path.relative_to(root)) in failures,"Missing run without recorded numerical failure"
                    rows.append(dict(learning_rate=rate,workers=w,seed=seed,status="numerical_failure",fresh_success=None,fresh_reward=None,training_seconds=None,source=str(path)))
                    continue
                run_data=audit(path,rate,None if rate==.001 else spec)
                reference=read_json(baseline/"reach3d"/f"w{w}-seed{seed}/config.json")
                assert {k:v for k,v in run_data["config"]["experiment"].items() if k!="learning_rate"}==reference["experiment"]
                s=run_data["summary"];runs[rate,w,seed]=run_data
                rows.append(dict(learning_rate=rate,workers=w,seed=seed,status="completed",fresh_success=s["held_out_success_rate"]*100,
                    fresh_reward=s["held_out_mean_return"],training_seconds=s["training_wall_seconds"],source=str(path)))
    with (root/"run-results.csv").open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    rel=f"../results/{root.name}"
    lines=["# Reaching: NAF learning-rate comparison","",
        "Ten seeds (0-9), each with 1, 2 and 4 asynchronous collectors, compare Adam learning rates 0.01, 0.001 and 0.0001. "
        "The 0.001 reaching policies are reused from the original NAF study. The 60 new reach-only runs started after all "
        "60 original reaching/door runs, audits and reports completed. No new door runs were trained.","",
        "Only learning rate changes. Each completed run retains 20,000 aggregate interactions, 1,000 warmup interactions, "
        "19,000 updates, one centralized learner, shared uniform replay, the same seed, 15 observation inputs, "
        "three two-128-ReLU branches, gamma 0.98, tau 0.005, batch 128, replay capacity 100,000, "
        "precision initialization/clipping, gradient norm limit 10, exploration schedule and collector synchronization. "
        "Fresh success is measured in 100 noise-free episodes per final policy. Training batches ran at different times; "
        "asynchronous scheduling is not deterministic.","",
        "## Mean fresh success","","Mean +/- sample SD across completed training seeds, in percent/percentage points. "
        "The completed count exposes numerical failures; reached-only averages do not include them and are not an "
        "unconditional algorithm comparison.","",
        "| Workers | Adam learning rate | Completed / planned | Mean fresh success (%) +/- SD | Fresh reward +/- SD |",
        "|---:|---:|---:|---:|---:|"]
    for w in (1,2,4):
        for rate in RATES:
            group=[r for r in rows if r["workers"]==w and r["learning_rate"]==rate and r["status"]=="completed"]
            def fmt(key):
                a=np.array([r[key] for r in group]);return f"{a.mean():.2f} +/- {a.std(ddof=1):.2f}" if len(a)>1 else (f"{a[0]:.2f} (one seed)" if len(a) else "unavailable")
            lines.append(f"| {w} | {rate:g} | {len(group)}/10 | {fmt('fresh_success')} | {fmt('fresh_reward')} |")
    lines += ["","## Paired success differences versus 0.001","",
        "Differences are new learning rate minus baseline, in percentage points. Intervals are 95% percentile "
        "bootstrap intervals over seed pairs (10,000 resamples), without multiplicity correction. "
        "Only pairs with complete results are included; intervals containing zero do not establish equivalence.","",
        "| Workers | New rate | Complete seed pairs | Success difference, pp [95% CI] |","|---:|---:|---:|---:|"]
    for w in (1,2,4):
        for rate in (.01,.0001):
            seeds=[s for s in range(10) if (rate,w,s) in runs]
            if seeds:
                differences=[100*(runs[rate,w,s]["summary"]["held_out_success_rate"]-runs[.001,w,s]["summary"]["held_out_success_rate"]) for s in seeds]
                stat=interval(differences);stats.append(dict(workers=w,learning_rate=rate,pairs=len(seeds),**stat))
                value=f"{stat['mean']:+.2f} [{stat['low']:+.2f}, {stat['high']:+.2f}]"
            else:value="unavailable"
            lines.append(f"| {w} | {rate:g} | {len(seeds)} | {value} |")
    (root/"paired-statistics.json").write_text(json.dumps(stats,indent=2))
    colors={.01:"#d37a24",.001:"#247ba0",.0001:"#21885a"}
    fig,ax=plt.subplots(figsize=(10,5),layout="constrained")
    for i,rate in enumerate(RATES):
        means=[];sds=[]
        for w in (1,2,4):
            group=[r["fresh_success"] for r in rows if r["workers"]==w and r["learning_rate"]==rate and r["status"]=="completed"]
            means.append(np.mean(group) if group else np.nan);sds.append(np.std(group,ddof=1) if len(group)>1 else 0)
        ax.bar(np.arange(3)+(i-1)*.25,means,.25,yerr=sds,capsize=4,label=f"lr={rate:g}",color=colors[rate])
    ax.set(xticks=np.arange(3),xticklabels=["1 worker","2 workers","4 workers"],ylabel="Fresh success (%)",ylim=(0,135),title="Reaching: NAF learning rates; mean +/- one seed SD")
    ax.legend();ax.grid(axis="y",alpha=.2);fig.savefig(root/"fresh-success-by-learning-rate.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout="constrained")
    for ax,w in zip(axes,(1,2,4)):
        for rate in RATES:
            group=[r["history"] for (lr,workers,seed),r in runs.items() if lr==rate and workers==w]
            if not group:continue
            values=np.array([[h["success_rate"] for h in g] for g in group]);x=[h["step"] for h in group[0]]
            ax.plot(x,values.mean(axis=0),label=f"lr={rate:g}",color=colors[rate])
        ax.set(title=f"{w} workers",xlabel="Real interactions",ylabel="Monitoring success",ylim=(-.03,1.03));ax.legend();ax.grid(alpha=.2)
    fig.savefig(root/"success-learning-curves.png",dpi=160);plt.close(fig)
    lines += ["","## Figures","",f"![Mean fresh success by learning rate]({rel}/fresh-success-by-learning-rate.png)","",
        "Error bars are seed standard deviations, not confidence intervals, and may exceed the valid percentage range.","",
        f"![Monitoring success curves]({rel}/success-learning-curves.png)","",
        "Curves use completed runs only; their sample counts must be read alongside the completion table. "
        "Fresh-test performance is a separate measurement from monitoring success.","",
        "## Reproducibility","",f"[Protocol]({rel}/manifest.json) · [Per-seed results]({rel}/run-results.csv) · "
        f"[Paired statistics]({rel}/paired-statistics.json). Numerical failures, if any, are recorded in numerical-failures.json and per-run failure.json. "
        "Raw evaluation, episode, transition and Q-loss logs and checkpoints are retained. A more favorable setting in this "
        "limited sweep does not establish a globally optimal learning rate or prove a unique cause of NAF instability."]
    REPORT.write_text("\n".join(lines)+"\n",encoding="utf-8")


def snapshot(root):
    state=read_json(root/"job-status.json");manifest=read_json(root/"manifest.json");baseline=Path(manifest["baseline_root"])
    baseline_state=read_json(baseline/"job-status.json");groups=[]
    for rate in RATES:
        for w in (1,2,4):
            parent=baseline/"reach3d" if rate==.001 else root/f"lr-{rate:g}"
            summaries=[read_json(p) for p in parent.glob(f"w{w}-seed*/summary.json")]
            groups.append(dict(rate=rate,workers=w,completed=len(summaries),success=float(np.mean([s["held_out_success_rate"] for s in summaries])) if summaries else None))
    return dict(**state,baseline_progress=f"{baseline_state['completed']}/{baseline_state['planned_runs']} ({baseline_state['phase']})",groups=groups)


HTML='''<!doctype html><html lang="en"><meta charset="utf-8"><title>NAF reaching learning rates</title><style>body{font:17px system-ui;max-width:1000px;margin:40px auto;padding:20px;background:#101825;color:#e7edf6}p{line-height:1.6}a{color:#6cddc0}td,th{padding:12px;text-align:left;border-bottom:1px solid #344258}table{width:100%;border-collapse:collapse}progress{width:100%;height:26px}pre{white-space:pre-wrap;color:#ffb6a8}</style>
<h1>Reaching: NAF learning-rate sweep</h1><p>10 seeds · 1, 2 and 4 workers · new rates 0.01 / 0.0001 · reused baseline 0.001</p><h2 id="status">Connecting</h2><progress id="bar" max="60" value="0"></progress><p id="baseline"></p><p id="active"></p><p id="latest"></p>
<table><thead><tr><th>Learning rate</th><th>Workers</th><th>Finished seeds</th><th>Mean fresh success</th></tr></thead><tbody id="groups"></tbody></table><p>Auto-refresh every 5 seconds. New training waits for the entire baseline study and its reports. <a href="/api/status">Raw status</a></p><pre id="error"></pre>
<script>async function refresh(){try{let d=await(await fetch('/api/status',{cache:'no-store'})).json();document.getElementById('status').textContent=d.phase.replaceAll('_',' ')+' · '+d.completed+' completed, '+d.failed+' numerical failures / 60 new runs';document.getElementById('bar').value=d.completed+d.failed;document.getElementById('baseline').textContent='Original study: '+d.baseline_progress;let a=d.active,p=d.latest;document.getElementById('active').textContent=a?`Active: lr=${a.learning_rate} · ${a.workers} workers · seed ${a.seed}`:'';document.getElementById('latest').textContent=p?`${p.step} interactions · ${(100*p.success_rate).toFixed(1)}% monitoring success`:'';document.getElementById('groups').innerHTML=d.groups.map(g=>`<tr><td>${g.rate}</td><td>${g.workers}</td><td>${g.completed}/10</td><td>${g.success==null?'—':(100*g.success).toFixed(1)+'%'}</td></tr>`).join('');document.getElementById('error').textContent=d.error||'';}catch(e){document.getElementById('error').textContent=e.message;}}refresh();setInterval(refresh,5000);</script></html>'''


def serve(root,port=0):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            try:
                if self.path=="/":body,mime=HTML.encode(),"text/html; charset=utf-8"
                elif self.path=="/api/status":body,mime=json.dumps(snapshot(root)).encode(),"application/json"
                else:self.send_error(404);return
                self.send_response(200);self.send_header("Content-Type",mime);self.send_header("Content-Length",str(len(body)));self.send_header("Cache-Control","no-store");self.end_headers();self.wfile.write(body)
            except Exception:self.send_error(503)
        def log_message(self,*args):pass
    server=ThreadingHTTPServer(("127.0.0.1",port),Handler)
    (root/"dashboard-address.json").write_text(json.dumps(dict(url=f"http://127.0.0.1:{server.server_address[1]}")))
    server.serve_forever()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("command",choices=("prepare","run","report","serve"));parser.add_argument("--root",type=Path,default=DEFAULT_ROOT);parser.add_argument("--port",type=int,default=0);args=parser.parse_args()
    if args.command=="serve":serve(args.root.resolve(),args.port)
    else:{"prepare":prepare,"run":run,"report":report}[args.command](args.root.resolve())


if __name__=="__main__":main()
