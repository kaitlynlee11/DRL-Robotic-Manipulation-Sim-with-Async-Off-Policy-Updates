"""Durable 10-seed NAF study for reaching and corrected-reward door pushing."""
import argparse
import csv
import hashlib
import json
import time
import traceback
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from .her_angle_study import write_status
from .her_p02_uniform_study import load_run
from .naf import NAFConfig, NAFExperiment
from .parallel import train_parallel

WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = WORKSPACE / "results/naf-10-seeds"
COLORS = {1:"#247ba0",2:"#dd8127",4:"#21885a"}


def read_json(path):
    return json.loads(path.read_text())


def prepare(root):
    root.mkdir(parents=True,exist_ok=False)
    specs=[]
    for seed in range(10):
        tasks=("reach3d","door") if seed%2==0 else ("door","reach3d")
        order=[1,2,4]; order=order[seed%3:]+order[:seed%3]
        for task in tasks:
            for w in order:
                specs.append(asdict(NAFExperiment(seed=seed,task=task,workers=w)))
    snapshot=root/"source-snapshot"; snapshot.mkdir()
    hashes={}
    for name in ("agent","naf","parallel","tasks","her","experiment","naf_study"):
        source=WORKSPACE/"ddpg"/f"{name}.py"
        (snapshot/source.name).write_bytes(source.read_bytes())
        hashes[source.name]=hashlib.sha256(source.read_bytes()).hexdigest()
    manifest=dict(runs=specs,seeds=list(range(10)),tasks=["reach3d","door"],worker_counts=[1,2,4],
        agent=asdict(NAFConfig()),algorithm="NAF",replay="uniform",source_sha256=hashes,
        throughput_axis="At each checkpoint, 1000 * cumulative learner updates / elapsed training wall seconds; average per-seed ratios, not a ratio of group means",
        notes="One learner and one uniform replay per run. Independent collector processes; mu-only snapshots. Same aggregate budget as DDPG: 20000 real transitions and 19000 updates. No HER, model-based rollouts or demonstrations.",
        architecture="Separate two-128-ReLU branches for mu, V and packed lower-triangular L; mu reuses bounded Actor module for collector compatibility. One Adam optimizer jointly trains all branches by Q regression; no actor optimizer.",
        observations="15 for reach: goal plus dwell; 16 for door: desired opening angle plus dwell. Matches goal-conditioned DDPG uniform controls.",
        reference="https://arxiv.org/abs/1603.00748; https://arxiv.org/abs/1610.00633",
        stabilization="L diagonals = exp(clamp(logdiag,-5,5)); L initialized to identity; global gradient norm clipped at 10. These are NAF implementation choices, not claims of exact paper reproduction.")
    (root/"manifest.json").write_text(json.dumps(manifest,indent=2))
    write_status(root,phase="ready",completed=0,planned_runs=60,started_epoch=time.time(),error=None)


def directory(root,spec):
    return root/spec["task"]/f"w{spec['workers']}-seed{spec['seed']}"


def audit(path,spec):
    run=load_run(path)
    assert run["config"]["experiment"]==spec
    assert run["config"]["agent"]==asdict(NAFConfig())
    assert run["summary"]["algorithm"]=="naf"
    assert run["summary"]["her_sampled"]==0
    assert run["config"]["observation_dim"]==(15 if spec["task"]=="reach3d" else 16)
    return run


def run(root):
    if not root.exists(): prepare(root)
    manifest=read_json(root/"manifest.json")
    for name,digest in manifest["source_sha256"].items():
        if name != "naf_study.py":
            assert hashlib.sha256((WORKSPACE/"ddpg"/name).read_bytes()).hexdigest()==digest, name
    write_status(root,phase="training",error=None,finished_epoch=None)
    completed=0
    try:
        for spec in manifest["runs"]:
            path=directory(root,spec)
            if (path/"summary.json").exists():
                audit(path,spec)
            else:
                write_status(root,active=spec,completed=completed,latest=None)
                def progress(history,agent):
                    write_status(root,latest=history[-1])
                    print(json.dumps(dict(algorithm="NAF",task=spec["task"],workers=spec["workers"],seed=spec["seed"],**history[-1])),flush=True)
                train_parallel(NAFExperiment(**spec),path,progress)
                audit(path,spec)
            completed+=1
            write_status(root,completed=completed)
        write_status(root,phase="generating_reports",active=None)
        report(root)
        write_status(root,phase="completed",finished_epoch=time.time())
    except BaseException:
        write_status(root,phase="failed",error=traceback.format_exc(),finished_epoch=time.time())
        raise


def throughput_points(runs):
    """Mean cumulative throughput and evaluation success at matched checkpoints."""
    points=[]
    for w in (1,2,4):
        group=[r for r in runs if r["summary"]["workers"]==w]
        if not group: continue
        common=set.intersection(*[{int(h["step"]) for h in r["history"]} for r in group])
        for step in sorted(common):
            rows=[next(h for h in r["history"] if int(h["step"])==step) for r in group]
            rates=[1000*h["updates"]/h["wall_seconds"] for h in rows]
            points.append(dict(workers=w,step=step,seeds=len(rows),updates=int(rows[0]["updates"]),
                mean_updates_per_1000_seconds=float(np.mean(rates)),
                mean_success_rate=float(np.mean([h["success_rate"] for h in rows])),
                sd_success_rate=float(np.std([h["success_rate"] for h in rows],ddof=1)) if len(rows)>1 else 0.))
    return points


def write_csv(path,rows):
    with path.open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def report(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    manifest=read_json(root/"manifest.json")
    all_rows=[]
    for task in ("reach3d","door"):
        runs=[audit(directory(root,s),s) for s in manifest["runs"] if s["task"]==task]
        assert len(runs)==30
        for r in runs:
            s=r["summary"]
            all_rows.append(dict(task=task,algorithm="NAF",training_type=s["training_type"],replay="uniform",
                workers=s["workers"],seed=s["seed"],interactions=s["steps"],updates=s["updates"],
                training_reward=s["average_training_episodic_reward"],training_success=s["training_success_rate"],
                monitoring_reward=s["final_evaluation_return"],monitoring_success=s["final_evaluation_success_rate"],
                fresh_reward=s["held_out_mean_return"],fresh_success=s["held_out_success_rate"],
                training_seconds=s["training_wall_seconds"],critic_loss=s["last_2000_mean_critic_loss"],
                interactions_to_criterion=s["threshold"]["step"] if s["threshold"] else None))
        for axis in ("step","wall_seconds"):
            fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
            for w in (1,2,4):
                group=[r["history"] for r in runs if r["summary"]["workers"]==w]
                x=np.array([h[axis] for h in group[0]]) if axis=="step" else np.linspace(max(g[0][axis] for g in group),min(g[-1][axis] for g in group),150)
                for ax,key,label in zip(axes.flat,("mean_return","success_rate","training_mean_return","training_success_rate"),
                    ("Noise-free evaluation reward","Noise-free success rate","Exploratory training episode reward","Exploratory training success rate")):
                    values=np.array([np.interp(x,[h[axis] for h in g],[h[key] for h in g]) for g in group])
                    valid=np.isfinite(values).all(axis=0); xx=x[valid]; values=values[:,valid]
                    mean,sd=values.mean(axis=0),values.std(axis=0,ddof=1)
                    ax.plot(xx,mean,label=f"{w} workers",color=COLORS[w])
                    ax.fill_between(xx,mean-sd,mean+sd,alpha=.13,color=COLORS[w])
                    ax.set(xlabel="Aggregate real interactions" if axis=="step" else "Training wall seconds",ylabel=label)
                    if "success" in key: ax.set_ylim(-.03,1.03)
                    ax.grid(alpha=.2)
            axes[0,0].legend();fig.suptitle(f"{task}: asynchronous NAF; 10 seeds per worker count; mean +/- SD")
            fig.savefig(root/f"{task}-learning-curves-{axis}.png",dpi=160);plt.close(fig)
        points=throughput_points(runs)
        write_csv(root/f"{task}-success-vs-updates-per-1000-seconds.csv",points)
        fig,ax=plt.subplots(figsize=(9,5),layout="constrained")
        for w in (1,2,4):
            group=[p for p in points if p["workers"]==w]
            ax.plot([p["mean_updates_per_1000_seconds"] for p in group],[p["mean_success_rate"] for p in group],
                "o-",label=f"{w} workers",color=COLORS[w])
            last=group[-1]; ax.annotate("20k",(last["mean_updates_per_1000_seconds"],last["mean_success_rate"]),xytext=(5,5),textcoords="offset points",fontsize=8)
        ax.set(xlabel="Cumulative learner throughput (updates per 1,000 wall seconds)",ylabel="Noise-free evaluation success rate",ylim=(-.03,1.05),title=f"{task}: asynchronous NAF; 10 seeds; chronological checkpoints")
        ax.legend();ax.grid(alpha=.2);fig.savefig(root/f"{task}-success-vs-updates-per-1000-seconds.png",dpi=160);plt.close(fig)
        fig,ax=plt.subplots(figsize=(9,4),layout="constrained")
        for w in (1,2,4):
            group=[r["history"] for r in runs if r["summary"]["workers"]==w]
            values=np.array([[h["mean_critic_loss"] for h in g][1:] for g in group])
            ax.plot([h["updates"] for h in group[0]][1:],values.mean(axis=0),label=f"{w} workers",color=COLORS[w])
        ax.set(xlabel="Learner updates",ylabel="Mean Q-regression MSE",yscale="log",title=f"{task}: NAF loss, averaged over evaluation intervals");ax.legend();ax.grid(alpha=.2)
        fig.savefig(root/f"{task}-critic-loss.png",dpi=160);plt.close(fig)
        rel=f"../results/{root.name}"
        lines=[f"# {task}: asynchronous NAF, 10 training seeds","",
            "Completed seeds 0-9 with 1, 2 and 4 independent environment collectors: 30 runs for this task. "
            "Each run has one centralized learner, one shared uniform replay buffer, 20,000 aggregate real interactions, "
            "1,000 random warmup interactions and 19,000 Q-regression updates. Collector inference never updates parameters. "
            "All runs passed raw transition, unique-ticket, per-worker contribution, update-count, loss, criterion and held-out-test audits.","",
            "## Algorithm and fixed protocol","",
            "NAF uses `Q(s,a) = V(s) - 0.5 * (a-mu(s))^T L(s)L(s)^T (a-mu(s))`, with analytic greedy action `mu(s)`. "
            "Three independent two-128-ReLU branches produce bounded mu, scalar V and packed lower-triangular L. "
            "One Adam optimizer (lr 0.001) jointly minimizes Bellman MSE; there is no actor-gradient objective. "
            "Targets use `r + 0.98 * (1-terminated) * V_target(next)`, and Polyak tau is 0.005. "
            "Replay capacity is 100,000 and batch size 128. The diagonal log entries are clipped to [-5,5] before exponentiation; "
            "L starts at identity and the global gradient norm is clipped at 10. These stabilization choices are declared before the study. "
            "This is model-free NAF, with no HER, demonstrations or imagination rollouts, not an exact replication of the paper.","",
            "Collectors receive locked greedy-mean snapshots every 64 learner updates and refresh at 16-transition boundaries. "
            "The queue capacity is eight chunks. Exploration matches DDPG's global schedule: Gaussian std max(0.05, 0.2*(1-step/20000)). "
            "Observations match the goal-conditioned uniform controls: 15 inputs for reaching and 16 for door, including dwell state. "
            "Reaching succeeds within 0.025 m for five steps; door uses corrected progress_v2 rewards and requires >=45 degrees for five steps. "
            "Each episode has a 100-step limit. Evaluation uses 20 fixed starts every 2,000 interactions and 100 fresh final starts. "
            "Evaluation transitions never enter replay. Timeouts bootstrap; genuine success terminals do not. "
            "The learner and all collectors use one CPU thread each; run order rotates worker counts and alternates task order by seed.","",
            "## Results","","Mean +/- sample SD across ten seeds. Success is fresh-test percent; success SD is in percentage points.","",
            "| Workers | Training type | Training reward | Fresh reward | Fresh success (%) | Wall seconds | Criterion reached |",
            "|---:|---|---:|---:|---:|---:|---:|"]
        for w in (1,2,4):
            group=[r["summary"] for r in runs if r["summary"]["workers"]==w]
            def fmt(key,scale=1):
                a=np.array([s[key] for s in group])*scale
                return f"{a.mean():.2f} +/- {a.std(ddof=1):.2f}"
            lines.append(f"| {w} | NAF / async / uniform | {fmt('average_training_episodic_reward')} | {fmt('held_out_mean_return')} | "
                f"{fmt('held_out_success_rate',100)} | {fmt('training_wall_seconds')} | {sum(s['threshold'] is not None for s in group)}/10 |")
        lines += ["","The monitoring criterion is >=90% success at two consecutive evaluations. Missing crossings are censored "
            "at 20,000 interactions. A crossing does not guarantee final or sustained reliability. Full-budget training continues after crossing.","",
            "## Learning curves","",f"![Reward and success versus interactions]({rel}/{task}-learning-curves-step.png)","",
            f"![Reward and success versus wall time]({rel}/{task}-learning-curves-wall_seconds.png)","",
            "Bands are +/- one seed SD, not confidence intervals, and may extend beyond the valid success range. "
            "Time curves use the interval observed in every seed of each worker group; they do not extrapolate.","",
            "## Success versus updates per 1,000 seconds","",
            f"![Success versus cumulative learner throughput, all worker counts]({rel}/{task}-success-vs-updates-per-1000-seconds.png)","",
            "The x-axis is `1000 * cumulative learner updates / elapsed training wall seconds`. "
            "At each matched interaction checkpoint, per-seed throughput ratios and success rates are averaged equally across ten seeds. "
            "Lines connect checkpoints in training order, not increasing throughput order; throughput can decrease. "
            "The '20k' annotation marks the final interaction checkpoint. This is a throughput/performance plot, not "
            "a count of updates or a direct measurement of sample efficiency. Timing includes startup, collection, "
            "optimization, monitoring and I/O; fresh final tests are outside training wall time.","",
            f"![Q loss versus updates]({rel}/{task}-critic-loss.png)","",
            "## Evidence and interpretation","",
            f"[Per-run metrics and training types]({rel}/training-results.csv) · [Every evaluation checkpoint]({rel}/evaluation-history.csv) · "
            f"[Throughput plot data]({rel}/{task}-success-vs-updates-per-1000-seconds.csv) · [Protocol]({rel}/manifest.json). "
            "Raw run directories also contain episodes.csv, updates.csv, transitions.csv, test_episodes.json and NAF checkpoints. "
            "actor_loss is blank because NAF does not optimize a separate actor loss. Q loss is a fit to bootstrapped targets, not task success. "
            "Ten seeds, simple tasks, one machine and asynchronous scheduling limit conclusions about algorithm superiority or general scaling.","",
            "References: [Gu et al., Continuous Deep Q-Learning with Model-based Acceleration, Section 4](https://arxiv.org/abs/1603.00748); "
            "[Gu et al., Deep Reinforcement Learning for Robotic Manipulation with Asynchronous Off-Policy Updates](https://arxiv.org/abs/1610.00633)."]
        (WORKSPACE/"docs"/f"naf-{task}-10-seed-results.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    write_csv(root/"training-results.csv",all_rows)
    histories=[]
    for spec in manifest["runs"]:
        with (directory(root,spec)/"evaluation.csv").open() as file:
            histories.extend(dict(task=spec["task"],algorithm="NAF",workers=spec["workers"],seed=spec["seed"],**r) for r in csv.DictReader(file))
    write_csv(root/"evaluation-history.csv",histories)


def snapshot(root):
    state=read_json(root/"job-status.json");groups=[];times=[]
    for task in ("reach3d","door"):
        for w in (1,2,4):
            summaries=[read_json(p) for p in (root/task).glob(f"w{w}-seed*/summary.json")]
            times.extend(s["total_wall_seconds"] for s in summaries)
            groups.append(dict(task=task,workers=w,completed=len(summaries),success=float(np.mean([s["held_out_success_rate"] for s in summaries])) if summaries else None))
    done=sum(g["completed"] for g in groups)
    return dict(**state,observed_completed=done,groups=groups,
        elapsed=(state.get("finished_epoch") or time.time())-state["started_epoch"],
        remaining=np.mean(times)*(60-done) if times else None)


HTML='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NAF training progress</title>
<style>body{font:17px system-ui;max-width:1050px;margin:30px auto;padding:20px;background:#101825;color:#e7edf6}p{line-height:1.6;color:#bac9dc}progress{width:100%;height:26px}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:12px;border-bottom:1px solid #344258}a{color:#6cddc0}pre{white-space:pre-wrap;color:#ffb6a8}</style>
<h1>Asynchronous NAF: reaching and door pushing</h1><p>Seeds 0–9 · 1, 2 and 4 collectors · centralized learner · shared uniform replay · 20,000 total interactions per run</p>
<h2 id="phase">Connecting</h2><progress id="bar" max="60" value="0"></progress><p id="timing"></p><p id="active"></p><p id="latest"></p>
<table><thead><tr><th>Task</th><th>Workers</th><th>Completed seeds</th><th>Mean fresh success</th></tr></thead><tbody id="groups"></tbody></table>
<p>Refreshes every 5 seconds. Closing this page does not stop training. <a href="/api/status">Raw status</a> · <a href="/manifest">Protocol</a></p><p id="reports"></p><pre id="error"></pre>
<script>function duration(s){return s==null?'estimating':Math.floor(s/3600)+'h '+Math.floor(s%3600/60)+'m';}
async function refresh(){try{let r=await fetch('/api/status',{cache:'no-store'});if(!r.ok)throw Error(r.status);let d=await r.json();
document.getElementById('phase').textContent=d.phase.replaceAll('_',' ')+' · '+d.observed_completed+' / 60 runs';document.getElementById('bar').value=d.observed_completed;
document.getElementById('timing').textContent='Elapsed '+duration(d.elapsed)+' · Estimated remaining '+(d.phase==='completed'?'done':duration(d.remaining));
let a=d.active,p=d.latest;document.getElementById('active').textContent=a?`Active: ${a.task} · ${a.workers} workers · seed ${a.seed}`:'No active training run';
document.getElementById('latest').textContent=p?`Latest evaluation: ${p.step.toLocaleString()} interactions · ${p.updates.toLocaleString()} updates · reward ${p.mean_return.toFixed(2)} · success ${(100*p.success_rate).toFixed(1)}% · throughput ${(1000*p.updates/p.wall_seconds).toFixed(0)} updates / 1,000 s`:'';
document.getElementById('groups').innerHTML=d.groups.map(g=>`<tr><td>${g.task}</td><td>${g.workers}</td><td>${g.completed} / 10</td><td>${g.success==null?'—':(100*g.success).toFixed(1)+'%'}</td></tr>`).join('');
document.getElementById('error').textContent=d.error||'';document.getElementById('reports').innerHTML=d.phase==='completed'?'<a href="/report/door">Door report</a> · <a href="/report/reach3d">Reaching report</a> · <a href="/throughput">Door throughput graph</a>':'Reports and learning curves generate automatically after all runs finish and pass audit.';
}catch(e){document.getElementById('error').textContent=e.message;}}refresh();setInterval(refresh,5000);</script></html>'''


def serve(root,port=0):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            try:
                if self.path=="/": body,mime=HTML.encode(),"text/html; charset=utf-8"
                elif self.path=="/api/status": body,mime=json.dumps(snapshot(root)).encode(),"application/json"
                elif self.path=="/manifest": body,mime=(root/"manifest.json").read_bytes(),"application/json"
                elif self.path in ("/report/door","/report/reach3d"):
                    task=self.path.split('/')[-1];body,mime=(WORKSPACE/"docs"/f"naf-{task}-10-seed-results.md").read_bytes(),"text/plain; charset=utf-8"
                elif self.path=="/throughput": body,mime=(root/"door-success-vs-updates-per-1000-seconds.png").read_bytes(),"image/png"
                else: self.send_error(404);return
                self.send_response(200);self.send_header("Content-Type",mime);self.send_header("Content-Length",str(len(body)));self.send_header("Cache-Control","no-store");self.end_headers();self.wfile.write(body)
            except FileNotFoundError: self.send_error(404)
            except Exception: self.send_error(503)
        def log_message(self,*args): pass
    server=ThreadingHTTPServer(("127.0.0.1",port),Handler)
    (root/"dashboard-address.json").write_text(json.dumps(dict(url=f"http://127.0.0.1:{server.server_address[1]}")))
    server.serve_forever()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("prepare","run","report","serve"));parser.add_argument("--root",type=Path,default=DEFAULT_ROOT);parser.add_argument("--port",type=int,default=0)
    args=parser.parse_args()
    if args.command=="serve":serve(args.root.resolve(),args.port)
    else:{"prepare":prepare,"run":run,"report":report}[args.command](args.root.resolve())


if __name__=="__main__":main()
