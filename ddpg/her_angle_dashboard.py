"""Read-only live dashboard for the door HER fraction study."""
import argparse
import csv
import json
import time
from pathlib import Path

from . import progress_dashboard as base


def snapshot(root):
    state = json.loads((root / "job-status.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    seeds = sorted({s["seed"] for s in manifest["runs"]})
    probabilities = sorted({s["her_probability"] for s in manifest["runs"]}, reverse=True)
    state["planned_runs"] = max(state["planned_runs"], len(manifest["runs"]))
    extension_path = root / "extension-status.json"
    if extension_path.exists():
        extension = json.loads(extension_path.read_text())
        seeds = extension["all_seeds"]
        state["planned_runs"] = max(state["planned_runs"], extension["planned_runs"])
        if extension["phase"] == "failed" and len(manifest["runs"]) <= extension["planned_runs"]:
            state.update(phase="failed", error=extension.get("error"))
        elif extension["phase"] == "waiting_for_current_batch" and state["phase"] == "completed":
            state.update(phase="starting_additional_seeds", finished_epoch=None)
    groups, points, seconds = [], {}, []
    for probability in probabilities:
        for workers in (1, 2, 4):
            summaries = []
            if "run_paths" in manifest:
                directories = [(root / manifest["run_paths"].get(
                    f"p{probability:.1f}/w{workers}-seed{s['seed']}",
                    f"p{probability:.1f}/w{workers}-seed{s['seed']}" )).resolve()
                    for s in manifest["runs"] if s["workers"] == workers and s["her_probability"] == probability]
            else:
                directories = (root / f"p{probability:.1f}").glob(f"w{workers}-seed*")
            for directory in directories:
                summary = directory / "summary.json"
                if summary.exists():
                    summaries.append(json.loads(summary.read_text()))
                evaluation = directory / "evaluation.csv"
                if evaluation.exists():
                    with evaluation.open() as file:
                        for row in csv.DictReader(file):
                            try:
                                key = probability, workers, int(row["step"])
                                points.setdefault(key, []).append(float(row["success_rate"]))
                            except (ValueError, TypeError, KeyError):
                                pass
            seconds.extend(s["total_wall_seconds"] for s in summaries)
            groups.append(dict(probability=probability, workers=workers, completed=len(summaries), planned=len(seeds),
                fresh_success=sum(s["held_out_success_rate"] for s in summaries)/len(summaries) if summaries else None))
    completed = sum(g["completed"] for g in groups)
    elapsed = (state.get("finished_epoch") or time.time()) - state["started_epoch"]
    return dict(**state, seeds=seeds, probabilities=probabilities,
        report=manifest.get("report", "docs/door-her-angle-ablation-5-seeds.md"),
        comparison=manifest.get("comparison", ""), observed_completed=completed, elapsed_seconds=elapsed,
        remaining_seconds=sum(seconds)/len(seconds)*(state["planned_runs"]-completed) if seconds else None,
        groups=groups, points=[dict(probability=p, workers=w, step=s, success=sum(v)/len(v), seeds=len(v))
                              for (p,w,s),v in sorted(points.items())])


HTML = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Door HER fraction study · live progress</title><style>
body{font:16px system-ui;background:#101825;color:#e7edf6;margin:auto;max-width:1100px;padding:28px}p{line-height:1.5;color:#bac9dc}
.cards{display:flex;gap:16px;flex-wrap:wrap}.card{padding:18px;background:#1b293c;border-radius:8px;flex:1;min-width:160px}.card strong{display:block;font-size:26px}
progress{width:100%;height:24px;margin:20px 0}table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:10px;border-bottom:1px solid #344258}
svg{width:100%;background:#172235;border-radius:8px}a{color:#6cddc0}pre{white-space:pre-wrap;color:#ffb6a8}img{width:100%}
</style><h1>Door pushing: HER fraction study</h1><p id="study">Loading study configuration…</p>
<div class="cards"><div class="card">Status<strong id="phase">Connecting</strong></div><div class="card">Completed<strong id="done">—</strong></div><div class="card">Elapsed<strong id="elapsed">—</strong></div><div class="card">Estimated remaining<strong id="eta">—</strong></div></div>
<progress id="bar" max="30" value="0"></progress><p id="active" aria-live="polite"></p><p id="latest"></p>
<table><thead><tr><th>HER candidate fraction</th><th>Workers</th><th>Finished seeds</th><th>Fresh-test success</th></tr></thead><tbody id="groups"></tbody></table>
<h2>Evaluation success versus real interactions</h2><p>Blue: 1 worker · orange: 2 workers · green: 4 workers. Solid: HER 0.8; dashed: HER 0.4; dotted: HER 0.2. Provisional means include available seeds at each checkpoint; counts change during training.</p>
<svg id="chart" viewBox="0 0 940 370" role="img" aria-label="Evaluation success versus aggregate real interactions"></svg>
<p>Auto-refresh every 5 seconds. Training continues when this page is closed. <a href="/api/status">Raw live status</a> · <a href="/artifacts/manifest.json">Protocol and angle-log schema</a></p>
<p id="finished"></p><pre id="error"></pre><small id="updated"></small>
<script>
const colors={1:'#70b7ff',2:'#ffb661',4:'#58dca3'};
function duration(s){return s==null?'Estimating':Math.floor(s/3600)+'h '+Math.floor(s%3600/60)+'m';}
function plot(points){let html='';for(let i=0;i<=4;i++){let y=310-i*65;html+=`<line x1="65" y1="${y}" x2="910" y2="${y}" stroke="#344258"/><text x="15" y="${y+5}" fill="#c5d4e5">${i*25}%</text>`;}for(let i=0;i<=4;i++){let x=65+i*211.25;html+=`<text x="${x-10}" y="342" fill="#c5d4e5">${i*5}k</text>`;}for(let p of [...new Set(points.map(v=>v.probability))])for(let w of [1,2,4]){let values=points.filter(v=>v.probability===p&&v.workers===w);let d=values.map((v,i)=>(i?'L':'M')+(65+v.step/20000*845)+','+(310-v.success*260)).join(' ');html+=`<path d="${d}" fill="none" stroke="${colors[w]}" stroke-width="3" stroke-dasharray="${p===.2?'2 5':p===.4?'8 5':'none'}"/>`;}document.getElementById('chart').innerHTML=html;}
async function refresh(){try{let response=await fetch('/api/status',{cache:'no-store'});if(!response.ok)throw Error(response.status);let d=await response.json();
document.getElementById('phase').textContent=d.phase.replaceAll('_',' ');document.getElementById('done').textContent=d.observed_completed+' / '+d.planned_runs;document.getElementById('bar').value=d.observed_completed;
document.getElementById('bar').max=d.planned_runs;document.getElementById('study').textContent=`Seeds ${d.seeds[0]}–${d.seeds[d.seeds.length-1]} · 1, 2 and 4 asynchronous workers · HER candidate fractions ${d.probabilities.join(' / ')} · ${d.planned_runs} runs`;
if(d.comparison)document.getElementById('study').textContent+=' · '+d.comparison;
document.getElementById('elapsed').textContent=duration(d.elapsed_seconds);document.getElementById('eta').textContent=d.phase==='completed'?'Done':duration(d.remaining_seconds);
let a=d.active,p=d.latest;document.getElementById('active').textContent=a?`Active: HER ${a.her_probability} · ${a.workers} workers · seed ${a.seed}`:'No active training run';
document.getElementById('latest').textContent=p?`Latest evaluation: ${p.step.toLocaleString()} / 20,000 interactions · ${(p.success_rate*100).toFixed(1)}% success · reward ${p.mean_return.toFixed(2)} · actual HER ${(p.her_fraction*100).toFixed(1)}%`:'';
document.getElementById('groups').innerHTML=d.groups.map(g=>`<tr><td>${g.probability}</td><td>${g.workers}</td><td>${g.completed} / ${g.planned}</td><td>${g.fresh_success==null?'—':(g.fresh_success*100).toFixed(1)+'%'}</td></tr>`).join('');
plot(d.points);document.getElementById('error').textContent=d.error||'';document.getElementById('updated').textContent='Updated '+new Date().toLocaleTimeString();
document.getElementById('finished').innerHTML=d.phase==='completed'?`Training and audits complete. <a href="/artifacts/learning-curves-step.png">Learning curves</a>. See ${d.report} for the comparison report.`:'Training is in progress. The final comparison report and figures will be generated after training and audits finish.';
}catch(e){document.getElementById('error').textContent='Cannot reach dashboard: '+e.message;}}
refresh();setInterval(refresh,5000);
</script></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/door-her-angle-ablation-5-seeds"))
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    base.HTML, base.snapshot = HTML, snapshot
    base.serve(args.root.resolve(), args.port)


if __name__ == "__main__":
    main()
