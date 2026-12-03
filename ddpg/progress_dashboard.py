"""Local, read-only progress dashboard for a long-running door study."""
import argparse
import csv
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

WORKSPACE = Path(__file__).resolve().parents[1]
HTML = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Door pushing · live training</title><style>
body{font:16px system-ui;margin:0;background:#101825;color:#e7edf6}main{max-width:1100px;margin:auto;padding:32px 20px}
h1{font-size:30px;margin-bottom:8px}p{color:#aebfd3;line-height:1.5}.row{display:flex;gap:18px;flex-wrap:wrap}
.stat{background:#1b293c;padding:20px;flex:1;min-width:160px;border-radius:10px}.number{font-size:30px;font-weight:650}
progress{width:100%;height:24px;accent-color:#49ceac;margin:20px 0}table{width:100%;border-collapse:collapse;margin:20px 0}th,td{text-align:left;padding:12px;border-bottom:1px solid #344258}
svg{width:100%;height:auto;background:#172235;border-radius:8px}a{color:#6cddc0}pre{white-space:pre-wrap;color:#f9b8a5}small{color:#aebfd3}button{padding:9px 18px;font:inherit;background:#25425a;color:white;border:1px solid #638098;border-radius:5px}
</style><main><h1>Door pushing: live training</h1><p>30 seeds each · 1, 2 and 4 asynchronous collectors · one centralized DDPG learner</p>
<div class="row"><div class="stat">Status<div class="number" id="phase">Connecting</div></div><div class="stat">Finished runs<div class="number" id="done">— / 90</div></div><div class="stat">Elapsed<div class="number" id="elapsed">—</div></div><div class="stat">Estimated remaining<div class="number" id="eta">—</div></div></div>
<progress id="progress" max="90" value="0"></progress><div id="active" role="status" aria-live="polite"></div>
<table><thead><tr><th>Workers</th><th>Seeds finished</th><th>Mean fresh-test success</th><th>Mean training seconds</th></tr></thead><tbody id="groups"></tbody></table>
<h2>Success versus learner updates</h2><p>Provisional averages over available seeds at each checkpoint; counts vary while training. Final report uses all 30 seeds.</p>
<svg id="chart" viewBox="0 0 900 350" role="img" aria-label="Live evaluation success against learner updates"></svg>
<p><span style="color:#70b7ff">1 worker</span> · <span style="color:#ffb661">2 workers</span> · <span style="color:#58dca3">4 workers</span></p>
<p id="outputs">The Markdown report and final curves are generated automatically after training and audit.</p><pre id="error"></pre>
<button onclick="refresh()">Refresh now</button> <small id="updated"></small>
<p>Auto-refresh: 5 seconds. All training is local. Leaving this page open is optional. Completion includes the raw-log audit and report generation.</p></main>
<script>
const colors={1:'#70b7ff',2:'#ffb661',4:'#58dca3'};
function duration(s){return s==null?'—':Math.floor(s/3600)+'h '+Math.floor(s%3600/60)+'m';}
function plot(points){let svg=document.getElementById('chart');let html='';for(let v=0;v<=1;v+=.25){let y=300-v*260;html+=`<line x1="65" y1="${y}" x2="870" y2="${y}" stroke="#344258"/><text x="18" y="${y+5}" fill="#c5d4e5">${Math.round(v*100)}%</text>`;}for(let v=0;v<=19000;v+=5000){let x=65+v/19000*805;html+=`<text x="${x}" y="329" fill="#c5d4e5">${v/1000}k</text>`;}for(let w of [1,2,4]){let p=points.filter(p=>p.workers==w).sort((a,b)=>a.updates-b.updates);let d=p.map((p,i)=>(i?'L':'M')+(65+p.updates/19000*805)+','+(300-p.success_rate*260)).join(' ');html+=`<path d="${d}" fill="none" stroke="${colors[w]}" stroke-width="3"/>`;}svg.innerHTML=html;}
async function refresh(){try{let response=await fetch('/api/status',{cache:'no-store'});if(!response.ok)throw Error('Server returned '+response.status);let d=await response.json();document.getElementById('phase').textContent=d.phase.replaceAll('_',' ');document.getElementById('done').textContent=d.completed+' / 90';document.getElementById('progress').value=d.completed;document.getElementById('elapsed').textContent=duration(d.elapsed);document.getElementById('eta').textContent=d.phase==='completed'?'Done':duration(d.remaining);document.getElementById('active').textContent=d.active.map(a=>`${a.workers} workers · seed ${a.seed} · ${a.step.toLocaleString()} / 20,000 interactions · success ${(a.success_rate*100).toFixed(0)}%`).join(' | ')||'No active evaluation checkpoint yet';document.getElementById('groups').innerHTML=d.groups.map(g=>`<tr><td>${g.workers}</td><td>${g.completed} / 30</td><td>${g.success==null?'—':(g.success*100).toFixed(1)+'%'}</td><td>${g.seconds==null?'—':g.seconds.toFixed(1)}</td></tr>`).join('');plot(d.points);document.getElementById('error').textContent=d.error||'';if(d.phase==='completed')document.getElementById('outputs').innerHTML='<a href="/report">Read the door-pushing Markdown report</a> · <a href="/artifacts/success-vs-updates-per-1000-seconds.png">Success vs updates per 1,000 seconds</a> · <a href="/artifacts/training-results.csv">Download run data</a>';document.getElementById('updated').textContent='Updated '+new Date().toLocaleTimeString();}catch(e){document.getElementById('error').textContent='Cannot reach the local dashboard: '+e.message;}}
refresh();setInterval(refresh,5000);
</script></html>'''


def snapshot(root):
    status = json.loads((root / "job-status.json").read_text())
    summaries, active, averages = [], [], {}
    for directory in root.glob("w*-seed*"):
        summary = directory / "summary.json"
        if summary.exists():
            summaries.append(json.loads(summary.read_text()))
        file = directory / "evaluation.csv"
        if file.exists():
            with file.open() as stream:
                points = list(csv.DictReader(stream))
            workers = int(directory.name.split("-")[0][1:])
            seed = int(directory.name.split("seed")[1])
            for point in points:
                try:
                    key = workers, int(point["updates"])
                    averages.setdefault(key, []).append(float(point["success_rate"]))
                except (ValueError, KeyError, TypeError):
                    continue  # A concurrently appended partial CSV line is retried on refresh.
            if not summary.exists() and points:
                try:
                    last = points[-1]
                    active.append(dict(workers=workers, seed=seed, step=int(last["step"]), success_rate=float(last["success_rate"])))
                except (ValueError, TypeError, KeyError):
                    pass
    elapsed = (status.get("finished_epoch") or time.time()) - status["started_epoch"]
    seconds = sum(s["training_wall_seconds"] for s in summaries)
    groups = []
    for w in (1, 2, 4):
        group = [s for s in summaries if s["workers"] == w]
        groups.append(dict(workers=w, completed=len(group), success=sum(s["held_out_success_rate"] for s in group)/len(group) if group else None,
                           seconds=sum(s["training_wall_seconds"] for s in group)/len(group) if group else None))
    return dict(phase=status["phase"], completed=len(summaries), elapsed=elapsed,
        remaining=seconds/len(summaries)*(90-len(summaries)) if summaries else None,
        active=active, groups=groups, error=status.get("error"),
        points=[dict(workers=w, updates=u, success_rate=sum(values)/len(values), seeds=len(values)) for (w,u),values in averages.items()])


def serve(root, port):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = unquote(urlparse(self.path).path)
            try:
                if path == "/":
                    content, mime = HTML.encode(), "text/html; charset=utf-8"
                elif path == "/api/status":
                    content, mime = json.dumps(snapshot(root)).encode(), "application/json"
                else:
                    import mimetypes
                    target = (WORKSPACE / json.loads((root / "job-status.json").read_text())["report"]).resolve() if path == "/report" else (root / path.removeprefix("/artifacts/")).resolve()
                    if path == "/report" and not target.is_relative_to(WORKSPACE / "docs"):
                        self.send_error(404)
                        return
                    if path != "/report" and (not path.startswith("/artifacts/") or not target.is_relative_to(root)):
                        self.send_error(404)
                        return
                    content = target.read_bytes()
                    mime = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(content)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(content)
            except FileNotFoundError:
                self.send_error(404)
            except Exception:
                self.send_error(503, "Progress temporarily unavailable; retry")
        def log_message(self, *args):
            pass
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    address = f"http://127.0.0.1:{server.server_address[1]}"
    (root / "dashboard-address.json").write_text(json.dumps({"url":address}))
    server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="results/door-pushing-30-seeds")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    serve(Path(args.root).resolve(), args.port)
