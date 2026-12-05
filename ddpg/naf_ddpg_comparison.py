"""Expand NAF lr=0.01 reaching to 30 seeds; compare existing matched DDPG runs."""
import argparse
import csv
import hashlib
import json
import time
import traceback
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path

import numpy as np

from .her_angle_study import write_status
from .her_p02_uniform_study import load_run
from .naf import NAFConfig
from .naf_lr_study import NAFRateExperiment,interval
from .parallel import train_parallel

WORKSPACE=Path(__file__).resolve().parents[1]
DEFAULT_ROOT=WORKSPACE/'results/naf-vs-ddpg-reach3d-30-seeds'
NAF_SOURCE=WORKSPACE/'results/naf-reach3d-learning-rates-10-seeds'
HER_SOURCE=WORKSPACE/'results/her-vs-uniform-30-seeds/reach3d-her'
UNIFORM_SOURCE=WORKSPACE/'results/goal-conditioned-uniform-controls-30-seeds/reach3d-uniform'
REPORT=WORKSPACE/'docs/naf-vs-ddpg-reach3d-30-seed-comparison.md'
METHODS=('NAF 0.01','DDPG HER 0.8','DDPG uniform')


def read_json(path):return json.loads(path.read_text())
def key(spec):return f"w{spec['workers']}-seed{spec['seed']}"
def naf_path(root,manifest,spec):return Path(manifest['reused_paths'].get(key(spec),str(root/'naf'/key(spec))))


def check_common(naf,ddpg,her_probability=.8):
    ignored={'algorithm','learning_rate','replay_strategy','her_probability','log_sampled_goals'}
    assert {k:v for k,v in naf['experiment'].items() if k not in ignored}=={k:v for k,v in ddpg['experiment'].items() if k not in ignored}
    for name in ('hidden','gamma','tau','capacity','batch_size'):assert naf['agent'][name]==ddpg['agent'][name],name
    assert naf['agent']==asdict(NAFConfig(learning_rate=.01))
    assert ddpg['agent']['actor_lr']==ddpg['agent']['critic_lr']==.001
    for name in ('observation_dim','monitoring_seed_start','test_seed_start','transition_queue_chunks','door_reward_version'):
        assert naf[name]==ddpg[name],name
    assert naf['observation_dim']==15 and naf['experiment']['task']=='reach3d'
    assert naf['experiment']['learning_rate']==.01 and naf['experiment']['replay_strategy']=='uniform'
    if ddpg['experiment']['replay_strategy']=='her':assert ddpg['experiment']['her_probability']==her_probability


def prepare(root):
    original=read_json(NAF_SOURCE/'manifest.json')
    for name in ('naf.py','agent.py','tasks.py','her.py','experiment.py'):
        assert hashlib.sha256((WORKSPACE/'ddpg'/name).read_bytes()).hexdigest()==original['baseline_source_sha256'][name],name
    specs=[];reused={}
    for seed in range(30):
        order=[1,2,4];order=order[seed%3:]+order[:seed%3]
        for w in order:
            spec=asdict(NAFRateExperiment(task='reach3d',seed=seed,workers=w,learning_rate=.01));specs.append(spec)
            prototype=read_json(NAF_SOURCE/'lr-0.01'/f'w{w}-seed0/config.json')
            prototype['experiment']=spec
            prototype['monitoring_seed_start']=10000+1000*seed;prototype['test_seed_start']=100000+1000*seed
            for source in (HER_SOURCE,UNIFORM_SOURCE):
                path=source/key(spec);assert read_json(path/'summary.json')['status']=='completed'
                check_common(prototype,read_json(path/'config.json'))
            if seed<10:
                path=NAF_SOURCE/'lr-0.01'/key(spec)
                assert read_json(path/'config.json')['experiment']==spec
                load_run(path);reused[key(spec)]=str(path)
    root.mkdir(parents=True,exist_ok=False);snapshot=root/'source-snapshot';snapshot.mkdir();hashes={}
    for name in ('naf.py','parallel.py','agent.py','tasks.py','her.py','experiment.py','naf_ddpg_comparison.py'):
        data=(WORKSPACE/'ddpg'/name).read_bytes();(snapshot/name).write_bytes(data);hashes[name]=hashlib.sha256(data).hexdigest()
    manifest=dict(runs=specs,reused_paths=reused,methods=list(METHODS),seeds=list(range(30)),worker_counts=[1,2,4],
        her_root=str(HER_SOURCE),uniform_root=str(UNIFORM_SOURCE),agent=asdict(NAFConfig(learning_rate=.01)),
        reused_naf_runs=30,new_naf_runs=60,existing_ddpg_runs=180,source_sha256=hashes,
        report=str(REPORT.relative_to(WORKSPACE)),
        selection_note='NAF lr=0.01 was selected after the 10-seed sweep. Reuse seeds 0-9 but also report follow-up seeds 10-29 separately. DDPG uses Adam 0.001/0.001; this is a tuned-method comparison, not an isolation of algorithm alone.',
        protocol='20,000 aggregate real interactions, 1,000 warmup, 19,000 updates; 15 goal-conditioned inputs, uniform real-transition capacity 100,000, batch 128, same gamma/tau/noise/evaluation/snapshot settings. NAF has one optimizer and three branches; DDPG has actor/critic optimizers. HER candidate fraction is 0.8.')
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2))
    write_status(root,phase='ready',completed=30,failed=0,planned_runs=90,started_epoch=time.time(),active=None,latest=None,error=None)


def audit_naf(path,spec):
    run=load_run(path);assert run['config']['experiment']==spec
    assert run['config']['agent']==asdict(NAFConfig(learning_rate=.01))
    assert run['summary']['algorithm']=='naf' and run['summary']['her_sampled']==0
    return run


def run(root):
    if not root.exists():prepare(root)
    manifest=read_json(root/'manifest.json')
    for name,digest in manifest['source_sha256'].items():
        if name!='naf_ddpg_comparison.py':assert hashlib.sha256((WORKSPACE/'ddpg'/name).read_bytes()).hexdigest()==digest,name
    failure_file=root/'numerical-failures.json';failures=read_json(failure_file) if failure_file.exists() else {};completed=0
    write_status(root,phase='training',finished_epoch=None,error=None)
    try:
        for spec in manifest['runs']:
            path=naf_path(root,manifest,spec)
            if (path/'summary.json').exists():audit_naf(path,spec);completed+=1
            elif key(spec) not in failures:
                write_status(root,active=spec,completed=completed,failed=len(failures),latest=None)
                def progress(history,agent):
                    write_status(root,latest=history[-1])
                    print(json.dumps(dict(method='NAF 0.01',workers=spec['workers'],seed=spec['seed'],**history[-1])),flush=True)
                try:
                    train_parallel(NAFRateExperiment(**spec),path,progress);audit_naf(path,spec);completed+=1
                except Exception as exception:
                    numerical=isinstance(exception,FloatingPointError) or (isinstance(exception,RuntimeError) and any(s in str(exception).lower() for s in ('non-finite','nonfinite')))
                    if not numerical:raise
                    failures[key(spec)]=dict(spec=spec,error=traceback.format_exc());failure_file.write_text(json.dumps(failures,indent=2))
            write_status(root,completed=completed,failed=len(failures))
        write_status(root,phase='auditing_and_reporting',active=None);report(root)
        write_status(root,phase='completed' if not failures else 'completed_with_numerical_failures',finished_epoch=time.time())
    except BaseException:
        write_status(root,phase='failed',error=traceback.format_exc(),finished_epoch=time.time());raise


def write_csv(path,rows):
    with path.open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def report(root,her_probability=.8,fresh_her=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    manifest=read_json(root/'manifest.json');failure_file=root/'numerical-failures.json';failures=read_json(failure_file) if failure_file.exists() else {}
    methods=(METHODS[0],f'DDPG HER {her_probability:g}',METHODS[2])
    rows=[];runs={};histories=[]
    for spec in manifest['runs']:
        w,seed=spec['workers'],spec['seed']
        paths={methods[0]:naf_path(root,manifest,spec),methods[1]:Path(manifest['her_root'])/key(spec),methods[2]:Path(manifest['uniform_root'])/key(spec)}
        loaded={}
        for method,path in paths.items():
            if not (path/'summary.json').exists():
                assert (method==methods[0] and key(spec) in failures) or (method==methods[1] and 'her-'+key(spec) in failures)
                rows.append(dict(method=method,workers=w,seed=seed,training_type=f'{method} / asynchronous / centralized',status='numerical_failure',fresh_success=None,fresh_reward=None,
                    training_reward=None,training_success=None,training_seconds=None,criterion_interactions=None,critic_loss=None,source=str(path)))
                continue
            r=audit_naf(path,spec) if method==methods[0] else load_run(path)
            loaded[method]=r;runs[method,w,seed]=r;s=r['summary']
            rows.append(dict(method=method,workers=w,seed=seed,training_type=s.get('training_type',f"DDPG / asynchronous {w}-worker collection / centralized learner / {r['config']['experiment']['replay_strategy']} replay"),status='completed',fresh_success=100*s['held_out_success_rate'],fresh_reward=s['held_out_mean_return'],
                training_reward=s['average_training_episodic_reward'],training_success=100*s['training_success_rate'],training_seconds=s['training_wall_seconds'],
                criterion_interactions=s['threshold']['step'] if s['threshold'] else None,critic_loss=s['last_2000_mean_critic_loss'],source=str(path)))
            histories.extend(dict(method=method,workers=w,seed=seed,**h) for h in r['history'])
        if methods[0] in loaded:
            for method in methods[1:]:
                if method not in loaded:continue
                check_common(loaded[methods[0]]['config'],loaded[method]['config'],her_probability)
                assert [t['target'] for t in loaded[methods[0]]['tests']]==[t['target'] for t in loaded[method]['tests']]
    write_csv(root/'run-results.csv',rows);write_csv(root/'evaluation-history.csv',histories)
    rel=f'../results/{root.name}'
    lines=['# Reaching: NAF 0.01 versus DDPG HER and uniform replay, 30 seeds','',
        'Seeds 0-29 are matched across 1, 2 and 4 asynchronous-worker configurations and three methods: NAF with fixed Adam rate 0.01, '
        f'DDPG with HER candidate fraction {her_probability:g}, and DDPG with uniform replay. '+
        ('The 90 planned NAF policies and 90 uniform DDPG policies are reused; 90 matching HER 0.2 reaching policies were newly trained after the NAF expansion finished. '
         'Door-pushing results and HER 0.8 results are not included in this comparison.' if fresh_her else
         'This includes 90 planned NAF policies and 180 pre-existing DDPG policies. NAF seeds 0-9 reuse the learning-rate sweep; only seeds 10-29 were newly trained. No DDPG control policies were retrained.'),'',
        '## Controlled settings and differences','',
        'All methods use the same reaching task, 15 goal-conditioned observations including dwell state, 20,000 aggregate real interactions, '
        '1,000 warmup interactions and 19,000 learner updates. A centralized learner owns the shared replay and updates; collectors perform '
        'inference independently and receive locked snapshots every 64 updates, refreshed at 16-transition chunk boundaries. '
        'Gamma is 0.98, tau 0.005, capacity 100,000 and batch 128. Exploration, monitoring seeds and fresh test targets are matched. '
        'Success requires staying within 0.025 m for five consecutive steps; episodes truncate at 100 steps. '
        'Monitoring uses 20 fixed targets every 2,000 interactions, with 100 fresh final targets per policy. Evaluation transitions never enter replay.','',
        '**Optimizer settings differ intentionally:** NAF jointly trains three two-128-ReLU branches by one Adam optimizer at 0.01, with '
        'precision/gradient stabilization unchanged from the NAF sweep. DDPG uses separate actor and critic networks, each with two 128-unit '
        'hidden layers, and Adam rates 0.001/0.001. HER changes goals at sampling time for accepted candidates, without adding interactions or updates. '
        'This compares tuned method configurations, not algorithm identity with every hyperparameter identical. The DDPG references are the '
        'matched-input controls, not the older 14-input worker studies.','',
        'NAF rate 0.01 was selected after the ten-seed sweep. The 30-seed aggregate reuses those seeds; the follow-up subset 10-29 is reported '
        'separately. Timing batches ran at different times, HER has relabeling overhead, and asynchronous scheduling is nondeterministic.','',
        '## Final fresh-test results','',
        'Mean +/- sample SD across completed training seeds; success and its SD are percent/percentage points. Numerical failures are '
        'recorded separately and excluded from completed-run means, not assigned invented success scores.','',
        '| Workers | Method | Completed / planned | Fresh success (%) +/- SD | Fresh reward +/- SD | Training seconds +/- SD | Criterion reached |',
        '|---:|---|---:|---:|---:|---:|---:|']
    for w in (1,2,4):
        for method in methods:
            group=[r for r in rows if r['workers']==w and r['method']==method and r['status']=='completed']
            def fmt(metric):
                a=np.array([r[metric] for r in group]);return f'{a.mean():.2f} +/- {a.std(ddof=1):.2f}' if len(a)>1 else ('unavailable' if not len(a) else f'{a[0]:.2f}')
            lines.append(f"| {w} | {method} | {len(group)}/30 | {fmt('fresh_success')} | {fmt('fresh_reward')} | {fmt('training_seconds')} | {sum(r['criterion_interactions'] is not None for r in group)}/{len(group)} |")
    lines+=['','The criterion is >=90% monitoring success on two consecutive evaluations. Missing crossings are censored at 20,000 interactions; '
        'training continues after crossing. Critic loss is a bootstrapped fit, not task success, and its scale differs between methods.']
    statistics=[]
    for subset,seeds in [('All seeds 0-29',range(30)),('Follow-up seeds 10-29',range(10,30))]:
        lines+=['',f'## {subset}: seed-paired comparisons','',
            'NAF minus the DDPG reference; 95% percentile bootstrap intervals use 10,000 resamples of complete seed pairs. '
            'Success differences are percentage points. Intervals are pointwise and unadjusted for multiple comparisons; including zero '
            'does not establish equivalence. Positive time differences mean slower NAF.','',
            '| Workers | DDPG reference | Complete pairs | Fresh-success difference, pp [CI] | Fresh-reward difference [CI] | Time difference, s [CI] |',
            '|---:|---|---:|---:|---:|---:|']
        for w in (1,2,4):
            for reference in methods[1:]:
                pair_seeds=[s for s in seeds if (methods[0],w,s) in runs and (reference,w,s) in runs]
                values=[]
                for metric in ('fresh_success','fresh_reward','training_seconds'):
                    lookup={(r['method'],r['seed']):r[metric] for r in rows if r['workers']==w and r['status']=='completed'}
                    if pair_seeds:
                        stat=interval([lookup[methods[0],s]-lookup[reference,s] for s in pair_seeds]);statistics.append(dict(subset=subset,workers=w,reference=reference,metric=metric,pairs=len(pair_seeds),**stat))
                        values.append(f"{stat['mean']:+.2f} [{stat['low']:+.2f}, {stat['high']:+.2f}]")
                    else:values.append('unavailable')
                lines.append(f'| {w} | {reference} | {len(pair_seeds)} | '+' | '.join(values)+' |')
    (root/'paired-statistics.json').write_text(json.dumps(statistics,indent=2))
    colors=dict(zip(methods,('#8551b6','#247ba0','#d37a24')))
    for axis in ('step','wall_seconds'):
        fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
        for col,w in enumerate((1,2,4)):
            all_group=[r['history'] for (method,workers,seed),r in runs.items() if workers==w]
            x=np.arange(0,20001,2000) if axis=='step' else np.linspace(max(g[0][axis] for g in all_group),min(g[-1][axis] for g in all_group),150)
            for method in methods:
                group=[r['history'] for (m,workers,seed),r in runs.items() if workers==w and m==method]
                if not group:continue
                for panel,metric,scale,label in ((0,'mean_return',1.,'Evaluation reward'),(1,'success_rate',100.,'Evaluation success (%)')):
                    values=np.array([np.interp(x,[h[axis] for h in g],[h[metric] for h in g]) for g in group])*scale
                    mean=values.mean(axis=0);sd=values.std(axis=0,ddof=1) if len(group)>1 else np.zeros_like(mean)
                    ax=axes[panel,col];ax.plot(x,mean,color=colors[method],label=method);ax.fill_between(x,mean-sd,mean+sd,color=colors[method],alpha=.1)
                    ax.set(xlabel='Real interactions' if axis=='step' else 'Training wall seconds',ylabel=label);ax.grid(alpha=.2)
                    if panel==1:ax.set_ylim(-3,103)
            axes[0,col].set_title(f'{w} workers')
        fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False)
        fig.suptitle('Reaching: NAF 0.01 versus goal-conditioned DDPG; 30 seeds; mean +/- seed SD')
        for ext in ('png','svg'):fig.savefig(root/f'learning-curves-{axis}.{ext}',dpi=160)
        plt.close(fig)
    lines+=['','## Learning curves','',f'![Evaluation reward and success versus interactions]({rel}/learning-curves-step.png)','',
        f'![Evaluation reward and success versus wall time]({rel}/learning-curves-wall_seconds.png)','',
        'Bands show +/- one training-seed SD, not confidence intervals. Time panels use the common observed interval across all completed '
        'seeds and methods within a worker count, with checkpoint interpolation and no extrapolation. Curves use completed runs only; '
        'read the completion counts above. Monitoring success is distinct from the final fresh test.','',
        '## Evidence','',f'[Per-policy results and training types]({rel}/run-results.csv) · [Every evaluation checkpoint]({rel}/evaluation-history.csv) · '
        f'[Paired statistics]({rel}/paired-statistics.json) · [Protocol and reused source paths]({rel}/manifest.json). '
        'Raw transition/update logs, per-worker contributions, fresh test targets and NAF fixed-rate configuration were audited. '
        'This is a follow-up comparison on a simplified task and one machine, not a general ranking of NAF and DDPG.']
    REPORT.write_text('\n'.join(lines)+'\n',encoding='utf-8')


def snapshot(root):
    manifest=read_json(root/'manifest.json');state=read_json(root/'job-status.json');groups=[]
    for method in METHODS:
        for w in (1,2,4):
            paths=[naf_path(root,manifest,s) for s in manifest['runs'] if s['workers']==w] if method==METHODS[0] else [Path(manifest['her_root'] if method==METHODS[1] else manifest['uniform_root'])/f'w{w}-seed{s}' for s in range(30)]
            summaries=[read_json(p/'summary.json') for p in paths if (p/'summary.json').exists()]
            groups.append(dict(method=method,workers=w,completed=len(summaries),success=float(np.mean([s['held_out_success_rate'] for s in summaries])) if summaries else None))
    return dict(**state,groups=groups)


HTML='''<!doctype html><html lang="en"><meta charset="utf-8"><title>NAF versus DDPG: reaching</title><style>body{font:17px system-ui;max-width:1050px;margin:40px auto;padding:20px;background:#101825;color:#e7edf6}p{line-height:1.6}a{color:#6cddc0}table{width:100%;border-collapse:collapse}th,td{padding:12px;text-align:left;border-bottom:1px solid #344258}progress{width:100%;height:26px}pre{white-space:pre-wrap;color:#ffb6a8}</style>
<h1>Reaching: NAF 0.01 versus DDPG</h1><p>Seeds 0–29 · 1, 2 and 4 workers · 20,000 aggregate interactions per run. Reuse 30 NAF policies and all 180 DDPG controls; train 60 additional NAF policies.</p><h2 id="status">Connecting</h2><progress id="bar" max="90" value="30"></progress><p id="active"></p><p id="latest"></p><table><thead><tr><th>Method</th><th>Workers</th><th>Finished seeds</th><th>Mean fresh success</th></tr></thead><tbody id="groups"></tbody></table><p>Provisional means use completed seeds only. Auto-refresh every 5 seconds. The comparison report generates automatically after training and audits. <a href="/api/status">Raw status</a></p><pre id="error"></pre>
<script>async function refresh(){try{let d=await(await fetch('/api/status',{cache:'no-store'})).json();document.getElementById('status').textContent=d.phase.replaceAll('_',' ')+' · '+d.completed+'/90 NAF policies complete · '+d.failed+' numerical failures';document.getElementById('bar').value=d.completed+d.failed;let a=d.active,p=d.latest;document.getElementById('active').textContent=a?`NAF lr=0.01 · ${a.workers} workers · seed ${a.seed}`:'';document.getElementById('latest').textContent=p?`${p.step} interactions · ${(100*p.success_rate).toFixed(1)}% monitoring success`:'';document.getElementById('groups').innerHTML=d.groups.map(g=>`<tr><td>${g.method}</td><td>${g.workers}</td><td>${g.completed}/30</td><td>${g.success==null?'—':(100*g.success).toFixed(1)+'%'}</td></tr>`).join('');document.getElementById('error').textContent=d.error||'';}catch(e){document.getElementById('error').textContent=e.message;}}refresh();setInterval(refresh,5000);</script></html>'''


def serve(root,port=0):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            try:
                if self.path=='/':body,mime=HTML.encode(),'text/html; charset=utf-8'
                elif self.path=='/api/status':body,mime=json.dumps(snapshot(root)).encode(),'application/json'
                else:self.send_error(404);return
                self.send_response(200);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
            except Exception:self.send_error(503)
        def log_message(self,*args):pass
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    (root/'dashboard-address.json').write_text(json.dumps(dict(url=f'http://127.0.0.1:{server.server_address[1]}')))
    server.serve_forever()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=('prepare','run','report','serve'));parser.add_argument('--root',type=Path,default=DEFAULT_ROOT);parser.add_argument('--port',type=int,default=0);args=parser.parse_args()
    if args.command=='serve':serve(args.root.resolve(),args.port)
    else:{'prepare':prepare,'run':run,'report':report}[args.command](args.root.resolve())


if __name__=='__main__':main()
