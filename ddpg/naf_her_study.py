"""180 new NAF/HER policies, reused matched controls, reports and live progress."""
import argparse,csv,hashlib,json,os,subprocess,time,traceback
from dataclasses import dataclass,asdict
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import numpy as np
from .naf import NAFExperiment,NAFConfig
from .parallel import ParallelExperiment,train_parallel
from .her_angle_study import write_status
from .her_p02_uniform_study import load_run

WORKSPACE=Path(__file__).resolve().parents[1]
ROOT=WORKSPACE/'results/naf-her-p02-both-tasks-30-seeds'
REPORT=WORKSPACE/'docs/naf-her-vs-ddpg-both-tasks-30-seed-comparison.md'
METHODS=('NAF HER 0.2','NAF uniform','DDPG HER 0.2','DDPG uniform')
BASELINE_INDEX=WORKSPACE/'results/naf-door-001-30-seeds/comparison-run-results.csv'

@dataclass
class NAFHERExperiment(NAFExperiment):
    learning_rate:float=.01
    replay_strategy:str='her'
    her_probability:float=.2
    log_sampled_goals:bool=False
    def validate(self):
        # NAFExperiment intentionally constrains the old uniform-only study.
        # This separate experiment preserves its protocol and optimizer.
        ParallelExperiment.validate(self)
        if self.algorithm!='naf' or not self.goal_conditioned or self.replay_strategy!='her':
            raise ValueError('NAF/HER requires goal-conditioned NAF with HER replay')
        if self.learning_rate!=.01 or self.her_probability!=.2:
            raise ValueError('This study fixes NAF learning rate .01 and HER candidate fraction .2')
        if self.log_sampled_goals and self.task!='door':raise ValueError('Angle logs are door-only')

def read(path):return json.loads(path.read_text())
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def key(spec):return f"{spec['task']}/w{spec['workers']}-seed{spec['seed']}"
def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def prepare(root):
    with BASELINE_INDEX.open() as f:baselines=list(csv.DictReader(f))
    assert len(baselines)==540 and all(r['status']=='completed' for r in baselines)
    specs=[]
    for seed in range(30):
        tasks=('reach3d','door') if seed%2==0 else ('door','reach3d')
        order=[1,2,4];order=order[seed%3:]+order[:seed%3]
        for task in tasks:
            for workers in order:specs.append(asdict(NAFHERExperiment(task=task,workers=workers,seed=seed,log_sampled_goals=task=='door')))
    root.mkdir(parents=True,exist_ok=False);snapshot=root/'source-snapshot';snapshot.mkdir()
    hashes={}
    for name in ('agent.py','naf.py','parallel.py','tasks.py','her.py','experiment.py','naf_her_study.py'):
        p=WORKSPACE/'ddpg'/name;(snapshot/name).write_bytes(p.read_bytes());hashes[name]=digest(p)
    for row in baselines:
        p=Path(row['source']);row['config_sha256']=digest(p/'config.json');row['summary_sha256']=digest(p/'summary.json')
    (root/'manifest.json').write_text(json.dumps(dict(runs=specs,baselines=baselines,source_sha256=hashes,
        protocol='Seeds 0-29, 1/2/4 independent collectors, one centralized NAF learner, shared future HER; .01 Adam, .2 candidate fraction, 20000 aggregate real interactions, 1000 warmup, 19000 updates. Reuse 540 baseline policies. Door angle logging matches DDPG HER controls; no reaching angle logs.'),indent=2))
    REPORT.write_text('# NAF HER 0.2 versus matched controls: both tasks\n\nTraining queued: 180 new policies, seeds 0-29 with 1, 2 and 4 collectors on reaching and corrected-reward door pushing. The comparison reuses the existing 540 NAF uniform, DDPG HER 0.2 and DDPG uniform policies. Final curves, fresh tests and episode-crossing tables will be generated after all attempted runs are audited.\n\nNAF learning rate is 0.01, HER candidate fraction 0.2, with 20,000 aggregate interactions and 19,000 learner updates per completed policy. This is the same dwell-correct future-goal relabeling used by DDPG HER, not extra physical interactions. Door sampled-goal logging matches the HER door baseline.\n\nThe presentation update follows report generation. The original learning-rate sweep is retained; only NAF 0.01 with HER is added as a follow-up, using matching seeds 0-9 for that figure. Other NAF learning rates with HER are not tested.\n',encoding='utf-8')
    write_status(root,phase='queued',completed=0,failed=0,planned_runs=180,started_epoch=time.time(),finished_epoch=None,active=None,latest=None,error=None,groups=[],training_done=False,presentation='pending')

def audit(path,spec):
    run=load_run(path);c=run['config'];s=run['summary']
    assert c['experiment']==spec and c['agent']==asdict(NAFConfig(learning_rate=.01))
    assert c['observation_dim']==(15 if spec['task']=='reach3d' else 16)
    if spec['task']=='door':assert c['door_reward_version']=='progress_v2'
    assert s['her_sampled']==19000*128 and s['her_relabeled']>0
    return run

def run(root):
    if not root.exists():prepare(root)
    manifest=read(root/'manifest.json');summaries=[];failures=read(root/'numerical-failures.json') if (root/'numerical-failures.json').exists() else {}
    def groups():
        return [dict(task=t,workers=w,completed=len(g),fresh_success=100*np.mean([s['held_out_success_rate'] for s in g]) if g else None,seconds=np.mean([s['training_wall_seconds'] for s in g]) if g else None)
                for t in ('reach3d','door') for w in (1,2,4) for g in [[s for s in summaries if s['task']==t and s['workers']==w]]]
    try:
        for name,h in manifest['source_sha256'].items():
            assert digest(WORKSPACE/'ddpg'/name)==h,f'Training source changed: {name}'
        write_status(root,phase='training',error=None)
        for spec in manifest['runs']:
            k=key(spec);path=root/k
            if (path/'summary.json').exists():summaries.append(audit(path,spec)['summary']);continue
            if k in failures:continue
            # Preserve interrupted partial attempts, never silently erase data.
            if path.exists():
                attempt=1
                while (root/'interrupted'/f"{k.replace('/','-')}-attempt{attempt}").exists():attempt+=1
                saved=root/'interrupted'/f"{k.replace('/','-')}-attempt{attempt}";saved.parent.mkdir(exist_ok=True);path.rename(saved)
            write_status(root,phase='training',active=spec,latest=None,completed=len(summaries),failed=len(failures),groups=groups())
            def progress(history,agent):write_status(root,latest=history[-1]);print(json.dumps(dict(task=spec['task'],workers=spec['workers'],seed=spec['seed'],**history[-1])),flush=True)
            try:
                train_parallel(NAFHERExperiment(**spec),path,progress);summaries.append(audit(path,spec)['summary'])
            except Exception as e:
                if not (isinstance(e,FloatingPointError) or isinstance(e,RuntimeError) and any(x in str(e).lower() for x in ('non-finite','nonfinite'))):raise
                failures[k]=dict(spec=spec,error=traceback.format_exc());(root/'numerical-failures.json').write_text(json.dumps(failures,indent=2))
            write_status(root,completed=len(summaries),failed=len(failures),groups=groups())
        write_status(root,phase='auditing_and_reporting',training_done=True,active=None,latest=None)
        report(root)
        write_status(root,phase='updating_presentation',presentation='building')
        runtime=Path('C:/Users/kaitl/.cache/codex-runtimes/codex-primary-runtime/dependencies')
        env=dict(os.environ,RUNTIME_NODE_MODULES=str(runtime/'node/node_modules'))
        subprocess.run([str(runtime/'node/bin/node.exe'),str(WORKSPACE/'tools/update_naf_her_presentation.mjs'),str(root)],cwd=WORKSPACE,env=env,check=True)
        publish_presentation(root)
        write_status(root,phase='completed_with_numerical_failures' if failures else 'completed',finished_epoch=time.time())
    except BaseException:write_status(root,phase='failed',error=traceback.format_exc(),finished_epoch=time.time());raise

def report(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .naf_lr_study import interval
    m=read(root/'manifest.json');rows=[];histories=[];runs={};groups=[];curve_data={}
    candidates=[dict(task=s['task'],workers=s['workers'],seed=s['seed'],method=METHODS[0],source=str(root/key(s)),spec=s) for s in m['runs']]
    for old in m['baselines']:
        p=Path(old['source']);assert digest(p/'config.json')==old['config_sha256'] and digest(p/'summary.json')==old['summary_sha256']
        candidates.append(dict(task=old['task'],workers=int(old['workers']),seed=int(old['seed']),method='NAF uniform' if old['method']=='NAF 0.01' else old['method'],source=old['source']))
    for candidate in candidates:
        t,method,w,seed=candidate['task'],candidate['method'],candidate['workers'],candidate['seed'];path=Path(candidate['source'])
        if not (path/'summary.json').exists():
            assert key(candidate) in read(root/'numerical-failures.json')
            rows.append(dict(task=t,method=method,workers=w,seed=seed,status='numerical_failure',fresh_success=None,fresh_reward=None,training_seconds=None,episodes_first_100=None,first_100_reached=False,source=str(path)));continue
        r=audit(path,candidate['spec']) if 'spec' in candidate else load_run(path)
        c=r['config'];s=r['summary'];runs[t,method,w,seed]=r
        if method in ('NAF uniform',METHODS[0]):assert c['agent']==asdict(NAFConfig(learning_rate=.01))
        else:assert c['agent']['actor_lr']==c['agent']['critic_lr']==.001
        assert c['observation_dim']==(15 if t=='reach3d' else 16)
        if t=='door':assert c['door_reward_version']=='progress_v2'
        first=next((h for h in r['history'] if h['success_rate']==1),None)
        with (path/'episodes.csv').open() as f:episodes=list(csv.DictReader(f))
        if first:assert int(first['completed_episodes'])==sum(int(e['step'])<=first['step'] for e in episodes)
        rows.append(dict(task=t,method=method,workers=w,seed=seed,status='completed',fresh_success=100*s['held_out_success_rate'],fresh_reward=s['held_out_mean_return'],training_seconds=s['training_wall_seconds'],episodes_first_100=int(first['completed_episodes']) if first else None,first_100_reached=first is not None,source=str(path)))
        histories.extend(dict(task=t,method=method,workers=w,seed=seed,**h) for h in r['history'])
    # Match observations, targets, budgets, synchronization and common optimizer settings.
    for t,method,w,seed in runs:
        r=runs[t,method,w,seed];ref=runs[t,'DDPG uniform',w,seed]
        assert [x['target'] for x in r['tests']]==[x['target'] for x in ref['tests']]
        for field in ('hidden','gamma','tau','capacity','batch_size'):assert r['config']['agent'][field]==ref['config']['agent'][field]
        for field in ('steps','warmup','eval_every','eval_episodes','test_episodes','chunk_size','publish_every'):
            assert r['config']['experiment'][field]==ref['config']['experiment'][field]
    write_csv(root/'comparison-run-results.csv',rows);write_csv(root/'evaluation-history.csv',histories)
    lines=['# NAF HER 0.2 versus matched controls: reaching and door pushing','',
        'Research question: do 2 or 4 independent collectors improve learning over 1, within each policy training type? '
        'A second question is whether future HER at candidate fraction 0.2 changes NAF performance relative to uniform replay. '
        'We train 180 new NAF HER policies and reuse 540 existing controls, seeds 0-29. '
        'Each completed policy uses 20,000 aggregate real interactions, 1,000 warmup actions and 19,000 learner updates. '
        'NAF uses Adam 0.01 with one Bellman objective; DDPG actor/critic use Adam 0.001 each. '
        'Goal inputs, corrected door rewards, dwell success, gamma 0.98, tau 0.005, capacity 100,000, batch 128, exploration and synchronization match the existing protocol. '
        'HER relabels same-worker episode prefixes at sampling time with dwell-correct rewards and terminations; accepted relabeling can be below 0.2. '
        'Door angle logging is enabled for both HER algorithms. Training seeds are the statistical unit. '
        'Historical controls ran at different times, so timing comparisons can include machine-load differences. '
        'Numerical failures are reported and excluded from completed-policy averages, without fabricated scores.','']
    contrasts=[]
    for t in ('reach3d','door'):
        lines += [f'## {t}: fresh final tests','', '| Workers | Policy | Completed | Success (%) mean +/- SD | Reward mean +/- SD | Training seconds mean +/- SD |','|---:|---|---:|---:|---:|---:|']
        for w in (1,2,4):
            for method in METHODS:
                selected=[r for r in rows if r['task']==t and r['workers']==w and r['method']==method and r['status']=='completed']
                metric={k:dict(mean=float(np.mean([r[k] for r in selected])) if selected else None,sd=float(np.std([r[k] for r in selected],ddof=1)) if len(selected)>1 else None) for k in ('fresh_success','fresh_reward','training_seconds')}
                crossed=[r['episodes_first_100'] for r in selected if r['first_100_reached']]
                g=dict(task=t,method=method,workers=w,completed=len(selected),planned=30,**metric,first100=dict(reached=len(crossed),mean=float(np.mean(crossed)) if crossed else None,sd=float(np.std(crossed,ddof=1)) if len(crossed)>1 else None));groups.append(g)
                fmt=lambda k:'unavailable' if metric[k]['mean'] is None else f"{metric[k]['mean']:.2f} +/- {metric[k]['sd']:.2f}" if metric[k]['sd'] is not None else f"{metric[k]['mean']:.2f} (SD unavailable)"
                lines.append(f'| {w} | {method} | {len(selected)}/30 | {fmt("fresh_success")} | {fmt("fresh_reward")} | {fmt("training_seconds")} |')
        lines+=['','### First 100% monitoring checkpoint','', 'Mean +/- sample SD episodes among reached seeds only. Monitoring is 20 noise-free fixed starts, evaluated every 2,000 interactions. Unreached seeds are censored. This is neither sustained success nor the fresh 100-episode final test.','', '| Workers | Policy | Episodes mean +/- SD | Reached / planned |','|---:|---|---:|---:|']
        for g in [g for g in groups if g['task']==t]:
            f=g['first100'];value='unavailable' if f['mean'] is None else f"{f['mean']:.2f} +/- {f['sd']:.2f}" if f['sd'] is not None else f"{f['mean']:.2f}"
            lines.append(f"| {g['workers']} | {g['method']} | {value} | {f['reached']}/30 |")
        curve_data[t]={}
        for method in METHODS:
            curve_data[t][method]={}
            for axis in ('step','wall_seconds'):
                available=[r['history'] for (task,meth,w,s),r in runs.items() if task==t and meth==method]
                if not available:continue
                x=np.arange(0,20001,2000) if axis=='step' else np.linspace(max(h[0][axis] for h in available),min(h[-1][axis] for h in available),11)
                fig,ax=plt.subplots(figsize=(8,4.8),layout='constrained');series={}
                for w,color in zip((1,2,4),('#0072B2','#E69F00','#009E73')):
                    selected=[r['history'] for (task,meth,workers,s),r in runs.items() if task==t and meth==method and workers==w]
                    if not selected:continue
                    v=np.array([np.interp(x,[h[axis] for h in history],[h['success_rate'] for h in history]) for history in selected]);mean=v.mean(0);sd=v.std(0,ddof=1) if len(v)>1 else mean*0
                    series[w]=mean.tolist();ax.plot(x/1000 if axis=='step' else x,100*mean,label=f'{w} collectors (n={len(v)})',color=color)
                    ax.fill_between(x/1000 if axis=='step' else x,100*np.maximum(0,mean-sd),100*np.minimum(1,mean+sd),color=color,alpha=.12)
                ax.set(title=t+': '+method,xlabel='Aggregate interactions (thousands)' if axis=='step' else 'Training wall-clock seconds',ylabel='Monitoring success (%)',ylim=(-2,102));ax.grid(alpha=.2);ax.legend(loc='lower right')
                slug=method.lower().replace(' ','-').replace('.','');name=f'{t}-{slug}-{axis}.png';fig.savefig(root/name,dpi=170);plt.close(fig)
                curve_data[t][method][axis]=dict(x=x.tolist(),series=series)
                lines+=['',f'![{t}, {method}, success versus {axis}](../results/{root.name}/{name})','']
        lines+=['','### Collector effects and NAF replay effects','', 'Paired differences use matched training seeds. Positive success differences favor the first setting; negative time differences indicate faster full-budget training. Intervals are 95% percentile bootstrap intervals over complete seed pairs, unadjusted for multiple comparisons.','', '| Policy / contrast | Metric | Pairs | Mean difference [95% CI] |','|---|---|---:|---:|']
        for method in METHODS:
            for w in (2,4):
                for metric,field,scale in [('fresh success (pp)','held_out_success_rate',100),('full-budget seconds','training_wall_seconds',1)]:
                    seeds=[s for s in range(30) if (t,method,w,s) in runs and (t,method,1,s) in runs]
                    if not seeds:continue
                    stat=interval([scale*(runs[t,method,w,s]['summary'][field]-runs[t,method,1,s]['summary'][field]) for s in seeds]);contrasts.append(dict(task=t,policy=method,contrast=f'{w} vs 1',metric=metric,pairs=len(seeds),**stat))
                    lines.append(f"| {method}, {w} vs 1 | {metric} | {len(seeds)} | {stat['mean']:+.2f} [{stat['low']:+.2f}, {stat['high']:+.2f}] |")
        for w in (1,2,4):
            seeds=[s for s in range(30) if (t,METHODS[0],w,s) in runs]
            if seeds:
                stat=interval([100*(runs[t,METHODS[0],w,s]['summary']['held_out_success_rate']-runs[t,'NAF uniform',w,s]['summary']['held_out_success_rate']) for s in seeds]);contrasts.append(dict(task=t,policy='NAF HER minus uniform',contrast=str(w),metric='fresh success (pp)',pairs=len(seeds),**stat))
                lines.append(f"| NAF HER minus uniform, {w} workers | fresh success (pp) | {len(seeds)} | {stat['mean']:+.2f} [{stat['low']:+.2f}, {stat['high']:+.2f}] |")
    # Add only a matching ten-seed HER .01 arm to the historical tuning figure.
    with (WORKSPACE/'results/naf-reach3d-decay-10-seeds/comparison-run-results.csv').open() as f:lr=list(csv.DictReader(f))
    for r in rows:
        if r['task']=='reach3d' and r['method']==METHODS[0] and r['seed']<10:lr.append(dict(setting='Fixed 0.01 + HER 0.2',workers=r['workers'],seed=r['seed'],status=r['status'],fresh_success=r['fresh_success']))
    settings=['Fixed 0.01','Fixed 0.001','Fixed 0.0001','Linear 0.03 to 0.01','Fixed 0.01 + HER 0.2'];fig,ax=plt.subplots(figsize=(12,5),layout='constrained');lr_stats=[]
    for j,setting in enumerate(settings):
        mean=[];sd=[]
        for w in (1,2,4):
            vals=[float(r['fresh_success']) for r in lr if r['setting']==setting and int(r['workers'])==w and r['status']=='completed'];mean.append(np.mean(vals) if vals else np.nan);sd.append(np.std(vals,ddof=1) if len(vals)>1 else 0)
            lr_stats.append(dict(setting=setting,workers=w,n=len(vals),mean=float(mean[-1]) if vals else None,sd=float(sd[-1])))
        ax.bar(np.arange(3)+(j-2)*.15,mean,.15,yerr=sd,label=setting,capsize=3)
    ax.set(xticks=np.arange(3),xticklabels=['1 collector','2 collectors','4 collectors'],ylabel='Fresh success (%)',title='Reaching: historical learning-rate sweep plus NAF .01 HER follow-up (seeds 0–9)');ax.legend(fontsize=9);fig.savefig(root/'naf-learning-rate-plus-her.png',dpi=180);plt.close(fig)
    lines+=['','## Learning-rate selection and HER follow-up','', 'Only NAF 0.01 with HER is newly tested. The figure uses matching seeds 0-9 for every arm; it does not test other NAF rates with HER. The historical uniform learning-rate sweep selected 0.01, and the 30-seed comparison reuses those seeds. This is follow-up evidence, not independent confirmation. Error bars show seed SD and may extend outside 0-100%.','',f'![Historical learning rates and HER follow-up](../results/{root.name}/naf-learning-rate-plus-her.png)','', 'Curve bands show one seed SD, not confidence intervals. Time curves use the common observed interval across collector counts and seeds within each policy, with linear interpolation and no extrapolation. Full-budget runtime includes setup, learning, monitoring, logging and shutdown. First-crossing episode counts can favor longer episodes and exclude failures to cross; compare interaction/time curves and reached counts jointly.','',f'[Run data](../results/{root.name}/comparison-run-results.csv) · [Evaluation histories](../results/{root.name}/evaluation-history.csv) · [Protocol](../results/{root.name}/manifest.json).']
    REPORT.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (root/'presentation-data.json').write_text(json.dumps(dict(groups=groups,curves=curve_data,contrasts=contrasts,learning_rates=lr_stats,methods=METHODS),indent=2))

def publish_presentation(root):
    delivery=read(root/'presentation-ready.json');source=Path(delivery['source']);updated=Path(delivery['updated'])
    # A fresh reviewed copy is always retained, even while PowerPoint locks the source.
    try:
        assert digest(source)==delivery['source_sha256'],'Presentation changed during generation'
        staged=source.with_name('.'+source.name+'.staged');staged.write_bytes(updated.read_bytes());staged.replace(source)
        write_status(root,presentation='updated')
    except (PermissionError,AssertionError) as e:
        write_status(root,presentation='completed_copy_available',presentation_note=str(e),presentation_copy=str(updated))

HTML='''<!doctype html><meta charset="utf-8"><title>NAF HER: live study</title><style>body{font:16px system-ui;background:#102033;color:#eef4ff;margin:32px auto;max-width:1100px;padding:20px}table{border-collapse:collapse;width:100%}td,th{padding:12px;border-bottom:1px solid #456}progress{width:100%;height:28px}a{color:#65dfca}pre{white-space:pre-wrap}svg{background:#182c44;width:100%}</style><h1>NAF 0.01 + HER 0.2: live study</h1><p>180 new runs · seeds 0–29 · reaching and door pushing · 1, 2 and 4 independent collectors · centralized learner/shared replay</p><h2 id="phase">Connecting</h2><progress id="bar" max="180"></progress><p id="totals"></p><p id="active"></p><p id="latest"></p><table><thead><tr><th>Task</th><th>Collectors</th><th>Completed /30</th><th>Mean fresh success</th><th>Training seconds</th></tr></thead><tbody id="groups"></tbody></table><h2>Current run monitoring success</h2><svg id="curve" viewBox="0 0 900 220"></svg><p id="presentation"></p><p><a href="/report">Comparison report</a> · <a href="/api/status">Raw status</a></p><pre id="error"></pre><p id="updated"></p><script>const q=id=>document.getElementById(id);async function refresh(){try{let d=await(await fetch('/api/status',{cache:'no-store'})).json();q('phase').textContent=d.phase.replaceAll('_',' ');q('bar').value=d.completed+d.failed;q('totals').textContent=`${d.completed}/180 completed; ${d.failed} numerical failures. Elapsed ${Math.round(d.elapsed/60)} min. Estimated training remaining: ${d.remaining==null?'calculating':Math.round(d.remaining/60)+' min'}.`;q('active').textContent=d.active?`${d.active.task}, ${d.active.workers} collectors, seed ${d.active.seed}`:'No active training run';q('latest').textContent=d.latest?`${d.latest.step}/20,000 interactions; success ${(100*d.latest.success_rate).toFixed(1)}%; reward ${d.latest.mean_return.toFixed(2)}; updates ${d.latest.updates}; HER accepted ${(100*d.latest.her_fraction).toFixed(1)}%`:'';q('groups').innerHTML=(d.groups||[]).map(g=>`<tr><td>${g.task}</td><td>${g.workers}</td><td>${g.completed}</td><td>${g.fresh_success==null?'—':g.fresh_success.toFixed(2)+'%'}</td><td>${g.seconds==null?'—':g.seconds.toFixed(1)}</td></tr>`).join('');q('presentation').textContent='Training complete: '+d.training_done+'; presentation: '+d.presentation+(d.presentation_note?' ('+d.presentation_note+')':'');q('error').textContent=d.error||'';let pts=d.points||[],path=pts.map((p,i)=>(i?'L':'M')+(40+p.step/20000*820)+','+(180-p.success_rate*150)).join(' ');q('curve').innerHTML='<text x="5" y="25" fill="white">100%</text><text x="5" y="183" fill="white">0%</text><text x="40" y="210" fill="white">0 interactions</text><text x="720" y="210" fill="white">20,000 interactions</text><path d="'+path+'" fill="none" stroke="#65dfca" stroke-width="3"/>';q('updated').textContent='Updated '+new Date().toLocaleTimeString()+'; refreshes every 5 seconds';}catch(e){q('error').textContent=e.message}}refresh();setInterval(refresh,5000)</script>'''

def serve(root,port):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            try:
                if self.path=='/':content=HTML.encode();mime='text/html; charset=utf-8'
                elif self.path=='/api/status':
                    d=read(root/'job-status.json');d['elapsed']=(d.get('finished_epoch') or time.time())-d['started_epoch'];processed=d['completed']+d['failed'];d['remaining']=d['elapsed']/processed*(180-processed) if processed and not d['training_done'] else (0 if d['training_done'] else None);d['points']=[]
                    if d.get('active'):
                        p=root/key(d['active'])/'evaluation.csv'
                        if p.exists():
                            with p.open() as f:
                                for row in csv.DictReader(f):
                                    try:d['points'].append(dict(step=int(row['step']),success_rate=float(row['success_rate'])))
                                    except (ValueError,TypeError,KeyError):pass
                    content=json.dumps(d).encode();mime='application/json'
                elif self.path=='/report':content=REPORT.read_bytes();mime='text/plain; charset=utf-8'
                else:self.send_error(404);return
                self.send_response(200);self.send_header('Content-Type',mime);self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(content)));self.end_headers();self.wfile.write(content)
            except (FileNotFoundError,json.JSONDecodeError):self.send_error(503)
        def log_message(self,*args):pass
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler);(root/'dashboard-address.json').write_text(json.dumps(dict(url=f'http://127.0.0.1:{server.server_address[1]}')));server.serve_forever()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=('prepare','run','report','dashboard'));p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--port',type=int,default=0);a=p.parse_args()
    if a.command=='dashboard':serve(a.root.resolve(),a.port)
    else:globals()[a.command](a.root.resolve())
