"""Queued 30-seed NAF door study and combined two-task comparison."""
import argparse,csv,hashlib,json,time,traceback
from dataclasses import asdict,dataclass
from pathlib import Path
import numpy as np
from .naf import NAFExperiment,NAFConfig
from .parallel import train_parallel
from .her_p02_uniform_study import load_run
from .her_angle_study import write_status

WORKSPACE=Path(__file__).resolve().parents[1]
ROOT=WORKSPACE/'results/naf-door-001-30-seeds'
PREVIOUS=WORKSPACE/'results/naf-vs-ddpg-her-p02-reach3d-30-seeds'
REPORT=WORKSPACE/'docs/naf-ddpg-both-tasks-30-seed-comparison.md'
METHODS=('NAF 0.01','DDPG HER 0.2','DDPG uniform')
def read(p):return json.loads(p.read_text())
def key(s):return f"w{s['workers']}-seed{s['seed']}"

@dataclass
class DoorExperiment(NAFExperiment):
    task:str='door'
    learning_rate:float=.01
    def validate(self):
        super().validate()
        if self.task!='door' or self.learning_rate!=.01:raise ValueError('Expected door NAF at fixed 0.01')

def prepare(root):
    specs=[]
    for seed in range(30):
        order=[1,2,4];order=order[seed%3:]+order[:seed%3]
        specs.extend(asdict(DoorExperiment(seed=seed,workers=w)) for w in order)
    door_her=WORKSPACE/'results/door-her-p02-vs-uniform-30-seeds'
    source=read(door_her/'manifest.json');paths={}
    for spec in specs:
        k='p0.2/'+key(spec)
        paths[key(spec)]=str((door_her/source['run_paths'].get(k,k)).resolve())
        c=read(Path(paths[key(spec)])/'config.json')
        assert c['experiment']['task']=='door' and c['experiment']['her_probability']==.2 and c['observation_dim']==16
    root.mkdir(parents=True,exist_ok=False);snapshot=root/'source-snapshot';snapshot.mkdir();hashes={}
    for name in ('naf.py','agent.py','parallel.py','tasks.py','her.py','experiment.py','naf_door_comparison.py'):
        data=(WORKSPACE/'ddpg'/name).read_bytes();(snapshot/name).write_bytes(data);hashes[name]=hashlib.sha256(data).hexdigest()
    m=dict(runs=specs,predecessor_root=str(PREVIOUS),door_her_paths=paths,
        door_uniform_root=str(WORKSPACE/'results/goal-conditioned-uniform-controls-30-seeds/door-uniform'),
        source_sha256=hashes,agent=asdict(NAFConfig(learning_rate=.01)),
        protocol='After queued HER 0.2 reaching comparison finishes: 90 new door NAF runs, seeds 0-29, 1/2/4 workers, fixed lr 0.01, 20000 aggregate interactions and 19000 updates. Reuse all other policies; compare both tasks separately.')
    (root/'manifest.json').write_text(json.dumps(m,indent=2))
    write_status(root,phase='waiting_for_reaching_comparison',completed=0,failed=0,planned_runs=90,started_epoch=time.time(),active=None,error=None)

def audit(path,spec):
    r=load_run(path)
    assert r['config']['experiment']==spec and r['config']['agent']==asdict(NAFConfig(learning_rate=.01))
    assert r['config']['observation_dim']==16 and r['config']['door_reward_version']=='progress_v2'
    return r

def run(root):
    if not root.exists():prepare(root)
    m=read(root/'manifest.json');previous=Path(m['predecessor_root'])
    try:
        while True:
            state=read(previous/'job-status.json')
            if state['phase'] in ('completed','completed_with_numerical_failures'):break
            if state['phase']=='failed':raise RuntimeError('Reaching comparison failed; waiting prerequisite not satisfied')
            write_status(root,phase='waiting_for_reaching_comparison',predecessor_completed=state['completed'],predecessor_planned=state['planned_runs']);time.sleep(5)
        for name,digest in m['source_sha256'].items():
            if name!='naf_door_comparison.py':assert hashlib.sha256((WORKSPACE/'ddpg'/name).read_bytes()).hexdigest()==digest,name
        failures_file=root/'numerical-failures.json';failures=read(failures_file) if failures_file.exists() else {};completed=0
        write_status(root,phase='training',error=None,finished_epoch=None)
        for spec in m['runs']:
            path=root/'naf'/key(spec)
            if (path/'summary.json').exists():audit(path,spec);completed+=1
            elif key(spec) not in failures:
                write_status(root,active=spec,completed=completed,failed=len(failures),latest=None)
                def progress(history,agent):
                    write_status(root,latest=history[-1]);print(json.dumps(dict(workers=spec['workers'],seed=spec['seed'],**history[-1])),flush=True)
                try:train_parallel(DoorExperiment(**spec),path,progress);audit(path,spec);completed+=1
                except Exception as e:
                    numerical=isinstance(e,FloatingPointError) or (isinstance(e,RuntimeError) and any(x in str(e).lower() for x in ('non-finite','nonfinite')))
                    if not numerical:raise
                    failures[key(spec)]=dict(spec=spec,error=traceback.format_exc());failures_file.write_text(json.dumps(failures,indent=2))
            write_status(root,completed=completed,failed=len(failures))
        write_status(root,phase='generating_combined_report',active=None);report(root)
        write_status(root,phase='completed' if not failures else 'completed_with_numerical_failures',finished_epoch=time.time())
    except BaseException:write_status(root,phase='failed',error=traceback.format_exc(),finished_epoch=time.time());raise

def policy_worker_success_curves(root,history_rows):
    """Plot workers together within each task/method using observed checkpoints."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    histories={}
    for row in history_rows:
        key=(row['task'],row['method'],int(row['workers']),int(row['seed']))
        history=histories.setdefault(key,{})
        step=float(row['step']);success=float(row['success_rate'])
        if step in history:raise ValueError(f'Duplicate monitoring checkpoint: {key}, {step}')
        if not np.isfinite(success) or not 0<=success<=1:raise ValueError(f'Invalid monitoring success: {key}')
        history[step]=success
    steps=np.arange(0,20001,2000)
    colors=('#0072B2','#E69F00','#009E73')
    slugs=('naf-001','ddpg-her-p02','ddpg-uniform')
    sections={}
    rel='../results/'+root.name
    for task,title in (('reach3d','3D reaching'),('door','Door pushing')):
        counts={(method,workers):sum(t==task and m==method and w==workers for t,m,w,seed in histories)
                for method in METHODS for workers in (1,2,4)}
        sample_note=('Each group below has 30 seeds. ' if all(n==30 for n in counts.values()) else
                     'Groups use completed seeds only; legends identify groups with fewer than 30 seeds. ')
        lines=[f'<!-- worker-success-curves:{task}:start -->',
            '### Success curves by training type','',
            'Each graph holds the training type fixed and overlays 1, 2 and 4 asynchronous workers. '
            'Lines show means across the completed training seeds; shaded bands show one sample standard deviation '
            'across seeds, clipped to 0–100%, not confidence intervals. '+sample_note+
            'The x-axis counts aggregate real environment interactions across all workers, in thousands. '
            'Success is measured without exploration on 20 fixed monitoring starts every 2,000 interactions, '
            'including the untrained checkpoint. These are monitoring learning curves, distinct from the final fresh tests. '
            'Points are connected directly without smoothing.','']
        for method,slug in zip(METHODS,slugs):
            fig,ax=plt.subplots(figsize=(9,5.2),layout='constrained')
            for workers,color,marker in zip((1,2,4),colors,('o','s','^')):
                group=[h for (t,m,w,seed),h in sorted(histories.items()) if t==task and m==method and w==workers]
                if not group:continue
                if any(sorted(h)!=steps.tolist() for h in group):raise ValueError('Monitoring grids do not match')
                values=np.array([[h[step] for step in steps] for h in group])*100
                mean=values.mean(0);sd=values.std(0,ddof=1) if len(group)>1 else np.zeros_like(mean)
                label=f'{workers} worker'+('' if workers==1 else 's')
                if len(group)!=30:label+=f' (n={len(group)})'
                ax.plot(steps/1000,mean,color=color,marker=marker,markersize=4,linewidth=2,
                        label=label)
                ax.fill_between(steps/1000,np.maximum(0,mean-sd),np.minimum(100,mean+sd),color=color,alpha=.12)
            ax.set(title=f'{title}: {method}',xlabel='Environment interactions (thousands)',
                   ylabel='Evaluation success rate (%)',xlim=(0,20),ylim=(-2,102),
                   xticks=np.arange(0,21,2),yticks=np.arange(0,101,20))
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=0))
            ax.grid(alpha=.2)
            if ax.has_data():ax.legend(loc='lower right',frameon=True)
            filename=f'{task}-{slug}-success-vs-interactions-workers.png'
            fig.savefig(root/filename,dpi=180);plt.close(fig)
            lines += [f'#### {method}','',f'![{title}: {method}, success versus interactions for 1, 2 and 4 workers]({rel}/{filename})','']
        lines += ['### Learning curves comparing training types','',f'<!-- worker-success-curves:{task}:end -->','']
        sections[task]=lines
    return sections

def add_worker_curves(root):
    """Refresh these six views from the existing report data, without training."""
    with (root/'evaluation-history.csv').open() as file:history_rows=list(csv.DictReader(file))
    sections=policy_worker_success_curves(root,history_rows)
    text=REPORT.read_text(encoding='utf-8')
    for task,lines in sections.items():
        block='\n'.join(lines)
        start=f'<!-- worker-success-curves:{task}:start -->'
        end=f'<!-- worker-success-curves:{task}:end -->'
        if start in text:
            before,rest=text.split(start,1);_,after=rest.split(end,1)
            text=before+block.rstrip()+after
        else:
            anchor=f'![{task} learning curves versus step]('
            if text.count(anchor)!=1:raise ValueError(f'Expected one original plot anchor: {task}')
            text=text.replace(anchor,block+'\n'+anchor,1)
    REPORT.write_text(text,encoding='utf-8')

def report(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    m=read(root/'manifest.json');previous=Path(m['predecessor_root']);reaching=read(previous/'manifest.json')
    rows=[];runs={};history_rows=[]
    for task in ('reach3d','door'):
        for seed in range(30):
            for w in (1,2,4):
                k=f'w{w}-seed{seed}'
                paths=( [Path(reaching['reused_paths'][k]),Path(reaching['her_root'])/k,Path(reaching['uniform_root'])/k] if task=='reach3d' else
                       [root/'naf'/k,Path(m['door_her_paths'][k]),Path(m['door_uniform_root'])/k])
                reference=None
                for method,path in zip(METHODS,paths):
                    if not (path/'summary.json').exists():
                        failure_root=read(root/'numerical-failures.json') if task=='door' and (root/'numerical-failures.json').exists() else (read(previous/'numerical-failures.json') if task=='reach3d' and (previous/'numerical-failures.json').exists() else {})
                        assert k in failure_root or 'her-'+k in failure_root,'Missing policy without failure record'
                        rows.append(dict(task=task,method=method,workers=w,seed=seed,status='numerical_failure',fresh_success=None,fresh_reward=None,training_seconds=None,source=str(path)));continue
                    r=load_run(path);c=r['config'];s=r['summary']
                    assert c['experiment']['task']==task and c['observation_dim']==(15 if task=='reach3d' else 16)
                    assert s['steps']==20000 and s['updates']==19000
                    if task=='door':assert c['door_reward_version']=='progress_v2'
                    if method==METHODS[0]:assert c['agent']==asdict(NAFConfig(learning_rate=.01))
                    if method==METHODS[1]:assert c['experiment']['her_probability']==.2
                    if reference is None:reference=r
                    else:
                        assert [t['target'] for t in r['tests']]==[t['target'] for t in reference['tests']]
                        for name in ('hidden','gamma','tau','batch_size','capacity'):assert c['agent'][name]==reference['config']['agent'][name]
                    runs[task,method,w,seed]=r
                    rows.append(dict(task=task,method=method,workers=w,seed=seed,status='completed',fresh_success=100*s['held_out_success_rate'],fresh_reward=s['held_out_mean_return'],training_seconds=s['training_wall_seconds'],source=str(path)))
                    history_rows.extend(dict(task=task,method=method,workers=w,seed=seed,**h) for h in r['history'])
    for name,data in (('comparison-run-results.csv',rows),('evaluation-history.csv',history_rows)):
        with (root/name).open('w',newline='') as file:
            writer=csv.DictWriter(file,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    rel='../results/'+root.name
    lines=['# Both tasks: NAF 0.01, DDPG HER 0.2 and uniform DDPG','',
        'Thirty seeds (0-29), 1/2/4 asynchronous workers and three methods per task: 540 planned policies across reaching and door pushing. '
        'Only 90 NAF door policies were newly trained for this extension, after the reaching comparison completed. All reaching policies and both door DDPG groups are reused. '
        'No HER 0.8 results or cross-task return pooling is used.','',
        'Each completed policy has 20,000 aggregate real interactions, 1,000 warmup interactions and 19,000 learner updates. '
        'A centralized learner owns shared replay; collectors interact independently. Observations are 15-dimensional for reaching and 16-dimensional for door, '
        'including dwell state. Door uses progress_v2 rewards. Shared settings include gamma 0.98, tau 0.005, batch 128, capacity 100,000, exploration and synchronization. '
        'NAF uses one Adam optimizer at 0.01; DDPG actor/critic rates are 0.001/0.001. Architectures and NAF stabilization differ, so this is a tuned-method comparison. '
        'Fresh success uses 100 noise-free tests per policy; training seed is the statistical unit. The NAF rate was selected using reaching seeds 0-9, '
        'so the aggregate reaching comparison is a follow-up rather than independent confirmation. Batches ran sequentially at different times.','']
    from .naf_lr_study import interval
    worker_plot_sections=policy_worker_success_curves(root,history_rows)
    stats=[]
    for task in ('reach3d','door'):
        lines += [f'## {task}: final fresh tests','','Mean +/- sample SD across completed seeds. Success and SD are percent/percentage points. '
            'Numerical failures are excluded from means and shown in completion counts; they are not assigned fabricated scores.','',
            '| Workers | Method | Completed / planned | Fresh success (%) +/- SD | Fresh reward +/- SD | Training seconds +/- SD |','|---:|---|---:|---:|---:|---:|']
        for w in (1,2,4):
            for method in METHODS:
                group=[r for r in rows if r['task']==task and r['workers']==w and r['method']==method and r['status']=='completed']
                def fmt(name):
                    a=np.array([r[name] for r in group]);return f'{a.mean():.2f} +/- {a.std(ddof=1):.2f}' if len(a)>1 else 'insufficient completed seeds'
                lines.append(f"| {w} | {method} | {len(group)}/30 | {fmt('fresh_success')} | {fmt('fresh_reward')} | {fmt('training_seconds')} |")
        lines+=['','### Paired fresh-success differences','','NAF minus DDPG, in percentage points, with 95% percentile seed-bootstrap intervals '
            '(10,000 resamples; complete pairs only; unadjusted for multiple comparisons).','',
            '| Workers | DDPG reference | Complete pairs | Difference [95% CI] |','|---:|---|---:|---:|']
        for w in (1,2,4):
            for method in METHODS[1:]:
                seeds=[s for s in range(30) if (task,METHODS[0],w,s) in runs and (task,method,w,s) in runs]
                if seeds:
                    stat=interval([100*(runs[task,METHODS[0],w,s]['summary']['held_out_success_rate']-runs[task,method,w,s]['summary']['held_out_success_rate']) for s in seeds])
                    stats.append(dict(task=task,workers=w,reference=method,pairs=len(seeds),**stat));value=f"{stat['mean']:+.2f} [{stat['low']:+.2f}, {stat['high']:+.2f}]"
                else:value='unavailable'
                lines.append(f'| {w} | {method} | {len(seeds)} | {value} |')
        lines+=['',*worker_plot_sections[task]]
        for axis in ('step','wall_seconds'):
            fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
            for col,w in enumerate((1,2,4)):
                all_group=[r['history'] for (t,method,workers,s),r in runs.items() if t==task and workers==w]
                x=np.arange(0,20001,2000) if axis=='step' else np.linspace(max(g[0][axis] for g in all_group),min(g[-1][axis] for g in all_group),150)
                for method,color in zip(METHODS,('#8551b6','#247ba0','#d37a24')):
                    group=[r['history'] for (t,meth,workers,s),r in runs.items() if t==task and meth==method and workers==w]
                    if not group:continue
                    for panel,metric,scale in ((0,'mean_return',1),(1,'success_rate',100)):
                        values=np.array([np.interp(x,[h[axis] for h in g],[h[metric] for h in g]) for g in group])*scale
                        mean=values.mean(0);sd=values.std(0,ddof=1) if len(group)>1 else mean*0
                        ax=axes[panel,col];ax.plot(x,mean,label=method,color=color);ax.fill_between(x,mean-sd,mean+sd,alpha=.1,color=color)
                        ax.set(xlabel='Real interactions' if axis=='step' else 'Training wall seconds',ylabel='Evaluation reward' if panel==0 else 'Evaluation success (%)');ax.grid(alpha=.2)
                        if panel==1:ax.set_ylim(-3,103)
                axes[0,col].set_title(f'{w} workers')
            fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False);fig.suptitle(task+': 30 seeds; mean +/- seed SD')
            fig.savefig(root/f'{task}-learning-curves-{axis}.png',dpi=160);plt.close(fig)
            lines+=['',f'![{task} learning curves versus {axis}]({rel}/{task}-learning-curves-{axis}.png)','']
    (root/'paired-statistics.json').write_text(json.dumps(stats,indent=2))
    lines+=['','Bands show seed SD, not confidence intervals. Time panels share the common observed interval across settings and seeds within a worker count; '
        'there is no extrapolation. Monitoring curves use 20 fixed starts, distinct from fresh tests. Compare rewards within tasks only.','',
        f'[All policy outcomes]({rel}/comparison-run-results.csv) · [Evaluation histories]({rel}/evaluation-history.csv) · [Protocol]({rel}/manifest.json).']
    REPORT.write_text('\n'.join(lines)+'\n',encoding='utf-8')

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=('prepare','run','report','worker-curves'));parser.add_argument('--root',type=Path,default=ROOT);args=parser.parse_args()
    {'prepare':prepare,'run':run,'report':report,'worker-curves':add_worker_curves}[args.command](args.root.resolve())
if __name__=='__main__':main()
