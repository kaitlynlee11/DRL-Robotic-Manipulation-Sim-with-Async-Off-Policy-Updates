"""Queue 30 NAF reaching runs with linear Adam decay, 0.03 to 0.01."""
import argparse
import csv
import hashlib
import importlib
import json
import time
import traceback
from dataclasses import asdict,dataclass
from pathlib import Path

import numpy as np

from . import parallel,naf_lr_study as fixed
from .her_angle_study import write_status
from .her_p02_uniform_study import load_run
from .naf import NAFConfig

WORKSPACE=Path(__file__).resolve().parents[1]
DEFAULT_ROOT=WORKSPACE/'results/naf-reach3d-decay-10-seeds'
PREDECESSOR=WORKSPACE/'results/naf-reach3d-learning-rates-10-seeds'
REPORT=WORKSPACE/'docs/naf-reach3d-learning-rate-comparison.md'
FACTORY='        agent = NAF(eval_env.observation_space.shape[0], eval_env.action_space.low, eval_env.action_space.high, config, s.seed)'
DECAY_FACTORY='''        if getattr(s, "learning_rate_schedule", None) == "linear":
            from .naf_decay import NAFLinearDecay
            agent = NAFLinearDecay(eval_env.observation_space.shape[0], eval_env.action_space.low, eval_env.action_space.high,
                                   config, s.seed, final_learning_rate=s.final_learning_rate, total_updates=s.steps-s.warmup)
        else:
            agent = NAF(eval_env.observation_space.shape[0], eval_env.action_space.low, eval_env.action_space.high, config, s.seed)'''
LABELS=('Fixed 0.01','Fixed 0.001','Fixed 0.0001','Linear 0.03 to 0.01')


@dataclass
class NAFDecayExperiment(fixed.NAFRateExperiment):
    learning_rate:float=.03
    final_learning_rate:float=.01
    learning_rate_schedule:str='linear'

    def validate(self):
        super().validate()
        if self.learning_rate_schedule!='linear' or not np.isfinite(self.final_learning_rate) or not 0<self.final_learning_rate<=self.learning_rate or self.steps-self.warmup<2:
            raise ValueError('Invalid linear learning-rate decay')


def read_json(path):return json.loads(path.read_text())
def directory(root,spec):return root/f"w{spec['workers']}-seed{spec['seed']}"


def prepare(root):
    previous=read_json(PREDECESSOR/'manifest.json')
    source=WORKSPACE/'ddpg/parallel.py';text=source.read_text(encoding='utf-8')
    assert hashlib.sha256(source.read_bytes()).hexdigest()==previous['queued_parallel_sha256'],'Fixed-rate training source changed'
    assert text.count(FACTORY)==1
    root.mkdir(parents=True,exist_ok=False)
    (root/'queued-parallel.py').write_text(text.replace(FACTORY,DECAY_FACTORY),encoding='utf-8')
    specs=[]
    for seed in range(10):
        workers=[1,2,4];workers=workers[seed%3:]+workers[:seed%3]
        specs.extend(asdict(NAFDecayExperiment(task='reach3d',workers=w,seed=seed)) for w in workers)
    manifest=dict(runs=specs,seeds=list(range(10)),worker_counts=[1,2,4],predecessor_root=str(PREDECESSOR),
        baseline_root=previous['baseline_root'],algorithm='NAF',agent=asdict(NAFConfig(learning_rate=.03)),
        source_sha256={name:hashlib.sha256((WORKSPACE/'ddpg'/name).read_bytes()).hexdigest() for name in
            ('naf.py','parallel.py','agent.py','tasks.py','her.py','experiment.py')},
        queued_parallel_sha256=hashlib.sha256((root/'queued-parallel.py').read_bytes()).hexdigest(),
        schedule=dict(kind='linear',initial=.03,final=.01,total_updates=19000,
            formula='lr(k) = 0.03 + (0.01-0.03)*(k-1)/(19000-1), k=1,...,19000',
            warmup='No optimizer updates during the first 1000 aggregate interactions; decay is indexed by learner updates.'),
        notes='Wait for the fixed-rate sweep and its reports. Same seeds, 20000 aggregate interactions, 19000 updates, all other NAF settings unchanged. Reuse existing three fixed-rate groups, train 30 decay policies, then extend the same comparison report.',
        report=str(REPORT.relative_to(WORKSPACE)))
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2))
    (root/'queued-runner.py').write_bytes(Path(__file__).read_bytes())
    write_status(root,phase='waiting_for_fixed_rates',completed=0,failed=0,planned_runs=30,started_epoch=time.time(),active=None,latest=None,error=None)


def activate(root):
    manifest=read_json(root/'manifest.json');previous=Path(manifest['predecessor_root'])
    if read_json(previous/'job-status.json')['phase'] not in ('completed','completed_with_numerical_failures'):
        raise RuntimeError('Fixed-rate sweep is not complete; refusing to change running source')
    for name,digest in manifest['source_sha256'].items():
        if name!='parallel.py':assert hashlib.sha256((WORKSPACE/'ddpg'/name).read_bytes()).hexdigest()==digest,name
    source=WORKSPACE/'ddpg/parallel.py';digest=hashlib.sha256(source.read_bytes()).hexdigest()
    if digest==manifest['queued_parallel_sha256']:return
    if digest!=manifest['source_sha256']['parallel.py']:raise RuntimeError('parallel.py changed; refusing to overwrite other edits')
    candidate=root/'queued-parallel.py'
    assert hashlib.sha256(candidate.read_bytes()).hexdigest()==manifest['queued_parallel_sha256']
    source.write_bytes(candidate.read_bytes())


def audit(path,spec):
    run=load_run(path)
    assert run['config']['agent']==asdict(NAFConfig(learning_rate=.03))
    assert run['config']['experiment']==spec
    assert run['summary']['algorithm']=='naf' and run['config']['observation_dim']==15
    with (path/'learning-rates.csv').open() as file:rows=list(csv.DictReader(file))
    assert [int(r['update']) for r in rows]==list(range(1,19001))
    np.testing.assert_allclose([float(r['learning_rate']) for r in rows],np.linspace(.03,.01,19000),rtol=1e-12,atol=1e-15)
    return run


def run(root):
    if not root.exists():prepare(root)
    manifest=read_json(root/'manifest.json');previous=Path(manifest['predecessor_root'])
    try:
        while True:
            status=read_json(previous/'job-status.json')
            if status['phase'] in ('completed','completed_with_numerical_failures'):break
            if status['phase']=='failed':raise RuntimeError('Fixed-rate sweep failed; queued decay requires its completion')
            write_status(root,phase='waiting_for_fixed_rates',predecessor_completed=status['completed'],predecessor_failed=status['failed'],predecessor_planned=status['planned_runs'])
            time.sleep(5)
        assert (previous/'run-results.csv').exists()
        activate(root);importlib.reload(parallel)
        snapshot=root/'source-snapshot';snapshot.mkdir(exist_ok=True)
        for name in ('naf.py','naf_decay.py','parallel.py','agent.py','tasks.py','her.py','experiment.py','naf_decay_study.py'):
            (snapshot/name).write_bytes((WORKSPACE/'ddpg'/name).read_bytes())
        archive=root/'fixed-rate-comparison-before-decay.md'
        if REPORT.exists() and not archive.exists():archive.write_bytes(REPORT.read_bytes())
        notice='> **Decay follow-up running:** 30 reaching policies use linear learning-rate decay from 0.03 to 0.01. The fixed-rate results below remain the completed comparison until these new runs finish.\n\n'
        if REPORT.exists() and not REPORT.read_text(encoding='utf-8').startswith('> **Decay follow-up'):REPORT.write_text(notice+REPORT.read_text(encoding='utf-8'),encoding='utf-8')
        write_status(root,phase='training',training_started_epoch=time.time(),finished_epoch=None,error=None)
        failure_file=root/'numerical-failures.json';failures=read_json(failure_file) if failure_file.exists() else {};completed=0
        for spec in manifest['runs']:
            path=directory(root,spec);key=path.name
            if (path/'summary.json').exists():audit(path,spec);completed+=1
            elif key not in failures:
                write_status(root,active=spec,completed=completed,failed=len(failures),latest=None)
                def progress(history,agent):
                    write_status(root,latest=dict(history[-1],optimizer_learning_rate=agent.optimizer.param_groups[0]['lr']))
                    print(json.dumps(dict(workers=spec['workers'],seed=spec['seed'],learning_rate=agent.optimizer.param_groups[0]['lr'],**history[-1])),flush=True)
                try:
                    parallel.train_parallel(NAFDecayExperiment(**spec),path,progress);audit(path,spec);completed+=1
                except Exception as exception:
                    numerical=isinstance(exception,FloatingPointError) or (isinstance(exception,RuntimeError) and any(s in str(exception).lower() for s in ('non-finite','nonfinite')))
                    if not numerical:raise
                    failures[key]=dict(spec=spec,error=traceback.format_exc());failure_file.write_text(json.dumps(failures,indent=2))
            write_status(root,completed=completed,failed=len(failures))
        write_status(root,phase='generating_report',active=None);report(root)
        write_status(root,phase='completed' if not failures else 'completed_with_numerical_failures',finished_epoch=time.time())
    except BaseException:
        write_status(root,phase='failed',error=traceback.format_exc(),finished_epoch=time.time());raise


def learning_curves(root,rows):
    """Reconstruct monitoring curves from each completed policy's saved logs."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    histories=[];exports=[]
    for row in rows:
        if row['status']!='completed':continue
        with (Path(row['source'])/'evaluation.csv').open() as file:
            history=[{key:float(r[key]) for key in ('step','updates','wall_seconds','mean_return','success_rate')} for r in csv.DictReader(file)]
        assert [h['step'] for h in history]==list(range(0,20001,2000))
        histories.append(dict(setting=row['setting'],workers=row['workers'],seed=row['seed'],history=history))
        exports.extend(dict(setting=row['setting'],workers=row['workers'],seed=row['seed'],**h) for h in history)
    with (root/'comparison-evaluation-history.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(exports[0]));writer.writeheader();writer.writerows(exports)
    colors=dict(zip(LABELS,('#d37a24','#247ba0','#21885a','#8551b6')))
    for axis in ('step','wall_seconds'):
        fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
        for col,w in enumerate((1,2,4)):
            worker_runs=[r for r in histories if r['workers']==w]
            if not worker_runs:continue
            # A common time window across ALL settings/seeds in this worker
            # panel prevents extrapolation or changing seed counts over time.
            x=np.arange(0,20001,2000) if axis=='step' else np.linspace(
                max(r['history'][0]['wall_seconds'] for r in worker_runs),
                min(r['history'][-1]['wall_seconds'] for r in worker_runs),150)
            for setting in LABELS:
                group=[r for r in worker_runs if r['setting']==setting]
                if not group:continue
                for panel,key,scale,ylabel in ((0,'mean_return',1.,'Mean evaluation reward'),(1,'success_rate',100.,'Evaluation success (%)')):
                    values=np.array([np.interp(x,[h[axis] for h in r['history']],[h[key] for h in r['history']]) for r in group])*scale
                    mean=values.mean(axis=0);sd=values.std(axis=0,ddof=1) if len(group)>1 else np.zeros_like(mean)
                    ax=axes[panel,col];ax.plot(x,mean,label=setting,color=colors[setting],linewidth=2)
                    ax.fill_between(x,mean-sd,mean+sd,alpha=.10,color=colors[setting])
                    ax.set(xlabel='Aggregate real interactions' if axis=='step' else 'Training wall time (seconds)',ylabel=ylabel)
                    ax.grid(alpha=.2)
                    if panel==1:ax.set_ylim(-3,103)
            axes[0,col].set_title(f'{w} worker' if w==1 else f'{w} workers')
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='outside lower center',ncol=4,frameon=False)
        fig.suptitle('Reaching: NAF learning-rate comparisons; mean +/- one training-seed SD')
        for ext in ('png','svg'):fig.savefig(root/f'learning-curves-{axis}.{ext}',dpi=160)
        plt.close(fig)


def report(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    manifest=read_json(root/'manifest.json');previous=Path(manifest['predecessor_root']);baseline=Path(manifest['baseline_root'])
    rows=[]
    with (previous/'run-results.csv').open() as file:
        for r in csv.DictReader(file):
            rate=float(r['learning_rate'])
            rows.append(dict(setting=f'Fixed {rate:g}',initial_learning_rate=rate,final_learning_rate=rate,workers=int(r['workers']),seed=int(r['seed']),status=r['status'],
                fresh_success=float(r['fresh_success']) if r['fresh_success'] else None,
                fresh_reward=float(r['fresh_reward']) if r['fresh_reward'] else None,
                training_seconds=float(r['training_seconds']) if r['training_seconds'] else None,source=r['source']))
    assert len(rows)==90
    failure_file=root/'numerical-failures.json';failures=read_json(failure_file) if failure_file.exists() else {}
    for spec in manifest['runs']:
        path=directory(root,spec)
        row=dict(setting=LABELS[-1],initial_learning_rate=.03,final_learning_rate=.01,workers=spec['workers'],seed=spec['seed'],status='completed',fresh_success=None,fresh_reward=None,training_seconds=None,source=str(path))
        if (path/'summary.json').exists():
            r=audit(path,spec);s=r['summary'];reference=read_json(baseline/'reach3d'/f"w{spec['workers']}-seed{spec['seed']}/config.json")
            assert {k:v for k,v in r['config']['experiment'].items() if k not in ('learning_rate','final_learning_rate','learning_rate_schedule')}==reference['experiment']
            row.update(fresh_success=100*s['held_out_success_rate'],fresh_reward=s['held_out_mean_return'],training_seconds=s['training_wall_seconds'])
        else:
            assert path.name in failures;row['status']='numerical_failure'
        rows.append(row)
    with (root/'comparison-run-results.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    learning_curves(root,rows)
    rel=f'../results/{root.name}'
    lines=['# Reaching: NAF learning-rate comparison','',
        'Ten seeds (0-9) with 1, 2 and 4 asynchronous workers compare fixed Adam rates 0.01, 0.001 and 0.0001 with **linear decay from 0.03 to 0.01**. '
        'The 90 fixed-rate policies are reused; only 30 decay policies were newly trained after the fixed-rate sweep and its reports finished. '
        'There are 120 planned reaching policies across four settings and three worker configurations. Numerical failures are retained as failures, not successful full-budget policies.','',
        '## Protocol','',
        'The decay schedule is `lr(k) = 0.03 + (0.01 - 0.03)*(k-1)/(19000-1)`, for optimizer updates k=1 through 19,000. '
        'It starts after 1,000 random warmup interactions, uses exactly 0.03 for the first update and 0.01 for the last, '
        'and applies to the single Adam optimizer for all NAF branches. Each completed run uses 20,000 aggregate real interactions, '
        '19,000 updates, 15 observations, three two-128-ReLU branches, one centralized learner and shared uniform replay. '
        'Gamma 0.98, tau 0.005, replay capacity 100,000, batch 128, gradient norm clip 10, precision initialization and diagonal clipping, '
        'exploration and worker synchronization remain fixed. Only learning-rate behavior changes. No new door runs were trained.','',
        'Fresh success uses 100 noise-free test episodes per final policy. Means and sample SDs summarize training seeds, not independent test episodes. '
        'The new schedule was requested after inspecting earlier results, so this is a follow-up comparison. Batches ran at different times, '
        'and asynchronous scheduling is nondeterministic.','',
        '## Mean fresh success','',
        '| Workers | Learning-rate setting | Completed / planned | Mean fresh success (%) +/- SD | Mean fresh reward +/- SD |',
        '|---:|---|---:|---:|---:|']
    for w in (1,2,4):
        for setting in LABELS:
            group=[r for r in rows if r['workers']==w and r['setting']==setting and r['status']=='completed']
            def fmt(key):
                a=np.array([r[key] for r in group]);return f'{a.mean():.2f} +/- {a.std(ddof=1):.2f}' if len(a)>1 else (f'{a[0]:.2f} (one seed)' if len(a) else 'unavailable')
            lines.append(f"| {w} | {setting} | {len(group)}/10 | {fmt('fresh_success')} | {fmt('fresh_reward')} |")
    lines += ['', 'Means include completed runs only. Read completion counts alongside means: numerical failures are not imputed as zero success, '
        'and excluding them can favor unstable settings. All completed policies are retained regardless of their score.','',
        '## Paired differences in fresh success','',
        'Differences are the first setting minus the reference, in percentage points. Intervals are 95% percentile seed-bootstrap '
        'intervals (10,000 resamples), unadjusted for multiple comparisons. Only complete seed pairs are included.','',
        '| Workers | Comparison | Complete pairs | Mean difference, pp [95% CI] |','|---:|---|---:|---:|']
    comparisons=[(LABELS[0],LABELS[1]),(LABELS[2],LABELS[1]),(LABELS[3],LABELS[1]),(LABELS[3],LABELS[0])];stats=[]
    for w in (1,2,4):
        for first,reference in comparisons:
            a={r['seed']:r['fresh_success'] for r in rows if r['workers']==w and r['setting']==first and r['status']=='completed'}
            b={r['seed']:r['fresh_success'] for r in rows if r['workers']==w and r['setting']==reference and r['status']=='completed'}
            seeds=sorted(a.keys() & b.keys())
            if seeds:
                stat=fixed.interval([a[s]-b[s] for s in seeds]);stats.append(dict(workers=w,setting=first,reference=reference,pairs=len(seeds),**stat))
                value=f"{stat['mean']:+.2f} [{stat['low']:+.2f}, {stat['high']:+.2f}]"
            else:value='unavailable'
            lines.append(f'| {w} | {first} minus {reference} | {len(seeds)} | {value} |')
    (root/'paired-statistics.json').write_text(json.dumps(stats,indent=2))
    fig,ax=plt.subplots(figsize=(11,5),layout='constrained')
    for i,(setting,color) in enumerate(zip(LABELS,('#d37a24','#247ba0','#21885a','#8551b6'))):
        means=[];sds=[]
        for w in (1,2,4):
            values=[r['fresh_success'] for r in rows if r['workers']==w and r['setting']==setting and r['status']=='completed']
            means.append(np.mean(values) if values else np.nan);sds.append(np.std(values,ddof=1) if len(values)>1 else 0)
        ax.bar(np.arange(3)+(i-1.5)*.2,means,.2,yerr=sds,capsize=3,color=color,label=setting)
    ax.set(xticks=np.arange(3),xticklabels=['1 worker','2 workers','4 workers'],ylabel='Mean fresh success (%)',ylim=(0,135),title='Reaching: NAF learning rates; mean +/- one seed SD')
    ax.legend();ax.grid(axis='y',alpha=.2);fig.savefig(root/'fresh-success-all-settings.png',dpi=160);plt.close(fig)
    lines += ['', '## Comparison figure','',f'![Fresh success across fixed and decaying rates]({rel}/fresh-success-all-settings.png)','',
        'Error bars show one seed SD, not confidence intervals, and can extend outside the valid percentage range.','',
        '## Learning curves','',
        'The panels compare **fixed rates 0.01, 0.001 and 0.0001** and **linear decay 0.03 to 0.01**, '
        'separately for 1, 2 and 4 workers. The top row shows noise-free evaluation reward; the bottom row shows evaluation success. '
        'Lines are means across completed training seeds and shading is +/- one seed SD, not a confidence interval. '
        'Read the completion counts above if any runs failed numerically. Every curve retains the same seeds throughout its displayed range.','',
        '### Versus aggregate environment interactions','',
        f'![NAF reward and success learning curves versus interactions]({rel}/learning-curves-step.png)','',
        '### Versus training wall time','',
        f'![NAF reward and success learning curves versus time]({rel}/learning-curves-wall_seconds.png)','',
        'Time panels use the common observed interval across all completed seeds and all four settings within each worker count. '
        'Linear interpolation connects recorded checkpoints; there is no extrapolation. Wall time includes startup, collection, '
        'optimization, monitoring, checkpoint and log I/O. Different batches and extra schedule logging can affect runtime. '
        'Monitoring curves use the same 20 fixed targets every 2,000 interactions; they are distinct from the final 100-episode fresh-success measurements. '
        'Success bands can extend beyond 0-100%; the plotted vertical range is limited for readability.','',
        f'[Per-seed curve data]({rel}/comparison-evaluation-history.csv) · '
        f'[Interaction-curve SVG]({rel}/learning-curves-step.svg) · [Time-curve SVG]({rel}/learning-curves-wall_seconds.svg).','',
        '## Evidence','',f'[All 120 planned policy outcomes]({rel}/comparison-run-results.csv) · [Paired statistics]({rel}/paired-statistics.json) · '
        f'[Decay protocol]({rel}/manifest.json) · [Archived fixed-rate comparison]({rel}/fixed-rate-comparison-before-decay.md). '
        'Each decay run contains learning-rates.csv with the exact rate used on every optimizer update, plus evaluation, transition, '
        'episode and Q-loss logs. Failed numerical runs are explicitly recorded. This sweep does not establish a globally optimal schedule.']
    REPORT.write_text('\n'.join(lines)+'\n',encoding='utf-8')


def snapshot(root):
    state=read_json(root/'job-status.json');manifest=read_json(root/'manifest.json');previous=Path(manifest['predecessor_root']);baseline=Path(manifest['baseline_root']);status=read_json(previous/'job-status.json');groups=[]
    for label,rate in zip(LABELS,(.01,.001,.0001,None)):
        for w in (1,2,4):
            parent=root if rate is None else (baseline/'reach3d' if rate==.001 else previous/f'lr-{rate:g}')
            summaries=[read_json(p) for p in parent.glob(f'w{w}-seed*/summary.json')]
            groups.append(dict(rate=label,workers=w,completed=len(summaries),success=float(np.mean([s['held_out_success_rate'] for s in summaries])) if summaries else None))
    return dict(**state,baseline_progress=f"{status['completed']}/{status['planned_runs']} ({status['phase']})",groups=groups)


def serve(root,port=0):
    fixed.snapshot=snapshot
    fixed.HTML=fixed.HTML.replace('NAF reaching learning rates','NAF reaching decay follow-up').replace('Reaching: NAF learning-rate sweep','Reaching: NAF linear-decay comparison').replace('new rates 0.01 / 0.0001 · reused baseline 0.001','new linear decay 0.03 → 0.01 · three reused fixed-rate settings').replace('max="60"','max="30"').replace('/ 60 new runs','/ 30 new runs').replace('Original study:','Fixed-rate sweep:').replace('New training waits for the entire baseline study and its reports.','New training waits for the fixed-rate sweep and its reports.').replace('lr=${a.learning_rate} ·','lr=${a.learning_rate} → ${a.final_learning_rate} ·')
    fixed.serve(root,port)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=('prepare','run','report','serve'));parser.add_argument('--root',type=Path,default=DEFAULT_ROOT);parser.add_argument('--port',type=int,default=0);args=parser.parse_args()
    if args.command=='serve':serve(args.root.resolve(),args.port)
    else:{'prepare':prepare,'run':run,'report':report}[args.command](args.root.resolve())


if __name__=='__main__':main()
