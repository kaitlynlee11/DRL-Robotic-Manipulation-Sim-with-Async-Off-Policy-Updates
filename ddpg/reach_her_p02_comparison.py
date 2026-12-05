"""Queue matching HER p=0.2 reaching controls after the NAF expansion."""
import argparse
import csv
import hashlib
import json
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import naf_ddpg_comparison as comparison
from .agent import Config
from .her import HERExperiment
from .her_angle_study import write_status
from .her_p02_uniform_study import load_run
from .parallel import train_parallel

WORKSPACE=Path(__file__).resolve().parents[1]
DEFAULT_ROOT=WORKSPACE/'results/naf-vs-ddpg-her-p02-reach3d-30-seeds'
NAF_ROOT=WORKSPACE/'results/naf-vs-ddpg-reach3d-30-seeds'
METHODS=('NAF 0.01','DDPG HER 0.2','DDPG uniform')
REPORT=comparison.REPORT


def read_json(path):return json.loads(path.read_text())
def directory(root,spec):return root/'her'/comparison.key(spec)


def prepare(root):
    prior=read_json(NAF_ROOT/'manifest.json');her_specs=[];paths={}
    for spec in prior['runs']:
        paths[comparison.key(spec)]=str(comparison.naf_path(NAF_ROOT,prior,spec))
        h=asdict(HERExperiment(task='reach3d',workers=spec['workers'],seed=spec['seed'],her_probability=.2))
        her_specs.append(h)
        # Use saved metadata to verify representation and settings before queueing.
        naf=read_json(Path(prior['reused_paths'][f"w{spec['workers']}-seed0"])/'config.json')
        naf['experiment']=spec;naf['monitoring_seed_start']=10000+1000*spec['seed'];naf['test_seed_start']=100000+1000*spec['seed']
        ddpg=read_json(Path(prior['her_root'])/comparison.key(spec)/'config.json');ddpg['experiment']=h
        comparison.check_common(naf,ddpg,her_probability=.2)
        assert ddpg['agent']==asdict(Config(hidden=128,actor_lr=.001,gamma=.98))
    root.mkdir(parents=True,exist_ok=False);snapshot=root/'source-snapshot';snapshot.mkdir();hashes={}
    for name in ('agent.py','parallel.py','her.py','tasks.py','experiment.py','reach_her_p02_comparison.py','naf_ddpg_comparison.py'):
        data=(WORKSPACE/'ddpg'/name).read_bytes();(snapshot/name).write_bytes(data);hashes[name]=hashlib.sha256(data).hexdigest()
    manifest=dict(runs=prior['runs'],her_runs=her_specs,reused_paths=paths,her_root=str(root/'her'),uniform_root=prior['uniform_root'],
        predecessor_root=str(NAF_ROOT),methods=list(METHODS),source_sha256=hashes,seeds=list(range(30)),worker_counts=[1,2,4],
        agent=asdict(Config(hidden=128,actor_lr=.001,gamma=.98)),report=str(REPORT.relative_to(WORKSPACE)),
        protocol='After the NAF expansion and its report finish, train 90 new HER 0.2 reaching policies, seeds 0-29 and 1/2/4 workers. Use 15 inputs, 20000 aggregate interactions, 1000 warmup and 19000 updates. Reuse NAF 0.01 and uniform DDPG; exclude HER 0.8 and all door data.',
        rationale='Existing HER 0.2 data were door pushing only. New reaching controls are needed for a task-matched comparison.')
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2))
    write_status(root,phase='waiting_for_naf',completed=0,failed=0,planned_runs=90,started_epoch=time.time(),active=None,latest=None,error=None)


def audit(path,spec):
    r=load_run(path)
    assert r['config']['experiment']==spec
    assert r['config']['agent']==asdict(Config(hidden=128,actor_lr=.001,gamma=.98))
    assert r['config']['observation_dim']==15 and r['summary']['replay_strategy']=='her'
    assert r['summary']['her_sampled']==19000*128 and r['summary']['her_relabeled']>0
    return r


def pending_notice(root):
    text='''# Reaching: NAF 0.01 versus DDPG HER 0.2 and uniform replay, 30 seeds

**HER 0.2 reaching controls are queued or training; the final comparison is pending.**

The comparison now uses **DDPG HER candidate fraction 0.2**, replacing 0.8. The existing 0.2 door-pushing results are excluded because this comparison concerns reaching. Ninety new matching HER reaching policies use seeds 0–29 with 1, 2 and 4 workers. They start after the current NAF 0.01 expansion finishes. Existing NAF and uniform DDPG reaching policies are reused.

All methods use 15 goal-conditioned inputs, 20,000 aggregate real interactions, 1,000 warmup interactions and 19,000 updates per run. DDPG retains actor/critic Adam rates 0.001/0.001; NAF retains its selected fixed rate 0.01. The same task, exploration, replay capacity, batch size, gamma/tau, collector synchronization and evaluation seeds are retained. Only the HER candidate fraction changes relative to the original HER controls.

The completed report will include fresh success and reward, paired uncertainty, wall times and learning curves for all three worker counts. Seeds 10–29 will also be summarized separately because NAF's rate was selected using seeds 0–9. Numerical failures are recorded explicitly rather than assigned invented test scores.

[Protocol and source paths](../results/ROOT/manifest.json) · [Live status](../results/ROOT/job-status.json) · [Training log](../results/ROOT/training.stdout.log).
'''
    if (root/'her-08-comparison-before-replacement.md').exists():text+='\n[Archived HER 0.8 comparison](../results/ROOT/her-08-comparison-before-replacement.md).\n'
    address=root/'dashboard-address.json'
    if address.exists():text+='\n[Live comparison dashboard]('+read_json(address)['url']+').\n'
    REPORT.write_text(text.replace('ROOT',root.name),encoding='utf-8')


def run(root):
    if not root.exists():prepare(root)
    m=read_json(root/'manifest.json');previous=Path(m['predecessor_root'])
    try:
        while True:
            state=read_json(previous/'job-status.json')
            if state['phase'] in ('completed','completed_with_numerical_failures'):break
            if state['phase']=='failed':raise RuntimeError('NAF expansion failed; comparison requires its completed outcomes')
            write_status(root,phase='waiting_for_naf',naf_completed=state['completed'],naf_planned=state['planned_runs'])
            time.sleep(5)
        for name,digest in m['source_sha256'].items():
            if name not in ('reach_her_p02_comparison.py','naf_ddpg_comparison.py'):
                assert hashlib.sha256((WORKSPACE/'ddpg'/name).read_bytes()).hexdigest()==digest,name
        archive=root/'her-08-comparison-before-replacement.md'
        if REPORT.exists() and not archive.exists():archive.write_bytes(REPORT.read_bytes())
        pending_notice(root)
        write_status(root,phase='training',training_started_epoch=time.time(),finished_epoch=None,error=None)
        failure_file=root/'numerical-failures.json';failures=read_json(failure_file) if failure_file.exists() else {}
        old_failures=previous/'numerical-failures.json'
        if old_failures.exists():failures.update(read_json(old_failures))
        completed=0
        for spec in m['her_runs']:
            path=directory(root,spec);key='her-'+comparison.key(spec)
            if (path/'summary.json').exists():audit(path,spec);completed+=1
            elif key not in failures:
                write_status(root,active=spec,completed=completed,failed=sum(k.startswith('her-') for k in failures),latest=None)
                def progress(history,agent):
                    write_status(root,latest=history[-1])
                    print(json.dumps(dict(method='DDPG HER 0.2',workers=spec['workers'],seed=spec['seed'],**history[-1])),flush=True)
                try:
                    train_parallel(HERExperiment(**spec),path,progress);audit(path,spec);completed+=1
                except Exception as exception:
                    numerical=isinstance(exception,FloatingPointError) or (isinstance(exception,RuntimeError) and any(s in str(exception).lower() for s in ('non-finite','nonfinite')))
                    if not numerical:raise
                    failures[key]=dict(spec=spec,error=traceback.format_exc())
            if failures:failure_file.write_text(json.dumps(failures,indent=2))
            write_status(root,completed=completed,failed=sum(k.startswith('her-') for k in failures))
        write_status(root,phase='auditing_and_reporting',active=None);report(root)
        write_status(root,phase='completed' if not failures else 'completed_with_numerical_failures',finished_epoch=time.time())
    except BaseException:
        write_status(root,phase='failed',error=traceback.format_exc(),finished_epoch=time.time());raise


def report(root):
    m=read_json(root/'manifest.json');failures_file=root/'numerical-failures.json';failures=read_json(failures_file) if failures_file.exists() else {}
    for spec in m['her_runs']:
        path=directory(root,spec)
        if (path/'summary.json').exists():audit(path,spec)
        else:assert 'her-'+comparison.key(spec) in failures
    comparison.report(root,her_probability=.2,fresh_her=True)


def snapshot(root):
    m=read_json(root/'manifest.json');state=read_json(root/'job-status.json');groups=[]
    for method in METHODS:
        for w in (1,2,4):
            if method==METHODS[0]:paths=[Path(m['reused_paths'][comparison.key(s)]) for s in m['runs'] if s['workers']==w]
            else:paths=[Path(m['her_root'] if method==METHODS[1] else m['uniform_root'])/f'w{w}-seed{s}' for s in range(30)]
            summaries=[read_json(p/'summary.json') for p in paths if (p/'summary.json').exists()]
            groups.append(dict(method=method,workers=w,completed=len(summaries),success=float(np.mean([s['held_out_success_rate'] for s in summaries])) if summaries else None))
    return dict(**state,groups=groups)


def serve(root,port=0):
    comparison.snapshot=snapshot
    comparison.HTML=comparison.HTML.replace('DDPG HER 0.8','DDPG HER 0.2').replace('Reuse 30 NAF policies and all 180 DDPG controls; train 60 additional NAF policies.','Reuse 90 NAF and 90 uniform DDPG policies; train 90 HER 0.2 reaching policies after NAF finishes.').replace('NAF policies complete','HER 0.2 policies complete').replace('NAF lr=0.01 ·','DDPG HER p=0.2 ·')
    comparison.serve(root,port)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=('prepare','run','report','serve','notice'));parser.add_argument('--root',type=Path,default=DEFAULT_ROOT);parser.add_argument('--port',type=int,default=0);args=parser.parse_args()
    if args.command=='serve':serve(args.root.resolve(),args.port)
    else:{'prepare':prepare,'run':run,'report':report,'notice':pending_notice}[args.command](args.root.resolve())


if __name__=='__main__':main()
