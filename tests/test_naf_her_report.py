import csv,json
from pathlib import Path
from dataclasses import asdict
import pytest
from ddpg import naf_her_study as study
from ddpg.naf import NAFConfig

def test_four_policy_report_curves_and_censored_crossings(tmp_path,monkeypatch):
    root=tmp_path/'results';root.mkdir();(tmp_path/'docs').mkdir()
    lr=tmp_path/'results/naf-reach3d-decay-10-seeds';lr.mkdir()
    study.write_csv(lr/'comparison-run-results.csv',[dict(setting=setting,workers=w,seed=0,status='completed',fresh_success=50)
        for setting in ('Fixed 0.01','Fixed 0.001','Fixed 0.0001','Linear 0.03 to 0.01') for w in (1,2,4)])
    monkeypatch.setattr(study,'WORKSPACE',tmp_path);monkeypatch.setattr(study,'REPORT',tmp_path/'docs/report.md')
    specs=[];baselines=[];fixtures={}
    for task in ('reach3d','door'):
        for w in (1,2,4):
            spec=asdict(study.NAFHERExperiment(task=task,workers=w));specs.append(spec)
            for method in study.METHODS:
                path=root/study.key(spec) if method==study.METHODS[0] else root/f'{task}-{w}-{method}'
                path.mkdir(parents=True);(path/'config.json').write_text('{}');(path/'summary.json').write_text('{}')
                (path/'episodes.csv').write_text('step\n'+''.join(f'{i}\n' for i in range(100,20001,100)))
                crossing=method!='NAF HER 0.2'
                history=[dict(step=step,updates=max(0,step-1000),wall_seconds=1+step/1000,success_rate=1. if crossing and step>=4000 else .5,completed_episodes=step//100)
                    for step in range(0,20001,2000)]
                agent=asdict(NAFConfig(learning_rate=.01)) if method.startswith('NAF') else dict(hidden=128,gamma=.98,tau=.005,capacity=100000,batch_size=128,actor_lr=.001,critic_lr=.001)
                fixtures[str(path)]=dict(config=dict(agent=agent,observation_dim=15 if task=='reach3d' else 16,door_reward_version='progress_v2',experiment=spec),
                    summary=dict(held_out_success_rate=.8,held_out_mean_return=10.,training_wall_seconds=25.),history=history,tests=[dict(target=[1,2,3])])
                if method!=study.METHODS[0]:baselines.append(dict(task=task,workers=w,seed=0,method='NAF 0.01' if method=='NAF uniform' else method,source=str(path),config_sha256=study.digest(path/'config.json'),summary_sha256=study.digest(path/'summary.json')))
    (root/'manifest.json').write_text(json.dumps(dict(runs=specs,baselines=baselines)))
    monkeypatch.setattr(study,'audit',lambda path,spec:fixtures[str(path)])
    monkeypatch.setattr(study,'load_run',lambda path:fixtures[str(path)])
    study.report(root)
    data=study.read(root/'presentation-data.json')
    assert len(data['groups'])==24 and len(data['methods'])==4
    for g in data['groups']:
        assert g['completed']==1
        if g['method']=='NAF HER 0.2':assert g['first100']==dict(reached=0,mean=None,sd=None)
        else:assert g['first100']['mean']==40
    assert len(list(root.glob('*-step.png')))==8 and len(list(root.glob('*-wall_seconds.png')))==8
    assert (root/'naf-learning-rate-plus-her.png').exists()
    with (root/'comparison-run-results.csv').open() as f:assert len(list(csv.DictReader(f)))==24
