import csv
import hashlib
import json
import re
from dataclasses import asdict

import pytest

from ddpg import naf_ddpg_comparison as study
from ddpg.agent import Config
from ddpg.her import HERExperiment
from ddpg.naf import NAFConfig
from ddpg.naf_lr_study import NAFRateExperiment


def config(seed,w,method,her_probability=.8):
    if method=='naf':
        experiment=asdict(NAFRateExperiment(task='reach3d',workers=w,seed=seed,learning_rate=.01));agent=asdict(NAFConfig(learning_rate=.01))
    else:
        experiment=asdict(HERExperiment(task='reach3d',workers=w,seed=seed,replay_strategy=method,her_probability=her_probability));agent=asdict(Config(hidden=128,actor_lr=.001,gamma=.98))
    return dict(experiment=experiment,agent=agent,observation_dim=15,monitoring_seed_start=10000+1000*seed,test_seed_start=100000+1000*seed,transition_queue_chunks=8,door_reward_version=None)


def test_common_protocol_allows_declared_optimizer_difference_and_rejects_budget_change():
    a,b=config(0,1,'naf'),config(0,1,'her')
    study.check_common(a,b)
    with pytest.raises(AssertionError):study.check_common(a,b,her_probability=.2)
    study.check_common(a,config(0,1,'her',.2),her_probability=.2)
    b['experiment']['steps']=40000
    with pytest.raises(AssertionError):study.check_common(a,b)


def test_prepare_reuses_30_and_adds_exactly_60_naf_runs(tmp_path,monkeypatch):
    naf,her,uniform=(tmp_path/n for n in ('naf','her','uniform'));naf.mkdir()
    hashes={n:hashlib.sha256((study.WORKSPACE/'ddpg'/n).read_bytes()).hexdigest() for n in ('naf.py','agent.py','tasks.py','her.py','experiment.py')}
    (naf/'manifest.json').write_text(json.dumps(dict(baseline_source_sha256=hashes)))
    for seed in range(30):
        for w in (1,2,4):
            for source,method in ((her,'her'),(uniform,'uniform')):
                path=source/f'w{w}-seed{seed}';path.mkdir(parents=True)
                (path/'summary.json').write_text(json.dumps(dict(status='completed')))
                (path/'config.json').write_text(json.dumps(config(seed,w,method)))
            if seed<10:
                path=naf/'lr-0.01'/f'w{w}-seed{seed}';path.mkdir(parents=True)
                (path/'config.json').write_text(json.dumps(config(seed,w,'naf')))
    monkeypatch.setattr(study,'NAF_SOURCE',naf);monkeypatch.setattr(study,'HER_SOURCE',her);monkeypatch.setattr(study,'UNIFORM_SOURCE',uniform)
    audited=[];monkeypatch.setattr(study,'load_run',lambda p:audited.append(p))
    root=tmp_path/'new';study.prepare(root)
    manifest=study.read_json(root/'manifest.json')
    assert len(manifest['runs'])==90 and len(manifest['reused_paths'])==30 and len(audited)==30
    assert {(s['seed'],s['workers']) for s in manifest['runs'] if study.key(s) not in manifest['reused_paths']}=={(s,w) for s in range(10,30) for w in (1,2,4)}
    assert all(s['task']=='reach3d' and s['learning_rate']==.01 and s['steps']==20000 for s in manifest['runs'])


@pytest.mark.parametrize('her_probability',[.8,.2])
def test_report_contains_all_270_policies_and_followup_comparisons(tmp_path,monkeypatch,her_probability):
    specs=[asdict(NAFRateExperiment(task='reach3d',workers=w,seed=s,learning_rate=.01)) for s in range(30) for w in (1,2,4)]
    (tmp_path/'manifest.json').write_text(json.dumps(dict(runs=specs,reused_paths={},her_root=str(tmp_path/'her'),uniform_root=str(tmp_path/'uniform'))))
    for spec in specs:
        for parent in ('naf','her','uniform'):
            path=tmp_path/parent/study.key(spec);path.mkdir(parents=True);(path/'summary.json').write_text('{}')
    def fake(path,method):
        w,seed=map(int,re.search(r'w(\d)-seed(\d+)',str(path)).groups())
        success={'naf':.9,'her':.95,'uniform':.85}[method]
        summary=dict(status='completed',workers=w,seed=seed,held_out_success_rate=success,held_out_mean_return=-9.,average_training_episodic_reward=-15.,training_success_rate=.8,training_wall_seconds=80.,threshold=dict(step=10000),last_2000_mean_critic_loss=.1)
        history=[dict(step=s,updates=max(0,s-1000),wall_seconds=1+s/250,mean_return=-9.,success_rate=success) for s in range(0,20001,2000)]
        return dict(config=config(seed,w,method,her_probability),summary=summary,history=history,tests=[dict(target=[0,0,0])])
    monkeypatch.setattr(study,'audit_naf',lambda path,spec:fake(path,'naf'))
    monkeypatch.setattr(study,'load_run',lambda path:fake(path,'her' if path.parent.name=='her' else 'uniform'))
    target=tmp_path/'report.md';monkeypatch.setattr(study,'REPORT',target)
    study.report(tmp_path,her_probability=her_probability,fresh_her=her_probability==.2)
    assert 'Follow-up seeds 10-29' in target.read_text() and 'Optimizer settings differ intentionally' in target.read_text()
    with (tmp_path/'run-results.csv').open() as file:assert len(list(csv.DictReader(file)))==270
    with (tmp_path/'evaluation-history.csv').open() as file:assert len(list(csv.DictReader(file)))==270*11
    stats=study.read_json(tmp_path/'paired-statistics.json')
    assert len(stats)==36
    assert all(s['mean']==pytest.approx(-5.) for s in stats if s['metric']=='fresh_success' and s['reference']==f'DDPG HER {her_probability:g}')
    if her_probability==.2:
        assert 'DDPG HER 0.8' not in target.read_text()
        assert '90 matching HER 0.2 reaching policies were newly trained' in target.read_text()
        with (tmp_path/'run-results.csv').open() as file:assert {r['method'] for r in csv.DictReader(file)}=={'NAF 0.01','DDPG HER 0.2','DDPG uniform'}
    assert (tmp_path/'learning-curves-step.png').stat().st_size>0
