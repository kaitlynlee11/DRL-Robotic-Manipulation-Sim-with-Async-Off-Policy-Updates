import csv
import hashlib
import json
from dataclasses import asdict

import numpy as np
import pytest

from ddpg import naf_decay_study as study,parallel
from ddpg.naf import NAFConfig,NAF
from ddpg.naf_decay import NAFLinearDecay


def test_schedule_endpoints_warmup_independence_and_checkpoint(tmp_path):
    agent=NAFLinearDecay(4,[-1]*3,[1]*3,NAFConfig(hidden=8,batch_size=2,capacity=16,learning_rate=.03),final_learning_rate=.01,total_updates=3)
    assert agent.learning_rate_at(0)==pytest.approx(.03)
    assert agent.learning_rate_at(1)==pytest.approx(.02)
    assert agent.learning_rate_at(2)==pytest.approx(.01)
    assert agent.learning_rate_at(19000)==pytest.approx(.01)
    agent.save(tmp_path/'checkpoint.pt')
    assert agent.completed_updates==0
    obs=np.zeros(4,np.float32)
    for i in range(2):agent.replay.add(obs,np.zeros(3),-1,obs,False)
    for i in range(3):
        agent.update();agent.save(tmp_path/'checkpoint.pt')
    agent.save(tmp_path/'threshold.pt') # No duplicated rate rows at extra saves.
    with (tmp_path/'learning-rates.csv').open() as file:rows=list(csv.DictReader(file))
    assert [int(r['update']) for r in rows]==[1,2,3]
    np.testing.assert_allclose([float(r['learning_rate']) for r in rows],[.03,.02,.01])
    restored=NAFLinearDecay.load(tmp_path/'checkpoint.pt')
    assert restored.completed_updates==3 and restored.optimizer.param_groups[0]['lr']==pytest.approx(.01)
    np.testing.assert_array_equal(agent.act(obs),restored.act(obs))
    np.testing.assert_array_equal(agent.act(obs),NAF.load(tmp_path/'checkpoint.pt').act(obs))


def test_staged_parallel_factory_applies_decay_without_changing_live_source(tmp_path):
    source_path=study.WORKSPACE/'ddpg/parallel.py';source=source_path.read_text(encoding='utf-8')
    assert source.count(study.FACTORY)==1
    namespace=dict(vars(parallel));exec(compile(source.replace(study.FACTORY,study.DECAY_FACTORY),str(source_path),'exec'),namespace)
    namespace['_collector']=parallel._collector
    spec=study.NAFDecayExperiment(task='reach3d',workers=2,steps=256,warmup=128,eval_every=128,eval_episodes=1,test_episodes=1)
    agent,_,summary=namespace['train_parallel'](spec,tmp_path/'run')
    assert summary['steps']==256 and summary['updates']==128
    assert isinstance(agent,NAFLinearDecay)
    with (tmp_path/'run/learning-rates.csv').open() as file:rows=list(csv.DictReader(file))
    assert len(rows)==128
    np.testing.assert_allclose([float(r['learning_rate']) for r in rows],np.linspace(.03,.01,128))
    assert source_path.read_text(encoding='utf-8')==source


def test_activation_waits_and_refuses_unrelated_edits(tmp_path,monkeypatch):
    workspace=tmp_path/'work';(workspace/'ddpg').mkdir(parents=True)
    source=workspace/'ddpg/parallel.py';source.write_text('original')
    previous=tmp_path/'previous';previous.mkdir();(previous/'job-status.json').write_text(json.dumps(dict(phase='training')))
    root=tmp_path/'queue';root.mkdir();candidate=root/'queued-parallel.py';candidate.write_text('reviewed')
    (root/'manifest.json').write_text(json.dumps(dict(predecessor_root=str(previous),
        source_sha256={'parallel.py':hashlib.sha256(source.read_bytes()).hexdigest()},
        queued_parallel_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest())))
    monkeypatch.setattr(study,'WORKSPACE',workspace)
    with pytest.raises(RuntimeError,match='not complete'):study.activate(root)
    assert source.read_text()=='original'
    (previous/'job-status.json').write_text(json.dumps(dict(phase='completed')))
    source.write_text('other edit')
    with pytest.raises(RuntimeError,match='refusing'):study.activate(root)
    assert source.read_text()=='other edit'
    source.write_text('original');study.activate(root)
    assert source.read_text()=='reviewed'


def test_expanded_report_retains_90_fixed_and_adds_30_decay_outcomes(tmp_path,monkeypatch):
    previous=tmp_path/'fixed';previous.mkdir();baseline=tmp_path/'baseline';baseline.mkdir()
    rows=[dict(learning_rate=rate,workers=w,seed=s,status='completed',fresh_success=80.,fresh_reward=-10.,training_seconds=80.,source=str(previous/f'lr-{rate:g}'/f'w{w}-seed{s}'))
          for rate in (.01,.001,.0001) for w in (1,2,4) for s in range(10)]
    def write_history(path):
        path.mkdir(parents=True,exist_ok=True)
        with (path/'evaluation.csv').open('w',newline='') as file:
            writer=csv.DictWriter(file,fieldnames=['step','updates','wall_seconds','mean_return','success_rate']);writer.writeheader()
            writer.writerows(dict(step=s,updates=max(0,s-1000),wall_seconds=1+s/250,mean_return=-10.,success_rate=.8) for s in range(0,20001,2000))
    for row in rows:write_history(study.Path(row['source']))
    with (previous/'run-results.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    specs=[asdict(study.NAFDecayExperiment(task='reach3d',workers=w,seed=s)) for w in (1,2,4) for s in range(10)]
    root=tmp_path/'queue';root.mkdir();(root/'manifest.json').write_text(json.dumps(dict(runs=specs,predecessor_root=str(previous),baseline_root=str(baseline))))
    for spec in specs:
        path=study.directory(root,spec);write_history(path);(path/'summary.json').write_text('{}')
        reference=baseline/'reach3d'/path.name;reference.mkdir(parents=True)
        experiment={k:v for k,v in spec.items() if k not in ('learning_rate','final_learning_rate','learning_rate_schedule')}
        (reference/'config.json').write_text(json.dumps(dict(experiment=experiment)))
    def fake_audit(path,spec):return dict(config=dict(experiment=spec),summary=dict(held_out_success_rate=.9,held_out_mean_return=-9.,training_wall_seconds=81.))
    monkeypatch.setattr(study,'audit',fake_audit)
    target=tmp_path/'report.md';monkeypatch.setattr(study,'REPORT',target)
    study.report(root)
    assert 'linear decay from 0.03 to 0.01' in target.read_text()
    with (root/'comparison-run-results.csv').open() as file:assert len(list(csv.DictReader(file)))==120
    stats=json.loads((root/'paired-statistics.json').read_text())
    assert len(stats)==12
    assert all(s['mean']==pytest.approx(10) for s in stats if s['setting']==study.LABELS[-1])
    assert (root/'fresh-success-all-settings.png').stat().st_size>0
    with (root/'comparison-evaluation-history.csv').open() as file:curves=list(csv.DictReader(file))
    assert len(curves)==120*11
    assert {r['setting'] for r in curves}==set(study.LABELS)
    assert (root/'learning-curves-step.png').stat().st_size>0
    assert (root/'learning-curves-wall_seconds.svg').stat().st_size>0
    assert '## Learning curves' in target.read_text()
