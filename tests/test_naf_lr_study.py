import csv
import hashlib
import json
from dataclasses import asdict

import numpy as np
import pytest

from ddpg import naf_lr_study as study, parallel
from ddpg.naf import NAFConfig,NAFExperiment


def test_rate_hook_waits_for_completion_and_protects_edits(tmp_path,monkeypatch):
    work=tmp_path/'work';(work/'ddpg').mkdir(parents=True)
    source=work/'ddpg/parallel.py';source.write_text(study.ORIGINAL_FACTORY+'\n')
    original=source.read_bytes()
    baseline=tmp_path/'baseline';baseline.mkdir()
    status=baseline/'job-status.json';status.write_text(json.dumps(dict(phase='training')))
    root=tmp_path/'queue';root.mkdir()
    candidate=root/'queued-parallel.py';candidate.write_text(study.RATE_FACTORY+'\n')
    manifest=dict(baseline_root=str(baseline),baseline_source_sha256={},
        original_parallel_sha256=hashlib.sha256(original).hexdigest(),
        queued_parallel_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest())
    (root/'manifest.json').write_text(json.dumps(manifest))
    monkeypatch.setattr(study,'WORKSPACE',work)
    with pytest.raises(RuntimeError,match='not complete'):study.activate_rate_hook(root)
    assert source.read_bytes()==original
    status.write_text(json.dumps(dict(phase='completed')))
    source.write_text('unrelated edit')
    with pytest.raises(RuntimeError,match='refusing to overwrite'):study.activate_rate_hook(root)
    assert source.read_text()=='unrelated edit'
    source.write_bytes(original)
    study.activate_rate_hook(root)
    assert source.read_bytes()==candidate.read_bytes()
    study.activate_rate_hook(root) # Safe resume after the patch was installed.


@pytest.mark.parametrize('rate',[.01,.0001])
def test_staged_factory_uses_requested_rate_without_editing_live_source(tmp_path,rate):
    # Execute the reviewed candidate in an isolated namespace. Collectors use
    # the unchanged, original function object so Windows spawn remains valid.
    source_path=study.WORKSPACE/'ddpg/parallel.py'
    source=source_path.read_text(encoding='utf-8')
    assert source.count(study.ORIGINAL_FACTORY)==1
    namespace=dict(vars(parallel))
    exec(compile(source.replace(study.ORIGINAL_FACTORY,study.RATE_FACTORY),str(source_path),'exec'),namespace)
    namespace['_collector']=parallel._collector
    settings=study.NAFRateExperiment(task='reach3d',workers=2,seed=0,learning_rate=rate,
        steps=256,warmup=128,eval_every=128,eval_episodes=1,test_episodes=1)
    agent,_,summary=namespace['train_parallel'](settings,tmp_path/'run')
    assert summary['steps']==256 and summary['updates']==128
    assert agent.config.learning_rate==rate
    assert all(group['lr']==rate for group in agent.optimizer.param_groups)
    assert json.loads((tmp_path/'run/config.json').read_text())['agent']['learning_rate']==rate
    assert source_path.read_text(encoding='utf-8')==source


def test_report_compares_90_reaching_policies_and_paired_seeds(tmp_path,monkeypatch):
    root=tmp_path/'queue';root.mkdir();baseline=tmp_path/'baseline';baseline.mkdir()
    specs=[asdict(study.NAFRateExperiment(task='reach3d',seed=s,workers=w,learning_rate=lr))
        for s in range(10) for w in (1,2,4) for lr in (.01,.0001)]
    (root/'manifest.json').write_text(json.dumps(dict(runs=specs,baseline_root=str(baseline))))
    for rate in study.RATES:
        for w in (1,2,4):
            for seed in range(10):
                if rate==.001:path=baseline/'reach3d'/f'w{w}-seed{seed}'
                else:path=study.directory(root,dict(specs[0],learning_rate=rate,workers=w,seed=seed))
                path.mkdir(parents=True);(path/'summary.json').write_text('{}')
                if rate==.001:(path/'config.json').write_text(json.dumps(dict(experiment=asdict(NAFExperiment(task='reach3d',workers=w,seed=seed)))))
    def fake_audit(path,rate,spec=None):
        import re
        w,seed=map(int,re.search(r'w(\d)-seed(\d+)',str(path)).groups())
        experiment=spec or asdict(NAFExperiment(task='reach3d',workers=w,seed=seed))
        return dict(config=dict(experiment=experiment),summary=dict(held_out_success_rate=.8,held_out_mean_return=-10.,training_wall_seconds=80.),
            history=[dict(step=step,success_rate=.8) for step in range(0,20001,2000)])
    monkeypatch.setattr(study,'audit',fake_audit)
    destination=tmp_path/'report.md';monkeypatch.setattr(study,'REPORT',destination)
    study.report(root)
    assert 'Mean fresh success' in destination.read_text()
    with (root/'run-results.csv').open() as file:assert len(list(csv.DictReader(file)))==90
    stats=json.loads((root/'paired-statistics.json').read_text())
    assert len(stats)==6 and all(s['pairs']==10 and s['mean']==0 for s in stats)
    assert (root/'fresh-success-by-learning-rate.png').stat().st_size>0
