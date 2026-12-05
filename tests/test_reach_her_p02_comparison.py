import json
from dataclasses import asdict

import pytest

from ddpg import reach_her_p02_comparison as study
from ddpg.agent import Config
from ddpg.her import HERExperiment
from ddpg.naf import NAFConfig
from ddpg.naf_lr_study import NAFRateExperiment


def test_queue_preserves_naf_paths_and_sets_all_her_goals_to_point_two(tmp_path,monkeypatch):
    previous=tmp_path/'naf';previous.mkdir();oldher=tmp_path/'her08';uniform=tmp_path/'uniform'
    specs=[asdict(NAFRateExperiment(task='reach3d',workers=w,seed=s,learning_rate=.01)) for s in range(30) for w in (1,2,4)]
    reused={}
    def metadata(spec,agent):
        s=spec['seed']
        return dict(experiment=spec,agent=agent,observation_dim=15,monitoring_seed_start=10000+1000*s,test_seed_start=100000+1000*s,transition_queue_chunks=8,door_reward_version=None)
    for spec in specs:
        k=study.comparison.key(spec)
        path=oldher/k;path.mkdir(parents=True)
        h=asdict(HERExperiment(task='reach3d',workers=spec['workers'],seed=spec['seed']))
        (path/'config.json').write_text(json.dumps(metadata(h,asdict(Config(hidden=128,actor_lr=.001,gamma=.98)))))
        if spec['seed']<10:
            path=previous/'old'/k;path.mkdir(parents=True);reused[k]=str(path)
            (path/'config.json').write_text(json.dumps(metadata(spec,asdict(NAFConfig(learning_rate=.01)))))
    (previous/'manifest.json').write_text(json.dumps(dict(runs=specs,reused_paths=reused,her_root=str(oldher),uniform_root=str(uniform))))
    monkeypatch.setattr(study,'NAF_ROOT',previous)
    root=tmp_path/'new';study.prepare(root)
    manifest=study.read_json(root/'manifest.json')
    assert len(manifest['her_runs'])==90 and len(manifest['reused_paths'])==90
    assert all(s['her_probability']==.2 and s['task']=='reach3d' and s['steps']==20000 for s in manifest['her_runs'])
    assert {(s['seed'],s['workers']) for s in manifest['her_runs']}=={(s,w) for s in range(30) for w in (1,2,4)}
    assert manifest['runs']==specs and manifest['uniform_root']==str(uniform)


def test_queue_does_not_train_before_naf_finishes(tmp_path,monkeypatch):
    previous=tmp_path/'naf';previous.mkdir();(previous/'job-status.json').write_text(json.dumps(dict(phase='training',completed=33,planned_runs=90)))
    root=tmp_path/'queue';root.mkdir();(root/'manifest.json').write_text(json.dumps(dict(predecessor_root=str(previous))))
    class StopWaiting(Exception):pass
    monkeypatch.setattr(study.time,'sleep',lambda seconds:(_ for _ in ()).throw(StopWaiting()))
    monkeypatch.setattr(study,'train_parallel',lambda *args,**kwargs:pytest.fail('Training started before prerequisite completed'))
    with pytest.raises(StopWaiting):study.run(root)
