import json
from dataclasses import asdict
import pytest
from ddpg import naf_door_comparison as study
from ddpg.parallel import train_parallel

def test_door_fixed_rate_and_shared_budget(tmp_path):
    spec=study.DoorExperiment(workers=2,steps=256,warmup=128,eval_every=128,eval_episodes=1,test_episodes=1)
    agent,_,summary=train_parallel(spec,tmp_path/'run')
    assert agent.config.learning_rate==.01 and agent.obs_dim==16
    assert summary['steps']==256 and summary['updates']==128
    assert sum(summary['worker_interactions'])==256 and all(summary['worker_interactions'])
    assert all(g['lr']==.01 for g in agent.optimizer.param_groups)
    assert json.loads((tmp_path/'run/config.json').read_text())['door_reward_version']=='progress_v2'

def test_waits_for_reaching_queue_before_training(tmp_path,monkeypatch):
    previous=tmp_path/'previous';previous.mkdir();(previous/'job-status.json').write_text(json.dumps(dict(phase='waiting_for_naf',completed=0,planned_runs=90)))
    root=tmp_path/'queue';root.mkdir();(root/'manifest.json').write_text(json.dumps(dict(predecessor_root=str(previous))))
    class Stop(Exception):pass
    monkeypatch.setattr(study.time,'sleep',lambda n:(_ for _ in ()).throw(Stop()))
    monkeypatch.setattr(study,'train_parallel',lambda *a,**k:pytest.fail('Started before prerequisite completed'))
    with pytest.raises(Stop):study.run(root)
