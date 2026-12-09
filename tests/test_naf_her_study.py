import csv,json
import numpy as np
import pytest
from ddpg.her import HERReplayBuffer
from ddpg.naf import NAF
from ddpg.naf_her_study import NAFHERExperiment
from ddpg.parallel import train_parallel

@pytest.mark.parametrize('task',['reach3d','door'])
@pytest.mark.parametrize('workers',[1,2,4])
def test_naf_her_shared_budget_and_bellman_updates(tmp_path,task,workers):
    spec=NAFHERExperiment(task=task,workers=workers,steps=512,warmup=128,eval_every=256,eval_episodes=1,test_episodes=1)
    agent,history,summary=train_parallel(spec,tmp_path/'run')
    assert isinstance(agent.replay,HERReplayBuffer) and agent.replay.probability==.2
    assert summary['steps']==summary['reserved_interactions']==512 and summary['updates']==384
    assert sum(summary['worker_interactions'])==512 and all(summary['worker_interactions'])
    assert summary['her_sampled']==384*128 and agent.replay.size==512
    assert agent.config.learning_rate==.01 and agent.obs_dim==(15 if task=='reach3d' else 16)
    assert len(history)==3
    with (tmp_path/'run/updates.csv').open() as f:updates=list(csv.DictReader(f))
    assert len(updates)==384 and all(r['actor_loss']=='' for r in updates)
    assert np.isfinite([float(r['critic_loss']) for r in updates]).all()
    if task=='reach3d':assert summary['her_relabeled']>0
    config=json.loads((tmp_path/'run/config.json').read_text())
    if task=='door':assert config['door_reward_version']=='progress_v2'
    restored=NAF.load(tmp_path/'run/checkpoint.pt')
    np.testing.assert_array_equal(agent.act(np.zeros(agent.obs_dim)),restored.act(np.zeros(agent.obs_dim)))

def test_keeps_old_uniform_study_unchanged_and_rejects_protocol_drift():
    from ddpg.naf import NAFExperiment
    with pytest.raises(ValueError):NAFExperiment(replay_strategy='her').validate()
    for kwargs in ({'learning_rate':.001},{'her_probability':.8},{'goal_conditioned':False}):
        with pytest.raises(ValueError):NAFHERExperiment(**kwargs).validate()
