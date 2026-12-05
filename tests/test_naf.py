import csv
import json
from dataclasses import asdict

import numpy as np
import pytest
import torch

from ddpg.naf import NAF, NAFConfig, NAFExperiment, NAFNetwork
from ddpg.parallel import train_parallel


def test_positive_precision_greedy_maximum_and_quadratic_orientation():
    torch.manual_seed(2)
    net=NAFNetwork(5,[-1]*3,[1]*3,hidden=16)
    with torch.no_grad():
        net.precision[-1].weight.normal_(std=.1)
        net.precision[-1].bias.normal_(std=.2)
    obs=torch.randn(12,5);action=torch.randn(12,3);mu=net.actor(obs)
    lower=net.cholesky(obs);precision=lower@lower.transpose(-1,-2)
    assert (torch.linalg.eigvalsh(precision)>0).all()
    assert (mu.abs()<=1).all()
    torch.testing.assert_close(net(obs,mu),net.value(obs))
    delta=(action-mu).unsqueeze(-1)
    expected=net.value(obs)-.5*(delta.transpose(-1,-2)@precision@delta).squeeze(-1)
    torch.testing.assert_close(net(obs,action),expected)
    assert (net(obs,action)<=net.value(obs)+1e-6).all()


def test_bellman_targets_terminal_mask_polyak_and_checkpoint(tmp_path):
    config=NAFConfig(hidden=8,batch_size=2,capacity=10,gamma=.5,tau=.1)
    agent=NAF(4,[-1]*3,[1]*3,config)
    with torch.no_grad():
        for p in agent.network.parameters(): p.zero_()
        for p in agent.target.parameters(): p.zero_()
        agent.target.value[-1].bias.fill_(4.)
    # The first transition bootstraps from V=4; success terminal does not.
    obs=np.zeros(4,np.float32);action=np.zeros(3,np.float32)
    agent.replay.add(obs,action,1.,obs,False)
    agent.replay.add(obs,action,1.,obs,True)
    old=[p.clone() for p in agent.target.parameters()]
    actor_loss,loss=agent.update()
    assert actor_loss is None and loss==pytest.approx((3**2+1**2)/2)
    assert all(p.grad is None for p in agent.target.parameters())
    for before,online,target in zip(old,agent.network.parameters(),agent.target.parameters()):
        torch.testing.assert_close(target,before*.9+online*.1)
    assert any(p.grad is not None for p in agent.network.parameters())
    path=tmp_path/'naf.pt';agent.save(path);restored=NAF.load(path)
    np.testing.assert_array_equal(agent.act(obs),restored.act(obs))
    for a,b in zip(agent.target.parameters(),restored.target.parameters()):torch.testing.assert_close(a,b)


@pytest.mark.parametrize('workers',[1,2,4])
@pytest.mark.parametrize('task',['reach3d','door'])
def test_async_naf_shared_replay_and_budget(tmp_path,workers,task):
    settings=NAFExperiment(workers=workers,task=task,steps=256,warmup=128,eval_every=128,eval_episodes=1,test_episodes=1)
    agent,history,summary=train_parallel(settings,tmp_path/'run')
    assert summary['algorithm']=='naf' and summary['updates']==128
    assert summary['steps']==summary['reserved_interactions']==256
    assert all(summary['worker_interactions']) and sum(summary['worker_interactions'])==256
    assert agent.replay.size==256 and summary['her_sampled']==0
    assert agent.obs_dim==(15 if task=='reach3d' else 16)
    with (tmp_path/'run/updates.csv').open() as file: updates=list(csv.DictReader(file))
    assert len(updates)==128 and all(r['actor_loss']=='' for r in updates)
    assert np.isfinite([float(r['critic_loss']) for r in updates]).all()
    with (tmp_path/'run/transitions.csv').open() as file: transitions=list(csv.DictReader(file))
    assert sorted(int(t['ticket']) for t in transitions)==list(range(256))
    restored=NAF.load(tmp_path/'run/checkpoint.pt')
    np.testing.assert_array_equal(agent.act(np.zeros(agent.obs_dim)),restored.act(np.zeros(agent.obs_dim)))


def test_study_throughput_averages_seed_ratios():
    from ddpg.naf_study import throughput_points
    runs=[dict(summary=dict(workers=1),history=[dict(step=2000,updates=1000,wall_seconds=t,success_rate=p)])
          for t,p in [(10,.5),(20,1.)]]
    point=throughput_points(runs)[0]
    assert point['mean_updates_per_1000_seconds']==75000
    assert point['mean_success_rate']==.75


def test_report_generates_both_tasks_and_three_worker_throughput_curves(tmp_path,monkeypatch):
    from ddpg import naf_study as study
    specs=[asdict(NAFExperiment(seed=s,task=t,workers=w)) for s in range(10) for t in ('reach3d','door') for w in (1,2,4)]
    (tmp_path/'manifest.json').write_text(json.dumps(dict(runs=specs)))
    (tmp_path/'docs').mkdir()
    monkeypatch.setattr(study,'WORKSPACE',tmp_path)
    def fake_audit(path,spec):
        history=[dict(step=step,updates=max(0,step-1000),wall_seconds=1+step/100,
            mean_return=40.,success_rate=1.,training_mean_return=30.,training_success_rate=.8,mean_critic_loss=.1)
            for step in range(0,20001,2000)]
        return dict(history=history,summary=dict(workers=spec['workers'],seed=spec['seed'],
            training_type='NAF / asynchronous / centralized / uniform',steps=20000,updates=19000,
            average_training_episodic_reward=30.,training_success_rate=.8,final_evaluation_return=40.,
            final_evaluation_success_rate=1.,held_out_mean_return=40.,held_out_success_rate=1.,
            training_wall_seconds=201.,last_2000_mean_critic_loss=.1,threshold=dict(step=4000)))
    monkeypatch.setattr(study,'audit',fake_audit)
    for spec in specs:
        path=study.directory(tmp_path,spec);path.mkdir(parents=True)
        rows=fake_audit(path,spec)['history']
        study.write_csv(path/'evaluation.csv',rows)
    study.report(tmp_path)
    for task in ('door','reach3d'):
        assert (tmp_path/'docs'/f'naf-{task}-10-seed-results.md').exists()
        with (tmp_path/f'{task}-success-vs-updates-per-1000-seconds.csv').open() as file:
            points=list(csv.DictReader(file))
        assert len(points)==33 and {r['workers'] for r in points}=={'1','2','4'}
        assert (tmp_path/f'{task}-learning-curves-step.png').stat().st_size>0
    with (tmp_path/'training-results.csv').open() as file:
        assert len(list(csv.DictReader(file)))==60
