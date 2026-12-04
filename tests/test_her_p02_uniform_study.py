import csv
import hashlib
import json
from dataclasses import asdict

import pytest

from ddpg import her_p02_uniform_study as study
from ddpg.agent import Config
from ddpg.her import HERExperiment


def config(seed, workers, strategy):
    return dict(agent=asdict(Config(hidden=128, actor_lr=.001, gamma=.98)),
        experiment=asdict(HERExperiment(task="door",seed=seed,workers=workers,
            replay_strategy=strategy,her_probability=.2,log_sampled_goals=strategy=="her")),
        observation_dim=16,door_reward_version="progress_v2",monitoring_seed_start=10000+1000*seed,
        test_seed_start=100000+1000*seed,transition_queue_chunks=8)


def test_matched_configs_reject_hyperparameter_changes():
    her,uniform=config(0,1,"her"),config(0,1,"uniform")
    study.check_matched_configs(her,uniform)
    uniform["agent"]["actor_lr"] = .01
    with pytest.raises(AssertionError):
        study.check_matched_configs(her,uniform)


def test_prepare_reuses_30_runs_and_plans_only_60_new(tmp_path, monkeypatch):
    old,uniform=tmp_path/"old",tmp_path/"uniform"
    old.mkdir()
    hashes={name:hashlib.sha256((study.WORKSPACE/"ddpg"/name).read_bytes()).hexdigest()
        for name in ("agent.py","tasks.py","parallel.py","her.py","experiment.py")}
    (old/"manifest.json").write_text(json.dumps(dict(source_sha256=hashes)))
    for seed in range(30):
        for w in (1,2,4):
            path=uniform/f"w{w}-seed{seed}"
            path.mkdir(parents=True)
            (path/"config.json").write_text(json.dumps(config(seed,w,"uniform")))
            if seed<10:
                path=old/f"p0.2/w{w}-seed{seed}"
                path.mkdir(parents=True)
                (path/"config.json").write_text(json.dumps(config(seed,w,"her")))
    monkeypatch.setattr(study,"HER_SOURCE",old)
    monkeypatch.setattr(study,"UNIFORM_SOURCE",uniform)
    audited=[]
    monkeypatch.setattr(study,"audit_angles",lambda path: audited.append(path))
    root=tmp_path/"new"
    study.prepare(root)
    manifest=study.read_json(root/"manifest.json")
    assert len(manifest["runs"])==90
    assert len(manifest["run_paths"])==30 and len(audited)==30
    assert manifest["new_runs"]==60
    from ddpg.her_angle_dashboard import snapshot
    live=snapshot(root)
    assert live["seeds"]==list(range(30)) and live["planned_runs"]==90
    assert len(live["groups"])==3 and all(g["planned"]==30 for g in live["groups"])


def test_report_contains_180_policies_and_followup_subset(tmp_path, monkeypatch):
    specs=[asdict(HERExperiment(task="door",seed=s,workers=w,her_probability=.2,log_sampled_goals=True))
        for s in range(30) for w in (1,2,4)]
    (tmp_path/"manifest.json").write_text(json.dumps(dict(runs=specs,run_paths={},uniform_root=str(tmp_path/"uniform"))))
    def fake_load(path, her=False):
        import re
        match=re.search(r"w(\d)-seed(\d+)",str(path))
        w,seed=map(int,match.groups())
        summary=dict(held_out_mean_return=44.,held_out_success_rate=1.,training_wall_seconds=100. if her else 50.,
            threshold=dict(step=4000),last_2000_mean_critic_loss=.1,her_relabeled=128 if her else 0,her_sampled=128)
        history=[dict(step=s,wall_seconds=s/100,mean_return=44.,success_rate=1.,mean_critic_loss=.1) for s in range(0,20001,2000)]
        return dict(summary=summary,config=config(seed,w,"her" if her else "uniform"),history=history,
            tests=[dict(target=None)],path=str(path))
    monkeypatch.setattr(study,"load_run",fake_load)
    report=tmp_path/"comparison.md"
    monkeypatch.setattr(study,"REPORT",report)
    study.report(tmp_path)
    content=report.read_text()
    assert "Follow-up seeds 10-29" in content
    assert "not an independent confirmation" in content
    assert "HER 0.2" in content and "uniform" in content
    with (tmp_path/"run-results.csv").open() as file:
        assert len(list(csv.DictReader(file)))==180
    assert len(study.read_json(tmp_path/"paired-statistics.json"))==30
    assert (tmp_path/"learning-curves-step.png").stat().st_size>0
    assert (tmp_path/"learning-curves-wall_seconds.png").stat().st_size>0
