import csv
import multiprocessing as mp

import numpy as np
import pytest

from ddpg.parallel import ParallelExperiment, train_parallel


@pytest.mark.parametrize("workers", [1, 2, 4])
def test_parallel_budget_shared_replay_and_losses(tmp_path, workers):
    before = {p.pid for p in mp.active_children()}
    settings = ParallelExperiment(workers=workers, steps=641, warmup=128,
        eval_every=320, eval_episodes=1, test_episodes=1, chunk_size=16, worker_timeout=30)
    agent, history, summary = train_parallel(settings, tmp_path / "run")
    assert summary["steps"] == summary["reserved_interactions"] == 641
    assert sum(summary["worker_interactions"]) == 641
    assert summary["updates"] == 513
    assert agent.replay.size == 641  # every collector contributes to this one buffer
    assert [row["step"] for row in history] == [0, 320, 640, 641]
    with (tmp_path / "run" / "transitions.csv").open() as file:
        transitions = list(csv.DictReader(file))
    assert sorted(int(t["ticket"]) for t in transitions) == list(range(641))
    assert all(int(t["policy_lag"]) >= 0 for t in transitions)
    assert all(float(t["queue_delay_seconds"]) >= 0 for t in transitions)
    # The final 41-step chunk of an episode is not reset into replay;
    # truncations are logged separately from the terminal mask.
    for transition, terminal in zip(transitions, agent.replay.terminated[:641, 0]):
        assert terminal == int(transition["terminated"])
    assert any(int(t["truncated"]) for t in transitions)
    with (tmp_path / "run" / "updates.csv").open() as file:
        losses = list(csv.DictReader(file))
    assert len(losses) == 513
    assert np.isfinite([float(row["critic_loss"]) for row in losses]).all()
    assert summary["training_wall_seconds"] <= summary["total_wall_seconds"]
    assert not ({p.pid for p in mp.active_children()} - before)


def test_parallel_validation_and_overwrite_protection(tmp_path):
    with pytest.raises(ValueError, match="workers"):
        train_parallel(ParallelExperiment(workers=3), tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()
    with pytest.raises(FileExistsError):
        train_parallel(output=tmp_path)


def test_parallel_failure_cleans_up_workers(tmp_path):
    before = {p.pid for p in mp.active_children()}
    def fail(history, agent):
        raise RuntimeError("monitor failed")
    with pytest.raises(RuntimeError, match="monitor failed"):
        train_parallel(ParallelExperiment(workers=2, steps=10, eval_episodes=1),
                       tmp_path / "failed", fail)
    assert not ({p.pid for p in mp.active_children()} - before)
    assert (tmp_path / "failed" / "failure.json").exists()
    assert not (tmp_path / "failed" / "summary.json").exists()
