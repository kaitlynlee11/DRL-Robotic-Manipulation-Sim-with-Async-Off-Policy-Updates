import json

import numpy as np
import pytest

from ddpg.experiment import Experiment, train_experiment
from ddpg.tasks import CartesianTask


@pytest.mark.parametrize("task", ["reach3d", "door"])
def test_task_seeding_and_bounded_observations(task):
    env = CartesianTask(task, horizon=3)
    try:
        obs, info = env.reset(seed=42)
        repeated, repeat_info = env.reset(seed=42)
        np.testing.assert_array_equal(obs, repeated)
        assert info["target"] == repeat_info["target"]
        assert env.observation_space.contains(obs)
        for step in range(3):
            obs, reward, terminated, truncated, _ = env.step(np.zeros(3))
            assert np.isfinite(reward) and env.observation_space.contains(obs)
            assert not terminated
            assert truncated == (step == 2)
    finally:
        env.close()


def test_reach_success_requires_five_consecutive_steps():
    env = CartesianTask()
    try:
        env.reset(seed=0)
        env.target = env.data.qpos[:3].copy()
        for i in range(5):
            _, _, terminated, _, info = env.step(np.zeros(3))
            assert info["is_success"] == (i == 4)
            assert terminated == (i == 4)
    finally:
        env.close()


def test_door_is_unactuated_and_opens_only_through_contact():
    env = CartesianTask("door")
    try:
        env.reset(seed=0)
        assert env.model.nu == 3 and env.model.nq == 4
        assert all(env.model.actuator_trnid[:, 0] != env.model.joint("hinge").id)
        for _ in range(15):
            env.step(np.zeros(3))
        assert abs(env.data.qpos[3]) < 1e-6
        # Physics feasibility check, not a controller used for learning or evaluation.
        for _ in range(60):
            _, _, terminated, truncated, info = env.step(np.array([0, 1, 0]))
            if terminated or truncated:
                break
        assert info["door_angle"] > 0.2
    finally:
        env.close()


def test_experiment_artifacts_and_early_stop(tmp_path):
    directory = tmp_path / "run"
    calls = []
    _, history, summary = train_experiment(
        Experiment(steps=4, warmup=0, eval_every=2, eval_episodes=1, test_episodes=1),
        directory, on_evaluation=lambda rows, agent: calls.append(rows[-1]["step"]))
    assert calls == [0, 2, 4]
    assert summary["updates"] == 0  # replay has not reached the batch size
    assert summary["status"] == "budget_exhausted"
    assert (directory / "checkpoint.pt").is_file()
    assert json.loads((directory / "summary.json").read_text()) == summary
    assert history[-1]["training_seconds"] <= history[-1]["wall_seconds"]
    with pytest.raises(FileExistsError):
        train_experiment(output=directory)
    _, _, stopped = train_experiment(
        Experiment(steps=4, eval_episodes=1, test_episodes=1), tmp_path / "stopped",
        stop_requested=lambda: True)
    assert stopped["status"] == "interrupted" and stopped["step"] == 0


def test_failed_callback_does_not_report_success(tmp_path):
    def fail(*args):
        raise RuntimeError("callback failed")
    with pytest.raises(RuntimeError, match="callback failed"):
        train_experiment(Experiment(steps=1, eval_episodes=1, test_episodes=1), tmp_path / "failed", fail)
    assert (tmp_path / "failed" / "failure.json").exists()
    assert not (tmp_path / "failed" / "summary.json").exists()
