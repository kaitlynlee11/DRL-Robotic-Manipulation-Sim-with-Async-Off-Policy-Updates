import numpy as np
import pytest

from ddpg.her import GoalTask, HERReplayBuffer, HERExperiment, relabel_transition
from ddpg.parallel import train_parallel


@pytest.mark.parametrize("task", ["reach3d", "door"])
def test_original_goal_recompute_matches_real_reward_and_dwell(task):
    env = GoalTask(task)
    try:
        obs, _ = env.reset(seed=5)
        history, actions = [obs], []
        for i in range(30):
            action = np.array([0, 1, 0], np.float32)
            next_obs, reward, term, trunc, _ = env.step(action)
            actions.append(action)
            history.append(next_obs)
            goal = obs[6:9] if task == "reach3d" else np.pi / 4
            relabeled = relabel_transition(task, history, actions, i, goal)
            assert relabeled is not None
            np.testing.assert_allclose(relabeled[0], obs, atol=1e-6)
            np.testing.assert_allclose(relabeled[3], next_obs, atol=1e-6)
            np.testing.assert_allclose(relabeled[2], reward, atol=3e-6)
            assert relabeled[4] == term
            obs = next_obs
            if term or trunc:
                break
    finally:
        env.close()


def test_hindsight_dwell_and_earlier_virtual_terminal():
    history = [np.zeros(15, np.float32) for _ in range(7)]
    actions = [np.zeros(3, np.float32) for _ in range(6)]
    goal = np.zeros(3)
    fourth = relabel_transition("reach3d", history, actions, 3, goal)
    fifth = relabel_transition("reach3d", history, actions, 4, goal)
    assert fourth[4] == 0 and fifth[4] == 1
    assert fifth[0][-1] == pytest.approx(0.8) and fifth[3][-1] == 1
    assert relabel_transition("reach3d", history, actions, 5, goal) is None


def test_hindsight_recomputes_door_goal_potential_and_terminal():
    history = [np.zeros(16, np.float32) for _ in range(6)]
    for state in history[1:]:
        state[12] = 0.4  # Meets hindsight goal, below actual 45-degree goal.
    result = relabel_transition("door", history, [np.zeros(3)]*5, 4, 0.3)
    assert result[4] == 1
    assert result[2] == pytest.approx(39.9)
    assert result[0][-2] == pytest.approx(0.3)


def test_replay_worker_isolation_capacity_and_real_terminal_override():
    replay = HERReplayBuffer(15, 3, 12, 0, "reach3d", probability=1)
    for i in range(20):
        worker = i % 2
        obs, next_obs = np.zeros(15, np.float32), np.zeros(15, np.float32)
        obs[0] = worker * 10 + i
        next_obs[0] = obs[0] + 1
        replay.add_for_worker(worker, obs, np.zeros(3), -1, next_obs, True, False)
    assert replay.size == 12
    batch = replay.sample(12, "cpu")
    # Every stored context is its own 1-step episode: goal must be its own next position.
    np.testing.assert_allclose(batch[3][:, 6:9], batch[3][:, :3])
    assert not batch[4].any()  # Original terminal is replaced by hindsight's 1-of-5 dwell.
    assert replay.relabeled == replay.sampled == 12


@pytest.mark.parametrize("task", ["reach3d", "door"])
@pytest.mark.parametrize("strategy", ["uniform", "her"])
def test_parallel_goal_conditioned_smoke(tmp_path, task, strategy):
    settings = HERExperiment(workers=2, task=task, replay_strategy=strategy,
        steps=256, warmup=128, eval_every=128, eval_episodes=1, test_episodes=1)
    agent, _, result = train_parallel(settings, tmp_path / "run")
    assert result["steps"] == 256 and result["updates"] == 128
    assert agent.obs_dim == (15 if task == "reach3d" else 16)
    assert result["her_sampled"] == (128 * 128 if strategy == "her" else 0)
    if strategy == "her":
        assert 0 < result["her_relabeled"] <= result["her_sampled"]
