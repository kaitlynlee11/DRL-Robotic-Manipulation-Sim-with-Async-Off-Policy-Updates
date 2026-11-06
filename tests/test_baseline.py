import numpy as np
import torch

from ddpg.agent import Config, DDPG, ReplayBuffer
from ddpg.env import make_env
from ddpg.train import evaluate


def test_reacher_seed_and_time_limit():
    env = make_env()
    try:
        obs, _ = env.reset(seed=7)
        repeated, _ = env.reset(seed=7)
        np.testing.assert_array_equal(obs, repeated)
        assert env.observation_space.contains(obs)
        for i in range(50):
            obs, reward, terminated, truncated, info = env.step(np.zeros(2, np.float32))
            assert np.isfinite(reward) and info["distance"] >= 0
            assert not terminated
            assert truncated == (i == 49)
            assert info["is_success"] == (info["distance"] <= 0.02)
    finally:
        env.close()


def test_replay_wraparound_preserves_terminal_flags():
    replay = ReplayBuffer(1, 1, 2, 0)
    for i in range(3):
        replay.add([i], [0], i, [i + 1], i == 2)
    obs, _, _, next_obs, terminal = replay.sample(2, "cpu")
    assert set(obs.flatten().tolist()) == {1, 2}
    torch.testing.assert_close(next_obs, obs + 1)
    torch.testing.assert_close(terminal, (obs == 2).float())


def test_update_and_checkpoint(tmp_path):
    torch.set_num_threads(1)
    env = make_env()
    try:
        agent = DDPG(env.observation_space.shape[0], env.action_space.low,
                     env.action_space.high, Config(hidden=32, batch_size=4, capacity=16))
        obs, _ = env.reset(seed=0)
        for _ in range(8):
            action = agent.act(obs, 0.1)
            assert env.action_space.contains(action)
            next_obs, reward, terminated, _, _ = env.step(action)
            agent.replay.add(obs, action, reward, next_obs, terminated)
            obs = next_obs
        before = [p.detach().clone() for p in agent.actor.parameters()]
        target_before = [p.detach().clone() for p in agent.actor_target.parameters()]
        losses = agent.update()
        assert np.isfinite(losses).all()
        assert any(not torch.equal(old, new) for old, new in zip(before, agent.actor.parameters()))
        assert all(p.grad is None for p in agent.actor_target.parameters())
        for old, online, target in zip(target_before, agent.actor.parameters(), agent.actor_target.parameters()):
            torch.testing.assert_close(target, (1 - agent.config.tau) * old + agent.config.tau * online)
        agent.save(tmp_path / "model.pt")
        restored = DDPG.load(tmp_path / "model.pt")
        np.testing.assert_array_equal(agent.act(obs), restored.act(obs))
        metrics = evaluate(restored, env, 2, 100)
        assert 0 <= metrics["success_rate"] <= 1
    finally:
        env.close()
