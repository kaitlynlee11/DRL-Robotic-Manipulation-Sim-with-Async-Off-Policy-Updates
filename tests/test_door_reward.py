import numpy as np

from ddpg.tasks import CartesianTask, door_progress_reward


def test_partial_opening_and_waiting_are_costly():
    for angle in (0.0, 0.3, 0.7, np.pi / 4):
        reward, _ = door_progress_reward(angle, angle, 0.1, 0.1, np.zeros(3), False)
        assert reward < 0
    opening, _ = door_progress_reward(0.1, 0.2, 0.1, 0.1, np.zeros(3), False)
    closing, _ = door_progress_reward(0.2, 0.1, 0.1, 0.1, np.zeros(3), False)
    assert opening > 0 > closing


def test_completion_beats_lingering_and_faster_completion_is_better():
    def discounted_trace(angles, finish):
        total = 0.0
        for step, (before, after) in enumerate(zip(angles, angles[1:])):
            reward, _ = door_progress_reward(before, after, 0.0, 0.0, np.zeros(3),
                                              finish and step == len(angles) - 2)
            total += 0.98**step * reward
        return total
    fast = [0.0, 0.3, 0.6] + [np.pi / 4]*5
    slow = [0.0]*20 + fast
    lingering = [0.0] + [0.7]*100
    assert discounted_trace(fast, True) > discounted_trace(slow, True) > discounted_trace(lingering, False)
    assert discounted_trace([0, 0.5, 0, 0.5, 0], False) < 0


def test_door_reward_components_match_returned_reward():
    env = CartesianTask("door")
    try:
        env.reset(seed=0)
        _, reward, _, _, info = env.step(np.zeros(3))
        assert reward < 0
        np.testing.assert_allclose(reward, sum(info[k] for k in
            ("reward_progress", "reward_time", "reward_control", "reward_completion")))
        assert info["reward_completion"] == 0
    finally:
        env.close()
