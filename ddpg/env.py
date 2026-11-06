"""Gymnasium/MuJoCo Reacher with explicit project success metrics."""
import gymnasium as gym
import numpy as np


class ReachMetrics(gym.Wrapper):
    def __init__(self, env, tolerance=0.02):
        super().__init__(env)
        if tolerance <= 0:
            raise ValueError("Success tolerance must be positive")
        self.tolerance = tolerance

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        # Measure the post-step physical state, independent of observation layout.
        robot = self.unwrapped
        distance = float(np.linalg.norm(
            robot.get_body_com("fingertip") - robot.get_body_com("target")))
        info = dict(info, distance=distance, is_success=distance <= self.tolerance)
        return observation, reward, terminated, truncated, info


def make_env(render_mode=None, tolerance=0.02):
    # Keep Gymnasium's reward, dynamics, and 50-step time limit unchanged.
    return ReachMetrics(gym.make("Reacher-v5", render_mode=render_mode), tolerance)
