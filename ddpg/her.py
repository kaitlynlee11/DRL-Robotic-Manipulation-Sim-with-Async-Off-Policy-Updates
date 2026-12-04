"""Goal-conditioned future HER with episode-history-correct dwell success."""
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch

from .agent import ReplayBuffer
from .parallel import ParallelExperiment
from .tasks import CartesianTask


@dataclass
class HERExperiment(ParallelExperiment):
    replay_strategy: str = "her"
    goal_conditioned: bool = True
    her_probability: float = 0.8
    log_sampled_goals: bool = False

    def validate(self):
        super().validate()
        if self.replay_strategy not in ("uniform", "her") or not self.goal_conditioned:
            raise ValueError("Matched study requires goal-conditioned uniform or HER replay")
        if not 0 <= self.her_probability <= 1:
            raise ValueError("HER probability must be in [0, 1]")


class GoalTask(gym.Wrapper):
    """Original physical task/reward; append desired angle and dwell state."""
    def __init__(self, task):
        super().__init__(CartesianTask(task))
        self.task = task
        self.horizon = self.env.horizon
        self.observation_space = gym.spaces.Box(-np.inf, np.inf,
            (15 if task == "reach3d" else 16,), np.float32)

    def augment(self, obs):
        extras = [min(self.env.hold, 5) / 5]
        if self.task == "door":
            extras.insert(0, self.env.open_angle)
        return np.concatenate((obs, extras)).astype(np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self.augment(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self.augment(obs), reward, terminated, truncated, info


def relabel_transition(task, observations, actions, index, goal):
    """Recompute both observations, reward and terminal flag under one goal.

    Observations are the received prefix from a single worker's single episode.
    Reject transitions occurring after that counterfactual episode terminated.
    Original-goal termination is NOT copied into the relabeled target.
    """
    history = np.asarray(observations[:index + 2], dtype=np.float32)
    if task == "reach3d":
        goal = np.asarray(goal, dtype=np.float32)
        reached = np.linalg.norm(history[1:, :3] - goal, axis=1) <= 0.025
    else:
        goal = float(goal)
        if goal <= 0:
            raise ValueError("Door goal must be positive")
        reached = history[1:, 12] >= goal
    # A convolution locates the FIRST five-step dwell, including earlier steps.
    runs = np.convolve(reached.astype(int), np.ones(5, dtype=int), mode="valid") if len(reached) >= 5 else np.array([])
    terminals = np.flatnonzero(runs == 5) + 4
    if len(terminals) and terminals[0] < index:
        return None
    def hold_before(count):
        n = 0
        for value in reached[:count][::-1]:
            if not value:
                break
            n += 1
            if n == 5:
                break
        return n
    old_hold, hold = hold_before(index), hold_before(index + 1)
    success = hold >= 5
    obs, next_obs = history[-2].copy(), history[-1].copy()
    obs[-1], next_obs[-1] = old_hold / 5, hold / 5
    action = np.asarray(actions[index])
    if task == "reach3d":
        for state in (obs, next_obs):
            state[6:9] = goal
            state[9:12] = goal - state[:3]
        distance = np.linalg.norm(next_obs[:3] - goal)
        reward = -5 * distance - 0.01 * float(action @ action) + (5 if success else 0)
    else:
        obs[-2] = next_obs[-2] = goal
        def potential(state):
            return 10 * np.clip(state[12] / goal, 0, 1) - 2 * np.clip(np.linalg.norm(state[9:12]), 0, 1)
        reward = 0.98 * (0 if success else potential(next_obs)) - potential(obs)
        reward += -0.1 - 0.01 * float(action @ action) + (50 if success else 0)
    return obs, action.copy(), float(reward), next_obs, float(success)


class HERReplayBuffer(ReplayBuffer):
    """Capacity counts REAL transitions; hindsight is generated at sampling time.

    Future goals come only from the sampled transition's same received episode
    prefix (never another worker/reset). Partial episodes can contribute valid
    future states already received. No hindsight data creates extra interactions
    or optimizer steps. Ring slots retain their episode context until evicted.
    """
    def __init__(self, obs_dim, act_dim, capacity, seed, task, probability=0.8):
        super().__init__(obs_dim, act_dim, capacity, seed)
        self.context = [None] * capacity
        self.active = {}
        self.her_rng = np.random.default_rng(seed + 50_000_003)
        self.task, self.probability = task, probability
        self.sampled = self.relabeled = self.rejected = 0
        self.goal_log = None
        self.sample_calls = 0

    # One record per minibatch row, including unchanged original-goal samples.
    goal_log_dtype = np.dtype([("update", "<u4"), ("candidate_angle", "<f4"),
                               ("used_angle", "<f4"), ("status", "u1")])

    def start_goal_log(self, path):
        if self.task != "door":
            raise ValueError("Angle logging requires the door task")
        self.goal_log = open(path, "xb", buffering=1024 * 1024)

    def close_goal_log(self):
        if self.goal_log is not None:
            self.goal_log.close()
            self.goal_log = None

    def add_for_worker(self, worker, obs, action, reward, next_obs, terminated, truncated):
        if worker not in self.active:
            self.active[worker] = dict(observations=[np.array(obs, copy=True)], actions=[])
        episode = self.active[worker]
        index = len(episode["actions"])
        episode["observations"].append(np.array(next_obs, copy=True))
        episode["actions"].append(np.array(action, copy=True))
        slot = self.position
        super().add(obs, action, reward, next_obs, terminated)
        self.context[slot] = episode, index
        if terminated or truncated:
            del self.active[worker]

    def sample(self, batch_size, device):
        if self.size < batch_size:
            raise ValueError("Not enough real transitions")
        indices = self.rng.choice(self.size, batch_size, replace=False)
        batch = [array[indices].copy() for array in
                 (self.obs, self.actions, self.rewards, self.next_obs, self.terminated)]
        self.sample_calls += 1
        logged = None
        if self.goal_log is not None:
            logged = np.zeros(batch_size, dtype=self.goal_log_dtype)
            logged["update"] = self.sample_calls
            logged["candidate_angle"] = np.nan
            logged["used_angle"] = batch[0][:, -2]
        for row, slot in enumerate(indices):
            self.sampled += 1
            if self.her_rng.random() >= self.probability:
                continue
            episode, index = self.context[slot]
            observations = episode["observations"]
            future = int(self.her_rng.integers(index + 1, len(observations)))
            goal = observations[future][:3] if self.task == "reach3d" else float(observations[future][12])
            if logged is not None:
                logged["candidate_angle"][row] = goal
            if self.task == "door" and goal < 0.05:
                if logged is not None:
                    logged["status"][row] = 2
                self.rejected += 1
                continue
            replacement = relabel_transition(self.task, observations, episode["actions"], index, goal)
            if replacement is None:
                if logged is not None:
                    logged["status"][row] = 3
                self.rejected += 1
                continue
            for array, value in zip(batch, replacement):
                array[row] = value
            self.relabeled += 1
            if logged is not None:
                logged["status"][row] = 1
                logged["used_angle"][row] = goal
        if logged is not None:
            self.goal_log.write(logged.tobytes())
        return tuple(torch.as_tensor(array, device=device) for array in batch)
