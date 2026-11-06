"""DDPG: uniform replay, deterministic actor, critic, and Polyak targets."""
from copy import deepcopy
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn


@dataclass
class Config:
    hidden: int = 256
    actor_lr: float = 1e-4
    critic_lr: float = 1e-3
    gamma: float = 0.99
    tau: float = 0.005
    capacity: int = 100_000
    batch_size: int = 128


def mlp(inputs, outputs, hidden):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, outputs))


class Actor(nn.Module):
    def __init__(self, obs_dim, low, high, hidden):
        super().__init__()
        self.net = mlp(obs_dim, len(low), hidden)
        self.register_buffer("scale", torch.as_tensor((high - low) / 2, dtype=torch.float32))
        self.register_buffer("bias", torch.as_tensor((high + low) / 2, dtype=torch.float32))

    def forward(self, observation):
        return self.bias + self.scale * torch.tanh(self.net(observation))


class ReplayBuffer:
    def __init__(self, obs_dim, act_dim, capacity, seed):
        if capacity < 1:
            raise ValueError("Replay capacity must be positive")
        self.obs = np.empty((capacity, obs_dim), np.float32)
        self.next_obs = np.empty_like(self.obs)
        self.actions = np.empty((capacity, act_dim), np.float32)
        self.rewards = np.empty((capacity, 1), np.float32)
        self.terminated = np.empty((capacity, 1), np.float32)
        self.capacity, self.size, self.position = capacity, 0, 0
        self.rng = np.random.default_rng(seed)

    def add(self, obs, action, reward, next_obs, terminated):
        i = self.position
        self.obs[i], self.actions[i] = obs, action
        self.rewards[i], self.next_obs[i], self.terminated[i] = reward, next_obs, terminated
        self.position = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, device):
        if self.size < batch_size:
            raise ValueError("Not enough transitions for a minibatch")
        indices = self.rng.choice(self.size, batch_size, replace=False)
        return tuple(torch.as_tensor(a[indices], device=device) for a in
                     (self.obs, self.actions, self.rewards, self.next_obs, self.terminated))


class DDPG:
    def __init__(self, obs_dim, low, high, config=None, seed=0, device="cpu"):
        self.config = config or Config()
        c = self.config
        if not 0 <= c.gamma <= 1 or not 0 < c.tau <= 1:
            raise ValueError("Invalid discount or target update rate")
        if c.batch_size < 1 or c.capacity < c.batch_size or c.hidden < 1:
            raise ValueError("Invalid network or replay dimensions")
        torch.manual_seed(seed)
        self.device = torch.device(device)
        self.low, self.high = np.asarray(low, np.float32), np.asarray(high, np.float32)
        self.actor = Actor(obs_dim, self.low, self.high, c.hidden).to(self.device)
        self.critic = mlp(obs_dim + len(low), 1, c.hidden).to(self.device)
        self.actor_target = deepcopy(self.actor).requires_grad_(False)
        self.critic_target = deepcopy(self.critic).requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=c.actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=c.critic_lr)
        self.replay = ReplayBuffer(obs_dim, len(low), c.capacity, seed)
        self.rng = np.random.default_rng(seed)
        self.obs_dim = obs_dim

    @torch.no_grad()
    def act(self, observation, noise_std=0.0):
        observation = torch.as_tensor(observation, dtype=torch.float32, device=self.device)
        action = self.actor(observation).cpu().numpy()
        noise = self.rng.normal(size=action.shape) * noise_std * (self.high - self.low) / 2
        return np.clip(action + noise, self.low, self.high).astype(np.float32)

    def update(self):
        c = self.config
        obs, actions, rewards, next_obs, terminated = self.replay.sample(c.batch_size, self.device)
        with torch.no_grad():
            next_actions = self.actor_target(next_obs)
            target = rewards + c.gamma * (1 - terminated) * self.critic_target(
                torch.cat((next_obs, next_actions), dim=-1))
        critic_loss = nn.functional.mse_loss(self.critic(torch.cat((obs, actions), -1)), target)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()
        self.critic.requires_grad_(False)
        actor_loss = -self.critic(torch.cat((obs, self.actor(obs)), -1)).mean()
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()
        self.critic.requires_grad_(True)
        with torch.no_grad():
            for online, target_net in ((self.actor, self.actor_target), (self.critic, self.critic_target)):
                for parameter, target_parameter in zip(online.parameters(), target_net.parameters()):
                    target_parameter.lerp_(parameter, c.tau)
        return float(actor_loss.detach()), float(critic_loss.detach())

    def save(self, path):
        # Model/optimizer checkpoint for evaluation; replay and RNG state are not saved.
        torch.save(dict(config=asdict(self.config), obs_dim=self.obs_dim,
                        low=self.low.tolist(), high=self.high.tolist(),
                        actor=self.actor.state_dict(), critic=self.critic.state_dict(),
                        actor_target=self.actor_target.state_dict(), critic_target=self.critic_target.state_dict(),
                        actor_optimizer=self.actor_optimizer.state_dict(),
                        critic_optimizer=self.critic_optimizer.state_dict()), path)

    @classmethod
    def load(cls, path, device="cpu"):
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        agent = cls(checkpoint["obs_dim"], checkpoint["low"], checkpoint["high"],
                    Config(**checkpoint["config"]), device=device)
        for name in ("actor", "critic", "actor_target", "critic_target", "actor_optimizer", "critic_optimizer"):
            getattr(agent, name).load_state_dict(checkpoint[name])
        return agent
