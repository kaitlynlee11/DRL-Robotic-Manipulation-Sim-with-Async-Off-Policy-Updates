"""Model-free normalized advantage functions (NAF), with uniform replay.

Q(s,a) = V(s) - 1/2 (a-mu(s))^T L(s)L(s)^T (a-mu(s)).
The bounded mean mu is the analytic greedy action. All three branches are
trained together by one Bellman regression optimizer, with no actor loss.
Reference: Gu et al., https://arxiv.org/abs/1603.00748, Section 4.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from .agent import Actor, ReplayBuffer, mlp
from .parallel import ParallelExperiment


@dataclass
class NAFConfig:
    hidden: int = 128
    learning_rate: float = .001
    gamma: float = .98
    tau: float = .005
    capacity: int = 100_000
    batch_size: int = 128
    log_diagonal_clip: float = 5.0
    gradient_norm_clip: float = 10.0


@dataclass
class NAFExperiment(ParallelExperiment):
    algorithm: str = "naf"
    replay_strategy: str = "uniform"
    goal_conditioned: bool = True

    def validate(self):
        super().validate()
        if self.algorithm != "naf" or self.replay_strategy != "uniform" or not self.goal_conditioned:
            raise ValueError("NAF study requires uniform replay and goal-conditioned observations")


class NAFNetwork(nn.Module):
    def __init__(self, obs_dim, low, high, hidden=128, log_diagonal_clip=5.):
        super().__init__()
        low, high = np.asarray(low,np.float32), np.asarray(high,np.float32)
        self.actor = Actor(obs_dim, low, high, hidden)  # Greedy mean branch, no policy optimizer.
        self.value = mlp(obs_dim, 1, hidden)
        self.action_dim = len(low)
        self.precision = mlp(obs_dim, self.action_dim*(self.action_dim+1)//2, hidden)
        self.log_diagonal_clip = log_diagonal_clip
        rows, cols = torch.tril_indices(self.action_dim, self.action_dim)
        self.register_buffer("rows", rows, persistent=False)
        self.register_buffer("cols", cols, persistent=False)
        # Start with an identity quadratic, avoiding extreme initial curvature.
        nn.init.zeros_(self.precision[-1].weight)
        nn.init.zeros_(self.precision[-1].bias)

    def cholesky(self, observations):
        raw = self.precision(observations)
        values = torch.where(self.rows == self.cols,
            raw.clamp(-self.log_diagonal_clip, self.log_diagonal_clip).exp(), raw)
        matrix = raw.new_zeros((*raw.shape[:-1], self.action_dim, self.action_dim))
        matrix[..., self.rows, self.cols] = values
        return matrix

    def forward(self, observations, actions):
        delta = (actions-self.actor(observations)).unsqueeze(-1)
        projected = self.cholesky(observations).transpose(-1,-2) @ delta
        advantage = -.5 * projected.square().sum(dim=(-2,-1)).unsqueeze(-1)
        return self.value(observations) + advantage


class NAF:
    def __init__(self, obs_dim, low, high, config=None, seed=0, device="cpu"):
        self.config = config or NAFConfig()
        c = self.config
        if not 0 <= c.gamma <= 1 or not 0 < c.tau <= 1:
            raise ValueError("Invalid discount or target update rate")
        if min(c.hidden,c.batch_size,c.log_diagonal_clip,c.gradient_norm_clip,c.learning_rate) <= 0 or c.capacity < c.batch_size:
            raise ValueError("Invalid NAF architecture, replay or optimizer settings")
        self.low, self.high = np.asarray(low,np.float32), np.asarray(high,np.float32)
        if self.low.shape != self.high.shape or np.any(self.low >= self.high):
            raise ValueError("Invalid action bounds")
        torch.manual_seed(seed)
        self.device, self.obs_dim = torch.device(device), obs_dim
        self.network = NAFNetwork(obs_dim,self.low,self.high,c.hidden,c.log_diagonal_clip).to(self.device)
        self.target = deepcopy(self.network).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.network.parameters(),lr=c.learning_rate)
        self.replay = ReplayBuffer(obs_dim,len(low),c.capacity,seed)
        self.rng = np.random.default_rng(seed)

    @property
    def actor(self):
        # The collector architecture matches this mean branch exactly.
        return self.network.actor

    @torch.no_grad()
    def act(self, observation, noise_std=0.):
        obs = torch.as_tensor(observation,dtype=torch.float32,device=self.device)
        action = self.actor(obs).cpu().numpy()
        noise = self.rng.normal(size=action.shape)*noise_std*(self.high-self.low)/2
        return np.clip(action+noise,self.low,self.high).astype(np.float32)

    def update(self):
        c = self.config
        obs,action,reward,next_obs,terminated = self.replay.sample(c.batch_size,self.device)
        with torch.no_grad():
            # max_a Q_target(s',a) = V_target(s'); timeouts bootstrap.
            target = reward+c.gamma*(1-terminated)*self.target.value(next_obs)
        loss = nn.functional.mse_loss(self.network(obs,action),target)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(),c.gradient_norm_clip,error_if_nonfinite=True)
        self.optimizer.step()
        with torch.no_grad():
            for online,target_parameter in zip(self.network.parameters(),self.target.parameters()):
                target_parameter.lerp_(online,c.tau)
        # Shared log schema: actor_loss is blank because NAF has no actor objective.
        return None,float(loss.detach())

    def save(self,path):
        torch.save(dict(algorithm="naf",config=asdict(self.config),obs_dim=self.obs_dim,
            low=self.low.tolist(),high=self.high.tolist(),network=self.network.state_dict(),
            target=self.target.state_dict(),optimizer=self.optimizer.state_dict()),path)

    @classmethod
    def load(cls,path,device="cpu"):
        state = torch.load(path,map_location=device,weights_only=True)
        if state.get("algorithm") != "naf":
            raise ValueError("Checkpoint is not a NAF policy")
        agent = cls(state["obs_dim"],state["low"],state["high"],NAFConfig(**state["config"]),device=device)
        for name in ("network","target","optimizer"):
            getattr(agent,name).load_state_dict(state[name])
        return agent
