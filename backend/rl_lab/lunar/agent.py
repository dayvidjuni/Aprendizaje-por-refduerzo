from dataclasses import dataclass, asdict, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DQNConfig:
    algo: str = "dqn"
    episodes: int = 600
    gamma: float = 0.99
    lr: float = 5e-4
    batch_size: int = 128
    buffer_size: int = 100_000
    warmup_steps: int = 1_000
    train_freq: int = 4
    target_update_steps: int = 1_000
    eps_start: float = 1.0
    eps_end: float = 0.01
    eps_decay: float = 0.99
    hidden: tuple = (256, 256)
    grad_clip: float = 10.0
    checkpoints: tuple = (0, 50, 100, 200, 300, 400, 500, 600)
    probe_episodes: int = 10
    probe_seed_base: int = 50_000
    episode_seed_stride: int = 100_000

    def to_dict(self):
        d = asdict(self)
        d["hidden"] = list(self.hidden)
        d["checkpoints"] = list(self.checkpoints)
        return d


class QNetwork(nn.Module):
    def __init__(self, obs_dim=8, n_actions=4, hidden=(256, 256)):
        super().__init__()
        layers = []
        last = obs_dim
        for h in hidden:
            layers += [nn.Linear(last, h), nn.ReLU()]
            last = h
        layers.append(nn.Linear(last, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity, obs_dim=8):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def add(self, obs, action, reward, next_obs, terminated):
        i = self.pos
        self.obs[i] = obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_obs[i] = next_obs
        self.terminated[i] = float(terminated)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, rng):
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.obs[idx]),
            torch.from_numpy(self.actions[idx]),
            torch.from_numpy(self.rewards[idx]),
            torch.from_numpy(self.next_obs[idx]),
            torch.from_numpy(self.terminated[idx]),
        )

    def state_dict(self):
        return {
            "obs": self.obs[: self.size].copy() if self.size < self.capacity else self.obs.copy(),
            "next_obs": self.next_obs[: self.size].copy() if self.size < self.capacity else self.next_obs.copy(),
            "actions": self.actions[: self.size].copy() if self.size < self.capacity else self.actions.copy(),
            "rewards": self.rewards[: self.size].copy() if self.size < self.capacity else self.rewards.copy(),
            "terminated": self.terminated[: self.size].copy() if self.size < self.capacity else self.terminated.copy(),
            "pos": self.pos,
            "size": self.size,
        }

    def load_state_dict(self, d):
        n = len(d["actions"])
        self.obs[:n] = d["obs"]
        self.next_obs[:n] = d["next_obs"]
        self.actions[:n] = d["actions"]
        self.rewards[:n] = d["rewards"]
        self.terminated[:n] = d["terminated"]
        self.pos = d["pos"]
        self.size = d["size"]


def td_target(policy_net, target_net, rewards, next_obs, terminated, gamma, double):
    with torch.no_grad():
        next_q_target = target_net(next_obs)
        if double:
            best_actions = policy_net(next_obs).argmax(dim=1, keepdim=True)
            next_values = next_q_target.gather(1, best_actions).squeeze(1)
        else:
            next_values = next_q_target.max(dim=1).values
        return rewards + gamma * (1.0 - terminated) * next_values


class DQNAgent:
    def __init__(self, config: DQNConfig, seed: int, obs_dim=8, n_actions=4):
        if config.algo not in ("dqn", "ddqn"):
            raise ValueError(config.algo)
        self.cfg = config
        self.double = config.algo == "ddqn"
        self.n_actions = n_actions
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.policy = QNetwork(obs_dim, n_actions, config.hidden)
        self.target = QNetwork(obs_dim, n_actions, config.hidden)
        self.target.load_state_dict(self.policy.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=config.lr)
        self.buffer = ReplayBuffer(config.buffer_size, obs_dim)
        self.total_steps = 0
        self.updates = 0

    def epsilon(self, episode):
        return max(self.cfg.eps_end, self.cfg.eps_start * self.cfg.eps_decay ** episode)

    def q_values(self, obs):
        with torch.no_grad():
            return self.policy(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()

    def act(self, obs, eps):
        q = self.q_values(obs)
        if self.rng.random() < eps:
            return int(self.rng.integers(self.n_actions)), q
        return int(np.argmax(q)), q

    def learn(self):
        obs, actions, rewards, next_obs, terminated = self.buffer.sample(self.cfg.batch_size, self.rng)
        q = self.policy(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        y = td_target(self.policy, self.target, rewards, next_obs, terminated, self.cfg.gamma, self.double)
        loss = F.smooth_l1_loss(q, y)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.grad_clip)
        self.optimizer.step()
        self.updates += 1
        return float(loss.item()), float(q.mean().item()), float(y.mean().item())

    def step(self, obs, action, reward, next_obs, terminated):
        self.buffer.add(obs, action, reward, next_obs, terminated)
        self.total_steps += 1
        out = None
        if self.total_steps >= self.cfg.warmup_steps and self.total_steps % self.cfg.train_freq == 0:
            out = self.learn()
        if self.total_steps % self.cfg.target_update_steps == 0:
            self.target.load_state_dict(self.policy.state_dict())
        return out

    def full_state(self):
        return {
            "policy": self.policy.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "buffer": self.buffer.state_dict(),
            "rng": self.rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
            "total_steps": self.total_steps,
            "updates": self.updates,
        }

    def load_full_state(self, s):
        self.policy.load_state_dict(s["policy"])
        self.target.load_state_dict(s["target"])
        self.optimizer.load_state_dict(s["optimizer"])
        self.buffer.load_state_dict(s["buffer"])
        self.rng.bit_generator.state = s["rng"]
        torch.set_rng_state(s["torch_rng"])
        self.total_steps = s["total_steps"]
        self.updates = s["updates"]


def load_policy(path, hidden=(256, 256)):
    data = torch.load(path, map_location="cpu", weights_only=False)
    net = QNetwork(8, 4, tuple(data.get("hidden", hidden)))
    net.load_state_dict(data["policy"])
    net.eval()
    return net, data
