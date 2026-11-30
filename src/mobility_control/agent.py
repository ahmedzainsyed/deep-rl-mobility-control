"""Double DQN implementation with replay, target network and Huber loss."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import random
from typing import Deque

import numpy as np
import torch
from torch import nn


class QNetwork(nn.Module):
    def __init__(self, observation_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(observation_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


@dataclass
class Transition:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    terminated: bool


class ReplayBuffer:
    def __init__(self, capacity: int, seed: int):
        self.data: Deque[Transition] = deque(maxlen=capacity)
        self.rng = random.Random(seed)

    def add(self, state, action, reward, next_state, terminated):
        self.data.append(Transition(np.asarray(state, dtype=np.float32).copy(), int(action),
                                    float(reward), np.asarray(next_state, dtype=np.float32).copy(),
                                    bool(terminated)))

    def sample(self, batch_size: int):
        batch = self.rng.sample(self.data, batch_size)
        return (
            np.stack([x.state for x in batch]),
            np.asarray([x.action for x in batch], dtype=np.int64),
            np.asarray([x.reward for x in batch], dtype=np.float32),
            np.stack([x.next_state for x in batch]),
            np.asarray([x.terminated for x in batch], dtype=np.float32),
        )

    def __len__(self):
        return len(self.data)


class DoubleDQNAgent:
    def __init__(self, observation_dim: int, action_dim: int, cfg: dict, seed: int,
                 device: str | None = None):
        self.seed = int(seed)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.device = torch.device(device or "cpu")
        hidden = int(cfg.get("hidden_dim", 128))
        self.online = QNetwork(observation_dim, action_dim, hidden).to(self.device)
        self.target = QNetwork(observation_dim, action_dim, hidden).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.AdamW(
            self.online.parameters(), lr=float(cfg.get("learning_rate", 3e-4)), amsgrad=True
        )
        self.replay = ReplayBuffer(int(cfg.get("replay_capacity", 60000)), seed + 100_003)
        self.gamma = float(cfg.get("gamma", 0.99))
        self.batch_size = int(cfg.get("batch_size", 128))
        self.tau = float(cfg.get("target_tau", 0.005))
        self.grad_clip = float(cfg.get("gradient_clip_norm", 10.0))
        self.action_dim = int(action_dim)
        self.loss_history: list[float] = []
        self.gradient_steps = 0

    @torch.no_grad()
    def act(self, observation: np.ndarray, epsilon: float = 0.0) -> int:
        if random.random() < epsilon:
            return random.randrange(self.action_dim)
        x = torch.as_tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)
        return int(self.online(x).argmax(dim=1).item())

    def optimize(self) -> float | None:
        if len(self.replay) < self.batch_size:
            return None
        states, actions, rewards, next_states, terminated = self.replay.sample(self.batch_size)
        s = torch.as_tensor(states, device=self.device)
        a = torch.as_tensor(actions, device=self.device).unsqueeze(1)
        r = torch.as_tensor(rewards, device=self.device)
        ns = torch.as_tensor(next_states, device=self.device)
        done = torch.as_tensor(terminated, device=self.device)

        q_sa = self.online(s).gather(1, a).squeeze(1)
        # Double DQN: online network selects the next action; target evaluates it.
        with torch.no_grad():
            next_actions = self.online(ns).argmax(dim=1, keepdim=True)
            next_q = self.target(ns).gather(1, next_actions).squeeze(1)
            td_target = r + self.gamma * (1.0 - done) * next_q
        loss = nn.functional.smooth_l1_loss(q_sa, td_target)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), self.grad_clip)
        self.optimizer.step()
        with torch.no_grad():
            for target_p, online_p in zip(self.target.parameters(), self.online.parameters()):
                target_p.mul_(1.0 - self.tau).add_(online_p, alpha=self.tau)
        value = float(loss.item())
        self.loss_history.append(value)
        self.gradient_steps += 1
        return value

    def save(self, path, metadata: dict):
        torch.save({
            "model_state_dict": self.online.state_dict(),
            "observation_dim": self.online.layers[0].in_features,
            "action_dim": self.action_dim,
            "hidden_dim": self.online.layers[0].out_features,
            "seed": self.seed,
            "metadata": metadata,
        }, path)

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.online.load_state_dict(checkpoint["model_state_dict"])
        self.target.load_state_dict(self.online.state_dict())
        return checkpoint
