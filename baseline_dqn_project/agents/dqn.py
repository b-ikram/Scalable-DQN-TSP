"""DQN and action-masked DQN agents, sized for a fixed number of cities."""
from __future__ import annotations

import random
import numpy as np
import torch
from torch import nn
from .replay_buffer import ReplayBuffer
from algorithms.action_masking import masked_argmax


def encode_observation(obs):
    n = len(obs["visited"])
    current = np.zeros(n, dtype=np.float32)
    current[int(obs["current_city"])] = 1.0
    return np.concatenate((np.asarray(obs["coordinates"], dtype=np.float32).reshape(-1), current,
                           np.asarray(obs["visited"], dtype=np.float32)))


class QNetwork(nn.Module):
    def __init__(self, input_dim, n_actions, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(),
                                 nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
                                 nn.Linear(hidden_dim, n_actions))

    def forward(self, x):
        return self.net(x)


class DQNAgent:
    def __init__(self, num_cities, hidden_dim=256, learning_rate=1e-3, gamma=.99,
                 batch_size=64, replay_capacity=50_000, target_update=250,
                 action_masking=False, device=None):
        self.num_cities = num_cities
        self.action_masking = action_masking
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        input_dim = 4 * num_cities
        self.policy = QNetwork(input_dim, num_cities, hidden_dim).to(self.device)
        self.target = QNetwork(input_dim, num_cities, hidden_dim).to(self.device)
        self.target.load_state_dict(self.policy.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=learning_rate)
        self.replay = ReplayBuffer(replay_capacity)
        self.gamma, self.batch_size, self.target_update = gamma, batch_size, target_update
        self.updates = 0

    def act(self, obs, epsilon=0.0):
        state = encode_observation(obs)
        valid = np.asarray(obs["visited"]) == 0
        if random.random() < epsilon:
            candidates = np.flatnonzero(valid) if self.action_masking else np.arange(self.num_cities)
            return int(random.choice(candidates.tolist()))
        with torch.no_grad():
            q = self.policy(torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0))[0].cpu().numpy()
        return masked_argmax(q, valid) if self.action_masking else int(q.argmax())

    def remember(self, obs, action, reward, next_obs, done):
        self.replay.push(encode_observation(obs), action, reward, encode_observation(next_obs), done,
                         np.asarray(next_obs["visited"]) == 0)

    def learn(self):
        if len(self.replay) < self.batch_size:
            return None
        batch = self.replay.sample(self.batch_size)
        states, actions, rewards, next_states, dones, masks = zip(*batch)
        states = torch.as_tensor(np.asarray(states), dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(actions, dtype=torch.long, device=self.device).unsqueeze(1)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        next_states = torch.as_tensor(np.asarray(next_states), dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(dones, dtype=torch.float32, device=self.device)
        q = self.policy(states).gather(1, actions).squeeze(1)
        with torch.no_grad():
            next_q = self.target(next_states)
            if self.action_masking:
                valid = torch.as_tensor(np.asarray(masks), dtype=torch.bool, device=self.device)
                next_q = next_q.masked_fill(~valid, -1e9)
                next_q = torch.where(valid.any(dim=1, keepdim=True), next_q, torch.zeros_like(next_q))
            targets = rewards + self.gamma * (1.0 - dones) * next_q.max(dim=1).values
        loss = nn.functional.smooth_l1_loss(q, targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), 10.0)
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.target_update == 0:
            self.target.load_state_dict(self.policy.state_dict())
        return float(loss.item())

    def parameter_count(self):
        return sum(p.numel() for p in self.policy.parameters() if p.requires_grad)
