"""DQN training and evaluation with a compact replay buffer."""

from __future__ import annotations

import copy
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from config import (
    BATCH_SIZE,
    EPSILON_END,
    EPSILON_START,
    GAMMA,
    LEARNING_RATE,
    LEARNING_STARTS,
    REPLAY_CAPACITY,
    TARGET_UPDATE_INTERVAL,
)
from src.envs.vehicle_tsp_env import VehicleTSPEnv


@dataclass
class Transition:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool
    next_action_mask: np.ndarray


class ReplayBuffer:
    """Bounded FIFO replay storage with seeded sampling."""

    def __init__(self, capacity: int, seed: int) -> None:
        self._memory: deque[Transition] = deque(maxlen=capacity)
        self._random = random.Random(seed)

    def add(self, transition: Transition) -> None:
        self._memory.append(transition)

    def sample(self, batch_size: int) -> list[Transition]:
        return self._random.sample(self._memory, batch_size)

    def __len__(self) -> int:
        return len(self._memory)


class DQNTrainer:
    """Train and evaluate a DQN policy for one customer-count setting."""

    def __init__(
        self,
        model: nn.Module,
        n_customers: int,
        seed: int,
        learning_rate: float = LEARNING_RATE,
        gamma: float = GAMMA,
        batch_size: int = BATCH_SIZE,
        replay_capacity: int = REPLAY_CAPACITY,
        learning_starts: int = LEARNING_STARTS,
        target_update_interval: int = TARGET_UPDATE_INTERVAL,
        max_episode_steps: int | None = None,
    ) -> None:
        self.device = torch.device("cpu")
        self.model = model.to(self.device)
        self.target_model = copy.deepcopy(self.model).to(self.device)
        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.eval()
        self.n_customers = n_customers
        self.gamma = gamma
        self.batch_size = batch_size
        self.learning_starts = learning_starts
        self.target_update_interval = target_update_interval
        self.replay = ReplayBuffer(replay_capacity, seed)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.loss_fn = nn.SmoothL1Loss()
        self.random = random.Random(seed)
        self.train_steps = 0
        self.max_episode_steps = max_episode_steps

    def train(
        self,
        episodes: int,
        seed: int,
        epsilon_start: float = EPSILON_START,
        epsilon_end: float = EPSILON_END,
    ) -> list[dict[str, float | int]]:
        """Train for a fixed number of episodes and return per-episode metrics."""
        if episodes < 1:
            raise ValueError("episodes must be at least one")
        env = VehicleTSPEnv(
            self.n_customers, max_episode_steps=self.max_episode_steps
        )
        metrics: list[dict[str, float | int]] = []
        for episode in range(episodes):
            obs, _ = env.reset(seed=seed + episode)
            episode_reward = 0.0
            invalid_actions = 0
            epsilon = epsilon_start + (epsilon_end - epsilon_start) * (
                episode / max(episodes - 1, 1)
            )
            done = False
            last_info: dict[str, Any] = {}
            while not done:
                action = self._select_action(obs, epsilon)
                next_obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                invalid_actions += int(info["invalid_action"])
                self.replay.add(
                    Transition(
                        state=obs["nodes"].copy(),
                        action=action,
                        reward=reward,
                        next_state=next_obs["nodes"].copy(),
                        done=done,
                        next_action_mask=next_obs["action_mask"].astype(bool),
                    )
                )
                episode_reward += reward
                obs = next_obs
                last_info = info
                self._optimize()

            completed = bool(last_info.get("completed", False))
            distance = float(last_info.get("distance", 0.0))
            if not completed:
                visited_count = int(obs["nodes"][1:, 2].sum())
                distance += 10.0 * (self.n_customers - visited_count)
            metrics.append(
                {
                    "episode": episode + 1,
                    "epsilon": float(epsilon),
                    "reward": float(episode_reward),
                    "distance": distance,
                    "completed": int(completed),
                    "invalid_actions": invalid_actions,
                }
            )

        return metrics

    @torch.no_grad()
    def evaluate(
        self, city_maps: np.ndarray, seed: int = 0
    ) -> list[dict[str, float | int]]:
        """Evaluate greedily on fixed depot/customer maps."""
        maps = np.asarray(city_maps, dtype=np.float32)
        expected_shape = (self.n_customers + 1, 2)
        if maps.ndim != 3 or maps.shape[1:] != expected_shape:
            raise ValueError(f"city_maps must have shape (count, {expected_shape})")
        env = VehicleTSPEnv(
            self.n_customers, max_episode_steps=self.max_episode_steps
        )
        results: list[dict[str, float | int]] = []
        self.model.eval()
        for map_index, cities in enumerate(maps):
            obs, _ = env.reset(seed=seed + map_index, options={"cities": cities})
            done = False
            invalid_actions = 0
            info: dict[str, Any] = {}
            while not done:
                action = self._select_action(obs, epsilon=0.0)
                obs, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                invalid_actions += int(info["invalid_action"])
            completed = bool(info.get("completed", False))
            distance = float(info.get("distance", 0.0))
            if not completed:
                visited_count = int(obs["nodes"][1:, 2].sum())
                distance += 10.0 * (self.n_customers - visited_count)
            results.append(
                {
                    "map_index": map_index,
                    "distance": distance,
                    "completed": int(completed),
                    "invalid_actions": invalid_actions,
                }
            )
        self.model.train()
        return results

    def save_checkpoint(self, path: str | Path, metadata: dict[str, Any]) -> None:
        """Save CPU weights and metadata in a portable checkpoint."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "metadata": metadata,
            },
            target,
        )

    @torch.no_grad()
    def _select_action(self, obs: dict[str, np.ndarray], epsilon: float) -> int:
        valid_actions = np.flatnonzero(obs["action_mask"])
        if self.random.random() < epsilon:
            if getattr(self.model, "uses_action_mask", False):
                return int(self.random.choice(valid_actions.tolist()))
            return self.random.randrange(self.n_customers)
        state = torch.as_tensor(obs["nodes"], dtype=torch.float32, device=self.device)
        model_state = state.unsqueeze(0) if self.model.is_gnn else state.flatten().unsqueeze(0)
        q_values = self.model(model_state).squeeze(0)
        if getattr(self.model, "uses_action_mask", False):
            mask = torch.as_tensor(obs["action_mask"], dtype=torch.bool)
            q_values = q_values.masked_fill(~mask, -torch.inf)
        return int(torch.argmax(q_values).item())

    def _optimize(self) -> None:
        if len(self.replay) < max(self.batch_size, self.learning_starts):
            return
        transitions = self.replay.sample(self.batch_size)
        states = torch.as_tensor(
            np.stack([item.state for item in transitions]), dtype=torch.float32
        )
        next_states = torch.as_tensor(
            np.stack([item.next_state for item in transitions]), dtype=torch.float32
        )
        if not self.model.is_gnn:
            states = states.flatten(start_dim=1)
            next_states = next_states.flatten(start_dim=1)
        actions = torch.tensor([item.action for item in transitions], dtype=torch.long)
        rewards = torch.tensor(
            [item.reward for item in transitions], dtype=torch.float32
        )
        dones = torch.tensor([item.done for item in transitions], dtype=torch.float32)
        current_q = self.model(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q = self.target_model(next_states)
            if getattr(self.model, "uses_action_mask", False):
                next_mask = torch.as_tensor(
                    np.stack([item.next_action_mask for item in transitions]),
                    dtype=torch.bool,
                )
                no_valid_actions = ~next_mask.any(dim=1)
                next_mask[no_valid_actions, 0] = True
                next_q = next_q.masked_fill(~next_mask, -torch.inf)
            max_next_q = next_q.max(dim=1).values
            targets = rewards + self.gamma * (1.0 - dones) * max_next_q

        loss = self.loss_fn(current_q, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
        self.optimizer.step()
        self.train_steps += 1
        if self.train_steps % self.target_update_interval == 0:
            self.target_model.load_state_dict(self.model.state_dict())
