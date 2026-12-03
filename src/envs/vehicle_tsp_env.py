"""A small Gymnasium environment for single-vehicle Euclidean TSP tours."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class VehicleTSPEnv(gym.Env):
    """Visit each customer once, then return to the depot.

    The depot is node zero and ``n_customers`` is the number of delivery
    locations, not including the depot. Actions are customer indices in
    ``[0, n_customers)``. Re-selecting a visited customer incurs a penalty and
    leaves the route unchanged, allowing unmasked policies to learn from it.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        n_customers: int = 10,
        seed: int | None = None,
        invalid_action_penalty: float = 3.0,
        max_episode_steps: int | None = None,
    ) -> None:
        super().__init__()
        if n_customers < 1:
            raise ValueError("n_customers must be at least one")
        self.n_customers = int(n_customers)
        self.invalid_action_penalty = float(invalid_action_penalty)
        self.max_episode_steps = (
            3 * self.n_customers
            if max_episode_steps is None
            else int(max_episode_steps)
        )
        if self.max_episode_steps < self.n_customers:
            raise ValueError("max_episode_steps must be at least n_customers")

        self.action_space = spaces.Discrete(self.n_customers)
        self.observation_space = spaces.Dict(
            {
                "nodes": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(self.n_customers + 1, 5),
                    dtype=np.float32,
                ),
                "action_mask": spaces.MultiBinary(self.n_customers),
            }
        )
        self._initial_seed = seed
        self._cities = np.zeros((self.n_customers + 1, 2), dtype=np.float32)
        self._visited = np.zeros(self.n_customers + 1, dtype=np.bool_)
        self._current_node = 0
        self._steps = 0
        self._distance = 0.0
        self._route: list[int] = []

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=self._initial_seed if seed is None else seed)
        fixed_cities = (options or {}).get("cities")
        if fixed_cities is None:
            self._cities = self.np_random.random(
                (self.n_customers + 1, 2), dtype=np.float32
            )
        else:
            cities = np.asarray(fixed_cities, dtype=np.float32)
            if cities.shape != (self.n_customers + 1, 2):
                raise ValueError(
                    f"cities must have shape {(self.n_customers + 1, 2)}"
                )
            if not np.isfinite(cities).all() or np.any(cities < 0) or np.any(cities > 1):
                raise ValueError("city coordinates must be finite and in [0, 1]")
            self._cities = cities.copy()

        self._visited = np.zeros(self.n_customers + 1, dtype=np.bool_)
        self._visited[0] = True
        self._current_node = 0
        self._steps = 0
        self._distance = 0.0
        self._route = [0]
        return self._get_observation(), {"distance": 0.0, "route": [0]}

    def step(
        self, action: int
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        if not self._route:
            raise RuntimeError("Call reset() before step()")
        if not self.action_space.contains(action):
            raise ValueError(f"action must be in [0, {self.n_customers})")

        customer_node = int(action) + 1
        self._steps += 1
        invalid_action = bool(self._visited[customer_node])
        reward = -self.invalid_action_penalty if invalid_action else 0.0
        terminated = False

        if not invalid_action:
            leg_distance = self._euclidean_distance(
                self._cities[self._current_node], self._cities[customer_node]
            )
            self._distance += leg_distance
            reward = -leg_distance
            self._current_node = customer_node
            self._visited[customer_node] = True
            self._route.append(customer_node)
            if self._visited[1:].all():
                return_distance = self._euclidean_distance(
                    self._cities[self._current_node], self._cities[0]
                )
                self._distance += return_distance
                reward -= return_distance
                self._route.append(0)
                terminated = True

        truncated = not terminated and self._steps >= self.max_episode_steps
        info = {
            "distance": float(self._distance),
            "route": self._route.copy(),
            "completed": terminated,
            "invalid_action": invalid_action,
        }
        return self._get_observation(), float(reward), terminated, truncated, info

    @property
    def cities(self) -> np.ndarray:
        """Return a copy of the active depot/customer coordinates."""
        return self._cities.copy()

    def _get_observation(self) -> dict[str, np.ndarray]:
        nodes = np.zeros((self.n_customers + 1, 5), dtype=np.float32)
        nodes[:, :2] = self._cities
        nodes[:, 2] = self._visited
        nodes[0, 3] = 1.0
        nodes[self._current_node, 4] = 1.0
        return {
            "nodes": nodes,
            "action_mask": (~self._visited[1:]).astype(np.int8),
        }

    @staticmethod
    def _euclidean_distance(first: np.ndarray, second: np.ndarray) -> float:
        return float(np.linalg.norm(first - second))
