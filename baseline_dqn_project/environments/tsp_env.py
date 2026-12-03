"""A small, reproducible Gymnasium environment for Euclidean TSP instances."""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class TSPEnv(gym.Env):
    """Visit every generated city once, then return to the start.

    Observations are dictionaries with ``coordinates`` (N x 2), ``current_city``
    (scalar int), and ``visited`` (N binary values). Invalid actions receive a
    fixed penalty without changing the route, allowing unmasked agents to be
    measured fairly. Episodes are truncated after ``max_steps`` attempts.
    """

    metadata = {"render_modes": []}

    def __init__(self, num_cities: int = 10, max_steps: int | None = None,
                 invalid_action_penalty: float = -1.0, coordinates: np.ndarray | None = None):
        super().__init__()
        if num_cities < 2:
            raise ValueError("num_cities must be at least 2")
        self.num_cities = int(num_cities)
        self.max_steps = int(max_steps or 2 * num_cities)
        self.invalid_action_penalty = float(invalid_action_penalty)
        self._provided_coordinates = None if coordinates is None else np.asarray(coordinates, dtype=np.float32)
        if self._provided_coordinates is not None and self._provided_coordinates.shape != (num_cities, 2):
            raise ValueError("coordinates must have shape (num_cities, 2)")
        self.action_space = spaces.Discrete(num_cities)
        self.observation_space = spaces.Dict({
            "coordinates": spaces.Box(0.0, 1.0, shape=(num_cities, 2), dtype=np.float32),
            "current_city": spaces.Discrete(num_cities),
            "visited": spaces.MultiBinary(num_cities),
        })
        self.coordinates: np.ndarray | None = None
        self.current_city = 0
        self.start_city = 0
        self.visited = np.zeros(num_cities, dtype=np.int8)
        self.route: list[int] = []
        self.accumulated_distance = 0.0
        self.invalid_action_count = 0
        self.steps = 0

    def _observation(self):
        return {"coordinates": self.coordinates.copy(), "current_city": int(self.current_city),
                "visited": self.visited.copy()}

    def action_mask(self) -> np.ndarray:
        """Boolean mask: True means the action is currently valid."""
        return self.visited == 0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        coords = options.get("coordinates", self._provided_coordinates)
        if coords is None:
            self.coordinates = self.np_random.random((self.num_cities, 2), dtype=np.float32)
        else:
            coords = np.asarray(coords, dtype=np.float32)
            if coords.shape != (self.num_cities, 2) or not np.isfinite(coords).all():
                raise ValueError("coordinates must be finite with shape (num_cities, 2)")
            self.coordinates = coords.copy()
        self.start_city = int(options.get("start_city", self.np_random.integers(self.num_cities)))
        if not 0 <= self.start_city < self.num_cities:
            raise ValueError("start_city out of range")
        self.current_city = self.start_city
        self.visited = np.zeros(self.num_cities, dtype=np.int8)
        self.visited[self.start_city] = 1
        self.route = [self.start_city]
        self.accumulated_distance = 0.0
        self.invalid_action_count = 0
        self.steps = 0
        return self._observation(), {"action_mask": self.action_mask(), "route": self.route.copy()}

    def step(self, action: int):
        if self.coordinates is None:
            raise RuntimeError("Call reset() before step().")
        if not self.action_space.contains(action):
            raise ValueError(f"action must be an integer in [0, {self.num_cities})")
        self.steps += 1
        action = int(action)
        terminated = False
        if self.visited[action]:
            self.invalid_action_count += 1
            reward = self.invalid_action_penalty
        else:
            distance = float(np.linalg.norm(self.coordinates[self.current_city] - self.coordinates[action]))
            self.accumulated_distance += distance
            reward = -distance
            self.current_city = action
            self.visited[action] = 1
            self.route.append(action)
            if self.visited.all():
                back = float(np.linalg.norm(self.coordinates[action] - self.coordinates[self.start_city]))
                self.accumulated_distance += back
                reward -= back
                terminated = True
        truncated = bool(not terminated and self.steps >= self.max_steps)
        info = {"action_mask": self.action_mask(), "route": self.route.copy(),
                "distance": self.accumulated_distance, "invalid_action_count": self.invalid_action_count}
        return self._observation(), float(reward), terminated, truncated, info
