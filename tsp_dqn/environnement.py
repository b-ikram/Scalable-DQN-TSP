import math
import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    gym = None

def distance_matrix(points):
    return np.linalg.norm(points[:, None] - points[None, :], axis=-1).astype(np.float32)


def longueur_tournee(points, tour):
    p = np.asarray(points)[np.asarray(tour, dtype=int)]
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum(dtype=np.float64))


def tournee_valide(tour, n):
    return len(tour) == n + 1 and tour[0] == tour[-1] == 0 and set(tour[:-1]) == set(range(n))


class TSPCore:
    """Simulation d'une tournée, indépendante de l'interface Gymnasium."""
    N_FEATURES = 10
    def __init__(self, n):
        self.n = int(n)
        if self.n < 2:
            raise ValueError("Il faut au moins deux villes.")
        self.max_steps = 4 * self.n
        self.rng = np.random.default_rng()

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        points = (options or {}).get("points")
        self.points = (self.rng.random((self.n, 2), dtype=np.float32) if points is None
                       else np.asarray(points, dtype=np.float32).copy())
        if self.points.shape != (self.n, 2) or not np.isfinite(self.points).all() or np.any((self.points < 0) | (self.points > 1)):
            raise ValueError("Coordonnées attendues : (n, 2) dans [0, 1].")
        self.dist = distance_matrix(self.points)
        self.dist_sans_diagonale = self.dist.copy()
        np.fill_diagonal(self.dist_sans_diagonale, np.inf)
        self.visited = np.zeros(self.n, dtype=bool)
        self.visited[0] = True
        self.current = 0
        self.tour = [0]
        self.steps = self.invalid = 0
        self.length = 0.0
        self.success = self.finished = False
        return self.observation(), self.info()

    def action_mask(self):
        return ~self.visited

    def observation(self):
        o = np.zeros((self.n, self.N_FEATURES), dtype=np.float32)
        o[:, :2] = self.points
        o[:, 2] = self.visited
        o[self.current, 3] = 1
        o[0, 4] = 1
        o[:, 5] = self.dist[self.current] / math.sqrt(2)
        o[:, 6] = self.dist[0] / math.sqrt(2)
        remaining = self.action_mask()
        if remaining.any():
            d = self.dist_sans_diagonale[:, remaining].min(axis=1)
            o[:, 7] = np.where(np.isfinite(d), d / math.sqrt(2), 0)
        o[:, 8] = remaining.mean()
        o[:, 9] = max(0, 1 - self.steps / self.max_steps)
        return o

    def info(self):
        return dict(action_mask=self.action_mask().copy(), distance=self.length,
                    success=self.success, invalid=self.invalid, steps=self.steps, tour=self.tour.copy())

    def step(self, action):
        if self.finished:
            raise RuntimeError("L'épisode est terminé : appeler reset().")
        if not isinstance(action, (int, np.integer)) or not 0 <= int(action) < self.n:
            raise ValueError("Indice de ville incorrect.")
        a = int(action)
        self.steps += 1
        if self.visited[a]:
            self.invalid += 1
            reward = -1.5
        else:
            d = float(self.dist[self.current, a])
            self.length += d
            reward = -d
            self.current = a
            self.visited[a] = True
            self.tour.append(a)
            if self.visited.all():
                retour = float(self.dist[a, 0])
                self.length += retour
                reward -= retour
                self.tour.append(0)
                self.current = 0
                self.success = True
        self.finished = self.success or self.steps >= self.max_steps
        if self.finished and not self.success:
            reward -= 2.0 * int((~self.visited).sum())
        return self.observation(), float(reward), bool(self.finished), False, self.info()


if gym is not None:
    class TSPEnv(gym.Env):
        metadata = {"render_modes": []}
        def __init__(self, n):
            super().__init__()
            self.core = TSPCore(n)
            self.action_space = spaces.Discrete(n)
            self.observation_space = spaces.Box(0, 1, shape=(n, TSPCore.N_FEATURES), dtype=np.float32)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            if seed is not None:
                self.action_space.seed(seed)
            # Le générateur Gymnasium est aussi celui du simulateur.
            self.core.rng = self.np_random
            return self.core.reset(options=options)

        def step(self, action):
            return self.core.step(action)
else:
    TSPEnv = TSPCore

def plus_proche_voisin(points):
    d = distance_matrix(points)
    n = len(points)
    remaining = np.ones(n, dtype=bool)
    remaining[0] = False
    tour = [0]
    while remaining.any():
        a = int(np.argmin(np.where(remaining, d[tour[-1]], np.inf)))
        remaining[a] = False
        tour.append(a)
    return tour + [0]
