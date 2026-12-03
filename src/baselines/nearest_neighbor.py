"""Deterministic nearest-neighbor solution for Euclidean TSP maps."""

import numpy as np


def nearest_neighbor_tour(cities: np.ndarray) -> tuple[list[int], float]:
    """Return a depot-rooted closed tour and its Euclidean length.

    ``cities[0]`` is the depot; ties are broken by the original node index.
    """
    points = np.asarray(cities, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
        raise ValueError("cities must have shape (n_customers + 1, 2)")
    if not np.isfinite(points).all():
        raise ValueError("city coordinates must be finite")

    unvisited = set(range(1, len(points)))
    route = [0]
    distance = 0.0
    current = 0
    while unvisited:
        next_node = min(
            unvisited,
            key=lambda node: (float(np.linalg.norm(points[current] - points[node])), node),
        )
        distance += float(np.linalg.norm(points[current] - points[next_node]))
        route.append(next_node)
        unvisited.remove(next_node)
        current = next_node
    distance += float(np.linalg.norm(points[current] - points[0]))
    route.append(0)
    return route, distance
