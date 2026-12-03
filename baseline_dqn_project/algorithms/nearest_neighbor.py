"""Nearest Neighbor reference heuristic."""
import numpy as np


def nearest_neighbor(coordinates, start_city=0):
    coords = np.asarray(coordinates, dtype=float)
    n = len(coords)
    if coords.shape != (n, 2) or n < 2 or not 0 <= start_city < n:
        raise ValueError("coordinates must be N x 2 and start_city must be valid")
    route = [int(start_city)]
    remaining = set(range(n)) - {int(start_city)}
    while remaining:
        current = route[-1]
        nxt = min(remaining, key=lambda city: (np.linalg.norm(coords[current] - coords[city]), city))
        route.append(nxt)
        remaining.remove(nxt)
    distance = sum(float(np.linalg.norm(coords[a] - coords[b])) for a, b in zip(route, route[1:]))
    distance += float(np.linalg.norm(coords[route[-1]] - coords[route[0]]))
    return route, distance
