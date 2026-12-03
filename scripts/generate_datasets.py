"""Generate fixed, reproducible Euclidean vehicle-routing test maps."""

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import (
    CITY_COUNTS,
    DATASET_DIR,
    DATASET_SEED,
    TEST_MAPS_PER_SIZE,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=str, default=str(DATASET_DIR))
    parser.add_argument("--city-counts", type=int, nargs="+", default=CITY_COUNTS)
    parser.add_argument("--maps", type=int, default=TEST_MAPS_PER_SIZE)
    parser.add_argument("--seed", type=int, default=DATASET_SEED)
    args = parser.parse_args()
    if args.maps < 1:
        parser.error("--maps doit être supérieur ou égal à 1")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for n_customers in args.city_counts:
        if n_customers < 1:
            parser.error("Chaque nombre de clients doit être supérieur à zéro")
        rng = np.random.default_rng(args.seed + n_customers)
        city_maps = rng.random(
            (args.maps, n_customers + 1, 2), dtype=np.float32
        )
        path = output_dir / f"test_maps_n{n_customers}.npz"
        np.savez_compressed(path, cities=city_maps, seed=args.seed + n_customers)
        print(
            f"Jeux de test générés : {args.maps} cartes, "
            f"{n_customers} clients — {path}"
        )


if __name__ == "__main__":
    main()
