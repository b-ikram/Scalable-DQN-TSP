"""Train all DQN variants and evaluate on fixed city-map datasets."""

import argparse
import csv
import json
import time
from pathlib import Path
import sys

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import (
    BATCH_SIZE,
    CITY_COUNTS,
    DEFAULT_EPISODES,
    DATASET_DIR,
    HIDDEN_SIZE,
    LOG_DIR,
    MODEL_DIR,
    SEEDS,
)
from src.agents.dqn_trainer import DQNTrainer
from src.baselines.nearest_neighbor import nearest_neighbor_tour
from src.models.base_dqn import BaseDQN
from src.models.gnn_dqn import GNNQNetwork
from src.models.masked_dqn import MaskedDuelingDQN
from src.utils.seed import set_global_seed


MODEL_FACTORIES = {
    "dqn_mlp": lambda n: BaseDQN(n, HIDDEN_SIZE),
    "dqn_dueling_masque": lambda n: MaskedDuelingDQN(n, HIDDEN_SIZE),
    "dqn_gnn_attention": lambda _n: GNNQNetwork(),
}
DISPLAY_NAMES = {
    "dqn_mlp": "DQN MLP",
    "dqn_dueling_masque": "DQN dueling masqué",
    "dqn_gnn_attention": "DQN GNN attention",
    "plus_proche_voisin": "Plus proche voisin",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODES)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--city-counts", type=int, nargs="+", default=CITY_COUNTS)
    parser.add_argument("--dataset-dir", type=str, default=str(DATASET_DIR))
    parser.add_argument("--model-dir", type=str, default=str(MODEL_DIR))
    parser.add_argument("--log-dir", type=str, default=str(LOG_DIR))
    parser.add_argument("--device", choices=("cpu",), default="cpu")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes doit être supérieur ou égal à 1")

    dataset_dir = Path(args.dataset_dir)
    model_dir = Path(args.model_dir)
    log_dir = Path(args.log_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    training_rows = []
    evaluation_rows = []
    total_runs = len(args.city_counts) * len(args.seeds) * len(MODEL_FACTORIES)
    progress = tqdm(total=total_runs, desc="Entraînement des modèles")

    for n_customers in args.city_counts:
        dataset_path = dataset_dir / f"test_maps_n{n_customers}.npz"
        if not dataset_path.exists():
            raise FileNotFoundError(
                f"Jeu de test absent : {dataset_path}. "
                "Lancez d'abord scripts/generate_datasets.py."
            )
        with np.load(dataset_path) as data:
            city_maps = data["cities"].copy()

        for seed in args.seeds:
            baseline_distances = [
                nearest_neighbor_tour(city_map)[1] for city_map in city_maps
            ]
            for model_name, factory in MODEL_FACTORIES.items():
                set_global_seed(seed)
                model = factory(n_customers)
                trainer = DQNTrainer(
                    model,
                    n_customers=n_customers,
                    seed=seed,
                    batch_size=BATCH_SIZE,
                )
                started = time.perf_counter()
                episode_metrics = trainer.train(args.episodes, seed=seed)
                elapsed = time.perf_counter() - started
                checkpoint = model_dir / (
                    f"{model_name}_n{n_customers}_seed{seed}.pt"
                )
                trainer.save_checkpoint(
                    checkpoint,
                    {
                        "modele": model_name,
                        "nb_clients": n_customers,
                        "graine": seed,
                        "episodes": args.episodes,
                    },
                )
                for metric in episode_metrics:
                    training_rows.append(
                        {
                            "modele": model_name,
                            "nb_clients": n_customers,
                            "graine": seed,
                            "episode": metric["episode"],
                            "epsilon": metric["epsilon"],
                            "recompense": metric["reward"],
                            "distance": metric["distance"],
                            "termine": metric["completed"],
                            "actions_invalides": metric["invalid_actions"],
                        }
                    )
                results = trainer.evaluate(city_maps, seed=seed + 10_000)
                for result in results:
                    evaluation_rows.append(
                        {
                            "modele": model_name,
                            "nb_clients": n_customers,
                            "graine": seed,
                            "carte": result["map_index"],
                            "distance": result["distance"],
                            "termine": result["completed"],
                            "actions_invalides": result["invalid_actions"],
                        }
                    )
                for map_index, distance in enumerate(baseline_distances):
                    evaluation_rows.append(
                        {
                            "modele": "plus_proche_voisin",
                            "nb_clients": n_customers,
                            "graine": seed,
                            "carte": map_index,
                            "distance": distance,
                            "termine": 1,
                            "actions_invalides": 0,
                        }
                    )
                print(
                    f"Résultat : {DISPLAY_NAMES[model_name]}, {n_customers} clients, "
                    f"graine {seed} — {elapsed:.1f} s, "
                    f"distance moyenne {np.mean([r['distance'] for r in results]):.3f}"
                )
                progress.update(1)
    progress.close()

    _write_csv(log_dir / "entrainement.csv", training_rows)
    _write_csv(log_dir / "evaluation.csv", evaluation_rows)
    metadata = {
        "episodes": args.episodes,
        "graines": args.seeds,
        "nombres_de_clients": args.city_counts,
        "appareil": args.device,
        "modeles": list(MODEL_FACTORIES),
    }
    (log_dir / "configuration.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"Entraînement terminé. Journaux enregistrés dans : {log_dir.resolve()}"
    )


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
