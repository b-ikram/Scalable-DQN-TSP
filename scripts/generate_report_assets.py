"""Create French publication-ready charts and result tables."""

import argparse
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import LOG_DIR, REPORT_DIR


DISPLAY_NAMES = {
    "dqn_mlp": "DQN MLP",
    "dqn_dueling_masque": "DQN dueling masqué",
    "dqn_gnn_attention": "DQN GNN attention",
    "plus_proche_voisin": "Plus proche voisin",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", type=str, default=str(LOG_DIR))
    parser.add_argument("--output-dir", type=str, default=str(REPORT_DIR))
    args = parser.parse_args()
    log_dir = Path(args.log_dir)
    output_dir = Path(args.output_dir)
    evaluation_path = log_dir / "evaluation.csv"
    training_path = log_dir / "entrainement.csv"
    if not evaluation_path.exists():
        raise FileNotFoundError(f"Journal d'évaluation absent : {evaluation_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    evaluation = pd.read_csv(evaluation_path)
    summary = (
        evaluation.groupby(["modele", "nb_clients"], as_index=False)
        .agg(
            distance_moyenne=("distance", "mean"),
            ecart_type=("distance", "std"),
            taux_reussite=("termine", "mean"),
        )
        .fillna({"ecart_type": 0.0})
    )
    summary["méthode"] = summary["modele"].map(DISPLAY_NAMES)
    summary = summary[
        [
            "méthode",
            "nb_clients",
            "distance_moyenne",
            "ecart_type",
            "taux_reussite",
        ]
    ].rename(
        columns={
            "nb_clients": "Nombre de clients",
            "distance_moyenne": "Distance moyenne",
            "ecart_type": "Écart-type",
            "taux_reussite": "Taux de réussite (%)",
        }
    )
    summary["Distance moyenne"] = summary["Distance moyenne"].round(3)
    summary["Écart-type"] = summary["Écart-type"].round(3)
    summary["Taux de réussite (%)"] = (100 * summary["Taux de réussite (%)"]).round(1)
    summary.to_csv(
        output_dir / "tableau_resultats.csv", index=False, encoding="utf-8-sig"
    )
    (output_dir / "tableau_resultats.md").write_text(
        _markdown_table(summary), encoding="utf-8"
    )
    _plot_evaluation(evaluation, output_dir / "distances_moyennes.png")
    if training_path.exists():
        training = pd.read_csv(training_path)
        _plot_training(training, output_dir / "apprentissage.png")
    print(f"Figures et tableaux générés dans : {output_dir.resolve()}")


def _plot_evaluation(evaluation: pd.DataFrame, output_path: Path) -> None:
    grouped = evaluation.groupby(["modele", "nb_clients"])["distance"]
    means = grouped.mean().unstack("modele")
    deviations = grouped.std().fillna(0).unstack("modele")
    fig, axis = plt.subplots(figsize=(9, 5.5))
    for model_name in means.columns:
        axis.errorbar(
            means.index,
            means[model_name],
            yerr=deviations[model_name],
            marker="o",
            capsize=3,
            label=DISPLAY_NAMES.get(model_name, model_name),
        )
    axis.set_title("Distance moyenne des tournées selon la taille de l'instance")
    axis.set_xlabel("Nombre de clients")
    axis.set_ylabel("Distance totale de la tournée")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def _markdown_table(table: pd.DataFrame) -> str:
    headers = [str(column) for column in table.columns]
    rows = [[str(value) for value in row] for row in table.itertuples(index=False)]
    widths = [
        max([len(headers[index])] + [len(row[index]) for row in rows])
        for index in range(len(headers))
    ]
    header_line = "| " + " | ".join(
        value.ljust(widths[index]) for index, value in enumerate(headers)
    ) + " |"
    separator = "| " + " | ".join("-" * width for width in widths) + " |"
    body = [
        "| " + " | ".join(
            value.ljust(widths[index]) for index, value in enumerate(row)
        ) + " |"
        for row in rows
    ]
    return "\n".join([header_line, separator, *body]) + "\n"


def _plot_training(training: pd.DataFrame, output_path: Path) -> None:
    grouped = (
        training.groupby(["modele", "nb_clients", "episode"])["distance"]
        .mean()
        .reset_index()
    )
    city_counts = sorted(grouped["nb_clients"].unique())
    fig, axes = plt.subplots(
        1, len(city_counts), figsize=(4.5 * len(city_counts), 4.2), squeeze=False
    )
    axes = axes[0]
    for axis, n_customers in zip(axes, city_counts):
        subset = grouped[grouped["nb_clients"] == n_customers]
        for model_name, model_data in subset.groupby("modele"):
            axis.plot(
                model_data["episode"],
                model_data["distance"],
                label=DISPLAY_NAMES.get(model_name, model_name),
            )
        axis.set_title(f"{n_customers} clients")
        axis.set_xlabel("Épisode")
        axis.set_ylabel("Distance de la tournée")
        axis.grid(alpha=0.25)
    axes[-1].legend(fontsize=8)
    fig.suptitle("Évolution de la distance pendant l'apprentissage")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
