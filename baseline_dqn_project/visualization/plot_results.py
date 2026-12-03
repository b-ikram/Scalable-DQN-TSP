"""Create training and comparison plots from experiment outputs."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def plot_training_curves(histories, output_path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, series in histories.items():
        ax.plot(range(1, len(series) + 1), series, label=label, alpha=.8)
    ax.set(xlabel="Episode", ylabel="Training episode reward", title="Training reward curves")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_distance_comparison(csv_path, output_path):
    data = pd.read_csv(csv_path)
    data = data[data["split"] == "evaluation"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for model, group in data.groupby("model"):
        summary = group.groupby("num_cities")["mean_distance"].mean()
        ax.plot(summary.index, summary.values, marker="o", label=model)
    ax.set(xlabel="Number of cities", ylabel="Mean tour distance", title="Evaluation scalability")
    ax.set_xticks(sorted(data["num_cities"].unique()))
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
