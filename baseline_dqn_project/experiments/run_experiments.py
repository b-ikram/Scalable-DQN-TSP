"""Run matched DQN, masked DQN, and Nearest Neighbor experiments."""
from __future__ import annotations
import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
from agents import DQNAgent
from algorithms import nearest_neighbor
from training.train import train_agent, seed_everything
from training.evaluate import evaluate_agent
from visualization.plot_results import plot_training_curves, plot_distance_comparison
from visualization.plot_routes import plot_route
from . import configs


def run(output_dir="results", city_sizes=configs.CITY_SIZES, seeds=configs.SEEDS,
        episodes=configs.TRAIN_EPISODES, eval_count=configs.EVAL_INSTANCES, quick=False):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if quick:
        city_sizes, seeds, episodes, eval_count = (10,), (7,), min(episodes, 20), min(eval_count, 5)
    rows, histories = [], {}
    for n in city_sizes:
        eval_rng = np.random.default_rng(9000 + n)
        instances = [(eval_rng.random((n, 2), dtype=np.float32), int(eval_rng.integers(n)))
                     for _ in range(eval_count)]
        for seed in seeds:
            for label, masked in (("baseline_dqn", False), ("masked_dqn", True)):
                seed_everything(seed)
                agent = DQNAgent(n, hidden_dim=configs.HIDDEN_DIM,
                                 learning_rate=configs.LEARNING_RATE, batch_size=configs.BATCH_SIZE,
                                 replay_capacity=configs.REPLAY_CAPACITY, target_update=configs.TARGET_UPDATE,
                                 action_masking=masked)
                trained = train_agent(agent, n, episodes=episodes, seed=seed)
                histories[f"{n} cities {label} seed {seed}"] = trained["rewards"]
                evaluated = evaluate_agent(agent, instances)
                common = {"num_cities": n, "seed": seed, "model": label,
                          "train_episodes": episodes, "training_seconds": trained["training_seconds"],
                          "trainable_parameters": agent.parameter_count(),
                          "training_mean_reward": float(np.mean(trained["rewards"])),
                          "training_mean_distance": float(np.mean(trained["distances"])),
                          "training_invalid_action_rate": float(np.mean(trained["invalid_rates"]))}
                rows.append({**common, "split": "training",
                             "mean_distance": common["training_mean_distance"],
                             "std_distance": float(np.std(trained["distances"])),
                             "mean_reward": common["training_mean_reward"],
                             "invalid_action_rate": common["training_invalid_action_rate"],
                             "completion_rate": float(np.mean(trained["completions"])),
                             "evaluation_seconds": 0.0, "instances": episodes})
                rows.append({**common, "split": "evaluation", **evaluated})
        nn_distances = [nearest_neighbor(coords, start)[1] for coords, start in instances]
        rows.append({"num_cities": n, "seed": -1, "model": "nearest_neighbor", "split": "evaluation",
                     "mean_distance": float(np.mean(nn_distances)), "std_distance": float(np.std(nn_distances)),
                     "mean_observed_distance": float(np.mean(nn_distances)),
                     "mean_reward": -float(np.mean(nn_distances)), "invalid_action_rate": 0.0,
                     "completion_rate": 1.0, "evaluation_seconds": 0.0,
                     "instances": len(instances), "training_seconds": 0.0, "trainable_parameters": 0,
                     "train_episodes": 0, "training_mean_reward": np.nan,
                     "training_mean_distance": np.nan, "training_invalid_action_rate": 0.0})
        # Example reproducible heuristic route for each size.
        route, distance = nearest_neighbor(*instances[0])
        plot_route(instances[0][0], route, out / f"route_{n}_nearest_neighbor.png",
                   title=f"{n}-city Nearest Neighbor (distance {distance:.3f})")
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "metrics.csv", index=False)
    plot_training_curves(histories, out / "training_rewards.png")
    plot_distance_comparison(out / "metrics.csv", out / "evaluation_distances.png")
    summary = frame[frame.split == "evaluation"].groupby(["num_cities", "model"], as_index=False).agg(
        mean_distance=("mean_distance", "mean"), distance_std=("mean_distance", "std"),
        mean_reward=("mean_reward", "mean"), training_seconds=("training_seconds", "mean"),
        trainable_parameters=("trainable_parameters", "mean"), evaluation_seconds=("evaluation_seconds", "mean"),
        invalid_action_rate=("invalid_action_rate", "mean"), completion_rate=("completion_rate", "mean"))
    summary.to_csv(out / "summary.csv", index=False)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results")
    parser.add_argument("--quick", action="store_true", help="small 10-city smoke experiment")
    parser.add_argument("--episodes", type=int, default=configs.TRAIN_EPISODES)
    parser.add_argument("--eval-instances", type=int, default=configs.EVAL_INSTANCES)
    parser.add_argument("--cities", type=int, nargs="+", default=list(configs.CITY_SIZES))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(configs.SEEDS))
    args = parser.parse_args()
    result = run(args.output, tuple(args.cities), tuple(args.seeds), args.episodes,
                 args.eval_instances, args.quick)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
