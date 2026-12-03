"""Evaluation on a shared, fixed set of instances."""
import time
import numpy as np
from environments import TSPEnv


def evaluate_agent(agent, instances):
    distances, rewards, invalid_rates, completed = [], [], [], []
    started = time.perf_counter()
    for coords, start in instances:
        env = TSPEnv(len(coords), coordinates=coords, max_steps=2 * len(coords))
        obs, _ = env.reset(options={"start_city": start})
        reward_sum, done = 0.0, False
        while not done:
            action = agent.act(obs, epsilon=0.0)
            obs, reward, terminated, truncated, info = env.step(action)
            reward_sum += reward
            done = terminated or truncated
        distances.append(info["distance"])
        rewards.append(reward_sum)
        invalid_rates.append(info["invalid_action_count"] / max(1, env.steps))
        completed.append(bool(terminated))
    completed_distances = [distance for distance, complete in zip(distances, completed) if complete]
    return {"mean_distance": float(np.mean(completed_distances)) if completed_distances else float("nan"),
            "std_distance": float(np.std(completed_distances)) if completed_distances else float("nan"),
            "mean_observed_distance": float(np.mean(distances)),
            "mean_reward": float(np.mean(rewards)), "invalid_action_rate": float(np.mean(invalid_rates)),
            "completion_rate": float(np.mean(completed)), "evaluation_seconds": time.perf_counter() - started,
            "instances": len(instances)}
