"""Episode-based DQN training."""
import random
import time
import numpy as np
import torch
from environments import TSPEnv


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_agent(agent, num_cities, episodes=100, seed=0, epsilon_start=1.0,
                epsilon_end=.05, epsilon_decay=.995, max_steps=None):
    seed_everything(seed)
    env = TSPEnv(num_cities, max_steps=max_steps)
    rewards, distances, invalid_rates, completions, losses = [], [], [], [], []
    epsilon = epsilon_start
    started = time.perf_counter()
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed + episode)
        total_reward = 0.0
        done = False
        while not done:
            action = agent.act(obs, epsilon)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            agent.remember(obs, action, reward, next_obs, done)
            loss = agent.learn()
            if loss is not None:
                losses.append(loss)
            total_reward += reward
            obs = next_obs
        rewards.append(total_reward)
        distances.append(info["distance"])
        invalid_rates.append(info["invalid_action_count"] / max(1, env.steps))
        completions.append(bool(terminated))
        epsilon = max(epsilon_end, epsilon * epsilon_decay)
    return {"rewards": rewards, "distances": distances, "invalid_rates": invalid_rates,
            "completions": completions,
            "losses": losses, "training_seconds": time.perf_counter() - started,
            "episodes": episodes}
