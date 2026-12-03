"""Focused tests for the environment, models, and routing baseline."""

import unittest

import numpy as np
import torch

from src.baselines.nearest_neighbor import nearest_neighbor_tour
from src.agents.dqn_trainer import DQNTrainer
from src.envs.vehicle_tsp_env import VehicleTSPEnv
from src.models.base_dqn import BaseDQN
from src.models.gnn_dqn import GNNQNetwork
from src.models.masked_dqn import MaskedDuelingDQN
from src.utils.seed import set_global_seed


class VehicleRoutingTests(unittest.TestCase):
    def test_seeded_reset_and_closed_tour_distance(self):
        env = VehicleTSPEnv(2)
        first, _ = env.reset(seed=17)
        second, _ = env.reset(seed=17)
        np.testing.assert_array_equal(first["nodes"], second["nodes"])

        cities = np.array([[0, 0], [1, 0], [1, 1]], dtype=np.float32)
        obs, _ = env.reset(options={"cities": cities})
        self.assertEqual(obs["action_mask"].tolist(), [1, 1])
        _, _, terminated, _, _ = env.step(0)
        self.assertFalse(terminated)
        _, reward, terminated, truncated, info = env.step(1)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertAlmostEqual(info["distance"], 2 + np.sqrt(2))
        self.assertAlmostEqual(reward, -(1 + np.sqrt(2)))
        self.assertEqual(info["route"], [0, 1, 2, 0])

    def test_invalid_action_is_penalized_without_mutating_route(self):
        env = VehicleTSPEnv(2)
        env.reset(seed=5)
        env.step(0)
        obs, reward, _, _, info = env.step(0)
        self.assertEqual(reward, -env.invalid_action_penalty)
        self.assertTrue(info["invalid_action"])
        self.assertEqual(obs["action_mask"].tolist(), [0, 1])

    def test_models_have_expected_outputs_and_gnn_accepts_variable_sizes(self):
        flat_state = torch.zeros(2, 3 * 5)
        self.assertEqual(BaseDQN(2)(flat_state).shape, (2, 2))
        self.assertEqual(MaskedDuelingDQN(2)(flat_state).shape, (2, 2))
        gnn = GNNQNetwork()
        for n_customers in (2, 5):
            nodes = torch.zeros(3, n_customers + 1, 5)
            self.assertEqual(gnn(nodes).shape, (3, n_customers))

    def test_nearest_neighbor_returns_each_customer_once_and_returns_home(self):
        cities = np.array([[0, 0], [1, 0], [1, 1]], dtype=np.float32)
        route, distance = nearest_neighbor_tour(cities)
        self.assertEqual(route[0], 0)
        self.assertEqual(route[-1], 0)
        self.assertEqual(sorted(route[1:-1]), [1, 2])
        self.assertAlmostEqual(distance, 2 + np.sqrt(2))

    def test_global_seed_reproduces_torch_initialization(self):
        set_global_seed(23)
        first = torch.rand(3)
        set_global_seed(23)
        second = torch.rand(3)
        torch.testing.assert_close(first, second)

    def test_masked_trainer_finishes_short_episode(self):
        trainer = DQNTrainer(
            MaskedDuelingDQN(2, hidden_size=8),
            n_customers=2,
            seed=31,
            batch_size=2,
            learning_starts=2,
            replay_capacity=16,
            target_update_interval=1,
        )
        metrics = trainer.train(episodes=1, seed=31)
        self.assertEqual(metrics[0]["completed"], 1)
        self.assertGreater(metrics[0]["distance"], 0)


if __name__ == "__main__":
    unittest.main()
