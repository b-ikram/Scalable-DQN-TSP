import numpy as np
import pytest
from environments import TSPEnv
from algorithms.action_masking import valid_action_mask, masked_argmax


def test_reset_observation_and_seed_reproducibility():
    env = TSPEnv(10)
    obs1, _ = env.reset(seed=123)
    obs2, _ = env.reset(seed=123)
    assert obs1["coordinates"].shape == (10, 2)
    assert obs1["visited"].shape == (10,)
    assert obs1["current_city"] == int(np.flatnonzero(obs1["visited"])[0])
    np.testing.assert_array_equal(obs1["coordinates"], obs2["coordinates"])


def test_reward_route_and_return_distance():
    coords = np.array([[0, 0], [1, 0], [1, 1]], dtype=np.float32)
    env = TSPEnv(3, coordinates=coords)
    obs, _ = env.reset(options={"start_city": 0})
    obs, reward1, terminated, _, _ = env.step(1)
    assert reward1 == pytest.approx(-1.0)
    assert not terminated
    obs, reward2, terminated, truncated, info = env.step(2)
    assert terminated and not truncated
    assert reward2 == pytest.approx(-(1 + np.sqrt(2)))
    assert info["route"] == [0, 1, 2]
    assert info["distance"] == pytest.approx(2 + np.sqrt(2))
    assert len(set(info["route"])) == 3


def test_invalid_action_penalized_without_changing_route():
    env = TSPEnv(3, coordinates=np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32))
    obs, _ = env.reset(options={"start_city": 0})
    obs, _, _, _, _ = env.step(1)
    route = obs["visited"].copy()
    obs, reward, terminated, truncated, info = env.step(0)
    assert reward == env.invalid_action_penalty
    np.testing.assert_array_equal(obs["visited"], route)
    assert not terminated and not truncated
    assert info["invalid_action_count"] == 1


@pytest.mark.parametrize("n", [10, 20, 50])
def test_supported_city_sizes(n):
    env = TSPEnv(n)
    obs, _ = env.reset(seed=n)
    assert env.observation_space.contains(obs)
    assert env.action_space.n == n


def test_action_masking_excludes_visited_cities():
    visited = np.array([1, 0, 1, 0])
    mask = valid_action_mask(visited)
    assert mask.tolist() == [False, True, False, True]
    assert masked_argmax(np.array([99, 1, 100, 2]), mask) == 3
    with pytest.raises(ValueError):
        masked_argmax(np.zeros(2), np.zeros(2, dtype=bool))
