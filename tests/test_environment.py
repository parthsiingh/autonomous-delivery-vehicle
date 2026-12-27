"""Focused Gymnasium API, sensing, and termination checks."""

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from src.environment import DeliveryEnv
from src.map import DeliveryMap


def test_gymnasium_api_and_seeded_reset():
    env = DeliveryEnv()
    check_env(env, skip_render_check=True)
    observation, info = env.reset(seed=123)
    assert env.observation_space.contains(observation)
    assert observation.shape == (13,)
    assert info["terminal_reason"] is None
    first_start = env.vehicle.position
    env.reset(seed=123)
    assert env.vehicle.position == first_start
    assert env.path[0] in ((3, 3), (3, 4), (4, 3))
    assert env.path[-1] == env.city_map.destination
    env.close()


def test_action_clipping_observation_bounds_and_reward_info():
    env = DeliveryEnv()
    env.reset(seed=1)
    observation, reward, terminated, truncated, info = env.step(np.array([0, 9], dtype=np.float32))
    assert env.observation_space.contains(observation)
    assert np.isfinite(reward)
    assert isinstance(terminated, bool) and isinstance(truncated, bool)
    assert sum(info["reward_components"].values()) == pytest.approx(reward)
    with pytest.raises(ValueError):
        env.step([float("nan"), 0])
    env.close()


def test_delivery_requires_stop():
    env = DeliveryEnv()
    env.reset(seed=1)
    env.vehicle.x, env.vehicle.y = env.goal
    env.vehicle.speed = 1.0
    _, _, terminated, _, info = env.step([0, 0])
    assert not terminated and info["terminal_reason"] is None
    env.vehicle.speed = 0.0
    _, reward, terminated, truncated, info = env.step([0, 0])
    assert terminated and not truncated and info["terminal_reason"] == "success"
    assert info["reward_components"]["delivery_success"] > 0 and reward > 0
    env.close()


@pytest.mark.parametrize("position,reason", [((8.5, 5.5), "collision"), ((0.5, 0.5), "off_road")])
def test_collision_and_off_road(position, reason):
    env = DeliveryEnv()
    env.reset(seed=1)
    env.vehicle.x, env.vehicle.y = position
    _, reward, terminated, truncated, info = env.step([0, 0])
    assert terminated and not truncated and info["terminal_reason"] == reason
    assert info["reward_components"][reason] < 0 and reward < 0
    env.close()


def test_timeout_and_stagnation():
    env = DeliveryEnv()
    env.reset(seed=1)
    env.steps = env.max_steps - 1
    _, _, terminated, truncated, info = env.step([0, 0])
    assert not terminated and truncated and info["terminal_reason"] == "timeout"
    env.reset(seed=1)
    env.stagnant_steps = env.max_stagnant_steps - 1
    _, _, terminated, truncated, info = env.step([0, 0])
    assert terminated and not truncated and info["terminal_reason"] == "stagnation"
    env.close()


def test_unreachable_map_rejected():
    # A custom map with matching dimensions and an isolated start.
    isolated = list(DeliveryEnv().city_map.rows)
    isolated[2] = isolated[2][:2] + "#" + isolated[2][3:]
    isolated[3] = isolated[3][:3] + "#" + isolated[3][4:]
    isolated[4] = isolated[4][:2] + "#" + isolated[4][3:]
    city = DeliveryMap(tuple(isolated), (2, 3), (16, 10))
    env = DeliveryEnv(city)
    with pytest.raises(ValueError, match="No reachable"):
        env.reset(seed=1)
    env.close()
