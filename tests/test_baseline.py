"""Phase 6 baseline checks."""

import numpy as np
from math import pi
from src.baseline import baseline_action, run_episode
from src.environment import DeliveryEnv


def test_action_shape_and_bounds():
    env = DeliveryEnv()
    env.reset(seed=42)
    action = baseline_action(env)
    assert action.shape == (2,) and action.dtype == np.float32
    assert env.action_space.contains(action)
    env.close()


def test_steering_responds_to_heading_error():
    env = DeliveryEnv()
    env.reset(seed=42)
    env.vehicle.heading = 0
    right = baseline_action(env)[0]
    env.vehicle.heading = 3.0
    left = baseline_action(env)[0]
    assert right > 0 and left < 0
    env.close()


def test_slows_for_turn_and_delivery():
    env = DeliveryEnv()
    env.reset(seed=42)
    env.vehicle.speed = 1.0
    env.vehicle.heading = pi / 2
    straight_throttle = baseline_action(env)[1]
    env.vehicle.heading = 0.0
    turning_throttle = baseline_action(env)[1]
    assert turning_throttle < straight_throttle
    env.vehicle.speed = 1.2
    env.vehicle.x, env.vehicle.y = 16.0, 10.5
    near_goal = baseline_action(env)[1]
    assert near_goal < 0
    env.close()


def test_complete_episode_reports_terminal_reason():
    result = run_episode(seed=42)
    assert 1 <= result["steps"] <= DeliveryEnv().max_steps
    assert result["terminal_reason"] in ("success", "collision", "off_road", "stagnation", "timeout")
