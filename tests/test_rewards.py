"""Focused reward-component checks."""

from src.environment import DeliveryEnv
from src.rewards import RewardInputs, calculate_reward


def inputs(**changes):
    values = dict(route_progress=0.0, obstacle_clearance=1.0,
                  distance_to_goal=5.0, speed=0.0, stop_speed=0.2,
                  terminal_reason=None)
    values.update(changes)
    return RewardInputs(**values)


def test_standing_still_is_not_rewarded():
    env = DeliveryEnv()
    total, parts = calculate_reward(inputs(), env.weights)
    assert parts["route_progress"] == 0
    assert total < 0


def test_progress_and_terminal_components():
    env = DeliveryEnv()
    forward, forward_parts = calculate_reward(inputs(route_progress=0.2), env.weights)
    backward, _ = calculate_reward(inputs(route_progress=-0.2), env.weights)
    assert forward > backward
    assert forward_parts["route_progress"] > 0
    success, success_parts = calculate_reward(inputs(terminal_reason="success"), env.weights)
    assert success_parts["delivery_success"] == env.weights.delivery_success
    assert success > 0
    for reason in ("collision", "off_road", "stagnation"):
        total, parts = calculate_reward(inputs(terminal_reason=reason), env.weights)
        assert parts[reason] < 0 and total < 0


def test_proximity_and_speed_penalties_are_separate():
    env = DeliveryEnv()
    far, _ = calculate_reward(inputs(), env.weights)
    near, parts = calculate_reward(inputs(obstacle_clearance=0.2, distance_to_goal=0.8, speed=1), env.weights)
    assert parts["obstacle_proximity"] < 0
    assert parts["excessive_speed_near_goal"] < 0
    assert near < far
