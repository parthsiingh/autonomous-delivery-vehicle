"""Explainable waypoint-following controller and headless episode demo."""

import argparse
from math import atan2, hypot, pi
import numpy as np

from .environment import DeliveryEnv


def _angle_error(target_angle: float, heading: float) -> float:
    return (target_angle - heading + pi) % (2 * pi) - pi


def baseline_action(env: DeliveryEnv) -> np.ndarray:
    """Steer toward a waypoint and slow for turns, hazards, and delivery.

    The controller reads the same map, route, vehicle state, and delivery rule
    used by the Gymnasium environment. It does not alter physics or success.
    """
    car = env.vehicle
    if car is None:
        raise RuntimeError("Call reset() before requesting an action")
    wx, wy = env.waypoint
    gx, gy = env.goal
    goal_distance = hypot(gx - car.x, gy - car.y)
    waypoint_distance = hypot(wx - car.x, wy - car.y)

    # Near the delivery zone, use its center as the final target.
    lookahead = env.waypoints[min(env.waypoint_index + 1, len(env.waypoints) - 1)]
    target_x, target_y = (gx, gy) if goal_distance < 1.5 else (lookahead if waypoint_distance < 1.0 else (wx, wy))
    error = _angle_error(atan2(target_y - car.y, target_x - car.x), car.heading)
    steer = float(np.clip(error * 2.0, -1.0, 1.0))

    target_speed = min(1.2, max(0.3, waypoint_distance * 1.4))
    if abs(error) > 0.4:
        target_speed = min(target_speed, 0.55)
    if goal_distance < 1.8:
        target_speed = min(target_speed, max(0.0, (goal_distance - 0.18) * 0.9))
    obstacle, boundary = env._sensor_distances()
    forward_clearance = min(obstacle[1], boundary[1]) * 3.0
    if forward_clearance < 0.9:
        target_speed = min(target_speed, max(0.2, forward_clearance * 0.6))

    throttle = float(np.clip((target_speed - car.speed) * 2.5, -1.0, 1.0))
    return np.array([steer, throttle], dtype=np.float32)


def run_episode(seed: int = 42) -> dict[str, float | int | str]:
    """Run one complete episode through DeliveryEnv and return actual results."""
    env = DeliveryEnv()
    env.reset(seed=seed)
    total_reward = 0.0
    for step in range(1, env.max_steps + 1):
        _, reward, terminated, truncated, info = env.step(baseline_action(env))
        total_reward += reward
        if terminated or truncated:
            result = {"seed": seed, "steps": step,
                      "terminal_reason": info["terminal_reason"],
                      "total_reward": round(total_reward, 3)}
            env.close()
            return result
    env.close()
    raise RuntimeError("Episode did not finish by its configured step limit")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one headless baseline episode")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(run_episode(args.seed))


if __name__ == "__main__":
    main()
