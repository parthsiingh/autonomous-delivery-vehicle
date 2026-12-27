"""Headless Gymnasium delivery environment using A* route guidance."""

from math import atan2, cos, floor, hypot, pi, sin
from pathlib import Path
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import yaml

from .astar import find_path, path_to_waypoints
from .config import DEFAULT_PHYSICS
from .map import DEFAULT_MAP, DeliveryMap, WorldPoint
from .rewards import RewardInputs, RewardWeights, calculate_reward
from .vehicle import Vehicle


def _wrapped_angle(angle: float) -> float:
    return (angle + pi) % (2 * pi) - pi


class DeliveryEnv(gym.Env):
    """One delivery per episode, with continuous steering and throttle.

    Observation (13 float32 values, each in [-1, 1]): normalized speed;
    sine/cosine of heading error to the next waypoint; waypoint distance / 5;
    goal distance / map diagonal; goal dx / width; goal dy / height;
    three obstacle ray distances and three boundary ray distances, each / 3.
    A ray value of 1 means no detection within three world units.
    """

    metadata = {"render_modes": ["ansi"], "render_fps": 10}

    def __init__(self, city_map: DeliveryMap = DEFAULT_MAP, render_mode: str | None = None):
        super().__init__()
        if render_mode not in (None, "ansi"):
            raise ValueError("Only headless and ansi rendering are available before Phase 10")
        self.render_mode = render_mode
        self.city_map = city_map
        data = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "default.yaml").read_text(encoding="utf-8"))
        sim, delivery = data["simulation"], data["delivery"]
        if (sim["width"], sim["height"]) != (city_map.width, city_map.height):
            raise ValueError("Map size and configuration size differ")
        self.max_steps = int(sim["max_episode_steps"])
        self.max_stagnant_steps = int(sim["max_stagnant_steps"])
        self.vehicle_radius = float(sim["vehicle_radius"])
        self.stop_speed = float(delivery["stop_speed_threshold"])
        self.zone_radius = float(delivery["zone_radius"])
        self.weights = RewardWeights(**data["reward"])
        if min(self.max_steps, self.max_stagnant_steps) <= 0 or min(self.vehicle_radius, self.stop_speed, self.zone_radius) <= 0:
            raise ValueError("Episode limits, vehicle radius, and delivery thresholds must be positive")
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(13,), dtype=np.float32)
        self.vehicle: Vehicle | None = None
        self.path: list[tuple[int, int]] = []
        self.waypoints: list[WorldPoint] = []
        self.waypoint_index = 0
        self.steps = 0
        self.stagnant_steps = 0
        self.best_remaining = float("inf")

    @property
    def goal(self) -> WorldPoint:
        return self.city_map.cell_center(self.city_map.destination)

    @property
    def waypoint(self) -> WorldPoint:
        return self.waypoints[self.waypoint_index]

    def _remaining_route(self) -> float:
        assert self.vehicle is not None
        return hypot(self.vehicle.x - self.waypoint[0], self.vehicle.y - self.waypoint[1]) + len(self.waypoints) - 1 - self.waypoint_index

    def _ray_distance(self, angle: float, kind: str) -> float:
        """Raycast from car center; return normalized distance to a blocked cell."""
        assert self.vehicle is not None
        for distance in np.arange(0.1, 3.01, 0.1):
            x = self.vehicle.x + cos(angle) * float(distance)
            y = self.vehicle.y + sin(angle) * float(distance)
            cell = (floor(x), floor(y))
            hit = self.city_map.is_obstacle(cell) if kind == "obstacle" else self.city_map.is_boundary(cell)
            if hit:
                return min(1.0, float(distance) / 3.0)
        return 1.0

    def _sensor_distances(self) -> tuple[list[float], list[float]]:
        assert self.vehicle is not None
        angles = [self.vehicle.heading + offset for offset in (-pi / 4, 0.0, pi / 4)]
        return ([self._ray_distance(angle, "obstacle") for angle in angles],
                [self._ray_distance(angle, "boundary") for angle in angles])

    def _observation(self) -> np.ndarray:
        assert self.vehicle is not None
        wx, wy = self.waypoint
        gx, gy = self.goal
        car = self.vehicle
        heading_error = _wrapped_angle(atan2(wy - car.y, wx - car.x) - car.heading)
        obstacle, boundary = self._sensor_distances()
        diagonal = hypot(self.city_map.width, self.city_map.height)
        observation = np.asarray([
            car.speed / DEFAULT_PHYSICS.vehicle.max_speed,
            sin(heading_error), cos(heading_error),
            min(1.0, hypot(wx - car.x, wy - car.y) / 5.0),
            min(1.0, hypot(gx - car.x, gy - car.y) / diagonal),
            (gx - car.x) / self.city_map.width,
            (gy - car.y) / self.city_map.height,
            *obstacle, *boundary,
        ], dtype=np.float32)
        return np.clip(observation, -1.0, 1.0)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        # Small, seeded start variation; all candidates are checked with A*.
        starts = (self.city_map.start, (3, 4), (4, 3)) if self.city_map is DEFAULT_MAP else (self.city_map.start,)
        valid = [(start, route) for start in starts if (route := find_path(self.city_map, start, self.city_map.destination))]
        if not valid:
            raise ValueError("No reachable start-to-destination route")
        start, self.path = valid[int(self.np_random.integers(len(valid)))]
        self.waypoints = path_to_waypoints(self.city_map, self.path)
        self.waypoint_index = min(1, len(self.waypoints) - 1)
        initial_x, initial_y = self.city_map.cell_center(start)
        first_x, first_y = self.waypoint
        initial_heading = atan2(first_y - initial_y, first_x - initial_x)
        self.vehicle = Vehicle(initial_x, initial_y, heading=initial_heading)
        self.steps = 0
        self.stagnant_steps = 0
        self.best_remaining = self._remaining_route()
        return self._observation(), {"terminal_reason": None}

    def step(self, action):
        if self.vehicle is None:
            raise RuntimeError("Call reset() before step()")
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (2,) or not np.all(np.isfinite(action)):
            raise ValueError("Action must contain two finite values")
        before = self._remaining_route()
        self.vehicle.step(np.clip(action, -1.0, 1.0))
        self.steps += 1
        if hypot(self.vehicle.x - self.waypoint[0], self.vehicle.y - self.waypoint[1]) < 0.8 and self.waypoint_index < len(self.waypoints) - 1:
            self.waypoint_index += 1
        after = self._remaining_route()
        progress = before - after
        if after < self.best_remaining - 0.02:
            self.best_remaining = after
            self.stagnant_steps = 0
        else:
            self.stagnant_steps += 1
        gx, gy = self.goal
        goal_distance = hypot(self.vehicle.x - gx, self.vehicle.y - gy)
        reason = self.city_map.collision_kind(self.vehicle.position, self.vehicle_radius)
        if reason is None and goal_distance <= self.zone_radius and self.vehicle.speed <= self.stop_speed:
            reason = "success"
        elif reason is None and self.stagnant_steps >= self.max_stagnant_steps:
            reason = "stagnation"
        elif reason is None and self.steps >= self.max_steps:
            reason = "timeout"
        obstacle, boundary = self._sensor_distances()
        reward, components = calculate_reward(RewardInputs(
            route_progress=progress,
            obstacle_clearance=min(obstacle + boundary),
            distance_to_goal=goal_distance,
            speed=self.vehicle.speed,
            stop_speed=self.stop_speed,
            terminal_reason=reason,
        ), self.weights)
        info = {"terminal_reason": reason, "reward_components": components,
                "waypoint_index": self.waypoint_index}
        terminated = reason in ("success", "collision", "off_road", "stagnation")
        truncated = reason == "timeout"
        return self._observation(), reward, terminated, truncated, info

    def render(self):
        if self.render_mode == "ansi":
            return self.city_map.render_ascii(self.path)
        return None

    def close(self) -> None:
        pass
