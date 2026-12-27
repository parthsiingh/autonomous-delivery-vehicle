"""Fixed-step, forward-only kinematic delivery vehicle."""

from dataclasses import dataclass, field
from math import cos, isfinite, pi, radians, sin, tan
from typing import Sequence

from .config import DEFAULT_PHYSICS, PhysicsConfig


@dataclass
class Vehicle:
    """Vehicle pose and speed in world units, radians and units per second.

    Heading 0 points right. Positive heading turns clockwise on the map's
    downward-positive y-axis. Steering -1 turns left; +1 turns right.
    """

    x: float
    y: float
    heading: float = 0.0
    speed: float = 0.0
    physics: PhysicsConfig = field(default_factory=lambda: DEFAULT_PHYSICS, repr=False)

    def __post_init__(self) -> None:
        if not all(isfinite(value) for value in (self.x, self.y, self.heading, self.speed)):
            raise ValueError("Vehicle state must be finite")
        if not 0 <= self.speed <= self.physics.vehicle.max_speed:
            raise ValueError("Initial speed must be within [0, max_speed]")

    @property
    def position(self) -> tuple[float, float]:
        return self.x, self.y

    def step(self, action: Sequence[float]) -> None:
        """Apply [steering, throttle] for one configured simulation time step.

        Actions are clipped to [-1, 1]. Negative throttle brakes but never
        reverses. Damping slows the vehicle while coasting. Bicycle-inspired
        yaw rate is speed / wheelbase * tan(steering angle).
        """
        if len(action) != 2 or not all(isfinite(float(value)) for value in action):
            raise ValueError("Action must contain two finite numbers")
        steering = max(-1.0, min(1.0, float(action[0])))
        throttle = max(-1.0, min(1.0, float(action[1])))
        cfg = self.physics.vehicle
        dt = self.physics.time_step

        if throttle >= 0:
            self.speed += throttle * cfg.acceleration * dt
        else:
            self.speed += throttle * cfg.braking * dt
        self.speed = max(0.0, min(cfg.max_speed, self.speed))
        self.speed *= max(0.0, 1.0 - cfg.damping * dt)

        steer_angle = radians(cfg.max_steering_angle_degrees) * steering
        self.heading += (self.speed / cfg.wheelbase) * tan(steer_angle) * dt
        self.heading = (self.heading + pi) % (2 * pi) - pi
        self.x += self.speed * cos(self.heading) * dt
        self.y += self.speed * sin(self.heading) * dt
