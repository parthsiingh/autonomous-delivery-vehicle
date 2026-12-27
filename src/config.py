"""Validated simulation and vehicle settings from configs/default.yaml."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import yaml


@dataclass(frozen=True)
class VehicleConfig:
    max_speed: float
    acceleration: float
    braking: float
    max_steering_angle_degrees: float
    wheelbase: float
    damping: float

    def __post_init__(self) -> None:
        if any(not isfinite(value) or value <= 0 for value in (
            self.max_speed, self.acceleration, self.braking,
            self.max_steering_angle_degrees, self.wheelbase,
        )):
            raise ValueError("Vehicle speed, forces, steering angle and wheelbase must be positive")
        if not isfinite(self.damping) or not 0 <= self.damping < 1:
            raise ValueError("Damping must be in [0, 1)")
        if self.max_steering_angle_degrees >= 90:
            raise ValueError("Maximum steering angle must be below 90 degrees")


@dataclass(frozen=True)
class PhysicsConfig:
    time_step: float
    vehicle: VehicleConfig

    def __post_init__(self) -> None:
        if not isfinite(self.time_step) or self.time_step <= 0:
            raise ValueError("Simulation time step must be positive")


def load_physics_config(path: str | Path | None = None) -> PhysicsConfig:
    """Read the physics values; other YAML sections are used in later phases."""
    if path is None:
        path = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return PhysicsConfig(
        time_step=float(data["simulation"]["time_step"]),
        vehicle=VehicleConfig(**data["vehicle"]),
    )


DEFAULT_PHYSICS = load_physics_config()
