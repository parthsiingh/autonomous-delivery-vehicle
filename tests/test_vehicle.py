"""Phase 3 vehicle physics tests."""

from math import isfinite
import pytest

from src.config import DEFAULT_PHYSICS, PhysicsConfig, VehicleConfig, load_physics_config
from src.vehicle import Vehicle


def test_config_loads_from_yaml():
    config = load_physics_config()
    assert config.time_step == 0.1
    assert config.vehicle.max_speed == 3.0
    assert config.vehicle.wheelbase > 0


def test_acceleration_and_position_update():
    car = Vehicle(3.5, 3.5)
    car.step((0, 1))
    assert car.speed > 0
    assert car.x > 3.5
    assert car.y == pytest.approx(3.5)
    assert car.heading == pytest.approx(0)


def test_steering_turns_in_expected_directions():
    left = Vehicle(3.5, 3.5, speed=1.0)
    right = Vehicle(3.5, 3.5, speed=1.0)
    left.step((-1, 0))
    right.step((1, 0))
    assert left.heading < 0 < right.heading
    assert left.y < 3.5 < right.y


def test_braking_coasting_and_no_reverse():
    braking = Vehicle(0, 0, speed=1.0)
    coasting = Vehicle(0, 0, speed=1.0)
    braking.step((0, -1))
    coasting.step((0, 0))
    assert 0 <= braking.speed < coasting.speed < 1.0
    for _ in range(20):
        braking.step((0, -1))
    assert braking.speed == pytest.approx(0)


def test_speed_limit_and_action_clipping():
    car = Vehicle(0, 0)
    for _ in range(500):
        car.step((0, 20))
        assert 0 <= car.speed <= DEFAULT_PHYSICS.vehicle.max_speed
    clipped = Vehicle(0, 0, speed=1)
    full = Vehicle(0, 0, speed=1)
    clipped.step((20, 20))
    full.step((1, 1))
    assert clipped.position == pytest.approx(full.position)
    assert clipped.heading == pytest.approx(full.heading)


def test_numerical_stability_and_invalid_action():
    car = Vehicle(0, 0)
    for i in range(10000):
        car.step((1 if i % 2 else -1, 1 if i % 3 else -1))
    assert all(isfinite(value) for value in (*car.position, car.heading, car.speed))
    with pytest.raises(ValueError):
        car.step((float("nan"), 0))
    with pytest.raises(ValueError):
        car.step((1,))


def test_invalid_physics_rejected():
    with pytest.raises(ValueError):
        PhysicsConfig(0, DEFAULT_PHYSICS.vehicle)
    with pytest.raises(ValueError):
        VehicleConfig(3, 2, 3, 90, 0.6, 0.1)
