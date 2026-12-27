"""Inspectable reward calculation for local route following and safe delivery."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class RewardWeights:
    route_progress: float
    delivery_success: float
    collision: float
    off_road: float
    time_penalty: float
    stagnation: float
    obstacle_proximity: float
    excessive_speed_near_goal: float

    def __post_init__(self) -> None:
        values = vars(self)
        if any(not isfinite(v) for v in values.values()):
            raise ValueError("Reward weights must be finite")
        if self.route_progress <= 0 or self.delivery_success <= 0:
            raise ValueError("Progress and delivery weights must be positive")
        if any(getattr(self, name) > 0 for name in (
            "collision", "off_road", "time_penalty", "stagnation",
            "obstacle_proximity", "excessive_speed_near_goal",
        )):
            raise ValueError("Penalty weights cannot be positive")


@dataclass(frozen=True)
class RewardInputs:
    route_progress: float
    obstacle_clearance: float
    distance_to_goal: float
    speed: float
    stop_speed: float
    terminal_reason: str | None = None


def calculate_reward(inputs: RewardInputs, weights: RewardWeights) -> tuple[float, dict[str, float]]:
    """Return total reward and every separately inspectable component.

    Progress is a signed decrease in estimated remaining route length. A
    negative time cost ensures standing still cannot earn positive reward.
    """
    if not all(isfinite(v) for v in (
        inputs.route_progress, inputs.obstacle_clearance,
        inputs.distance_to_goal, inputs.speed, inputs.stop_speed,
    )):
        raise ValueError("Reward inputs must be finite")
    components = {
        "route_progress": weights.route_progress * max(-0.5, min(0.5, inputs.route_progress)),
        "delivery_success": 0.0,
        "collision": 0.0,
        "off_road": 0.0,
        "time_penalty": weights.time_penalty,
        "stagnation": 0.0,
        "obstacle_proximity": weights.obstacle_proximity * max(0.0, 1.0 - inputs.obstacle_clearance),
        "excessive_speed_near_goal": 0.0,
    }
    if inputs.distance_to_goal < 1.5 and inputs.speed > inputs.stop_speed:
        components["excessive_speed_near_goal"] = weights.excessive_speed_near_goal * min(1.0, (inputs.speed - inputs.stop_speed) / 2.0)
    if inputs.terminal_reason == "success":
        components["delivery_success"] = weights.delivery_success
    elif inputs.terminal_reason in ("collision", "off_road", "stagnation"):
        components[inputs.terminal_reason] = getattr(weights, inputs.terminal_reason)
    return float(sum(components.values())), components
