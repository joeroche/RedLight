"""Versioned reward functions shared by simulation, training, and evaluation."""

from dataclasses import dataclass
from typing import Callable

import numpy as np

from streetcraft.config import ScenarioConfig


# Select 1 (original), 2 (safety), 3 (progress), or 4 (anti-stall and lane progress).
ACTIVE_REWARD_VERSION = 4


@dataclass(frozen=True)
class RewardContext:
    """Measured transition data; terminal decisions belong to the environment."""

    dx: float
    steer_error_sq: float
    throttle_delta: float
    outside_lane_distance: float
    dt: float
    average_forward_speed: float
    speed_window_coverage: float
    first_collision: bool
    goal_reached: bool
    timeout: bool


def reward_v1(context: RewardContext, config: ScenarioConfig) -> tuple[float, dict[str, float]]:
    """Original progress, control, lane exposure, low-speed, and terminal reward."""
    reward = 0.10 * context.dx - config.steer_delta_coef * context.steer_error_sq - 0.001 * context.throttle_delta
    parts = {
        "progress": 0.10 * context.dx,
        "steer": -config.steer_delta_coef * context.steer_error_sq,
        "throttle": -0.001 * context.throttle_delta,
    }
    lane_cost = config.off_lane_cost_per_meter_second * context.dt * context.outside_lane_distance
    reward -= lane_cost
    parts["lane"] = -lane_cost
    deficit = float(np.clip(
        (config.low_speed_threshold - context.average_forward_speed) / config.low_speed_threshold,
        0.0, 1.0,
    ))
    slow_cost = config.low_speed_cost_per_second * context.dt * deficit if context.speed_window_coverage >= 1.0 else 0.0
    reward -= slow_cost
    parts["low_speed"] = -slow_cost
    parts["terminal"] = 0.0
    if context.first_collision:
        parts["terminal"] = -8.0
        reward -= 8.0
    elif context.goal_reached:
        parts["terminal"] = 20.0
        reward += 20.0
    if context.timeout:
        parts["terminal"] = -8.0
        reward -= 8.0
    return float(reward), parts


def _weighted_reward(
    context: RewardContext,
    config: ScenarioConfig,
    *,
    progress_weight: float,
    steer_multiplier: float,
    throttle_weight: float,
    lane_multiplier: float,
    low_speed_multiplier: float,
    terminal_penalty: float,
    completion_bonus: float,
) -> tuple[float, dict[str, float]]:
    """Common components for new versions, retaining configurable base costs."""
    deficit = float(np.clip(
        (config.low_speed_threshold - context.average_forward_speed) / config.low_speed_threshold,
        0.0, 1.0,
    ))
    parts = {
        "progress": progress_weight * context.dx,
        "steer": -steer_multiplier * config.steer_delta_coef * context.steer_error_sq,
        "throttle": -throttle_weight * context.throttle_delta,
        "lane": -lane_multiplier * config.off_lane_cost_per_meter_second * context.dt * context.outside_lane_distance,
        "low_speed": (
            -low_speed_multiplier * config.low_speed_cost_per_second * context.dt * deficit
            if context.speed_window_coverage >= 1.0 else 0.0
        ),
        "terminal": 0.0,
    }
    if context.first_collision:
        parts["terminal"] = -terminal_penalty
    elif context.goal_reached:
        parts["terminal"] = completion_bonus
    if context.timeout:
        parts["terminal"] -= terminal_penalty
    return float(sum(parts.values())), parts


def reward_v2(context: RewardContext, config: ScenarioConfig) -> tuple[float, dict[str, float]]:
    """Prioritize collision avoidance and smooth control; allow cautious slowing."""
    return _weighted_reward(
        context, config,
        progress_weight=0.10,
        steer_multiplier=2.0,
        throttle_weight=0.002,
        lane_multiplier=2.0,
        low_speed_multiplier=0.5,
        terminal_penalty=16.0,
        completion_bonus=30.0,
    )


def reward_v3(context: RewardContext, config: ScenarioConfig) -> tuple[float, dict[str, float]]:
    """Prioritize forward progress and discourage stalls while allowing evasions."""
    return _weighted_reward(
        context, config,
        progress_weight=0.15,
        steer_multiplier=0.5,
        throttle_weight=0.0005,
        lane_multiplier=0.5,
        low_speed_multiplier=2.0,
        terminal_penalty=12.0,
        completion_bonus=25.0,
    )


def reward_v4(context: RewardContext, config: ScenarioConfig) -> tuple[float, dict[str, float]]:
    """Tenfold v3 stall cost, stronger lane costs, and extra in-lane progress."""
    _, parts = _weighted_reward(
        context, config,
        progress_weight=0.15,
        steer_multiplier=0.5,
        throttle_weight=0.0005,
        lane_multiplier=2.0,
        low_speed_multiplier=20.0,
        terminal_penalty=12.0,
        completion_bonus=25.0,
    )
    # Pay for displacement rather than time in the lane; reverse travel removes
    # the same bonus, and a parked car receives no lane-progress reward.
    parts["lane_progress"] = 0.10 * context.dx if context.outside_lane_distance <= 0.0 else 0.0
    return float(sum(parts.values())), parts


RewardFunction = Callable[[RewardContext, ScenarioConfig], tuple[float, dict[str, float]]]

# Register future implementations here, retaining earlier versions.
REWARD_FUNCTIONS: dict[int, RewardFunction] = {
    1: reward_v1,
    2: reward_v2,
    3: reward_v3,
    4: reward_v4,
}


def get_reward_function(version: int) -> RewardFunction:
    """Resolve an explicit version, failing early for an unregistered selection."""
    try:
        return REWARD_FUNCTIONS[version]
    except KeyError:
        raise ValueError(
            f"Unknown reward version {version!r}; available versions: {sorted(REWARD_FUNCTIONS)}"
        ) from None
