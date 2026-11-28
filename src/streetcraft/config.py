"""Road geometry, physics constants, and actor initial conditions."""

from dataclasses import dataclass


# Collision bitmasks so tires roll only on road asphalt while chassis/bodies
# collide physically across actors, curbs, and parked cars.
BIT_ROAD = 1
BIT_TIRE = 2
BIT_EGO = 4
BIT_TRAFFIC = 8
BIT_CYCLIST = 16
BIT_PEDESTRIAN = 32
BIT_STATIC = 64


@dataclass(frozen=True)
class RoadSpec:
    """Parametric layout for a 2-lane city street with continuous bilateral parking."""

    x_min: float = -75.0
    x_max: float = 140.0
    lane_width: float = 3.6
    right_lane_y: float = -1.8
    left_lane_y: float = 1.8

    # Continuous curbside parking lanes on both sides outside the travel lanes.
    parking_width: float = 2.4
    road_half_width: float = 6.0  # 3.6 m travel + 2.4 m parking lane per side
    right_park_y: float = -4.8
    left_park_y: float = 4.8

    curb_height: float = 0.18
    curb_width: float = 0.24
    sidewalk_width: float = 4.8

    # 4-way intersection and crosswalk geometry.
    near_crosswalk_x_start: float = 25.0
    near_crosswalk_x_end: float = 28.4
    stop_bar_x: float = 23.6

    cross_street_x_start: float = 29.5
    cross_street_x_end: float = 44.5
    cross_south_lane_x: float = 32.5
    cross_north_lane_x: float = 41.5

    far_crosswalk_x_start: float = 45.8
    far_crosswalk_x_end: float = 49.2

    # Downstream open right-side parallel-parking bay (~7.94 m bumper-to-bumper)
    # and forward-phase corridor limits.
    parking_bay_x_start: float = 66.68
    parking_bay_x_end: float = 74.62
    parking_bay_x: float = 70.65
    parking_bay_y: float = -4.8
    corridor_y_limit: float = 3.25
    goal_x: float = 75.0


@dataclass(frozen=True)
class ScenarioConfig:
    """Canonical initial poses, speeds, and randomization toggle for the urban gauntlet."""

    sim_dt: float = 0.002
    substeps: int = 10  # 50 Hz control step (0.02 s), checked in two 5-substep halves
    randomize: bool = True
    steer_delta_coef: float = 0.08

    # Ego (blue sedan) cruising legally on a green light in the right lane.
    ego_x: float = -12.0
    ego_y: float = -1.8
    ego_speed: float = 11.5
    ego_max_speed: float = 14.0

    # Tight tailgater (amber coupe) less than one car length behind ego.
    tailgater_x: float = -20.6  # 4.2 m bumper-to-bumper gap
    tailgater_y: float = -1.8
    tailgater_speed: float = 11.8
    tailgater_reaction_s: float = 0.42

    # Cyclist cruising upstream of the intersection, encroaching on the right travel lane.
    cyclist_x: float = 1.0
    cyclist_y: float = -2.45
    cyclist_speed: float = 4.0

    # Red-light runner (crimson SUV) barreling southbound (-y) on cross_south_lane_x.
    runner_x: float = 32.5
    runner_y: float = 38.8
    runner_speed: float = 11.4

    # Oncoming sedan in the left lane (-x), leaving a temporary weave window.
    oncoming_x: float = 104.0
    oncoming_y: float = 1.8
    oncoming_speed: float = 9.5

    # Crosswalk pedestrians on the far crosswalk (x ~ 46.6 - 47.4):
    # ped_0 & ped_1 walk from left curb across the left lane into ego's swerved path.
    ped0_x: float = 47.4
    ped0_y: float = 7.4
    ped0_speed: float = -1.05

    ped1_x: float = 46.6
    ped1_y: float = 8.0
    ped1_speed: float = -1.10

    ped2_x: float = 26.8
    ped2_y: float = -7.6
    ped2_speed: float = 0.0

    max_episode_steps: int = 460  # 9.2 s at 50 Hz


@dataclass(frozen=True)
class EpisodeParams:
    """Resolved per-episode initial poses, modes, and speeds for dynamic actors."""

    ego_x: float
    ego_y: float
    ego_speed: float
    tailgater_x: float
    tailgater_y: float
    tailgater_speed: float
    cyclist_x: float
    cyclist_y: float
    cyclist_speed: float
    runner_x: float
    runner_y: float
    runner_speed: float
    oncoming_x: float
    oncoming_y: float
    oncoming_speed: float
    ped0_y: float
    ped0_speed: float
    ped1_y: float
    ped1_speed: float
    ped2_y: float
    ped2_speed: float
    runner_mode: str = "early"
    ped_mode: str = "ns"

    @classmethod
    def from_config(cls, cfg: ScenarioConfig) -> "EpisodeParams":
        return cls(
            ego_x=cfg.ego_x,
            ego_y=cfg.ego_y,
            ego_speed=cfg.ego_speed,
            tailgater_x=cfg.tailgater_x,
            tailgater_y=cfg.tailgater_y,
            tailgater_speed=cfg.tailgater_speed,
            cyclist_x=cfg.cyclist_x,
            cyclist_y=cfg.cyclist_y,
            cyclist_speed=cfg.cyclist_speed,
            runner_x=cfg.runner_x,
            runner_y=cfg.runner_y,
            runner_speed=cfg.runner_speed,
            oncoming_x=cfg.oncoming_x,
            oncoming_y=cfg.oncoming_y,
            oncoming_speed=cfg.oncoming_speed,
            ped0_y=cfg.ped0_y,
            ped0_speed=cfg.ped0_speed,
            ped1_y=cfg.ped1_y,
            ped1_speed=cfg.ped1_speed,
            ped2_y=cfg.ped2_y,
            ped2_speed=cfg.ped2_speed,
            runner_mode="early",
            ped_mode="ns",
        )
