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


@dataclass(frozen=True)
class ScenarioConfig:
    """Initial poses and speeds for the red-light runner + crosswalk double-swerve episode."""

    sim_dt: float = 0.002
    substeps: int = 10  # 50 Hz control step (0.02 s)

    # Ego (blue sedan) cruising legally on a green light in the right lane.
    ego_x: float = -2.0
    ego_y: float = -1.8
    ego_speed: float = 11.5

    # Tight tailgater (amber coupe) less than one car length behind ego.
    tailgater_x: float = -10.8
    tailgater_y: float = -1.8
    tailgater_speed: float = 11.7
    tailgater_reaction_s: float = 0.42

    # Red-light runner (crimson sedan) barreling southbound (-y) on cross_south_lane_x.
    runner_x: float = 32.5
    runner_y: float = 29.0
    runner_speed: float = 11.4

    # Oncoming sedan in the left lane (-x), far enough ahead to leave a temporary escape window.
    oncoming_x: float = 104.0
    oncoming_y: float = 1.8
    oncoming_speed: float = 9.5

    # Cyclist cruising along the far-side bike/lane margin downstream.
    cyclist_x: float = 64.0
    cyclist_y: float = -3.15
    cyclist_speed: float = 4.0

    # Crosswalk pedestrians on the far crosswalk (x ~ 46.6 - 47.4):
    # ped_0 & ped_1 walk from left curb across the left lane directly into ego's swerved path.
    ped0_x: float = 47.4
    ped0_y: float = 5.4
    ped0_speed: float = -1.00

    ped1_x: float = 46.6
    ped1_y: float = 6.0
    ped1_speed: float = -1.05

    ped2_x: float = 26.8
    ped2_y: float = -7.6
    ped2_speed: float = 0.0

    max_episode_steps: int = 310  # 6.2 s at 50 Hz
