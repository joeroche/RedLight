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
    """Parametric layout for a 2-lane city street with gated right-side parking."""

    x_min: float = -75.0
    x_max: float = 140.0
    lane_width: float = 3.6
    right_lane_y: float = -1.8
    left_lane_y: float = 1.8

    # Curbside parking lies outside travel lanes; downstream right shoulder is open.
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
    far_crosswalk_x_mid: float = 47.5

    # Downstream open right-side shoulder from gate through goal
    # and forward-phase corridor limits.
    parking_bay_x_start: float = 62.0  # ASSUMPTION: gate allows full sedan clearance before cyclist conflict.
    parking_bay_x_end: float = 90.0  # ASSUMPTION: shoulder extends beyond goal plus rear clearance.
    parking_bay_y: float = -4.8
    corridor_y_max: float = 3.35
    corridor_y_min: float = -3.45
    bay_corridor_y_min: float = -5.20
    goal_x: float = 83.0

    @property
    def parking_bay_x(self) -> float:
        return (self.parking_bay_x_start + self.parking_bay_x_end) / 2.0  # HARD LIMIT: markings use the midpoint of the shared shoulder interval.


@dataclass(frozen=True)
class ScenarioConfig:
    """Canonical initial poses, speeds, and randomization toggle for the urban gauntlet."""

    sim_dt: float = 0.002
    substeps: int = 10  # HARD LIMIT: 50 Hz control with 2 ms physics; inspect contacts after every substep.
    randomize: bool = True
    pedestrian_social: bool = True  # ASSUMPTION: enable local pace matching; disable only for matched removal controls.
    sidewalk_ped_anticipation_y: float = -7.8  # ASSUMPTION: visible pedestrian approach threshold, shared by behavior and observation.
    low_speed_window_seconds: float = 2.0  # ASSUMPTION: user accepted two-second rolling forward-speed window; tune in matched experiments.
    low_speed_threshold: float = 4.0  # ASSUMPTION: user accepted 4 m/s minimum average forward progress; does not clamp control.
    low_speed_yield_waiver_s: float = 12.0  # ASSUMPTION: allow up to 12 s of waived speed deficit between periods of normal progress; verify scripted waits remain unchanged.
    low_speed_cost_per_second: float = 0.2  # ASSUMPTION: double the full ungated deficit cost within the in-corridor reward bound.
    off_lane_cost_per_meter_second: float = 0.05  # ASSUMPTION: one metre outside for ten seconds costs 0.5 reward; integrate lane-distance exposure.
    off_road_cost_per_meter_second: float = 0.10  # ASSUMPTION: one metre beyond the roadway for ten seconds adds one reward unit of cost.
    steer_delta_coef: float = 0.025  # ASSUMPTION: squared radian tracking cost; audit against bang-bang.

    # Ego (blue sedan) cruising legally on a green light in the right lane.
    ego_x: float = -12.00000000  # ASSUMPTION: canonical pose from feasible seed 10; verify coupled filter.
    ego_y: float = -1.80000000  # ASSUMPTION: canonical pose from feasible seed 10; verify coupled filter.
    ego_speed: float = 12.48560445  # ASSUMPTION: canonical pose from feasible seed 10; verify coupled filter.
    ego_max_speed: float = 14.0

    # Canonical aggressive follower; randomized episodes sample driver response.
    tailgater_gap: float = 3.29075453  # ASSUMPTION: canonical pose from feasible seed 10; verify coupled filter.
    tailgater_x: float = -19.69075453  # ASSUMPTION: canonical pose from feasible seed 10; verify coupled filter.
    tailgater_y: float = -1.80000000  # ASSUMPTION: canonical pose from feasible seed 10; verify coupled filter.
    tailgater_speed: float = 12.85840464  # ASSUMPTION: canonical pose from feasible seed 10; verify coupled filter.
    tailgater_reaction_s: float = 0.42

    # Two-phase intercept-timed red-light runner (crimson SUV) on cross_south_lane_x.
    runner_x: float = 32.50000000  # ASSUMPTION: canonical pose from feasible seed 10; verify coupled filter.
    runner_y: float = 37.40333696  # ASSUMPTION: canonical pose from feasible seed 10; verify coupled filter.
    runner_speed: float = 10.63979901  # ASSUMPTION: canonical pose from feasible seed 10; verify coupled filter.
    runner_min_speed: float = 8.0
    runner_max_speed: float = 16.0
    runner_commit_ttc_s: float = 1.25
    runner_commit_y: float = 10.5
    runner_intercept_y: float = -2.29231723  # ASSUMPTION: canonical pose from feasible seed 10; verify coupled filter.

    # Cross-street cyclist forcing runner to visibly swerve left/right on ~50% episodes.
    cross_cyc_x: float = 31.10000000  # ASSUMPTION: canonical pose from feasible seed 10; verify coupled filter.
    cross_cyc_y: float = 7.62550900  # ASSUMPTION: canonical pose from feasible seed 10; verify coupled filter.
    cross_cyc_speed: float = -5.10504863  # ASSUMPTION: canonical pose from feasible seed 10; verify coupled filter.

    # Oncoming sedan in the left lane (-x).
    oncoming_x: float = 105.52062431  # ASSUMPTION: canonical pose from feasible seed 10; verify coupled filter.
    oncoming_y: float = 1.80000000  # ASSUMPTION: canonical pose from feasible seed 10; verify coupled filter.
    oncoming_speed: float = 9.65152110  # ASSUMPTION: canonical pose from feasible seed 10; verify coupled filter.

    # Five pedestrians populating both sides of the far crosswalk (x ~ 46.4 - 48.5).
    ped0_x: float = 46.2  # ASSUMPTION: 0.6 m pedestrian tracks exceed 0.5 m hull diameter; verify no overlap.
    ped0_y: float = 9.88608335  # ASSUMPTION: canonical pose from feasible seed 10; verify coupled filter.
    ped0_speed: float = -1.15677598  # ASSUMPTION: canonical pose from feasible seed 10; verify coupled filter.

    ped1_x: float = 47.4  # ASSUMPTION: 0.6 m pedestrian tracks exceed 0.5 m hull diameter; verify no overlap.
    ped1_y: float = 10.61452513  # ASSUMPTION: canonical pose from feasible seed 10; verify coupled filter.
    ped1_speed: float = -1.18335962  # ASSUMPTION: canonical pose from feasible seed 10; verify coupled filter.

    ped2_x: float = 46.8  # ASSUMPTION: 0.6 m pedestrian tracks exceed 0.5 m hull diameter; verify no overlap.
    ped2_y: float = -6.59394876  # ASSUMPTION: canonical pose from feasible seed 10; verify coupled filter.
    ped2_speed: float = 0.88483785  # ASSUMPTION: canonical pose from feasible seed 10; verify coupled filter.

    ped3_x: float = 48.0  # ASSUMPTION: 0.6 m pedestrian tracks exceed 0.5 m hull diameter; verify no overlap.
    ped3_y: float = -8.10921167  # ASSUMPTION: canonical pose from feasible seed 10; verify coupled filter.
    ped3_speed: float = 1.07663219  # ASSUMPTION: canonical pose from feasible seed 10; verify coupled filter.

    ped4_x: float = 48.6  # ASSUMPTION: 0.6 m pedestrian tracks exceed 0.5 m hull diameter; verify no overlap.
    ped4_y: float = -1.47226220  # ASSUMPTION: canonical pose from feasible seed 10; verify coupled filter.
    ped4_speed: float = 1.21126357  # ASSUMPTION: canonical pose from feasible seed 10; verify coupled filter.

    ped_trigger_dist: float = 21.82770401  # ASSUMPTION: canonical pose from feasible seed 10; verify coupled filter.
    ped_sprint_speed: float = 2.93013316  # ASSUMPTION: canonical pose from feasible seed 10; verify coupled filter.

    # Sidewalk biker yields into road when a pedestrian blocks the riding line.
    sidewalk_cyc_x: float = 50.28458629  # ASSUMPTION: canonical pose from feasible seed 10; verify coupled filter.
    sidewalk_cyc_y: float = -6.66286610  # ASSUMPTION: canonical pose from feasible seed 10; verify coupled filter.
    sidewalk_cyc_speed: float = 2.97284733  # ASSUMPTION: canonical pose from feasible seed 10; verify coupled filter.
    sidewalk_dart_dist: float = 15.19460110  # ASSUMPTION: canonical pose from feasible seed 10; verify coupled filter.
    sidewalk_target_y: float = -1.79527850  # ASSUMPTION: canonical pose from feasible seed 10; verify coupled filter.

    max_episode_steps: int = 3000  # HARD LIMIT: requested 60 s safety cap at 50 Hz.


@dataclass(frozen=True)
class EpisodeParams:
    """Resolved per-episode initial poses, modes, and speeds for dynamic actors."""

    ego_x: float
    ego_y: float
    ego_speed: float
    tailgater_gap: float
    tailgater_x: float
    tailgater_y: float
    tailgater_speed: float
    runner_x: float
    runner_y: float
    runner_speed: float
    runner_intercept_y: float
    cross_cyc_active: bool
    cross_cyc_x: float
    cross_cyc_y: float
    cross_cyc_speed: float
    runner_swerve_dir: int  # -1 (west/-x), 0 (straight), +1 (east/+x)
    runner_swerve_offset: float
    oncoming_x: float
    oncoming_y: float
    oncoming_speed: float
    ped0_y: float
    ped0_speed: float
    ped1_y: float
    ped1_speed: float
    ped2_y: float
    ped2_speed: float
    ped3_y: float
    ped3_speed: float
    ped4_y: float
    ped4_speed: float
    ped_trigger_dist: float
    ped_sprint_speed: float
    sidewalk_cyc_x: float
    sidewalk_cyc_y: float
    sidewalk_cyc_speed: float
    sidewalk_dart_dist: float
    sidewalk_target_y: float
    blocker_x: float = 89.0  # ASSUMPTION: deterministic canonical blocker start; randomized episodes derive a safe headway.
    blocker_speed: float = 1.5  # ASSUMPTION: canonical queue speed; randomized episodes derive arrival speed.
    runner_feint: float = 0.0  # ASSUMPTION: reset-sampled non-cyclist lane drift in meters.
    interaction_x: float = 65.0  # ASSUMPTION: pedestrian conflict lies inside shoulder opening.
    dive_speed: float = 3.2  # ASSUMPTION: cyclist lateral servo target in m/s.
    ped_reactions: tuple[float, ...] = (0.0, 0.4, 0.0, 0.4, 0.2)  # ASSUMPTION: individual trigger offsets, meters.
    regime: str = "C"
    tailgater_reaction_s: float = 0.42  # ASSUMPTION: canonical delayed driver; random episodes sample the delay.
    tailgater_braking: float = 6.2  # ASSUMPTION: canonical maximum deceleration in m/s²; verify physical stopping distance.
    tailgater_aggressiveness: float = 0.9  # ASSUMPTION: unitless short-headway preference; sampled per episode.
    sidewalk_merge: bool = True
    runner_mode: str = "swerve_left"
    ped_mode: str = "ns"

    @classmethod
    def from_config(cls, cfg: ScenarioConfig) -> "EpisodeParams":
        return cls(
            ego_x=cfg.ego_x,
            ego_y=cfg.ego_y,
            ego_speed=cfg.ego_speed,
            tailgater_gap=cfg.tailgater_gap,
            tailgater_x=cfg.tailgater_x,
            tailgater_y=cfg.tailgater_y,
            tailgater_speed=cfg.tailgater_speed,
            runner_x=cfg.runner_x,
            runner_y=cfg.runner_y,
            runner_speed=cfg.runner_speed,
            runner_intercept_y=cfg.runner_intercept_y,
            cross_cyc_active=True,
            cross_cyc_x=cfg.cross_cyc_x,
            cross_cyc_y=cfg.cross_cyc_y,
            cross_cyc_speed=cfg.cross_cyc_speed,
            runner_swerve_dir=1,
            runner_swerve_offset=2.5,
            oncoming_x=cfg.oncoming_x,
            oncoming_y=cfg.oncoming_y,
            oncoming_speed=cfg.oncoming_speed,
            ped0_y=cfg.ped0_y,
            ped0_speed=cfg.ped0_speed,
            ped1_y=cfg.ped1_y,
            ped1_speed=cfg.ped1_speed,
            ped2_y=cfg.ped2_y,
            ped2_speed=cfg.ped2_speed,
            ped3_y=cfg.ped3_y,
            ped3_speed=cfg.ped3_speed,
            ped4_y=cfg.ped4_y,
            ped4_speed=cfg.ped4_speed,
            ped_trigger_dist=cfg.ped_trigger_dist,
            ped_sprint_speed=cfg.ped_sprint_speed,
            sidewalk_cyc_x=cfg.sidewalk_cyc_x,
            sidewalk_cyc_y=cfg.sidewalk_cyc_y,
            sidewalk_cyc_speed=cfg.sidewalk_cyc_speed,
            sidewalk_dart_dist=cfg.sidewalk_dart_dist,
            sidewalk_target_y=cfg.sidewalk_target_y,
            tailgater_reaction_s=cfg.tailgater_reaction_s,
            runner_mode="swerve_left",
            ped_mode="ns",
        )
