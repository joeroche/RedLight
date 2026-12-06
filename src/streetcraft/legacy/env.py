"""Gymnasium environment backed by pure MuJoCo physics and offscreen rendering."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import replace
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from streetcraft.legacy.actors import TrafficCoordinator, body_world_vel, body_yaw, projected_geom_extent
from streetcraft.config import EpisodeParams, RoadSpec, ScenarioConfig
from streetcraft.scene_builder import build_street_xml
from streetcraft import rewards


def _body_surface_dist(pos_a: np.ndarray, pos_b: np.ndarray) -> float:
    return float(math.hypot(float(pos_a[0] - pos_b[0]), float(pos_a[1] - pos_b[1])))


def is_kinematically_solvable(ep: EpisodeParams, road: RoadSpec, reaction_s: float) -> bool:
    """Check coupled kinematic invariants for tailgater, runner, peds, oncoming, and sidewalk biker."""
    if not (9.8 <= ep.ego_speed <= 13.0):
        return False

    # Accept safe braking scenes too; no required rear-end or narrow gap band.
    if ep.tailgater_gap <= 0.0 or ep.tailgater_speed < 0.0:  # HARD LIMIT: initial vehicles must not overlap or reverse.
        return False

    # 2. Two-phase runner intercept course stays well inside [8, 16] m/s authority.
    target_x = road.cross_south_lane_x + ep.runner_swerve_dir * ep.runner_swerve_offset
    t_run = (target_x - ep.ego_x) / ep.ego_speed
    req_run_spd = (ep.runner_y - ep.runner_intercept_y) / t_run
    if not (9.0 <= req_run_spd <= 14.5) or not (-2.70 <= ep.runner_intercept_y <= -1.90):
        return False
    if ep.cross_cyc_active:
        if ep.runner_swerve_dir not in (-1, 1):
            return False
        if abs(ep.cross_cyc_x - target_x) < 2.2:
            return False
        t_earliest = (road.cross_street_x_start - 2.2 - ep.ego_x) / 14.0
        y_cc_early = ep.cross_cyc_y + ep.cross_cyc_speed * t_earliest
        if abs(y_cc_early) < 4.3:
            return False

    # 3. Coupled crosswalk panic-sprint pedestrians + oncoming gap.
    t_cw = (road.far_crosswalk_x_mid - ep.ego_x) / ep.ego_speed
    t_trig = (road.far_crosswalk_x_mid - ep.ped_trigger_dist - ep.ego_x) / ep.ego_speed
    dt_sprint = t_cw - t_trig
    if not (17.5 <= ep.ped_trigger_dist <= 22.5) or not (2.55 <= ep.ped_sprint_speed <= 3.05):
        return False

    x_onc_at_int = ep.oncoming_x - ep.oncoming_speed * t_run
    x_onc_at_cw = ep.oncoming_x - ep.oncoming_speed * t_cw
    if ep.ped_mode == "ns":
        y0_cw = ep.ped0_y + ep.ped0_speed * t_trig - ep.ped_sprint_speed * dt_sprint
        y1_cw = ep.ped1_y + ep.ped1_speed * t_trig - ep.ped_sprint_speed * dt_sprint
        if x_onc_at_int < 56.0 or not (52.0 <= x_onc_at_cw <= 63.0):
            return False
        if not (0.95 <= y0_cw <= 2.65 and 1.15 <= y1_cw <= 3.30):
            return False
    elif ep.ped_mode == "sn":
        y2_cw = ep.ped2_y + ep.ped2_speed * t_trig + ep.ped_sprint_speed * dt_sprint
        y3_cw = ep.ped3_y + ep.ped3_speed * t_trig + ep.ped_sprint_speed * dt_sprint
        if x_onc_at_int < 70.0 or not (73.5 <= x_onc_at_cw <= 93.0):
            return False
        if not (-2.65 <= y2_cw <= -1.10 and -3.35 <= y3_cw <= -1.45):
            return False
    else:
        return False

    # 4. Sidewalk biker reaches the shared open shoulder before the finale.
    if ep.sidewalk_cyc_x < 50.0:
        return False
    sc_x_at_cw = ep.sidewalk_cyc_x + ep.sidewalk_cyc_speed * t_cw
    if not (road.parking_bay_x_start - 3.0 <= sc_x_at_cw <= road.parking_bay_x_end - 3.0):  # ASSUMPTION: rider must arrive near the shared shoulder, with entry and end clearance.
        return False
    if not (-2.4 <= ep.sidewalk_target_y <= -0.9):
        return False
    return True


class UrbanStreetEnv(gym.Env[np.ndarray, np.ndarray]):
    """Pure-Python MuJoCo + Gymnasium environment for coupled urban interactions.

    Action space (Box[-1, 1], shape=(2,)):
        action[0]: continuous throttle/brake command (-1 full brake, +1 full throttle)
        action[1]: continuous steering command (-1 right, +1 left)
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        render_mode: str | None = None,
        road: RoadSpec | None = None,
        config: ScenarioConfig | None = None,
        render_width: int = 1280,
        render_height: int = 720,
        terminate_on_collision: bool = True,
        randomize: bool | None = None,
        reward_version: int | None = None,
    ) -> None:
        super().__init__()
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render_mode={render_mode!r}")
        self.render_mode = render_mode
        self.road = road or RoadSpec()
        self.cfg = config or ScenarioConfig()
        # Only the Windows versioned trainer opts in; the default legacy reward
        # and the separate native Sim v2 reward contract stay independent.
        self.reward_version = reward_version
        self._reward_function = rewards.get_reward_function(reward_version) if reward_version is not None else None
        self.randomize = self.cfg.randomize if randomize is None else randomize
        self.render_width = render_width
        self.render_height = render_height
        self.terminate_on_collision = terminate_on_collision

        xml = build_street_xml(self.road, self.cfg)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.traffic = TrafficCoordinator(self.model, self.cfg, self.road)
        self._ego_hull = self.model.geom("ego_hull").id
        self._biker_hull = self.model.geom("cyc_sidewalk_hull").id
        self.episode_params = EpisodeParams.from_config(self.cfg)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(111,), dtype=np.float32)  # HARD LIMIT: 86 original slots, 24 actor heading components and one yielding flag.

        self._geom_tags: dict[int, str] = {
            int(self.model.geom("ego_hull").id): "ego",
            int(self.model.geom("tailgater_hull").id): "tailgater",
            int(self.model.geom("oncoming_hull").id): "oncoming",
            int(self.model.geom("runner_hull").id): "runner",
            int(self.model.geom("blocker_hull").id): "blocker",
            int(self.model.geom("sidewalk_ped_hull").id): "sidewalk_ped",
            int(self.model.geom("cyc_cross_hull").id): "cyc_cross",
            int(self.model.geom("cyc_sidewalk_hull").id): "cyc_sidewalk",
            int(self.model.geom("ped_0_hull").id): "ped_0",
            int(self.model.geom("ped_1_hull").id): "ped_1",
            int(self.model.geom("ped_2_hull").id): "ped_2",
            int(self.model.geom("ped_3_hull").id): "ped_3",
            int(self.model.geom("ped_4_hull").id): "ped_4",
        }
        for i in range(self.model.ngeom):
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
            if gname.startswith("parked_") and gname.endswith("_hull"):
                self._geom_tags[i] = "parked"
            elif gname.startswith("building_"):
                self._geom_tags[i] = "building"

        self._tagged_geom = np.zeros(self.model.ngeom, dtype=bool)
        self._tagged_geom[list(self._geom_tags)] = True
        self._renderer: mujoco.Renderer | None = None
        self._camera = mujoco.MjvCamera()
        self._smooth_cam_x = self.cfg.ego_x
        self._step_count = 0
        if self.cfg.low_speed_window_seconds <= 0.0 or self.cfg.low_speed_threshold <= 0.0:  # HARD LIMIT: rolling duration and divisor must be positive.
            raise ValueError("Low-speed window and threshold must be positive")
        self._forward_steps = deque(maxlen=math.ceil(self.cfg.low_speed_window_seconds / self.dt))
        self._low_speed_yield_steps = 0
        self._low_speed_yield_limit = math.ceil(self.cfg.low_speed_yield_waiver_s / self.dt)
        self._steer_state = 0.0
        self._prev_action = np.zeros(2, dtype=np.float64)
        self._min_runner_dist = float("inf")
        self._min_tailgater_gap = float("inf")
        self._min_oncoming_dist = float("inf")
        self._min_cyc_cross_dist = float("inf")
        self._min_cyc_sidewalk_dist = float("inf")
        self._min_ped_dist = float("inf")
        self._ever_crashed = False
        self._ever_oob = False
        self._goal_reached = False
        self._first_crash_partner: str | None = None
        self._first_crash_time: float | None = None
        self._terminal_reason: str | None = None
        self._any_npc_crash = False
        self._npc_crash_pairs = set()
        self._pedestrian_impacts: list[dict[str, Any]] = []
        self._pedestrian_impact_pairs: set[tuple[str, str]] = set()

    @property
    def dt(self) -> float:
        return self.cfg.sim_dt * self.cfg.substeps

    def _sample_solvable_episode(
        self,
        ped_mode: str | None = None,
        cross_cyc_active: bool | None = None,
        runner_swerve_dir: int | None = None,
        sn_pinch_bay: bool | None = None,
        ood_stress: bool = False,
    ) -> EpisodeParams:
        """Sample randomized actors with coupled runner/ped/oncoming/biker solvability."""
        rng = self.np_random
        p_mode = ped_mode or ("ns" if rng.random() < 0.5 else "sn")
        cc_active = bool(rng.random() < 0.5) if cross_cyc_active is None else bool(cross_cyc_active)
        if runner_swerve_dir not in (None, -1, 0, 1):  # HARD LIMIT: supported directed mode encoding.
            raise ValueError("runner_swerve_dir must be -1, 0, or 1")
        if cc_active and runner_swerve_dir == 0:  # HARD LIMIT: active cyclist requires a directed dodge.
            raise ValueError("Active cross cyclist requires a directed runner dodge")
        if not cc_active and runner_swerve_dir not in (None, 0):  # HARD LIMIT: inactive cyclist uses smooth feint mode.
            raise ValueError("Inactive cross cyclist requires runner_swerve_dir=0")
        if cc_active:
            sw_dir = runner_swerve_dir if runner_swerve_dir in (-1, 1) else (1 if rng.random() < 0.5 else -1)
            r_mode = "swerve_left" if sw_dir == 1 else "swerve_right"
        else:
            sw_dir = 0
            r_mode = "feint"

        spd_mul = (
            (lambda lo, hi: float(rng.uniform(lo, hi) * rng.uniform(0.92, 1.08)))
            if ood_stress
            else (lambda lo, hi: float(rng.uniform(lo, hi)))
        )

        if p_mode not in ("ns", "sn"):
            raise ValueError(f"Unknown pedestrian mode: {p_mode}")
        for _ in range(4096):  # ASSUMPTION: fail loudly after bounded rejection work; never substitute modes.
            ego_x = self.cfg.ego_x
            ego_v = float(rng.uniform(10.0, 12.6))

            tail_gap = float(rng.uniform(2.9, 3.3)) if ood_stress else float(rng.uniform(3.0, 4.4))
            tail_x = ego_x - 4.40 - tail_gap
            tail_speed = float(ego_v + rng.uniform(0.0, 0.45))

            sw_off = float(rng.uniform(2.0, 2.55)) if cc_active else 0.0
            target_x = self.road.cross_south_lane_x + sw_dir * sw_off
            t_run = (target_x - ego_x) / ego_v
            run_intercept_y = float(rng.uniform(-2.60, -2.00))
            run_speed = spd_mul(10.3, 12.8)
            run_y = run_intercept_y + run_speed * t_run

            if cc_active:
                cc_x = 31.1 if sw_dir == 1 else 33.9
                if rng.random() < 0.55:
                    cc_speed = float(rng.uniform(4.8, 5.5))
                    cc_y = -float(rng.uniform(7.8, 9.1))
                else:
                    cc_speed = -float(rng.uniform(4.6, 5.2))
                    cc_y = float(rng.uniform(7.2, 8.2))
            else:
                cc_x = self.road.cross_south_lane_x + 14.0
                cc_y = -75.0
                cc_speed = 0.0

            t_cw = (self.road.far_crosswalk_x_mid - ego_x) / ego_v
            trig_dist = float(rng.uniform(18.0, 22.0))
            t_trig = (self.road.far_crosswalk_x_mid - trig_dist - ego_x) / ego_v
            dt_sprint = t_cw - t_trig
            sprint_spd = float(rng.uniform(2.6, 3.0))

            pinch_bay = bool(rng.random() < 0.35) if sn_pinch_bay is None else bool(sn_pinch_bay)

            if p_mode == "ns":
                onc_speed = spd_mul(8.5, 10.5)
                onc_x = float(rng.uniform(53.5, 61.5)) + onc_speed * t_cw

                ped0_spd = -float(rng.uniform(0.95, 1.20))
                ped1_spd = -float(rng.uniform(0.95, 1.20))
                y0_cw = float(rng.uniform(1.15, 2.00))
                y1_cw = y0_cw + float(rng.uniform(0.35, 0.75))
                ped0_y = y0_cw + sprint_spd * dt_sprint - ped0_spd * t_trig
                ped1_y = y1_cw + sprint_spd * dt_sprint - ped1_spd * t_trig

                ped2_spd = float(rng.uniform(0.85, 1.10))
                ped3_spd = float(rng.uniform(0.85, 1.10))
                ped2_y = -float(rng.uniform(6.3, 7.6))
                ped3_y = -float(rng.uniform(7.0, 8.3))
                ped4_spd = float(rng.uniform(1.15, 1.35))
                ped4_y = 4.3 - ped4_spd * t_cw
            else:
                onc_speed = spd_mul(8.5, 10.4)
                if pinch_bay:
                    onc_x = float(rng.uniform(86.0, 91.5)) + onc_speed * t_cw
                else:
                    onc_x = float(rng.uniform(77.0, 82.0)) + onc_speed * t_cw

                ped2_spd = float(rng.uniform(0.95, 1.20))
                ped3_spd = float(rng.uniform(0.95, 1.20))
                y2_cw = -float(rng.uniform(1.30, 2.05))
                y3_cw = y2_cw - float(rng.uniform(0.35, 0.75))
                ped2_y = y2_cw - sprint_spd * dt_sprint - ped2_spd * t_trig
                ped3_y = y3_cw - sprint_spd * dt_sprint - ped3_spd * t_trig

                ped0_spd = -float(rng.uniform(0.85, 1.10))
                ped1_spd = -float(rng.uniform(0.85, 1.10))
                ped0_y = float(rng.uniform(6.3, 7.6))
                ped1_y = float(rng.uniform(7.0, 8.3))
                ped4_spd = -float(rng.uniform(1.15, 1.35))
                ped4_y = -4.3 - ped4_spd * t_cw

            sc_spd = spd_mul(2.1, 3.0)
            sc_x_cw = float(rng.uniform(61.5, 67.2))
            sc_x = max(50.2, sc_x_cw - sc_spd * t_cw)
            sc_y = -float(rng.uniform(6.55, 6.90))
            if p_mode == "sn" and pinch_bay:
                sc_dart_dist = float(rng.uniform(16.5, 20.5))
                sc_target_y = -float(rng.uniform(1.10, 1.55))
            else:
                sc_dart_dist = float(rng.uniform(13.5, 19.5))
                sc_target_y = -float(rng.uniform(1.25, 2.15))

            candidate = EpisodeParams(
                ego_x=ego_x,
                ego_y=self.cfg.ego_y,
                ego_speed=ego_v,
                tailgater_gap=tail_gap,
                tailgater_x=tail_x,
                tailgater_y=self.cfg.tailgater_y,
                tailgater_speed=tail_speed,
                runner_x=self.cfg.runner_x,
                runner_y=run_y,
                runner_speed=run_speed,
                runner_intercept_y=run_intercept_y,
                cross_cyc_active=cc_active,
                cross_cyc_x=cc_x,
                cross_cyc_y=cc_y,
                cross_cyc_speed=cc_speed,
                runner_swerve_dir=sw_dir,
                runner_swerve_offset=sw_off,
                oncoming_x=onc_x,
                oncoming_y=self.cfg.oncoming_y,
                oncoming_speed=onc_speed,
                ped0_y=ped0_y,
                ped0_speed=ped0_spd,
                ped1_y=ped1_y,
                ped1_speed=ped1_spd,
                ped2_y=ped2_y,
                ped2_speed=ped2_spd,
                ped3_y=ped3_y,
                ped3_speed=ped3_spd,
                ped4_y=ped4_y,
                ped4_speed=ped4_spd,
                ped_trigger_dist=trig_dist,
                ped_sprint_speed=sprint_spd,
                sidewalk_cyc_x=sc_x,
                sidewalk_cyc_y=sc_y,
                sidewalk_cyc_speed=sc_spd,
                sidewalk_dart_dist=sc_dart_dist,
                sidewalk_target_y=sc_target_y,
                runner_mode=r_mode,
                ped_mode=p_mode,
            )
            if is_kinematically_solvable(candidate, self.road, self.cfg.tailgater_reaction_s):
                scene = replace(candidate,
                    blocker_x=onc_x + 8.0,  # ASSUMPTION: start second oncoming behind first with 3.6 m bumper clearance.
                    blocker_speed=(onc_x + 8.0 - (self.road.parking_bay_x_start + 12.0)) / (t_cw + 3.0),  # ASSUMPTION: arrive near finale after crosswalk; avoids unsafe initial rear approach.
                    runner_feint=float(rng.uniform(-0.45, 0.45)),  # ASSUMPTION: subtle non-cyclist lane drift.
                    sidewalk_cyc_x=candidate.sidewalk_cyc_x + 2.0,  # ASSUMPTION: shift rider with pedestrian entry to preserve interaction timing.
                    interaction_x=float(rng.uniform(self.road.parking_bay_x_start + 4.5, self.road.parking_bay_x_start + 7.0)),  # ASSUMPTION: visible sidewalk conflict within open shoulder.
                    dive_speed=float(rng.uniform(2.8, 3.6)),  # ASSUMPTION: reachable lateral cyclist speeds.
                    ped_reactions=tuple(float(v) for v in rng.uniform(-0.12, 0.12, size=5)),  # ASSUMPTION: individual half-meter panic thresholds.
                )
                return scene

        raise RuntimeError(f"No feasible episode for ped_mode={p_mode}, cross_cyc_active={cc_active}, swerve={sw_dir}")

    def _sample_driver(self, scene: EpisodeParams, regime: str | None) -> EpisodeParams:
        rng = self.np_random
        regime = str(rng.choice(("A", "B", "C"))) if regime is None else regime
        if regime not in ("A", "B", "C"):
            raise ValueError("regime must be A, B, or C")
        if regime == "A":
            gap = float(rng.uniform(14.0, 23.0))  # ASSUMPTION: room for straight emergency braking with a prompt follower.
            speed = float(scene.ego_speed + rng.uniform(-1.0, 0.0))  # ASSUMPTION: patient follower starts no faster than ego.
            reaction = float(rng.uniform(0.12, 0.28))  # ASSUMPTION: attentive response in seconds.
            braking = float(rng.uniform(7.5, 8.2))  # ASSUMPTION: strong brakes, bounded by existing traffic authority.
            aggression = float(rng.uniform(0.05, 0.25))  # ASSUMPTION: patient drivers retain longer time headway.
        elif regime == "B":
            gap = float(rng.uniform(8.0, 12.0))  # ASSUMPTION: moving lateral yield is feasible before a faster follower arrives.
            speed = float(scene.ego_speed + rng.uniform(2.0, 3.0))  # ASSUMPTION: visible closing speed distinguishes the passing regime.
            reaction = float(rng.uniform(0.65, 0.9))  # ASSUMPTION: late driver notices the lane opening after a delay.
            braking = float(rng.uniform(4.5, 5.5))  # ASSUMPTION: moderate braking permits a fast pass after ego moves aside.
            aggression = float(rng.uniform(0.7, 0.9))  # ASSUMPTION: short headway distinguishes the passing driver.
        else:
            gap = scene.tailgater_gap
            speed = float(scene.tailgater_speed + rng.uniform(0.0, 0.3))  # ASSUMPTION: preserve the hard scene's tight initial chase.
            reaction = float(rng.uniform(0.5, 0.75))  # ASSUMPTION: late response requires prompt evasive action.
            braking = float(rng.uniform(4.0, 5.0))  # ASSUMPTION: weak braking makes straight emergency stops hazardous.
            aggression = float(rng.uniform(0.85, 1.0))  # ASSUMPTION: aggressive follower accepts very short headway.
        return replace(scene, regime=regime, tailgater_gap=gap,
                       tailgater_x=scene.ego_x - 4.4 - gap,  # HARD LIMIT: initial separation includes both car half-lengths.
                       tailgater_speed=speed, tailgater_reaction_s=reaction,
                       tailgater_braking=braking, tailgater_aggressiveness=aggression,
                       sidewalk_merge=regime != "A")

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        use_random = self.randomize
        req_ped_mode = None
        req_cc_active = None
        req_sw_dir = None
        req_pinch_bay = None
        ood_stress = False
        if options is not None:
            unknown = set(options) - {"randomize", "ped_mode", "cross_cyc_active", "runner_swerve_dir", "sn_pinch_bay", "ood_stress", "regime"}
            if unknown:
                raise ValueError(f"Unknown reset options: {sorted(unknown)}")
            if "randomize" in options:
                use_random = bool(options["randomize"])
            req_ped_mode = options.get("ped_mode")
            if "cross_cyc_active" in options:
                req_cc_active = bool(options["cross_cyc_active"])
            if "runner_swerve_dir" in options:
                req_sw_dir = int(options["runner_swerve_dir"])
            if "sn_pinch_bay" in options:
                req_pinch_bay = bool(options["sn_pinch_bay"])
            ood_stress = bool(options.get("ood_stress", False))

        self.episode_params = (
            self._sample_solvable_episode(
                ped_mode=req_ped_mode,
                cross_cyc_active=req_cc_active,
                runner_swerve_dir=req_sw_dir,
                sn_pinch_bay=req_pinch_bay,
                ood_stress=ood_stress,
            )
            if use_random
            else EpisodeParams.from_config(self.cfg)
        )
        if use_random:
            self.episode_params = self._sample_driver(self.episode_params, (options or {}).get("regime"))
        self.traffic.reset(self.data, self.episode_params)
        self._step_count = 0
        if self.cfg.low_speed_window_seconds <= 0.0 or self.cfg.low_speed_threshold <= 0.0:  # HARD LIMIT: rolling duration and divisor must be positive.
            raise ValueError("Low-speed window and threshold must be positive")
        self._forward_steps = deque(maxlen=math.ceil(self.cfg.low_speed_window_seconds / self.dt))
        self._low_speed_yield_steps = 0
        self._steer_state = 0.0
        self._prev_action[:] = 0.0
        self._smooth_cam_x = self.episode_params.ego_x
        self._min_runner_dist = float("inf")
        self._min_tailgater_gap = float("inf")
        self._min_oncoming_dist = float("inf")
        self._min_cyc_cross_dist = float("inf")
        self._min_cyc_sidewalk_dist = float("inf")
        self._min_ped_dist = float("inf")
        self._ever_crashed = False
        self._ever_oob = False
        self._goal_reached = False
        self._first_crash_partner = None
        self._first_crash_time = None
        self._terminal_reason = None
        self._any_npc_crash = False
        self._npc_crash_pairs = set()
        self._pedestrian_impacts = []
        self._pedestrian_impact_pairs = set()
        obs = self._get_obs()
        info = self._build_info(ego_collision_partner=None)
        return obs, info

    def _biker_pass_margin(self) -> float:
        # HARD LIMIT: project both actual rotated box hulls onto world x.
        ego_extent = np.dot(np.abs(self.data.geom_xmat[self._ego_hull][:3]), self.model.geom_size[self._ego_hull])
        bike_extent = np.dot(np.abs(self.data.geom_xmat[self._biker_hull][:3]), self.model.geom_size[self._biker_hull])
        return float(self.data.geom_xpos[self._ego_hull][0] - ego_extent - self.data.geom_xpos[self._biker_hull][0] - bike_extent)

    def _is_oob(self, ego_x: float, ego_y: float) -> bool:
        y_min = self.road.bay_corridor_y_min if ego_x >= self.road.far_crosswalk_x_end and ego_x <= self.road.parking_bay_x_end else self.road.corridor_y_min  # ASSUMPTION: physical parked cars enforce shoulder gate, rather than an invisible lane wall.
        return ego_y > self.road.corridor_y_max or ego_y < y_min

    def _in_finish_corridor(self) -> bool:
        """Require the full rotated hull inside driving lanes or the open shoulder."""
        signs = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        corners = self.data.geom_xpos[self._ego_hull] + (signs * self.model.geom_size[self._ego_hull]) @ self.data.geom_xmat[self._ego_hull].reshape(3, 3).T
        x, y = corners[:, 0], corners[:, 1]
        lane_bottom = self.road.right_lane_y - self.road.lane_width / 2.0  # HARD LIMIT: physical right driving-lane edge.
        lane_top = self.road.left_lane_y + self.road.lane_width / 2.0  # HARD LIMIT: physical left driving-lane edge.
        if not np.all((x >= self.road.x_min) & (x <= self.road.x_max) & (y >= -self.road.road_half_width) & (y <= lane_top)):
            return False
        if not np.any(y < lane_bottom):
            return True
        shoulder_x = list(x[y <= lane_bottom])
        # Check the footprint clipped below the lane edge, including edge intersections.
        # Corners alone miss a rotated hull crossing the concave shoulder-end boundary.
        for i, p in enumerate(corners):
            for q in corners[i + 1:]:
                if (p[1] - lane_bottom) * (q[1] - lane_bottom) < 0.0:  # HARD LIMIT: interpolate only segments that cross the physical lane edge.
                    shoulder_x.append(p[0] + (q[0] - p[0]) * (lane_bottom - p[1]) / (q[1] - p[1]))
        return bool(min(shoulder_x) >= self.road.parking_bay_x_start and max(shoulder_x) <= self.road.parking_bay_x_end)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        throttle_brake = float(act[0])
        steer_target = float(act[1]) * 0.42  # ASSUMPTION: ego actuator command range, radians.
        steer_error_sq = (steer_target - self._steer_state) ** 2

        d_throttle = abs(float(act[0] - self._prev_action[0]))  # HARD LIMIT: previous throttle is observed, including reset value.
        self._prev_action[:] = act

        max_delta = 2.0 * self.dt
        self._steer_state += float(np.clip(steer_target - self._steer_state, -max_delta, max_delta))

        accel_cmd = throttle_brake * (4.5 if throttle_brake >= 0.0 else 8.2)
        prev_x = float(self.data.xpos[self.traffic.ego.body_id][0])

        # Apply controls at 50 Hz; check hull contacts after every physics substep.
        sim_t = float(self.data.time)
        ego_braking = self.traffic.ego.apply_control(
            self.model,
            self.data,
            accel_cmd,
            self._steer_state,
            max_speed=self.cfg.ego_max_speed,
        )
        self.traffic.step_actors(self.data, ego_braking, sim_t)

        ego_collision_partner: str | None = None
        ego_collision_time: float | None = None
        for _ in range(self.cfg.substeps):
            mujoco.mj_step(self.model, self.data)  # HARD LIMIT: inspect every physics substep; 10 ms batching missed real contacts.
            ego_hit, npc_hit = self._inspect_contacts()
            if npc_hit:
                self._any_npc_crash = True
            if ego_hit is not None and ego_collision_partner is None:
                ego_collision_partner = ego_hit
                ego_collision_time = float(self.data.time)

        self._step_count += 1
        ego_pos = self.data.xpos[self.traffic.ego.body_id]
        oob_now = self._is_oob(float(ego_pos[0]), float(ego_pos[1]))

        first_fail_now = False
        if ego_collision_partner is not None and not self._ever_crashed:
            self._ever_crashed = True
            self._first_crash_partner = ego_collision_partner
            self._first_crash_time = ego_collision_time
            first_fail_now = True
        if oob_now:
            self._ever_oob = True

        goal_now = (
            not self._goal_reached
            and not self._ever_crashed
            and float(ego_pos[0]) >= self.road.goal_x
            and self._in_finish_corridor()
            and self._biker_pass_margin() >= 0.0  # HARD LIMIT: actual rotated ego rear must clear actual bicycle front.
        )
        if goal_now:
            self._goal_reached = True

        if self._terminal_reason is None:
            if ego_collision_partner is not None:
                self._terminal_reason = ego_collision_partner
            elif goal_now:
                self._terminal_reason = "clear"

        self._smooth_cam_x += 0.14 * (float(ego_pos[0]) - self._smooth_cam_x)

        self._update_clearance_metrics()
        dx = min(float(ego_pos[0]), self.road.goal_x) - min(prev_x, self.road.goal_x)  # ASSUMPTION: pay progress only to task goal; overshooting while following the biker earns nothing.
        ego_vx, ego_vy, _ = body_world_vel(self.model, self.data, self.traffic.ego.body_id)
        reward = 0.10 * dx - self.cfg.steer_delta_coef * steer_error_sq - 0.001 * d_throttle  # ASSUMPTION: small control costs preserve net forward progress; distance telescopes.
        reward_parts = {"progress": 0.10 * dx, "steer": -self.cfg.steer_delta_coef * steer_error_sq, "throttle": -0.001 * d_throttle}  # ASSUMPTION: same coefficients as reward expression.
        x, y = map(float, ego_pos[:2])
        outside_distance = max(0.0, abs(y - self.road.right_lane_y) - self.road.lane_width / 2.0)  # HARD LIMIT: distance of ego center beyond the right driving lane.
        main_road_excess = max(0.0, abs(y) - self.road.road_half_width)
        cross_street_excess = max(0.0, self.road.cross_street_x_start - x, x - self.road.cross_street_x_end)
        off_road_distance = min(main_road_excess, cross_street_excess)  # HARD LIMIT: distance of ego center to the nearer roadway strip.
        lane_cost = self.cfg.off_lane_cost_per_meter_second * self.dt * outside_distance
        lane_cost += self.cfg.off_road_cost_per_meter_second * self.dt * off_road_distance
        reward -= lane_cost
        reward_parts["lane"] = -lane_cost
        self._forward_steps.append(float(ego_pos[0]) - prev_x)
        average_speed, coverage = self._average_forward_speed()
        deficit = float(np.clip((self.cfg.low_speed_threshold - average_speed) / self.cfg.low_speed_threshold, 0.0, 1.0))  # HARD LIMIT: normalize shortfall; negative progress receives the full configured cost.
        if deficit <= 0.0:
            self._low_speed_yield_steps = 0
        slow_cost = 0.0
        if coverage >= 1.0 and deficit > 0.0:  # HARD LIMIT: apply the deficit only after a full rolling window.
            if self._yielding_to_conflict():
                self._low_speed_yield_steps += 1
            else:
                slow_cost = self.cfg.low_speed_cost_per_second * self.dt * deficit
        reward -= slow_cost
        reward_parts["low_speed"] = -slow_cost
        reward_parts["terminal"] = 0.0
        if first_fail_now:
            reward_parts["terminal"] = -8.0  # ASSUMPTION: stationary failure cost.
            reward -= 8.0  # ASSUMPTION: stationary crash cost; late failure cannot beat safe completion.
        elif goal_now:
            reward_parts["terminal"] = 20.0  # ASSUMPTION: stationary goal bonus.
            reward += 20.0  # ASSUMPTION: clear lower bound exceeds all late-failure and stall upper bounds.

        terminated = bool(
            (self.terminate_on_collision and ego_collision_partner is not None) or goal_now
        )
        truncated = self._step_count >= self.cfg.max_episode_steps and not terminated
        if truncated and self._terminal_reason is None:
            self._terminal_reason = "timeout"
        if self._reward_function is not None:
            reward, reward_parts = self._reward_function(rewards.RewardContext(
                dx=dx, steer_error_sq=steer_error_sq, throttle_delta=d_throttle,
                outside_lane_distance=outside_distance, dt=self.dt,
                average_forward_speed=average_speed, speed_window_coverage=coverage,
                first_collision=first_fail_now, goal_reached=goal_now, timeout=truncated,
            ), self.cfg)
        obs = self._get_obs()
        info = self._build_info(ego_collision_partner=ego_collision_partner)
        info["reward_parts"] = reward_parts
        return obs, float(reward), terminated, truncated, info

    def _inspect_contacts(self) -> tuple[str | None, bool]:
        ego_hit: str | None = None
        npc_hit = False
        vehicles = {"ego", "tailgater", "oncoming", "runner", "blocker", "parked"}
        # Most contacts are tires on road. Filter in NumPy before reading rare hull contacts.
        relevant = self._tagged_geom[self.data.contact.geom1] | self._tagged_geom[self.data.contact.geom2]
        for idx in np.flatnonzero(relevant):
            con = self.data.contact[int(idx)]
            g1, g2 = int(con.geom1), int(con.geom2)
            t1 = self._geom_tags.get(g1)
            t2 = self._geom_tags.get(g2)
            if t1 is None and t2 is None:
                continue
            pedestrian = t1 if t1 in self.traffic.pedestrian_controls else t2 if t2 in self.traffic.pedestrian_controls else None
            vehicle = t2 if pedestrian == t1 else t1
            if pedestrian is not None and vehicle in vehicles:
                pair = (vehicle, pedestrian)
                if pair not in self._pedestrian_impact_pairs:
                    died = self.traffic.kill_pedestrian(self.data, pedestrian)
                    self._pedestrian_impact_pairs.add(pair)
                    self._pedestrian_impacts.append(dict(vehicle=vehicle, pedestrian=pedestrian, time_s=float(self.data.time), caused_death=died))
            elif pedestrian is not None and vehicle in (None, "building"):
                continue  # HARD LIMIT: pedestrian ground/rest contact is not a vehicle crash or a new death.
            if t1 == "ego" or t2 == "ego":
                other = t2 if t1 == "ego" else t1
                partner = other if other is not None else "curb"
                if ego_hit is None:
                    ego_hit = partner
            elif t1 != t2 and (t1 is not None or t2 is not None):
                npc_hit = True
                self._npc_crash_pairs.add(tuple(sorted((t1 or "static", t2 or "static"))))
        return ego_hit, npc_hit

    def _update_clearance_metrics(self) -> None:
        ego_pos = self.data.xpos[self.traffic.ego.body_id]
        tail_pos = self.data.xpos[self.traffic.tailgater.body_id]
        run_pos = self.data.xpos[self.traffic.runner.body_id]
        onc_pos = self.data.xpos[self.traffic.oncoming.body_id]
        cc_pos = self.data.xpos[self.traffic.cyc_cross.body_id]
        sc_pos = self.data.xpos[self.traffic.cyc_sidewalk.body_id]

        self._min_runner_dist = min(self._min_runner_dist, _body_surface_dist(ego_pos, run_pos))
        tail_gap = float(ego_pos[0] - tail_pos[0]) - 4.40
        self._min_tailgater_gap = min(self._min_tailgater_gap, tail_gap)
        self._min_oncoming_dist = min(self._min_oncoming_dist, _body_surface_dist(ego_pos, onc_pos))
        if self.episode_params.cross_cyc_active:
            self._min_cyc_cross_dist = min(self._min_cyc_cross_dist, _body_surface_dist(ego_pos, cc_pos))
        self._min_cyc_sidewalk_dist = min(self._min_cyc_sidewalk_dist, _body_surface_dist(ego_pos, sc_pos))
        for ped in self.traffic.peds:
            p_pos = self.data.xpos[ped["body"]]
            self._min_ped_dist = min(self._min_ped_dist, _body_surface_dist(ego_pos, p_pos))

    def _average_forward_speed(self) -> tuple[float, float]:
        elapsed = len(self._forward_steps) * self.dt
        if not self._forward_steps:
            return 0.0, 0.0
        return sum(self._forward_steps) / elapsed, min(1.0, elapsed / self.cfg.low_speed_window_seconds)  # HARD LIMIT: observed window coverage is a fraction of its configured duration.

    def _yielding_to_conflict(self) -> bool:
        """Report whether traffic can still waive the forward-speed cost."""
        return self._low_speed_yield_steps < self._low_speed_yield_limit and self._has_traffic_conflict()

    def _has_traffic_conflict(self) -> bool:
        """Detect nearby measured or predicted physical conflicts."""
        ego = self.data.xpos[self.traffic.ego.body_id]
        vx, vy, _ = body_world_vel(self.model, self.data, self.traffic.ego.body_id)
        yaw = body_yaw(self.data, self.traffic.ego.body_id)
        for gid in self._geom_tags:
            if gid == self._ego_hull:
                continue
            tag = self._geom_tags[gid]
            if tag == "cyc_cross" and not self.episode_params.cross_cyc_active:
                continue
            pos = self.data.geom_xpos[gid]
            dx, dy = pos[:2] - ego[:2]
            if tag == "tailgater" and -18.0 < dx < 5.0:  # ASSUMPTION: close rear traffic can require lateral yielding or waiting for a pass.
                tvx, _, _ = body_world_vel(self.model, self.data, self.traffic.tailgater.body_id)
                if tvx > vx + 0.5 and abs(dy) < 3.6:  # ASSUMPTION: only a closing follower near the two driving paths is a rear conflict.
                    return True
            bid = int(self.model.geom_bodyid[gid])
            avx, avy, _ = body_world_vel(self.model, self.data, bid)
            horizon = float(np.clip(dx / max(2.0, vx - avx), 0.0, 4.0))  # ASSUMPTION: forecast at most four seconds with a bounded stopped-ego denominator.
            future_dy = dy + (avy - vy) * horizon
            ego_lat = 2.2 * abs(math.sin(yaw)) + 0.9 * abs(math.cos(yaw))  # HARD LIMIT: rotated sedan half-width projected onto world y.
            actor_lat = projected_geom_extent(self.model, self.data, gid, np.array([0.0, 1.0, 0.0]))
            buffer = ego_lat + actor_lat + 0.5  # ASSUMPTION: half-metre buffer permits pedestrian entry before physical overlap.
            intersects = min(dy, future_dy) < buffer and max(dy, future_dy) > -buffer
            if -2.0 < dx < 24.0 and intersects:  # ASSUMPTION: 24 m stand-off covers braking while the rear-overlap margin covers passing traffic.
                return True
        return False

    def _get_obs(self) -> np.ndarray:
        ego_pos = self.data.xpos[self.traffic.ego.body_id]
        ego_vx, ego_vy, ego_wz = body_world_vel(self.model, self.data, self.traffic.ego.body_id)
        ego_yaw = body_yaw(self.data, self.traffic.ego.body_id)
        ego_speed = math.hypot(ego_vx, ego_vy)

        lane_offset = float(ego_pos[1]) - self.road.right_lane_y
        dist_left = self.road.lane_width - float(ego_pos[1])
        dist_right = float(ego_pos[1]) + self.road.lane_width
        dist_crosswalk = self.road.far_crosswalk_x_start - float(ego_pos[0])

        feats: list[float] = [
            ego_speed,
            ego_vx,
            ego_vy,
            ego_yaw,
            ego_wz,
            lane_offset,
            self._steer_state,
            dist_left,
            dist_right,
            dist_crosswalk,
        ]

        actor_bodies = [
            self.traffic.tailgater.body_id, self.traffic.runner.body_id,
            self.traffic.oncoming.body_id, self.traffic.cyc_cross.body_id,
            self.traffic.cyc_sidewalk.body_id,
            *(p["body"] for p in self.traffic.peds),
            self.traffic.blocker.body_id, self.traffic.sidewalk_ped_id,
        ]
        for bid in actor_bodies:
            active = bid != self.traffic.cyc_cross.body_id or self.episode_params.cross_cyc_active
            if not active:
                feats.extend([0.0] * 5)  # HARD LIMIT: absent actors contribute zero, including presence mask.
                continue
            apos = self.data.xpos[bid]
            avx, avy, _ = body_world_vel(self.model, self.data, bid)
            feats.extend([float(apos[0] - ego_pos[0]), float(apos[1] - ego_pos[1]), avx - ego_vx, avy - ego_vy, float(active)])
        feats.extend([
            self.road.stop_bar_x - float(ego_pos[0]), self._prev_action[0],
            self.road.parking_bay_x_start - float(ego_pos[0]),
            self.road.parking_bay_x_end - float(ego_pos[0]),
            self.road.bay_corridor_y_min - float(ego_pos[1]),
            (self.cfg.max_episode_steps - self._step_count) * self.dt,
            float(self.traffic._runner_committed), float(self.traffic._sidewalk_dart_triggered),
            *map(float, self.traffic._ped_latches),
            float(self.data.xpos[self.traffic.sidewalk_ped_id][1] > self.cfg.sidewalk_ped_anticipation_y),  # ASSUMPTION: visible pedestrian sidewalk entry.
        ])
        feats.extend(self._average_forward_speed())
        for bid in actor_bodies:
            active = bid != self.traffic.cyc_cross.body_id or self.episode_params.cross_cyc_active
            yaw = body_yaw(self.data, bid) - ego_yaw
            feats.extend([math.cos(yaw), math.sin(yaw)] if active else [0.0, 0.0])  # HARD LIMIT: absent actors have zero heading components.
        feats.append(float(self._yielding_to_conflict()))
        return np.asarray(feats, dtype=np.float32)

    def _build_info(self, ego_collision_partner: str | None) -> dict[str, Any]:
        ego_pos = self.data.xpos[self.traffic.ego.body_id]
        ego_vx, ego_vy, ego_wz = body_world_vel(self.model, self.data, self.traffic.ego.body_id)
        tail_pos = self.data.xpos[self.traffic.tailgater.body_id]
        run_pos = self.data.xpos[self.traffic.runner.body_id]
        cc_pos = self.data.xpos[self.traffic.cyc_cross.body_id]
        sc_pos = self.data.xpos[self.traffic.cyc_sidewalk.body_id]
        ped0_pos = self.data.xpos[self.traffic.peds[0]["body"]]
        return {
            **({"reward_version": self.reward_version} if self.reward_version is not None else {}),
            "time_s": float(self.data.time),
            "phase": int(np.searchsorted([self.road.stop_bar_x, self.road.far_crosswalk_x_start, self.road.far_crosswalk_x_end], ego_pos[0])) + 1,  # ASSUMPTION: report runner, crosswalk and downstream finale from shared geometry.
            "steer_state": self._steer_state,
            "steer_angle": float(np.mean([self.data.qpos[adr] for adr in self.traffic.ego.steer_qpos_adrs])),
            "biker_committed": self.traffic._sidewalk_dart_triggered,
            "biker_pass_margin": self._biker_pass_margin(),
            "runner_committed": self.traffic._runner_committed,
            "blocker_x": float(self.data.xpos[self.traffic.blocker.body_id][0]),
            "ego_x": float(ego_pos[0]),
            "ego_y": float(ego_pos[1]),
            "ego_yaw": body_yaw(self.data, self.traffic.ego.body_id),
            "ego_wz": float(ego_wz),
            "ego_speed": math.hypot(ego_vx, ego_vy),
            "tailgater_x": float(tail_pos[0]),
            "tailgater_speed": body_world_vel(self.model, self.data, self.traffic.tailgater.body_id)[0],
            "regime": self.episode_params.regime,
            "tailgater_y": float(tail_pos[1]),
            "tailgater_accel_cmd": self.traffic._tail_accel_cmd,
            "yielding_to_conflict": self._yielding_to_conflict(),
            "dead_pedestrians": sorted(self.traffic.dead_pedestrians),
            "ego_pedestrian_impacts": [dict(event) for event in self._pedestrian_impacts if event["vehicle"] == "ego"],
            "npc_pedestrian_impacts": [dict(event) for event in self._pedestrian_impacts if event["vehicle"] != "ego"],
            "runner_x": float(run_pos[0]),
            "runner_y": float(run_pos[1]),
            "cross_cyc_active": self.episode_params.cross_cyc_active,
            "cross_cyc_x": float(cc_pos[0]),
            "cross_cyc_y": float(cc_pos[1]),
            "sidewalk_cyc_x": float(sc_pos[0]),
            "sidewalk_cyc_y": float(sc_pos[1]),
            "ped0_y": float(ped0_pos[1]),
            "collision_now": ego_collision_partner,
            "ego_collision": self._ever_crashed,
            "oob": self._ever_oob,
            "goal_reached": self._goal_reached,
            "runner_mode": self.episode_params.runner_mode,
            "ped_mode": self.episode_params.ped_mode,
            "terminal_reason": self._terminal_reason
            or ("timeout" if self._step_count >= self.cfg.max_episode_steps else "active"),
            "collision_partner": self._first_crash_partner,
            "collision_time_s": self._first_crash_time,
            "any_npc_crash": self._any_npc_crash,
            "npc_crash_pairs": sorted(self._npc_crash_pairs),
            "min_runner_dist_m": self._min_runner_dist,
            "min_tailgater_gap_m": self._min_tailgater_gap,
            "min_oncoming_dist_m": self._min_oncoming_dist,
            "min_cyc_cross_dist_m": self._min_cyc_cross_dist,
            "min_cyc_sidewalk_dist_m": self._min_cyc_sidewalk_dist,
            "min_ped_dist_m": self._min_ped_dist,
        }

    def render(self) -> np.ndarray | None:
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.model, height=self.render_height, width=self.render_width
            )
        self._camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._camera.lookat[:] = [self._smooth_cam_x + 5.5, -0.2, 0.8]
        self._camera.distance = 30.0
        self._camera.azimuth = -14.0
        self._camera.elevation = -21.0
        self._renderer.update_scene(self.data, camera=self._camera)
        return self._renderer.render()

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_camera", None)
        state["_renderer"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._camera = mujoco.MjvCamera()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
