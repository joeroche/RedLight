"""Gymnasium environment backed by pure MuJoCo physics and offscreen rendering."""

from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from streetcraft.actors import TrafficCoordinator, body_world_vel, body_yaw
from streetcraft.config import EpisodeParams, RoadSpec, ScenarioConfig
from streetcraft.scene_builder import build_street_xml


def _body_surface_dist(pos_a: np.ndarray, pos_b: np.ndarray) -> float:
    return float(math.hypot(float(pos_a[0] - pos_b[0]), float(pos_a[1] - pos_b[1])))


def is_kinematically_solvable(ep: EpisodeParams, road: RoadSpec, reaction_s: float) -> bool:
    """Check coupled kinematic invariants across all 4 (runner_mode, ped_mode) quadrants."""
    if not (10.0 <= ep.ego_speed <= 12.8):
        return False
    if ep.ego_speed <= ep.cyclist_speed + 2.0:
        return False

    # 1. Upstream cyclist overlaps ego's right-lane path with enough room to cut back before runner.
    if not (-2.62 <= ep.cyclist_y <= -2.23):
        return False
    t_catch = (ep.cyclist_x - ep.ego_x) / (ep.ego_speed - ep.cyclist_speed)
    x_catch = ep.ego_x + ep.ego_speed * t_catch
    max_catch_x = 12.8 if ep.runner_mode == "late" else 17.5
    if not (0.70 <= t_catch <= 2.35 and x_catch <= max_catch_x):
        return False

    # 2. Straight-line hard braking (-8.2 m/s^2) guarantees tailgater rear-end conflict.
    gap0 = (ep.ego_x - 2.20) - (ep.tailgater_x + 2.20)
    ego_stop_d = (ep.ego_speed**2) / (2.0 * 8.2)
    tail_stop_d = ep.tailgater_speed * reaction_s + (ep.tailgater_speed**2) / (2.0 * 6.0)
    if gap0 > 5.4 or (tail_stop_d - ego_stop_d) <= gap0 + 1.0:
        return False

    # 3. Bimodal runner: early clears left lane by t_front; late blocks left lane through t_rear.
    t_front = (road.cross_south_lane_x - 0.90 - 2.20 - ep.ego_x) / ep.ego_speed
    t_rear = (road.cross_south_lane_x + 0.90 + 2.20 - ep.ego_x) / ep.ego_speed
    if ep.runner_mode == "early":
        y_run_at_front = ep.runner_y - ep.runner_speed * t_front
        if not (-3.50 <= y_run_at_front <= -2.10):
            return False
    elif ep.runner_mode == "late":
        y_run_at_rear = ep.runner_y - ep.runner_speed * t_rear
        if not (3.10 <= y_run_at_rear <= 4.90):
            return False
    else:
        return False

    # 4. Bimodal crosswalk pedestrians + oncoming gap.
    cw_mid_x = 0.5 * (road.far_crosswalk_x_start + road.far_crosswalk_x_end)
    t_cw = (cw_mid_x - ep.ego_x) / ep.ego_speed
    x_onc_at_int = ep.oncoming_x - ep.oncoming_speed * t_front
    x_onc_at_cw = ep.oncoming_x - ep.oncoming_speed * t_cw
    y_ped0 = ep.ped0_y + ep.ped0_speed * t_cw
    y_ped1 = ep.ped1_y + ep.ped1_speed * t_cw

    if ep.ped_mode == "ns":
        if x_onc_at_int < 56.0 or not (52.0 <= x_onc_at_cw <= 63.0):
            return False
        if not (0.95 <= y_ped0 <= 2.55 and 1.10 <= y_ped1 <= 3.30):
            return False
    elif ep.ped_mode == "sn":
        if x_onc_at_int < 68.0 or not (75.0 <= x_onc_at_cw <= 85.0):
            return False
        if not (-2.65 <= y_ped0 <= -1.60 and -3.30 <= y_ped1 <= -1.80):
            return False
    else:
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
    ) -> None:
        super().__init__()
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render_mode={render_mode!r}")
        self.render_mode = render_mode
        self.road = road or RoadSpec()
        self.cfg = config or ScenarioConfig()
        self.randomize = self.cfg.randomize if randomize is None else randomize
        self.render_width = render_width
        self.render_height = render_height
        self.terminate_on_collision = terminate_on_collision

        xml = build_street_xml(self.road, self.cfg)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.traffic = TrafficCoordinator(self.model, self.cfg, self.road)
        self.episode_params = EpisodeParams.from_config(self.cfg)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(35,), dtype=np.float32)

        self._geom_tags: dict[int, str] = {
            int(self.model.geom("ego_hull").id): "ego",
            int(self.model.geom("tailgater_hull").id): "tailgater",
            int(self.model.geom("oncoming_hull").id): "oncoming",
            int(self.model.geom("runner_hull").id): "runner",
            int(self.model.geom("cyclist_hull").id): "cyclist",
            int(self.model.geom("ped_0_hull").id): "ped_0",
            int(self.model.geom("ped_1_hull").id): "ped_1",
            int(self.model.geom("ped_2_hull").id): "ped_2",
        }
        for i in range(self.model.ngeom):
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
            if gname.startswith("parked_") and gname.endswith("_hull"):
                self._geom_tags[i] = "parked"

        self._renderer: mujoco.Renderer | None = None
        self._camera = mujoco.MjvCamera()
        self._smooth_cam_x = self.cfg.ego_x
        self._step_count = 0
        self._steer_state = 0.0
        self._prev_action = np.zeros(2, dtype=np.float64)
        self._prev_lane_err = 0.0
        self._min_runner_dist = float("inf")
        self._min_tailgater_gap = float("inf")
        self._min_oncoming_dist = float("inf")
        self._min_cyclist_dist = float("inf")
        self._min_ped_dist = float("inf")
        self._ever_crashed = False
        self._ever_oob = False
        self._goal_reached = False
        self._first_crash_partner: str | None = None
        self._first_crash_time: float | None = None
        self._terminal_reason: str | None = None
        self._any_npc_crash = False

    @property
    def dt(self) -> float:
        return self.cfg.sim_dt * self.cfg.substeps

    def _sample_solvable_episode(
        self,
        runner_mode: str | None = None,
        ped_mode: str | None = None,
        ood_stress: bool = False,
    ) -> EpisodeParams:
        """Sample wide bimodal NPC spawns/speeds and verify kinematic solvability."""
        rng = self.np_random
        cw_mid_x = 0.5 * (self.road.far_crosswalk_x_start + self.road.far_crosswalk_x_end)
        r_mode = runner_mode or ("early" if rng.random() < 0.5 else "late")
        p_mode = ped_mode or ("ns" if rng.random() < 0.5 else "sn")
        spd_mul = (lambda lo, hi: float(rng.uniform(lo, hi) * rng.uniform(0.90, 1.10))) if ood_stress else (lambda lo, hi: float(rng.uniform(lo, hi)))

        for _ in range(128):
            ego_x = self.cfg.ego_x
            ego_v = float(rng.uniform(10.0, 12.8))
            t_front = (self.road.cross_south_lane_x - 0.90 - 2.20 - ego_x) / ego_v
            t_rear = (self.road.cross_south_lane_x + 0.90 + 2.20 - ego_x) / ego_v
            t_cw = (cw_mid_x - ego_x) / ego_v

            tail_gap = float(rng.uniform(2.6, 3.2)) if ood_stress else float(rng.uniform(3.2, 5.0))
            tail_x = ego_x - 4.40 - tail_gap
            tail_speed = float(ego_v + rng.uniform(-0.1, 0.7)) * (float(rng.uniform(0.90, 1.10)) if ood_stress else 1.0)

            cyc_x = float(rng.uniform(-3.0, 7.0))
            cyc_y = float(rng.uniform(-2.60, -2.25))
            cyc_speed = spd_mul(3.4, 4.7)

            run_speed = spd_mul(10.4, 12.6)
            if r_mode == "early":
                run_y = float(rng.uniform(-3.20, -2.25)) + run_speed * t_front
            else:
                run_y = float(rng.uniform(3.40, 4.50)) + run_speed * t_rear

            if p_mode == "ns":
                onc_speed = spd_mul(8.5, 10.6)
                onc_x = float(rng.uniform(53.5, 61.5)) + onc_speed * t_cw
                ped0_speed = -spd_mul(0.92, 1.24)
                ped1_speed = -spd_mul(0.95, 1.28)
                ped0_y_cw = float(rng.uniform(1.20, 2.25))
                ped1_y_cw = float(ped0_y_cw + rng.uniform(0.25, 0.85))
            else:
                onc_speed = spd_mul(8.5, 10.2)
                onc_x = float(rng.uniform(76.0, 83.5)) + onc_speed * t_cw
                ped0_speed = spd_mul(0.95, 1.28)
                ped1_speed = spd_mul(0.95, 1.30)
                ped0_y_cw = -float(rng.uniform(1.75, 2.45))
                ped1_y_cw = float(ped0_y_cw - rng.uniform(0.25, 0.70))

            ped0_y = ped0_y_cw - ped0_speed * t_cw
            ped1_y = ped1_y_cw - ped1_speed * t_cw

            candidate = EpisodeParams(
                ego_x=ego_x,
                ego_y=self.cfg.ego_y,
                ego_speed=ego_v,
                tailgater_x=tail_x,
                tailgater_y=self.cfg.tailgater_y,
                tailgater_speed=tail_speed,
                cyclist_x=cyc_x,
                cyclist_y=cyc_y,
                cyclist_speed=cyc_speed,
                runner_x=self.cfg.runner_x,
                runner_y=run_y,
                runner_speed=run_speed,
                oncoming_x=onc_x,
                oncoming_y=self.cfg.oncoming_y,
                oncoming_speed=onc_speed,
                ped0_y=ped0_y,
                ped0_speed=ped0_speed,
                ped1_y=ped1_y,
                ped1_speed=ped1_speed,
                ped2_y=self.cfg.ped2_y,
                ped2_speed=self.cfg.ped2_speed,
                runner_mode=r_mode,
                ped_mode=p_mode,
            )
            if is_kinematically_solvable(candidate, self.road, self.cfg.tailgater_reaction_s):
                return candidate

        return EpisodeParams.from_config(self.cfg)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        use_random = self.randomize
        req_runner_mode = None
        req_ped_mode = None
        ood_stress = False
        if options is not None:
            if "randomize" in options:
                use_random = bool(options["randomize"])
            req_runner_mode = options.get("runner_mode")
            req_ped_mode = options.get("ped_mode")
            ood_stress = bool(options.get("ood_stress", False))

        self.episode_params = (
            self._sample_solvable_episode(req_runner_mode, req_ped_mode, ood_stress=ood_stress)
            if use_random
            else EpisodeParams.from_config(self.cfg)
        )
        self.traffic.reset(self.data, self.episode_params)
        self._step_count = 0
        self._steer_state = 0.0
        self._prev_action[:] = 0.0
        self._prev_lane_err = abs(self.episode_params.ego_y - self.road.right_lane_y)
        self._smooth_cam_x = self.episode_params.ego_x
        self._min_runner_dist = float("inf")
        self._min_tailgater_gap = float("inf")
        self._min_oncoming_dist = float("inf")
        self._min_cyclist_dist = float("inf")
        self._min_ped_dist = float("inf")
        self._ever_crashed = False
        self._ever_oob = False
        self._goal_reached = False
        self._first_crash_partner = None
        self._first_crash_time = None
        self._terminal_reason = None
        self._any_npc_crash = False
        obs = self._get_obs()
        info = self._build_info(ego_collision_partner=None)
        return obs, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        throttle_brake = float(act[0])
        steer_target = float(act[1]) * 0.42

        if self._step_count == 0:
            d_throttle = 0.0
            d_steer = 0.0
        else:
            d_throttle = abs(float(act[0] - self._prev_action[0]))
            d_steer = abs(float(act[1] - self._prev_action[1]))
        self._prev_action[:] = act

        max_delta = 2.0 * self.dt
        self._steer_state += float(np.clip(steer_target - self._steer_state, -max_delta, max_delta))

        accel_cmd = throttle_brake * (4.5 if throttle_brake >= 0.0 else 8.2)
        prev_x = float(self.data.xpos[self.traffic.ego.body_id][0])

        # Apply controls and update NPCs once at 50 Hz; run physics in two
        # nstep=5 halves so brief grazing contacts (10 ms) are never skipped.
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
        half = self.cfg.substeps // 2
        rem = self.cfg.substeps - half
        for nsub in (half, rem):
            if nsub <= 0:
                continue
            mujoco.mj_step(self.model, self.data, nstep=nsub)
            ego_hit, npc_hit = self._inspect_contacts()
            if npc_hit:
                self._any_npc_crash = True
            if ego_hit is not None and ego_collision_partner is None:
                ego_collision_partner = ego_hit

        self._step_count += 1
        ego_pos = self.data.xpos[self.traffic.ego.body_id]
        oob_now = abs(float(ego_pos[1])) > self.road.corridor_y_limit

        first_fail_now = False
        if ego_collision_partner is not None and not self._ever_crashed:
            self._ever_crashed = True
            self._first_crash_partner = ego_collision_partner
            self._first_crash_time = float(self.data.time)
            if not self._ever_oob:
                first_fail_now = True
        if oob_now and not self._ever_oob:
            self._ever_oob = True
            if not self._ever_crashed and ego_collision_partner is None:
                first_fail_now = True

        goal_now = (
            not self._ever_crashed
            and not self._ever_oob
            and float(ego_pos[0]) >= self.road.goal_x
        )
        if goal_now:
            self._goal_reached = True

        if self._terminal_reason is None:
            if ego_collision_partner is not None:
                self._terminal_reason = ego_collision_partner
            elif oob_now:
                self._terminal_reason = "oob"
            elif goal_now:
                self._terminal_reason = "clear"

        self._smooth_cam_x += 0.14 * (float(ego_pos[0]) - self._smooth_cam_x)

        self._update_clearance_metrics()
        dx = float(ego_pos[0]) - prev_x
        ego_vx, ego_vy, _ = body_world_vel(self.model, self.data, self.traffic.ego.body_id)
        ego_speed = math.hypot(ego_vx, ego_vy)
        stall_pen = 0.22 * max(0.0, 1.0 - ego_speed / 8.0)
        lane_err_now = abs(float(ego_pos[1]) - self.road.right_lane_y)
        lane_potential = 1.5 * (self._prev_lane_err - lane_err_now)
        self._prev_lane_err = lane_err_now
        reward = (
            dx
            + lane_potential
            - self.cfg.steer_delta_coef * d_steer
            - 0.04 * d_throttle
            - 0.005 * abs(self._steer_state)
            - stall_pen
        )
        if first_fail_now:
            reward -= 100.0
        elif goal_now:
            ego_yaw = body_yaw(self.data, self.traffic.ego.body_id)
            lane_err = abs(float(ego_pos[1]) - self.road.right_lane_y)
            align = math.exp(-1.5 * (lane_err**2) - 4.0 * (ego_yaw**2))
            reward += 20.0 + 30.0 * align

        terminated = bool(
            (self.terminate_on_collision and (ego_collision_partner is not None or oob_now)) or goal_now
        )
        truncated = (not terminated) and (self._step_count >= self.cfg.max_episode_steps)
        obs = self._get_obs()
        info = self._build_info(ego_collision_partner=ego_collision_partner)
        return obs, float(reward), terminated, truncated, info

    def _inspect_contacts(self) -> tuple[str | None, bool]:
        ego_hit: str | None = None
        npc_hit = False
        for idx in range(int(self.data.ncon)):
            con = self.data.contact[idx]
            g1, g2 = int(con.geom1), int(con.geom2)
            t1 = self._geom_tags.get(g1)
            t2 = self._geom_tags.get(g2)
            if t1 is None and t2 is None:
                continue
            if t1 == "ego" or t2 == "ego":
                other = t2 if t1 == "ego" else t1
                partner = other if other is not None else "curb"
                if ego_hit is None:
                    ego_hit = partner
            elif t1 is not None and t2 is not None and t1 != t2:
                npc_hit = True
        return ego_hit, npc_hit

    def _update_clearance_metrics(self) -> None:
        ego_pos = self.data.xpos[self.traffic.ego.body_id]
        tail_pos = self.data.xpos[self.traffic.tailgater.body_id]
        run_pos = self.data.xpos[self.traffic.runner.body_id]
        onc_pos = self.data.xpos[self.traffic.oncoming.body_id]
        cyc_pos = self.data.xpos[self.traffic.cyclist_body]

        self._min_runner_dist = min(self._min_runner_dist, _body_surface_dist(ego_pos, run_pos))
        tail_gap = float(ego_pos[0] - tail_pos[0]) - 4.40
        self._min_tailgater_gap = min(self._min_tailgater_gap, tail_gap)
        self._min_oncoming_dist = min(self._min_oncoming_dist, _body_surface_dist(ego_pos, onc_pos))
        self._min_cyclist_dist = min(self._min_cyclist_dist, _body_surface_dist(ego_pos, cyc_pos))
        for ped in self.traffic.peds:
            p_pos = self.data.xpos[ped["body"]]
            self._min_ped_dist = min(self._min_ped_dist, _body_surface_dist(ego_pos, p_pos))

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
            self.traffic.tailgater.body_id,
            self.traffic.runner.body_id,
            self.traffic.oncoming.body_id,
            self.traffic.cyclist_body,
        ]
        ped_dists = sorted(
            (
                (_body_surface_dist(ego_pos, self.data.xpos[p["body"]]), p["body"])
                for p in self.traffic.peds
            ),
            key=lambda item: item[0],
        )
        actor_bodies.extend(bid for _, bid in ped_dists[:2])

        for bid in actor_bodies:
            apos = self.data.xpos[bid]
            avx, avy, _ = body_world_vel(self.model, self.data, bid)
            feats.extend(
                [
                    float(apos[0] - ego_pos[0]),
                    float(apos[1] - ego_pos[1]),
                    float(avx - ego_vx),
                    float(avy - ego_vy),
                ]
            )

        dist_stop_bar = self.road.stop_bar_x - float(ego_pos[0])
        feats.append(dist_stop_bar)
        return np.asarray(feats, dtype=np.float32)

    def _build_info(self, ego_collision_partner: str | None) -> dict[str, Any]:
        ego_pos = self.data.xpos[self.traffic.ego.body_id]
        ego_vx, ego_vy, ego_wz = body_world_vel(self.model, self.data, self.traffic.ego.body_id)
        tail_pos = self.data.xpos[self.traffic.tailgater.body_id]
        run_pos = self.data.xpos[self.traffic.runner.body_id]
        cyc_pos = self.data.xpos[self.traffic.cyclist_body]
        ped0_pos = self.data.xpos[self.traffic.peds[0]["body"]]
        return {
            "time_s": float(self.data.time),
            "ego_x": float(ego_pos[0]),
            "ego_y": float(ego_pos[1]),
            "ego_yaw": body_yaw(self.data, self.traffic.ego.body_id),
            "ego_wz": float(ego_wz),
            "ego_speed": math.hypot(ego_vx, ego_vy),
            "tailgater_x": float(tail_pos[0]),
            "cyclist_x": float(cyc_pos[0]),
            "cyclist_y": float(cyc_pos[1]),
            "runner_x": float(run_pos[0]),
            "runner_y": float(run_pos[1]),
            "ped0_y": float(ped0_y := float(ped0_pos[1])),
            "collision_now": ego_collision_partner,
            "ego_collision": self._ever_crashed,
            "oob": self._ever_oob,
            "goal_reached": self._goal_reached,
            "runner_mode": self.episode_params.runner_mode,
            "ped_mode": self.episode_params.ped_mode,
            "terminal_reason": self._terminal_reason or ("timeout" if self._step_count >= self.cfg.max_episode_steps else "active"),
            "collision_partner": self._first_crash_partner,
            "collision_time_s": self._first_crash_time,
            "any_npc_crash": self._any_npc_crash,
            "min_runner_dist_m": self._min_runner_dist,
            "min_tailgater_gap_m": self._min_tailgater_gap,
            "min_oncoming_dist_m": self._min_oncoming_dist,
            "min_cyclist_dist_m": self._min_cyclist_dist,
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
        self._camera.lookat[:] = [self._smooth_cam_x + 6.5, -0.2, 0.8]
        self._camera.distance = 28.5
        self._camera.azimuth = -14.0
        self._camera.elevation = -21.0
        self._renderer.update_scene(self.data, camera=self._camera)
        return self._renderer.render()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
