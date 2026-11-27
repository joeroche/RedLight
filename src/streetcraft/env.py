"""Gymnasium environment backed by pure MuJoCo physics and offscreen rendering."""

from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from streetcraft.actors import TrafficCoordinator, body_world_vel, body_yaw
from streetcraft.config import RoadSpec, ScenarioConfig
from streetcraft.scene_builder import build_street_xml


def _body_surface_dist(pos_a: np.ndarray, pos_b: np.ndarray) -> float:
    return float(math.hypot(float(pos_a[0] - pos_b[0]), float(pos_a[1] - pos_b[1])))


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
    ) -> None:
        super().__init__()
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render_mode={render_mode!r}")
        self.render_mode = render_mode
        self.road = road or RoadSpec()
        self.cfg = config or ScenarioConfig()
        self.render_width = render_width
        self.render_height = render_height
        self.terminate_on_collision = terminate_on_collision

        xml = build_street_xml(self.road, self.cfg)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.traffic = TrafficCoordinator(self.model, self.cfg, self.road)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(37,), dtype=np.float32)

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
        self._min_runner_dist = float("inf")
        self._min_tailgater_gap = float("inf")
        self._min_oncoming_dist = float("inf")
        self._min_ped_dist = float("inf")
        self._ever_crashed = False
        self._first_crash_partner: str | None = None
        self._first_crash_time: float | None = None
        self._any_npc_crash = False

    @property
    def dt(self) -> float:
        return self.cfg.sim_dt * self.cfg.substeps

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.traffic.reset(self.data)
        self._step_count = 0
        self._steer_state = 0.0
        self._smooth_cam_x = self.cfg.ego_x
        self._min_runner_dist = float("inf")
        self._min_tailgater_gap = float("inf")
        self._min_oncoming_dist = float("inf")
        self._min_ped_dist = float("inf")
        self._ever_crashed = False
        self._first_crash_partner = None
        self._first_crash_time = None
        self._any_npc_crash = False
        obs = self._get_obs()
        info = self._build_info(ego_collision_partner=None)
        return obs, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        throttle_brake = float(act[0])
        steer_target = float(act[1]) * 0.42

        max_delta = 2.0 * self.dt
        self._steer_state += float(np.clip(steer_target - self._steer_state, -max_delta, max_delta))

        accel_cmd = throttle_brake * (4.5 if throttle_brake >= 0.0 else 8.2)
        prev_x = float(self.data.xpos[self.traffic.ego.body_id][0])

        ego_collision_partner: str | None = None
        for _ in range(self.cfg.substeps):
            sim_t = float(self.data.time)
            ego_braking = self.traffic.ego.apply_control(self.model, self.data, accel_cmd, self._steer_state)
            self.traffic.step_actors(self.data, ego_braking, sim_t)
            mujoco.mj_step(self.model, self.data)

            ego_hit, npc_hit = self._inspect_contacts()
            if npc_hit:
                self._any_npc_crash = True
            if ego_hit is not None and ego_collision_partner is None:
                ego_collision_partner = ego_hit

        self._step_count += 1
        if ego_collision_partner is not None and not self._ever_crashed:
            self._ever_crashed = True
            self._first_crash_partner = ego_collision_partner
            self._first_crash_time = float(self.data.time)

        ego_pos = self.data.xpos[self.traffic.ego.body_id]
        self._smooth_cam_x += 0.14 * (float(ego_pos[0]) - self._smooth_cam_x)

        self._update_clearance_metrics()
        dx = float(ego_pos[0]) - prev_x
        reward = dx - 0.02 * abs(self._steer_state)
        if ego_collision_partner is not None:
            reward -= 100.0

        terminated = bool(self.terminate_on_collision and ego_collision_partner is not None)
        truncated = self._step_count >= self.cfg.max_episode_steps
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

        self._min_runner_dist = min(self._min_runner_dist, _body_surface_dist(ego_pos, run_pos))
        tail_gap = float(ego_pos[0] - tail_pos[0]) - 4.40
        self._min_tailgater_gap = min(self._min_tailgater_gap, tail_gap)
        self._min_oncoming_dist = min(self._min_oncoming_dist, _body_surface_dist(ego_pos, onc_pos))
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

        is_green = 1.0
        dist_stop_bar = self.road.stop_bar_x - float(ego_pos[0])
        feats.extend([is_green, dist_stop_bar, float(self.data.time)])
        return np.asarray(feats, dtype=np.float32)

    def _build_info(self, ego_collision_partner: str | None) -> dict[str, Any]:
        ego_pos = self.data.xpos[self.traffic.ego.body_id]
        ego_vx, ego_vy, _ = body_world_vel(self.model, self.data, self.traffic.ego.body_id)
        tail_pos = self.data.xpos[self.traffic.tailgater.body_id]
        run_pos = self.data.xpos[self.traffic.runner.body_id]
        ped0_pos = self.data.xpos[self.traffic.peds[0]["body"]]
        return {
            "time_s": float(self.data.time),
            "ego_x": float(ego_pos[0]),
            "ego_y": float(ego_pos[1]),
            "ego_yaw": body_yaw(self.data, self.traffic.ego.body_id),
            "ego_speed": math.hypot(ego_vx, ego_vy),
            "tailgater_x": float(tail_pos[0]),
            "runner_x": float(run_pos[0]),
            "runner_y": float(run_pos[1]),
            "ped0_y": float(ped0_pos[1]),
            "collision_now": ego_collision_partner,
            "ego_collision": self._ever_crashed,
            "collision_partner": self._first_crash_partner,
            "collision_time_s": self._first_crash_time,
            "any_npc_crash": self._any_npc_crash,
            "min_runner_dist_m": self._min_runner_dist,
            "min_tailgater_gap_m": self._min_tailgater_gap,
            "min_oncoming_dist_m": self._min_oncoming_dist,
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
