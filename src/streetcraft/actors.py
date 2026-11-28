"""Physics-native controllers for ego and urban traffic actors in MuJoCo."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import mujoco
import numpy as np

from streetcraft.config import EpisodeParams, RoadSpec, ScenarioConfig


WHEEL_RADIUS = 0.33
CAR_MASS_KG = 1468.0
BASE_WHEEL_DAMPING = 0.15
MAX_BRAKE_DAMPING = 280.0
BRAKE_OFF_RGBA = np.array([0.38, 0.04, 0.04, 1.0], dtype=np.float32)
BRAKE_ON_RGBA = np.array([1.00, 0.10, 0.08, 1.0], dtype=np.float32)


def wrap_angle(angle: float) -> float:
    """Wrap angle in radians to [-pi, pi]."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def body_yaw(data: mujoco.MjData, body_id: int) -> float:
    """Extract world yaw (heading about +z) from a body's quaternion."""
    w, x, y, z = data.xquat[body_id]
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def body_world_vel(model: mujoco.MjModel, data: mujoco.MjData, body_id: int) -> tuple[float, float, float]:
    """Return world-frame (vx, vy, yaw_rate) for a MuJoCo body."""
    buf = np.zeros(6, dtype=np.float64)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body_id, buf, 0)
    return float(buf[3]), float(buf[4]), float(buf[2])


@dataclass
class CarHandles:
    """Cached MuJoCo IDs for a 4-wheel freejoint vehicle."""

    name: str
    body_id: int
    free_qpos_adr: int
    free_dof_adr: int
    steer_acts: tuple[int, int]
    steer_qpos_adrs: tuple[int, int]
    drive_acts: tuple[int, int, int, int]
    wheel_dofs: tuple[int, int, int, int]
    brake_geoms: tuple[int, int]

    @classmethod
    def from_model(cls, model: mujoco.MjModel, name: str) -> CarHandles:
        free_jnt = model.joint(f"{name}_free").id
        steer0_jnt = model.joint(f"{name}_steer0").id
        steer1_jnt = model.joint(f"{name}_steer1").id
        return cls(
            name=name,
            body_id=model.body(name).id,
            free_qpos_adr=int(model.jnt_qposadr[free_jnt]),
            free_dof_adr=int(model.jnt_dofadr[free_jnt]),
            steer_acts=(
                int(model.actuator(f"{name}_steer0_act").id),
                int(model.actuator(f"{name}_steer1_act").id),
            ),
            steer_qpos_adrs=(
                int(model.jnt_qposadr[steer0_jnt]),
                int(model.jnt_qposadr[steer1_jnt]),
            ),
            drive_acts=tuple(int(model.actuator(f"{name}_drive{i}").id) for i in range(4)),  # type: ignore[arg-type]
            wheel_dofs=tuple(int(model.jnt_dofadr[model.joint(f"{name}_wheel{i}").id]) for i in range(4)),  # type: ignore[arg-type]
            brake_geoms=(
                int(model.geom(f"{name}_brake_l").id),
                int(model.geom(f"{name}_brake_r").id),
            ),
        )

    def reset_state(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        x: float,
        y: float,
        yaw: float,
        forward_speed: float,
    ) -> None:
        """Initialize world pose, wheel damping, and forward velocity with matching wheel spin."""
        q0 = self.free_qpos_adr
        d0 = self.free_dof_adr
        data.qpos[q0 : q0 + 3] = [x, y, 0.495]
        half = 0.5 * yaw
        data.qpos[q0 + 3 : q0 + 7] = [math.cos(half), 0.0, 0.0, math.sin(half)]
        data.qvel[d0 : d0 + 6] = [
            forward_speed * math.cos(yaw),
            forward_speed * math.sin(yaw),
            0.0,
            0.0,
            0.0,
            0.0,
        ]
        omega = forward_speed / WHEEL_RADIUS
        for w_dof in self.wheel_dofs:
            data.qvel[w_dof] = omega
            model.dof_damping[w_dof] = BASE_WHEEL_DAMPING
        for s_adr in self.steer_qpos_adrs:
            data.qpos[s_adr] = 0.0

    def apply_control(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        accel_cmd: float,
        steer_angle: float,
        max_speed: float = 22.0,
    ) -> bool:
        """Apply wheel drive/implicit-brake damping and front steering, returning brake-light state."""
        steer_clamped = float(np.clip(steer_angle, -0.45, 0.45))
        data.ctrl[self.steer_acts[0]] = steer_clamped
        data.ctrl[self.steer_acts[1]] = steer_clamped

        vx, vy, _ = body_world_vel(model, data, self.body_id)
        yaw = body_yaw(data, self.body_id)
        fwd_speed = vx * math.cos(yaw) + vy * math.sin(yaw)

        braking = accel_cmd < -0.15
        if accel_cmd < 0.0:
            # Use MuJoCo implicit viscous wheel damping so 50 Hz holds never
            # spin unloaded wheels backwards or chatter near rest.
            capacity = -accel_cmd * WHEEL_RADIUS * CAR_MASS_KG / 4.0
            for act_id, w_dof in zip(self.drive_acts, self.wheel_dofs):
                data.ctrl[act_id] = 0.0
                w_spd = abs(float(data.qvel[w_dof]))
                model.dof_damping[w_dof] = BASE_WHEEL_DAMPING + min(
                    MAX_BRAKE_DAMPING, capacity / max(0.25, w_spd)
                )
        else:
            capped_accel = min(accel_cmd, max(0.0, (max_speed - fwd_speed) / 0.15))
            torque_val = capped_accel * WHEEL_RADIUS * CAR_MASS_KG / 4.0
            for act_id, w_dof in zip(self.drive_acts, self.wheel_dofs):
                model.dof_damping[w_dof] = BASE_WHEEL_DAMPING
                data.ctrl[act_id] = float(torque_val)

        rgba = BRAKE_ON_RGBA if braking else BRAKE_OFF_RGBA
        for g_id in self.brake_geoms:
            model.geom_rgba[g_id] = rgba
        return braking


def lane_steer_command(
    x: float,
    y: float,
    yaw: float,
    ref_x: float,
    ref_y: float,
    target_yaw: float,
    k_lat: float = 0.24,
    k_yaw: float = 1.45,
) -> float:
    """Compute signed steering angle to track a directed straight lane centerline."""
    dx = x - ref_x
    dy = y - ref_y
    left_x = -math.sin(target_yaw)
    left_y = math.cos(target_yaw)
    lat_err = dx * left_x + dy * left_y
    yaw_err = wrap_angle(target_yaw - yaw)
    return float(np.clip(k_yaw * yaw_err - k_lat * lat_err, -0.38, 0.38))


class TrafficCoordinator:
    """Drives tailgater, red-light runner, oncoming traffic, pedestrians, and cyclist at 50 Hz."""

    def __init__(self, model: mujoco.MjModel, cfg: ScenarioConfig, road: RoadSpec) -> None:
        self.model = model
        self.cfg = cfg
        self.road = road
        self.episode = EpisodeParams.from_config(cfg)

        self.ego = CarHandles.from_model(model, "ego")
        self.tailgater = CarHandles.from_model(model, "tailgater")
        self.oncoming = CarHandles.from_model(model, "oncoming")
        self.runner = CarHandles.from_model(model, "runner")

        self.cyclist_body = model.body("cyclist").id
        self.cyclist_vx = model.actuator("cyclist_vx").id
        self.cyclist_vy = model.actuator("cyclist_vy").id
        self.cyclist_yaw = model.actuator("cyclist_yaw_act").id
        self.cyclist_wf = model.actuator("cyclist_wf_v").id
        self.cyclist_wr = model.actuator("cyclist_wr_v").id
        self.cyclist_leg_l = model.actuator("cyclist_leg_l_act").id
        self.cyclist_leg_r = model.actuator("cyclist_leg_r_act").id
        self.cyclist_xqpos = int(model.jnt_qposadr[model.joint("cyclist_x").id])
        self.cyclist_yqpos = int(model.jnt_qposadr[model.joint("cyclist_y").id])
        self.cyclist_xdof = int(model.jnt_dofadr[model.joint("cyclist_x").id])

        self.peds: list[dict[str, int]] = []
        for idx in range(3):
            name = f"ped_{idx}"
            self.peds.append(
                {
                    "body": model.body(name).id,
                    "vx": model.actuator(f"{name}_vx").id,
                    "vy": model.actuator(f"{name}_vy").id,
                    "yaw": model.actuator(f"{name}_yaw_act").id,
                    "leg_l": model.actuator(f"{name}_leg_l_act").id,
                    "leg_r": model.actuator(f"{name}_leg_r_act").id,
                    "yqpos": int(model.jnt_qposadr[model.joint(f"{name}_y").id]),
                    "ydof": int(model.jnt_dofadr[model.joint(f"{name}_y").id]),
                    "yaw_qpos": int(model.jnt_qposadr[model.joint(f"{name}_yaw").id]),
                }
            )

        self.signal_red = model.geom("signal_red").id
        self.signal_amber = model.geom("signal_amber").id
        self.signal_green = model.geom("signal_green").id

        # Tailgater observation queue runs at the 50 Hz control rate (0.42 s -> 21 steps).
        self._delay_steps = max(1, round(cfg.tailgater_reaction_s / (cfg.sim_dt * cfg.substeps)))
        self._tail_obs_buffer: deque[tuple[float, float, bool]] = deque()

    def reset(self, data: mujoco.MjData, episode: EpisodeParams | None = None) -> None:
        """Reset all actor states, rolling speeds, slide offsets, and reaction buffer."""
        ep = episode or EpisodeParams.from_config(self.cfg)
        self.episode = ep

        self.ego.reset_state(self.model, data, ep.ego_x, ep.ego_y, 0.0, ep.ego_speed)
        self.tailgater.reset_state(self.model, data, ep.tailgater_x, ep.tailgater_y, 0.0, ep.tailgater_speed)
        self.oncoming.reset_state(
            self.model, data, ep.oncoming_x, ep.oncoming_y, math.pi, ep.oncoming_speed
        )
        self.runner.reset_state(
            self.model, data, ep.runner_x, ep.runner_y, -0.5 * math.pi, ep.runner_speed
        )

        data.qpos[self.cyclist_xqpos] = ep.cyclist_x - self.cfg.cyclist_x
        data.qpos[self.cyclist_yqpos] = ep.cyclist_y - self.cfg.cyclist_y
        data.qvel[self.cyclist_xdof] = ep.cyclist_speed

        ped_targets = (
            (ep.ped0_y, self.cfg.ped0_y, ep.ped0_speed),
            (ep.ped1_y, self.cfg.ped1_y, ep.ped1_speed),
            (ep.ped2_y, self.cfg.ped2_y, ep.ped2_speed),
        )
        for ped, (py, cfg_py, spd) in zip(self.peds, ped_targets):
            data.qpos[ped["yqpos"]] = py - cfg_py
            data.qvel[ped["ydof"]] = spd
            data.qpos[ped["yaw_qpos"]] = math.pi if spd > 0.05 else 0.0

        mujoco.mj_forward(self.model, data)

        init_gap = (ep.ego_x - 2.20) - (ep.tailgater_x + 2.20)
        self._tail_obs_buffer.clear()
        for _ in range(self._delay_steps):
            self._tail_obs_buffer.append((init_gap, ep.ego_speed, True))

    def step_actors(self, data: mujoco.MjData, ego_braking: bool, sim_time: float) -> None:
        """Update non-ego traffic controls once per 50 Hz control tick."""
        del ego_braking
        ep = self.episode
        self.model.geom_rgba[self.signal_red] = [0.30, 0.05, 0.05, 1.0]
        self.model.geom_rgba[self.signal_amber] = [0.28, 0.20, 0.04, 1.0]
        self.model.geom_rgba[self.signal_green] = [0.12, 0.94, 0.34, 1.0]

        tail_pos = data.xpos[self.tailgater.body_id]
        tail_vx, tail_vy, _ = body_world_vel(self.model, data, self.tailgater.body_id)
        tail_yaw = body_yaw(data, self.tailgater.body_id)
        tail_speed = tail_vx * math.cos(tail_yaw) + tail_vy * math.sin(tail_yaw)

        ego_pos = data.xpos[self.ego.body_id]
        ego_vx, _, _ = body_world_vel(self.model, data, self.ego.body_id)
        run_pos = data.xpos[self.runner.body_id]
        cyc_pos = data.xpos[self.cyclist_body]
        cyc_vx, _, _ = body_world_vel(self.model, data, self.cyclist_body)

        ego_in_right_lane = (ego_pos[1] < -1.05) and (ego_pos[0] > tail_pos[0])
        cyc_blocking = (-3.20 < cyc_pos[1] < -0.40) and (cyc_pos[0] > tail_pos[0])
        runner_blocking = (-5.2 < run_pos[1] < 10.0) and (run_pos[0] > tail_pos[0])

        ego_dist = (ego_pos[0] - 2.20) - (tail_pos[0] + 2.20) if ego_in_right_lane else float("inf")
        cyc_dist = (cyc_pos[0] - 0.90) - (tail_pos[0] + 2.20) if cyc_blocking else float("inf")
        run_dist = (run_pos[0] - 0.95) - (tail_pos[0] + 2.20) if runner_blocking else float("inf")

        if ego_dist <= cyc_dist and ego_dist <= run_dist:
            current_gap = ego_dist
            current_lead_vx = ego_vx
            tracking_mode = "ego"
        elif cyc_dist <= run_dist:
            current_gap = cyc_dist
            current_lead_vx = cyc_vx
            tracking_mode = "cyclist"
        else:
            current_gap = run_dist if math.isfinite(run_dist) else 35.0
            current_lead_vx = 0.0 if math.isfinite(run_dist) else ep.tailgater_speed
            tracking_mode = "runner"

        self._tail_obs_buffer.append((float(current_gap), float(current_lead_vx), tracking_mode == "ego"))
        d_gap, d_lead_vx, d_track_ego = self._tail_obs_buffer.popleft()

        if d_track_ego:
            desired_gap = 2.6 + 0.28 * max(0.0, tail_speed)
            accel_tail = 0.8 * (d_gap - desired_gap) - 1.55 * (tail_speed - d_lead_vx) + 0.35 * (
                ep.tailgater_speed - tail_speed
            )
            accel_tail = float(np.clip(accel_tail, -6.0, 2.8))
        else:
            desired_gap = 6.5 + 0.65 * max(0.0, tail_speed)
            accel_tail = float(np.clip(0.85 * (d_gap - desired_gap) - 1.85 * (tail_speed - d_lead_vx), -8.2, 2.4))

        steer_tail = lane_steer_command(
            float(tail_pos[0]), float(tail_pos[1]), tail_yaw, 0.0, self.road.right_lane_y, 0.0
        )
        self.tailgater.apply_control(self.model, data, accel_tail, steer_tail, max_speed=14.0)

        onc_pos = data.xpos[self.oncoming.body_id]
        onc_vx, onc_vy, _ = body_world_vel(self.model, data, self.oncoming.body_id)
        onc_yaw = body_yaw(data, self.oncoming.body_id)
        onc_fwd = onc_vx * math.cos(onc_yaw) + onc_vy * math.sin(onc_yaw)
        ped_in_crosswalk = any(
            -0.80 < float(data.xpos[p["body"]][1]) < 5.80
            and abs(float(data.xpos[p["body"]][0]) - 47.0) < 2.2
            for p in self.peds
        )
        stop_x = self.road.far_crosswalk_x_end + 4.0
        gap_to_stop = float(onc_pos[0]) - stop_x
        if ped_in_crosswalk and -6.0 < gap_to_stop < 20.0:
            v_des = 0.0 if gap_to_stop <= 0.5 else min(
                ep.oncoming_speed, math.sqrt(2.0 * 3.2 * (gap_to_stop - 0.5))
            )
            accel_onc = float(np.clip(3.2 * (v_des - onc_fwd), -7.5, 2.0))
        else:
            accel_onc = float(np.clip(1.6 * (ep.oncoming_speed - onc_fwd), -4.0, 3.0))
        steer_onc = lane_steer_command(
            float(onc_pos[0]), float(onc_pos[1]), onc_yaw, 0.0, self.road.left_lane_y, math.pi
        )
        self.oncoming.apply_control(self.model, data, accel_onc, steer_onc, max_speed=12.0)

        run_vx, run_vy, _ = body_world_vel(self.model, data, self.runner.body_id)
        run_yaw = body_yaw(data, self.runner.body_id)
        run_fwd = run_vx * math.cos(run_yaw) + run_vy * math.sin(run_yaw)
        accel_run = float(np.clip(1.8 * (ep.runner_speed - run_fwd), -4.0, 3.5))
        steer_run = lane_steer_command(
            float(run_pos[0]),
            float(run_pos[1]),
            run_yaw,
            self.road.cross_south_lane_x,
            0.0,
            -0.5 * math.pi,
        )
        self.runner.apply_control(self.model, data, accel_run, steer_run, max_speed=14.0)

        cyc_vx, _, _ = body_world_vel(self.model, data, self.cyclist_body)
        data.ctrl[self.cyclist_vx] = ep.cyclist_speed
        data.ctrl[self.cyclist_vy] = 0.0
        data.ctrl[self.cyclist_yaw] = 0.0
        wheel_omega = cyc_vx / 0.34
        data.ctrl[self.cyclist_wf] = wheel_omega
        data.ctrl[self.cyclist_wr] = wheel_omega
        pedal_phase = 5.5 * sim_time
        data.ctrl[self.cyclist_leg_l] = 0.42 * math.sin(pedal_phase)
        data.ctrl[self.cyclist_leg_r] = -0.42 * math.sin(pedal_phase)

        ped_speeds = (ep.ped0_speed, ep.ped1_speed, ep.ped2_speed)
        for idx, (ped, spd) in enumerate(zip(self.peds, ped_speeds)):
            py = float(data.xpos[ped["body"]][1])
            y_stop = 6.4 if spd > 0 else -6.4
            walking = abs(spd) > 0.05 and ((spd > 0 and py < y_stop) or (spd < 0 and py > y_stop))
            data.ctrl[ped["vx"]] = 0.0
            data.ctrl[ped["vy"]] = spd if walking else 0.0
            data.ctrl[ped["yaw"]] = math.pi if spd > 0.05 else 0.0
            swing = 0.42 * math.sin(6.5 * sim_time + idx * 1.1) if walking else 0.0
            data.ctrl[ped["leg_l"]] = swing
            data.ctrl[ped["leg_r"]] = -swing
