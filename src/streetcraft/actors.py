"""Physics-native controllers for ego and urban traffic actors in MuJoCo."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import mujoco
import numpy as np

from streetcraft.config import RoadSpec, ScenarioConfig


WHEEL_RADIUS = 0.33
CAR_MASS_KG = 1468.0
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
        data: mujoco.MjData,
        x: float,
        y: float,
        yaw: float,
        forward_speed: float,
    ) -> None:
        """Initialize world pose and forward velocity with matching wheel spin."""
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
        """Apply wheel drive/brake torque and front steering, returning brake-light state."""
        steer_clamped = float(np.clip(steer_angle, -0.45, 0.45))
        data.ctrl[self.steer_acts[0]] = steer_clamped
        data.ctrl[self.steer_acts[1]] = steer_clamped

        vx, vy, _ = body_world_vel(model, data, self.body_id)
        yaw = body_yaw(data, self.body_id)
        fwd_speed = vx * math.cos(yaw) + vy * math.sin(yaw)

        wheel_speeds = np.array([data.qvel[d] for d in self.wheel_dofs], dtype=np.float64)
        braking = accel_cmd < -0.15
        if accel_cmd < 0.0:
            capacity = -accel_cmd * WHEEL_RADIUS * CAR_MASS_KG / 4.0
            torques = np.clip(-280.0 * wheel_speeds, -capacity, capacity)
        else:
            capped_accel = min(accel_cmd, max(0.0, (max_speed - fwd_speed) / 0.15))
            torque_val = capped_accel * WHEEL_RADIUS * CAR_MASS_KG / 4.0
            torques = np.full(4, torque_val, dtype=np.float64)

        for act_id, tq in zip(self.drive_acts, torques):
            data.ctrl[act_id] = float(tq)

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
    """Drives tailgater, red-light runner, oncoming traffic, pedestrians, and cyclist."""

    def __init__(self, model: mujoco.MjModel, cfg: ScenarioConfig, road: RoadSpec) -> None:
        self.model = model
        self.cfg = cfg
        self.road = road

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
                    "ydof": int(model.jnt_dofadr[model.joint(f"{name}_y").id]),
                }
            )

        self.signal_red = model.geom("signal_red").id
        self.signal_amber = model.geom("signal_amber").id
        self.signal_green = model.geom("signal_green").id

        self._delay_steps = max(1, round(cfg.tailgater_reaction_s / (cfg.sim_dt * cfg.substeps)))
        self._tail_obs_buffer: deque[tuple[float, float, bool]] = deque()

    def reset(self, data: mujoco.MjData) -> None:
        """Reset all actor states, rolling speeds, and reaction buffer."""
        self.ego.reset_state(data, self.cfg.ego_x, self.cfg.ego_y, 0.0, self.cfg.ego_speed)
        self.tailgater.reset_state(
            data, self.cfg.tailgater_x, self.cfg.tailgater_y, 0.0, self.cfg.tailgater_speed
        )
        self.oncoming.reset_state(
            data, self.cfg.oncoming_x, self.cfg.oncoming_y, math.pi, self.cfg.oncoming_speed
        )
        self.runner.reset_state(
            data, self.cfg.runner_x, self.cfg.runner_y, -0.5 * math.pi, self.cfg.runner_speed
        )
        data.qvel[self.cyclist_xdof] = self.cfg.cyclist_speed
        ped_speeds = (self.cfg.ped0_speed, self.cfg.ped1_speed, self.cfg.ped2_speed)
        for ped, spd in zip(self.peds, ped_speeds):
            data.qvel[ped["ydof"]] = spd

        mujoco.mj_forward(self.model, data)

        init_gap = (self.cfg.ego_x - 2.20) - (self.cfg.tailgater_x + 2.20)
        self._tail_obs_buffer.clear()
        for _ in range(self._delay_steps):
            self._tail_obs_buffer.append((init_gap, self.cfg.ego_speed, True))

    def step_actors(self, data: mujoco.MjData, ego_braking: bool, sim_time: float) -> None:
        """Update non-ego traffic controls for the upcoming control tick."""
        del ego_braking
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

        ego_in_right_lane = (ego_pos[1] < -0.10) and (ego_pos[0] > tail_pos[0])
        runner_blocking = (-5.2 < run_pos[1] < 2.5) and (run_pos[0] > tail_pos[0])
        ego_dist = (ego_pos[0] - 2.20) - (tail_pos[0] + 2.20) if ego_in_right_lane else float("inf")
        run_dist = (run_pos[0] - 0.95) - (tail_pos[0] + 2.20) if runner_blocking else float("inf")

        if ego_dist <= run_dist:
            current_gap = ego_dist
            current_lead_vx = ego_vx
            tracking_ego = True
        else:
            current_gap = run_dist if math.isfinite(run_dist) else 35.0
            current_lead_vx = 0.0 if math.isfinite(run_dist) else self.cfg.tailgater_speed
            tracking_ego = False

        self._tail_obs_buffer.append((float(current_gap), float(current_lead_vx), tracking_ego))
        d_gap, d_lead_vx, d_track_ego = self._tail_obs_buffer.popleft()

        if d_track_ego:
            desired_gap = 2.6 + 0.28 * max(0.0, tail_speed)
            accel_tail = 0.8 * (d_gap - desired_gap) - 1.55 * (tail_speed - d_lead_vx) + 0.35 * (
                self.cfg.tailgater_speed - tail_speed
            )
            accel_tail = float(np.clip(accel_tail, -6.0, 2.8))
        else:
            desired_gap = 6.0 + 0.6 * max(0.0, tail_speed)
            accel_tail = float(np.clip(0.65 * (d_gap - desired_gap) - 1.45 * (tail_speed - d_lead_vx), -6.5, 2.4))

        steer_tail = lane_steer_command(
            float(tail_pos[0]), float(tail_pos[1]), tail_yaw, 0.0, self.road.right_lane_y, 0.0
        )
        self.tailgater.apply_control(self.model, data, accel_tail, steer_tail, max_speed=14.0)

        onc_pos = data.xpos[self.oncoming.body_id]
        onc_vx, onc_vy, _ = body_world_vel(self.model, data, self.oncoming.body_id)
        onc_yaw = body_yaw(data, self.oncoming.body_id)
        onc_fwd = onc_vx * math.cos(onc_yaw) + onc_vy * math.sin(onc_yaw)
        accel_onc = float(np.clip(1.6 * (self.cfg.oncoming_speed - onc_fwd), -4.0, 3.0))
        steer_onc = lane_steer_command(
            float(onc_pos[0]), float(onc_pos[1]), onc_yaw, 0.0, self.road.left_lane_y, math.pi
        )
        self.oncoming.apply_control(self.model, data, accel_onc, steer_onc, max_speed=12.0)

        run_vx, run_vy, _ = body_world_vel(self.model, data, self.runner.body_id)
        run_yaw = body_yaw(data, self.runner.body_id)
        run_fwd = run_vx * math.cos(run_yaw) + run_vy * math.sin(run_yaw)
        accel_run = float(np.clip(1.8 * (self.cfg.runner_speed - run_fwd), -4.0, 3.5))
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
        data.ctrl[self.cyclist_vx] = self.cfg.cyclist_speed
        data.ctrl[self.cyclist_vy] = 0.0
        data.ctrl[self.cyclist_yaw] = 0.0
        wheel_omega = cyc_vx / 0.34
        data.ctrl[self.cyclist_wf] = wheel_omega
        data.ctrl[self.cyclist_wr] = wheel_omega
        pedal_phase = 5.5 * sim_time
        data.ctrl[self.cyclist_leg_l] = 0.42 * math.sin(pedal_phase)
        data.ctrl[self.cyclist_leg_r] = -0.42 * math.sin(pedal_phase)

        ped_specs = (
            (self.cfg.ped0_speed, -6.4),
            (self.cfg.ped1_speed, -6.4),
            (self.cfg.ped2_speed, 6.4),
        )
        for idx, (ped, (spd, y_stop)) in enumerate(zip(self.peds, ped_specs)):
            py = float(data.xpos[ped["body"]][1])
            walking = abs(spd) > 0.05 and ((spd > 0 and py < y_stop) or (spd < 0 and py > y_stop))
            data.ctrl[ped["vx"]] = 0.0
            data.ctrl[ped["vy"]] = spd if walking else 0.0
            data.ctrl[ped["yaw"]] = 0.0
            swing = 0.42 * math.sin(6.5 * sim_time + idx * 1.1) if walking else 0.0
            data.ctrl[ped["leg_l"]] = swing
            data.ctrl[ped["leg_r"]] = -swing
