"""Physics-native controllers for ego and urban traffic actors in MuJoCo."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import mujoco
import numpy as np

from streetcraft.config import EpisodeParams, RoadSpec, ScenarioConfig


WHEEL_RADIUS = 0.33
CAR_MASS_KG = 1468.0  # ASSUMPTION: legacy force-conversion calibration; actual subtree mass is 1584.62 kg. Derive from model before recalibration.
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


def projected_geom_extent(model: mujoco.MjModel, data: mujoco.MjData, gid: int, axis: np.ndarray) -> float:
    """Support extent of a rotated physical hull along a world-space unit axis."""
    local = axis @ data.geom_xmat[gid].reshape(3, 3)
    size = model.geom_size[gid]
    kind = model.geom_type[gid]
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        return float(np.abs(local) @ size)
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return float(size[0] * math.hypot(local[0], local[1]) + size[1] * abs(local[2]))  # HARD LIMIT: MuJoCo cylinders store radius and axial half-height, not box half-widths.
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return float(size[0] + size[1] * abs(local[2]))  # HARD LIMIT: unit-axis capsule support adds sphere radius to projected axial half-segment.
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        return float(size[0])
    raise ValueError(f"Unsupported traffic hull geometry: {kind}")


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


@dataclass
class CyclistHandles:
    """Cached MuJoCo IDs for a slide+hinge animated cyclist actor."""

    name: str
    body_id: int
    vx_act: int
    vy_act: int
    z_act: int | None
    yaw_act: int
    wf_act: int
    wr_act: int
    leg_l_act: int
    leg_r_act: int
    x_qpos: int
    y_qpos: int
    z_qpos: int | None
    yaw_qpos: int
    x_dof: int
    y_dof: int
    cfg_x: float
    cfg_y: float

    @classmethod
    def from_model(
        cls,
        model: mujoco.MjModel,
        name: str,
        cfg_x: float,
        cfg_y: float,
        with_z_slide: bool = False,
    ) -> CyclistHandles:
        z_act = int(model.actuator(f"{name}_z_act").id) if with_z_slide else None
        z_qpos = int(model.jnt_qposadr[model.joint(f"{name}_z").id]) if with_z_slide else None
        return cls(
            name=name,
            body_id=model.body(name).id,
            vx_act=int(model.actuator(f"{name}_vx").id),
            vy_act=int(model.actuator(f"{name}_vy").id),
            z_act=z_act,
            yaw_act=int(model.actuator(f"{name}_yaw_act").id),
            wf_act=int(model.actuator(f"{name}_wf_v").id),
            wr_act=int(model.actuator(f"{name}_wr_v").id),
            leg_l_act=int(model.actuator(f"{name}_leg_l_act").id),
            leg_r_act=int(model.actuator(f"{name}_leg_r_act").id),
            x_qpos=int(model.jnt_qposadr[model.joint(f"{name}_x").id]),
            y_qpos=int(model.jnt_qposadr[model.joint(f"{name}_y").id]),
            z_qpos=z_qpos,
            yaw_qpos=int(model.jnt_qposadr[model.joint(f"{name}_yaw").id]),
            x_dof=int(model.jnt_dofadr[model.joint(f"{name}_x").id]),
            y_dof=int(model.jnt_dofadr[model.joint(f"{name}_y").id]),
            cfg_x=cfg_x,
            cfg_y=cfg_y,
        )

    def reset_state(
        self,
        data: mujoco.MjData,
        x: float,
        y: float,
        z: float,
        yaw: float,
        vx: float,
        vy: float,
    ) -> None:
        data.qpos[self.x_qpos] = x - self.cfg_x
        data.qpos[self.y_qpos] = y - self.cfg_y
        if self.z_qpos is not None:
            data.qpos[self.z_qpos] = z
        data.qpos[self.yaw_qpos] = yaw
        data.qvel[self.x_dof] = vx
        data.qvel[self.y_dof] = vy

    def apply_velocity(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        vx: float,
        vy: float,
        yaw: float,
        sim_time: float,
        z_target: float | None = None,
    ) -> None:
        data.ctrl[self.vx_act] = vx
        data.ctrl[self.vy_act] = vy
        data.ctrl[self.yaw_act] = yaw
        if self.z_act is not None and z_target is not None:
            data.ctrl[self.z_act] = z_target
        cur_vx, cur_vy, _ = body_world_vel(model, data, self.body_id)
        spd = math.hypot(cur_vx, cur_vy)
        wheel_omega = spd / 0.34
        data.ctrl[self.wf_act] = wheel_omega
        data.ctrl[self.wr_act] = wheel_omega
        if spd > 0.25:
            pedal_phase = 5.5 * sim_time
            data.ctrl[self.leg_l_act] = 0.42 * math.sin(pedal_phase)
            data.ctrl[self.leg_r_act] = -0.42 * math.sin(pedal_phase)
        else:
            data.ctrl[self.leg_l_act] = 0.0
            data.ctrl[self.leg_r_act] = 0.0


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


def pedestrian_social_speed(
    index: int, preferred_speed: float, positions: np.ndarray,
    velocities: np.ndarray, directions: np.ndarray,
) -> float:
    """Match nearby walkers ahead using their current measured motion only."""
    direction = float(directions[index])
    speed = abs(preferred_speed)
    for other in range(len(positions)):
        if other == index or directions[other] != direction:
            continue
        delta = positions[other] - positions[index]
        ahead = direction * float(delta[1])
        lateral = abs(float(delta[0]))
        weight = math.exp(-(lateral / 1.5) ** 2 - (ahead / 3.0) ** 2)  # ASSUMPTION: companion influence decays over 1.5 m laterally and 3 m forward; tune against filmed groups.
        weight *= min(1.0, max(0.0, ahead / 0.05))  # ASSUMPTION: fade influence within 5 cm ahead; walkers behind must not slow leaders.
        lead_speed = max(0.0, direction * float(velocities[other]))  # HARD LIMIT: backward leader motion cannot request reverse walking.
        follow_speed = max(0.0, lead_speed + (ahead - 0.8) / 1.0)  # ASSUMPTION: maintain 0.8 m longitudinal spacing with a 1 s closing response; validate contacts.
        speed = min(speed, (1.0 - weight) * abs(preferred_speed) + weight * follow_speed)
    return direction * speed


class TrafficCoordinator:
    """Drives tailgater, two-phase runner, oncoming, 5 pedestrians, and both cyclists at 50 Hz."""

    def __init__(self, model: mujoco.MjModel, cfg: ScenarioConfig, road: RoadSpec) -> None:
        self.model = model
        self.cfg = cfg
        self.road = road
        self.episode = EpisodeParams.from_config(cfg)

        self.ego = CarHandles.from_model(model, "ego")
        self.tailgater = CarHandles.from_model(model, "tailgater")
        self.oncoming = CarHandles.from_model(model, "oncoming")
        self.runner = CarHandles.from_model(model, "runner")
        self.blocker = CarHandles.from_model(model, "blocker")
        self.sidewalk_ped_id = model.body("sidewalk_ped").id
        self._ped_latches = [False] * 5  # HARD LIMIT: five crosswalk actor slots.
        self._runner_dodge = False
        self._runner_target_x = road.cross_south_lane_x

        self.cyc_cross = CyclistHandles.from_model(
            model, "cyc_cross", cfg.cross_cyc_x, cfg.cross_cyc_y, with_z_slide=False
        )
        self.cyc_sidewalk = CyclistHandles.from_model(
            model, "cyc_sidewalk", cfg.sidewalk_cyc_x, cfg.sidewalk_cyc_y, with_z_slide=True
        )

        self.peds: list[dict[str, int]] = []
        for idx in range(5):
            name = f"ped_{idx}"
            self.peds.append(
                {
                    "body": model.body(name).id,
                    "vx": model.actuator(f"{name}_vx").id,
                    "vy": model.actuator(f"{name}_vy").id,
                    "yaw": model.actuator(f"{name}_yaw_act").id,
                    "height": model.actuator(f"{name}_z_act").id,
                    "leg_l": model.actuator(f"{name}_leg_l_act").id,
                    "leg_r": model.actuator(f"{name}_leg_r_act").id,
                    "yqpos": int(model.jnt_qposadr[model.joint(f"{name}_y").id]),
                    "ydof": int(model.jnt_dofadr[model.joint(f"{name}_y").id]),
                    "yaw_qpos": int(model.jnt_qposadr[model.joint(f"{name}_yaw").id]),
                }
            )

        self.pedestrian_controls = {
            name: tuple(model.actuator(f"{name}_{suffix}").id for suffix in
                        ("vx", "vy", "z_act", "yaw_act", "roll_act", "pitch_act", "leg_l_act", "leg_r_act"))
            for name in ("sidewalk_ped", *(f"ped_{i}" for i in range(len(self.peds))))
        }
        self._ped_actuator_ids = np.array([act for acts in self.pedestrian_controls.values() for act in acts])
        self._ped_gains = model.actuator_gainprm[self._ped_actuator_ids].copy()
        self._ped_biases = model.actuator_biasprm[self._ped_actuator_ids].copy()
        self.dead_pedestrians: set[str] = set()

        self.signal_red = model.geom("signal_red").id
        self.signal_amber = model.geom("signal_amber").id
        self.signal_green = model.geom("signal_green").id

        # Reset fills the delay queue from the sampled driver's reaction time.
        self._tail_obs_buffer: deque[tuple[float, float, bool]] = deque()
        self._runner_committed = False
        self._runner_locked_speed = cfg.runner_speed
        self._ped_sprint_triggered = False
        self._sidewalk_dart_triggered = False

    def reset(self, data: mujoco.MjData, episode: EpisodeParams | None = None) -> None:
        """Reset all actor states, rolling speeds, slide offsets, and choreography latches."""
        ep = episode or EpisodeParams.from_config(self.cfg)
        self.episode = ep

        self._ped_latches = [False] * len(self.peds)
        self.dead_pedestrians.clear()
        self.model.actuator_gainprm[self._ped_actuator_ids] = self._ped_gains
        self.model.actuator_biasprm[self._ped_actuator_ids] = self._ped_biases
        self._tail_accel_cmd = 0.0
        self._runner_dodge = False
        self._runner_target_x = self.road.cross_south_lane_x
        self.blocker.reset_state(self.model, data, ep.blocker_x, self.road.left_lane_y, math.pi, ep.blocker_speed)  # ASSUMPTION: resolved blocker pose preserves initial NPC separation.
        data.qpos[self.model.jnt_qposadr[self.model.joint("sidewalk_ped_x").id]] = ep.interaction_x - 65.0  # ASSUMPTION: matches sidewalk pedestrian XML origin.
        self.ego.reset_state(self.model, data, ep.ego_x, ep.ego_y, 0.0, ep.ego_speed)
        self.tailgater.reset_state(self.model, data, ep.tailgater_x, ep.tailgater_y, 0.0, ep.tailgater_speed)
        self.oncoming.reset_state(
            self.model, data, ep.oncoming_x, ep.oncoming_y, math.pi, ep.oncoming_speed
        )
        self.runner.reset_state(
            self.model, data, ep.runner_x, ep.runner_y, -0.5 * math.pi, ep.runner_speed
        )

        if ep.cross_cyc_active:
            cc_yaw = 0.5 * math.pi if ep.cross_cyc_speed >= 0.0 else -0.5 * math.pi
            self.cyc_cross.reset_state(
                data, ep.cross_cyc_x, ep.cross_cyc_y, 0.0, cc_yaw, 0.0, ep.cross_cyc_speed
            )
        else:
            # Keep inactive cross-street cyclist parked far offscreen and well clear of runner's lane.
            self.cyc_cross.reset_state(data, self.road.cross_south_lane_x + 14.0, -75.0, 0.0, -0.5 * math.pi, 0.0, 0.0)

        self.cyc_sidewalk.reset_state(
            data, ep.sidewalk_cyc_x, ep.sidewalk_cyc_y, 0.16, 0.0, ep.sidewalk_cyc_speed, 0.0
        )

        ped_targets = (
            (ep.ped0_y, self.cfg.ped0_y, ep.ped0_speed),
            (ep.ped1_y, self.cfg.ped1_y, ep.ped1_speed),
            (ep.ped2_y, self.cfg.ped2_y, ep.ped2_speed),
            (ep.ped3_y, self.cfg.ped3_y, ep.ped3_speed),
            (ep.ped4_y, self.cfg.ped4_y, ep.ped4_speed),
        )
        for ped, (py, cfg_py, spd) in zip(self.peds, ped_targets):
            data.qpos[ped["yqpos"]] = py - cfg_py
            data.qvel[ped["ydof"]] = spd
            data.qpos[ped["yaw_qpos"]] = math.pi if spd > 0.05 else 0.0

        mujoco.mj_forward(self.model, data)

        self._delay_steps = max(1, round(ep.tailgater_reaction_s / (self.cfg.sim_dt * self.cfg.substeps)))  # ASSUMPTION: quantize each driver's reaction delay to control intervals.
        self._tail_obs_buffer.clear()
        reading = self._tail_lead(data)
        for _ in range(self._delay_steps):
            self._tail_obs_buffer.append(reading)

        self._runner_committed = False
        self._runner_locked_speed = ep.runner_speed
        self._ped_sprint_triggered = False
        self._sidewalk_dart_triggered = False

    def kill_pedestrian(self, data: mujoco.MjData, name: str) -> bool:
        """Latch death on vehicle impact; retain momentum and disable every actuator."""
        if name in self.dead_pedestrians:
            return False
        self.dead_pedestrians.add(name)
        acts = list(self.pedestrian_controls[name])
        self.model.actuator_gainprm[acts] = 0.0
        self.model.actuator_biasprm[acts] = 0.0
        data.ctrl[acts] = 0.0
        return True

    def _tail_lead(self, data: mujoco.MjData) -> tuple[float, float, bool]:
        """Project rotated actor hulls into the follower's measured heading frame."""
        pos = data.xpos[self.tailgater.body_id]
        yaw = body_yaw(data, self.tailgater.body_id)
        forward = np.array([math.cos(yaw), math.sin(yaw)])
        lateral = np.array([-forward[1], forward[0]])
        best = (float("inf"), self.episode.tailgater_speed, False)
        tail_vx, tail_vy, _ = body_world_vel(self.model, data, self.tailgater.body_id)
        tail_speed = tail_vx * forward[0] + tail_vy * forward[1]
        names = ["ego", "runner", "oncoming", "blocker", "cyc_sidewalk", "sidewalk_ped", *(f"ped_{i}" for i in range(len(self.peds)))]
        if self.episode.cross_cyc_active:
            names.append("cyc_cross")
        for name in names:
            gid = self.model.geom(f"{name}_hull").id
            bid = int(self.model.geom_bodyid[gid])
            delta = data.geom_xpos[gid, :2] - pos[:2]
            longitudinal = float(delta @ forward)
            half_length = projected_geom_extent(self.model, data, gid, np.array([*forward, 0.0]))
            half_width = projected_geom_extent(self.model, data, gid, np.array([*lateral, 0.0]))
            avx, avy, _ = body_world_vel(self.model, data, bid)
            lateral_speed = float(np.array([avx, avy]) @ lateral)
            arrival = float(np.clip(longitudinal / max(2.0, tail_speed - avx * forward[0] - avy * forward[1]), 0.0, 3.0))  # ASSUMPTION: forecast crossing traffic to arrival, bounded at three seconds.
            current_lat = float(delta @ lateral)
            forecast_lat = current_lat + lateral_speed * arrival
            clearance = 0.9 + half_width + 0.15  # ASSUMPTION: follower half-width plus projected hull and a 15 cm perception buffer.
            intersects = min(current_lat, forecast_lat) <= clearance and max(current_lat, forecast_lat) >= -clearance
            if longitudinal <= 0.0 or not intersects:  # HARD LIMIT: only obstacles ahead in the projected driving path lead the car.
                continue
            gap = longitudinal - 2.2 - half_length  # HARD LIMIT: bumper distance includes the follower's actual half-length.
            if gap < best[0]:
                best = (gap, avx * forward[0] + avy * forward[1], name == "ego")
        return best

    def _step_tailgater(self, data: mujoco.MjData) -> None:
        ep = self.episode
        pos = data.xpos[self.tailgater.body_id]
        vx, vy, _ = body_world_vel(self.model, data, self.tailgater.body_id)
        yaw = body_yaw(data, self.tailgater.body_id)
        speed = vx * math.cos(yaw) + vy * math.sin(yaw)
        self._tail_obs_buffer.append(self._tail_lead(data))
        gap, lead_speed, _ = self._tail_obs_buffer.popleft()
        closing = max(0.0, speed - lead_speed)  # HARD LIMIT: separating leads have no positive closing speed.
        headway = 1.2 - ep.tailgater_aggressiveness  # ASSUMPTION: driver preference ranges from patient to short following headway, seconds.
        desired_gap = 2.0 + headway * max(0.0, speed) + closing**2 / (2.0 * ep.tailgater_braking)  # ASSUMPTION: stand-off, time headway and relative stopping distance.
        cruise = 1.5 * (ep.tailgater_speed - speed)  # ASSUMPTION: proportional free-road speed tracking.
        following = 1.05 * (gap - desired_gap) - 1.65 * (speed - lead_speed)  # ASSUMPTION: gap feedback plus closing-speed damping.
        accel = float(np.clip(min(cruise, following), -ep.tailgater_braking, 3.0))  # ASSUMPTION: driver-specific braking and shared acceleration authority.
        steer = lane_steer_command(float(pos[0]), float(pos[1]), yaw, 0.0, self.road.right_lane_y, 0.0)
        self._tail_accel_cmd = accel
        self.tailgater.apply_control(self.model, data, accel, steer, max_speed=18.0)  # ASSUMPTION: permits sampled fast tailgaters without overriding following control.

    def _step_oncoming(self, data: mujoco.MjData) -> None:
        ep = self.episode
        onc_pos = data.xpos[self.oncoming.body_id]
        onc_vx, onc_vy, _ = body_world_vel(self.model, data, self.oncoming.body_id)
        onc_yaw = body_yaw(data, self.oncoming.body_id)
        onc_fwd = onc_vx * math.cos(onc_yaw) + onc_vy * math.sin(onc_yaw)

        ped_in_left_crosswalk = False
        for ped in self.peds:
            pp = data.xpos[ped['body']]
            _, pvy, _ = body_world_vel(self.model, data, ped['body'])
            ttc = max(0.0, (float(onc_pos[0] - pp[0]) + 2.2) / max(2.0, onc_fwd))  # ASSUMPTION: rear-bumper clearance includes the full car occupancy; 2 m/s floor bounds a stopped driver's lookahead.
            predicted_y = float(pp[1]) + pvy * min(5.0, ttc + 1.0)  # ASSUMPTION: 5 s crossing forecast plus 1 s entry margin; verify early-stop seeds.
            if min(float(pp[1]), predicted_y) < 3.1 and max(float(pp[1]), predicted_y) > 0.5:  # ASSUMPTION: car half-width 0.9 m plus pedestrian radius 0.25 m and 0.15 m entry margin.
                ped_in_left_crosswalk = True
        stop_x = self.road.far_crosswalk_x_end + 6.0  # ASSUMPTION: 6 m stand-off covers car nose and pedestrian entry during braking.
        gap_to_stop = float(onc_pos[0]) - stop_x
        if ped_in_left_crosswalk and float(onc_pos[0]) > self.road.far_crosswalk_x_start - 3.0:  # ASSUMPTION: yield from any approach distance until the rear clears the pedestrian tracks.
            v_des = 0.0 if gap_to_stop <= 0.5 else min(
                ep.oncoming_speed, math.sqrt(2.0 * 2.0 * (gap_to_stop - 0.5))  # ASSUMPTION: conservative 2 m/s² stopping envelope allows brake tracking lag.
            )
            accel_onc = float(np.clip(3.2 * (v_des - onc_fwd), -7.5, 2.0))
        else:
            accel_onc = float(np.clip(1.6 * (ep.oncoming_speed - onc_fwd), -4.0, 3.0))
        blocker_x = float(data.xpos[self.blocker.body_id][0])
        queue_gap = float(onc_pos[0]) - blocker_x - 4.4  # HARD LIMIT: two car hull half-lengths.
        if queue_gap > 0.0:  # HARD LIMIT: blocker only leads in the negative-x direction.
            safe_speed = math.sqrt(max(0.0, 2.0 * 4.0 * (queue_gap - 3.0)))  # ASSUMPTION: 4 m/s² queue braking with 3 m gap.
            accel_onc = min(accel_onc, 2.0 * (min(ep.oncoming_speed, 1.5 + safe_speed) - onc_fwd))  # ASSUMPTION: follow slow queue without rear-ending.
        steer_onc = lane_steer_command(
            float(onc_pos[0]), float(onc_pos[1]), onc_yaw, 0.0, self.road.left_lane_y, math.pi
        )
        self.oncoming.apply_control(self.model, data, accel_onc, steer_onc, max_speed=12.0)

    def _step_runner(self, data: mujoco.MjData) -> None:
        ep = self.episode
        ego_pos = data.xpos[self.ego.body_id]
        ego_vx, _, _ = body_world_vel(self.model, data, self.ego.body_id)
        run_pos = data.xpos[self.runner.body_id]
        run_vx, run_vy, _ = body_world_vel(self.model, data, self.runner.body_id)
        run_yaw = body_yaw(data, self.runner.body_id)
        run_fwd = run_vx * math.cos(run_yaw) + run_vy * math.sin(run_yaw)

        # Lateral dodge around the cross-street cyclist as runner enters/runs the red light.
        cc_pos = data.xpos[self.cyc_cross.body_id]
        conflict = ep.cross_cyc_active and abs(float(cc_pos[0] - run_pos[0])) < 3.2 and abs(float(cc_pos[1] - run_pos[1])) < 60.0  # ASSUMPTION: broad lookahead permits a physically smooth cyclist dodge.
        self._runner_dodge = self._runner_dodge or (conflict and float(run_pos[1]) <= 32.0)  # ASSUMPTION: keep ample dodge clearance before TTC lock.
        if not self._runner_committed:
            if self._runner_dodge:
                self._runner_target_x = self.road.cross_south_lane_x + ep.runner_swerve_dir * ep.runner_swerve_offset
            else:
                self._runner_target_x = self.road.cross_south_lane_x + ep.runner_feint * math.sin(min(math.pi / 2, float(data.time)))  # ASSUMPTION: smooth reset-sampled drift settles before commitment.
        target_x = self._runner_target_x if (not ep.cross_cyc_active or float(run_pos[1]) <= 27.0) else self.road.cross_south_lane_x  # ASSUMPTION: committed dodge plan starts at fixed approach waypoint.

        dx_center = target_x - float(ego_pos[0])
        dx_bumper = dx_center - 3.10
        ttc_bumper = dx_bumper / max(ego_vx, 3.5) if dx_bumper > 0.0 else 0.0

        if not self._runner_committed:
            t_pred = max(0.25, dx_center / max(ego_vx, 3.5) if dx_center > 0.0 else 0.25)
            dist_y = float(run_pos[1]) - ep.runner_intercept_y
            dyn_spd = float(np.clip(dist_y / t_pred, self.cfg.runner_min_speed, self.cfg.runner_max_speed))
            if (dx_center > 0.0 and ttc_bumper <= self.cfg.runner_commit_ttc_s) or (
                float(run_pos[1]) <= self.cfg.runner_commit_y
            ):
                self._runner_committed = True
                self._runner_locked_speed = dyn_spd
            des_spd = dyn_spd
        else:
            des_spd = self._runner_locked_speed

        accel_run = float(np.clip(2.4 * (des_spd - run_fwd), -6.0, 5.5))
        steer_run = lane_steer_command(
            float(run_pos[0]),
            float(run_pos[1]),
            run_yaw,
            target_x,
            0.0,
            -0.5 * math.pi,
            k_lat=0.30,
            k_yaw=1.65,
        )
        self.runner.apply_control(self.model, data, accel_run, steer_run, max_speed=17.0)

    def _step_cyclists(self, data: mujoco.MjData, sim_time: float) -> None:
        ep = self.episode
        if ep.cross_cyc_active:
            cc_yaw = 0.5 * math.pi if ep.cross_cyc_speed >= 0.0 else -0.5 * math.pi
            self.cyc_cross.apply_velocity(self.model, data, 0.0, ep.cross_cyc_speed, cc_yaw, sim_time)
        else:
            self.cyc_cross.apply_velocity(self.model, data, 0.0, 0.0, -0.5 * math.pi, sim_time)

        ego_pos = data.xpos[self.ego.body_id]
        sc_pos = data.xpos[self.cyc_sidewalk.body_id]
        if (
            ep.sidewalk_merge
            and not self._sidewalk_dart_triggered
            and abs(float(data.xpos[self.sidewalk_ped_id][0] - sc_pos[0])) < 5.0  # ASSUMPTION: biker reacts to a pedestrian approaching its riding line.
            and float(data.xpos[self.sidewalk_ped_id][1]) > self.cfg.sidewalk_ped_anticipation_y  # ASSUMPTION: anticipate the moving pedestrian before a physical collision.
            and float(sc_pos[0]) >= self.road.parking_bay_x_start + 1.0  # ASSUMPTION: rear bicycle clearance from final parked car.
        ):
            self._sidewalk_dart_triggered = True

        if not self._sidewalk_dart_triggered:
            des_vx = ep.sidewalk_cyc_speed
            des_vy = 0.0
            des_yaw = 0.0
        elif float(sc_pos[1]) < ep.sidewalk_target_y - 0.04:
            des_vx = 0.0 if (float(sc_pos[0]) >= self.road.parking_bay_x_end - 1.8 and float(sc_pos[1]) < -3.4) else (4.5 if float(sc_pos[1]) < -2.8 else 2.5)  # ASSUMPTION: rider rolls through curb departure, then brakes after emergency merge.
            des_vy = float(np.clip(3.2 * (ep.sidewalk_target_y - float(sc_pos[1])), 0.0, ep.dive_speed))  # ASSUMPTION: randomized dive rate, proportional settling.
            des_yaw = math.atan2(des_vy, max(1.4, des_vx))
        else:
            des_vx = 2.0  # ASSUMPTION: rider brakes after emergency merge; ego must complete a real pass.
            des_vy = float(np.clip(2.0 * (ep.sidewalk_target_y - float(sc_pos[1])), -0.8, 0.8))
            des_yaw = 0.0

        curb_frac = max(0.0, min(1.0, (-5.85 - float(sc_pos[1])) / 0.45))
        des_z = 0.16 * curb_frac
        self.cyc_sidewalk.apply_velocity(
            self.model, data, des_vx, des_vy, des_yaw, sim_time, z_target=des_z
        )

    def _step_pedestrians(self, data: mujoco.MjData, sim_time: float) -> None:
        ep = self.episode
        ego_pos = data.xpos[self.ego.body_id]
        ego_x = float(ego_pos[0])
        ego_y = float(ego_pos[1])
        ego_vx, _, _ = body_world_vel(self.model, data, self.ego.body_id)

        if (self.road.far_crosswalk_x_mid - ego_x) <= ep.ped_trigger_dist:
            self._ped_sprint_triggered = True

        init_speeds = (ep.ped0_speed, ep.ped1_speed, ep.ped2_speed, ep.ped3_speed, ep.ped4_speed)
        positions = np.array([data.xpos[p["body"], :2].copy() for p in self.peds])
        velocities = np.array([body_world_vel(self.model, data, p["body"])[1] for p in self.peds])
        directions = np.sign(init_speeds)
        for idx, (ped, base_spd) in enumerate(zip(self.peds, init_speeds)):
            if f"ped_{idx}" in self.dead_pedestrians:
                continue
            py = float(data.xpos[ped["body"]][1])
            spd = base_spd
            walking = True

            if (self.road.far_crosswalk_x_mid - ego_x) <= ep.ped_trigger_dist + ep.ped_reactions[idx]:
                self._ped_latches[idx] = True
            sprint = ep.ped_sprint_speed * (1.0 + 0.005 * (idx % 2))  # ASSUMPTION: small individual sprint variation preserves reachable gaps.
            if ep.ped_mode == "ns":
                if idx in (0, 1):
                    if self._ped_latches[idx]:
                        spd = -sprint
                    # Centerline hesitation only if timing shifts and ego is approaching right lane.
                    if py <= 0.65 and 26.0 < ego_x < 48.8 and ego_y < 0.25 and ego_vx > 2.0:  # ASSUMPTION: pedestrians continue crossing when ego yields at walking speed.
                        walking = False
                elif idx in (2, 3):
                    if py >= -5.15 and ego_x < 50.0:
                        walking = False
            else:
                if idx in (2, 3):
                    if self._ped_latches[idx]:
                        spd = sprint
                    if py >= -0.65 and 26.0 < ego_x < 48.8 and ego_y > -0.25 and ego_vx > 2.0:  # ASSUMPTION: a stopped ego must not deadlock a south-to-north crossing.
                        walking = False
                elif idx in (0, 1):
                    if py <= 5.15 and ego_x < 50.0:
                        walking = False

            if self.cfg.pedestrian_social:
                spd = pedestrian_social_speed(idx, spd, positions, velocities, directions)

            y_stop = 6.4 if spd > 0 else -6.4
            in_bounds = abs(spd) > 0.05 and ((spd > 0 and py < y_stop) or (spd < 0 and py > y_stop))
            walking = walking and in_bounds

            # Nearby oncoming traffic makes pedestrians wait at the centerline.
            onc = data.xpos[self.oncoming.body_id]
            if abs(float(onc[0]) - self.road.far_crosswalk_x_mid) < 7.0 and 0.1 < py < 0.7 and spd > 0:  # ASSUMPTION: yield before entering oncoming hull corridor.
                walking = False
            data.ctrl[ped["height"]] = 0.0
            data.ctrl[ped["vx"]] = 0.0
            data.ctrl[ped["vy"]] = spd if walking else 0.0
            data.ctrl[ped["yaw"]] = math.pi if spd > 0.05 else 0.0
            freq = 10.5 if abs(spd) > 2.0 else 6.5
            amp = 0.56 if abs(spd) > 2.0 else 0.42
            swing = amp * math.sin(freq * sim_time + idx * 1.1) if walking else 0.0
            data.ctrl[ped["leg_l"]] = swing
            data.ctrl[ped["leg_r"]] = -swing

    def step_actors(self, data: mujoco.MjData, ego_braking: bool, sim_time: float) -> None:
        """Update non-ego traffic controls once per 50 Hz control tick."""
        del ego_braking
        self.model.geom_rgba[self.signal_red] = [0.30, 0.05, 0.05, 1.0]
        self.model.geom_rgba[self.signal_amber] = [0.28, 0.20, 0.04, 1.0]
        self.model.geom_rgba[self.signal_green] = [0.12, 0.94, 0.34, 1.0]

        bp = data.xpos[self.blocker.body_id]
        bvx, _, _ = body_world_vel(self.model, data, self.blocker.body_id)
        byaw = body_yaw(data, self.blocker.body_id)
        blocker_accel = 2.0 * (self.episode.blocker_speed + bvx)  # ASSUMPTION: track reset-sampled arrival speed.
        lead_x = float(data.xpos[self.oncoming.body_id][0])
        lead_vx, _, _ = body_world_vel(self.model, data, self.oncoming.body_id)
        lead_gap = float(bp[0]) - lead_x - 4.4  # HARD LIMIT: two car hull half-lengths.
        if lead_gap > 0.0:  # HARD LIMIT: first oncoming car is ahead in the negative-x direction.
            closing = max(0.0, -bvx + lead_vx)  # HARD LIMIT: a separating pair has zero closing speed.
            safe_gap = 3.0 + 0.3 * closing + closing**2 / 8.0  # ASSUMPTION: 3 m stand-off, 0.3 s response and conservative 4 m/s² relative braking.
            blocker_accel = min(blocker_accel, 1.5 * (lead_gap - safe_gap) - 3.0 * closing)  # ASSUMPTION: damp closing speed before lead car yields to pedestrians.
        blocker_accel = float(np.clip(blocker_accel, -8.2, 3.0))  # ASSUMPTION: same emergency brake and cruise authority as traffic controllers.
        self.blocker.apply_control(self.model, data, blocker_accel, lane_steer_command(float(bp[0]), float(bp[1]), byaw, 0.0, self.road.left_lane_y, math.pi))  # ASSUMPTION: track resolved oncoming arrival speed.
        pp = data.xpos[self.sidewalk_ped_id]
        sc = data.xpos[self.cyc_sidewalk.body_id]
        walk = self.episode.sidewalk_merge and "sidewalk_ped" not in self.dead_pedestrians and sc[0] > self.episode.interaction_x - 6.0 and pp[1] < -7.45  # ASSUMPTION: living pedestrian steps into biker path then stops before road edge.
        data.ctrl[self.model.actuator("sidewalk_ped_vy").id] = 1.4 if walk else 0.0  # ASSUMPTION: ordinary pedestrian walking speed.
        swing = 0.42 * math.sin(6.5 * sim_time) if walk else 0.0  # ASSUMPTION: walking gait matches existing pedestrians.
        data.ctrl[self.model.actuator("sidewalk_ped_leg_l_act").id] = swing
        data.ctrl[self.model.actuator("sidewalk_ped_leg_r_act").id] = -swing
        self._step_tailgater(data)
        self._step_oncoming(data)
        self._step_runner(data)
        self._step_cyclists(data, sim_time)
        self._step_pedestrians(data, sim_time)
