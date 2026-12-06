"""Physics-native controllers for ego and urban traffic actors in MuJoCo."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import mujoco
import numpy as np

from streetcraft import v2_contract as v2


WHEEL_RADIUS = 0.33
CAR_MASS_KG = v2.EGO_TARGET_MASS_KG  # HARD LIMIT: physical v2 mass; drop when: model mass changes.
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
    if kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        return float(np.linalg.norm(local * size))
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


@dataclass(frozen=True)
class _FreeActor:
    body_id: int
    qpos: int
    dof: int
    mass: float

    @classmethod
    def from_model(cls, model: mujoco.MjModel, name: str) -> _FreeActor:
        body_id = model.body(name).id
        joint_id = model.joint(f"{name}_free").id
        return cls(body_id, int(model.jnt_qposadr[joint_id]), int(model.jnt_dofadr[joint_id]),
                   float(model.body_subtreemass[body_id]))


@dataclass(frozen=True)
class _LeadReading:
    gap: float = math.inf
    speed: float = 0.0


@dataclass(frozen=True)
class _RiderPlan:
    lane: float
    speed: float
    phase: float
    frequency: float
    notice_gap: float
    glance_time: float
    merge_time: float
    merge: bool
    merge_offset: float
    side: int = -1
    direction: float = 1.0


_PULLERS = ("puller_0", "puller_1", "puller_2", "puller_3", "puller_4")
_V2_CARS = ("ego", "tailgater", "runner", "runner2", "oncoming", "oncoming2", *_PULLERS)
_V2_CYCLISTS = ("cross_cyc", "cyc_0", "cyc_1", "cyc_2", "cyc_3")
_V2_HUMANS = ("kid_0", "kid_1", "dad", "mom", "ped_0", "ped_1")
_FAMILY = ("kid_0", "kid_1", "dad", "mom")
_LIT_SIGNAL = {
    "red": (0.98, 0.14, 0.12, 1.0),
    "amber": (1.0, 0.68, 0.10, 1.0),
    "green": (0.12, 0.95, 0.34, 1.0),
}
_DIM_SIGNAL = {
    "red": (0.28, 0.04, 0.04, 1.0),
    "amber": (0.28, 0.20, 0.04, 1.0),
    "green": (0.05, 0.24, 0.08, 1.0),
}
_SIGNAL_CYCLE = (
    ("EW_GREEN", "green", "red"),
    ("EW_AMBER", "amber", "red"),
    ("ALL_RED_EW_TO_NS", "red", "red"),
    ("NS_GREEN", "red", "green"),
    ("NS_AMBER", "red", "amber"),
    ("ALL_RED_NS_TO_EW", "red", "red"),
)


class V2Actors:
    """100 Hz Sim v2 actor controller for one scene model/data pair.

    The environment owns ego controls and runs five physics steps after each
    update(). Call record_contacts() after each physics step to latch all fatal
    VRU contacts, including contacts shorter than one actor tick.

    HARD LIMIT: mission speed/delay bands and bounded control forces below keep
    acceleration finite; why: causal physical motion; drop when: requirement changes.
    ASSUMPTION: waypoint and controller gains are public development hypotheses;
    drop when: measured contact/trajectory evidence supports another local controller.
    """

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self.model = model
        self.data = data
        self.cars = {name: CarHandles.from_model(model, name) for name in _V2_CARS}
        self._free = {
            name: _FreeActor.from_model(model, name)
            for name in (*_V2_CYCLISTS, *_V2_HUMANS, "football", "goose", "dog")
        }
        self._hulls = {name: model.geom(f"{name}_hull").id
                       for name in ("ego", *(slot.name for slot in v2.ACTOR_SLOTS))}
        self._vru_names = {self._hulls[name]: name for name in (*_V2_CYCLISTS, *_V2_HUMANS, "goose", "dog")}
        impact_names = (*_V2_CARS, *_V2_CYCLISTS, "van")
        self._impact_hulls = {self._hulls[name] for name in impact_names}
        self._impact_hulls.update(
            gid for gid in range(model.ngeom)
            if (model.geom(gid).name or "").startswith("parked_")
            and model.geom(gid).name.endswith("_hull")
        )
        self._cycler_acts = {
            name: tuple(model.actuator(f"{name}_{suffix}").id
                        for suffix in ("wf_v", "wr_v", "leg_l_act", "leg_r_act"))
            for name in _V2_CYCLISTS
        }
        self._signal_ids = {
            (direction, color): model.geom(f"signal_{direction}_{color}").id
            for direction in v2.SIGNAL_DIRECTIONS for color in v2.SIGNAL_COLORS
        }
        self._hazard_ids = [model.geom(name).id for name in v2.VAN_HAZARD_GEOMS]
        self._highbeam_ids = [model.geom(f"oncoming_highbeam_{side}").id for side in ("l", "r")]
        self._x_axis = np.array([1.0, 0.0, 0.0])
        self._y_axis = np.array([0.0, 1.0, 0.0])
        self.present: dict[str, bool] = dict.fromkeys((slot.name for slot in v2.ACTOR_SLOTS), False)
        self.dead: set[str] = set()
        self.event_flags: dict[str, object] = {}
        self.signal_phase = ""
        self._optional_hulls = {name:(self._hulls[name], int(model.geom_contype[self._hulls[name]]), int(model.geom_conaffinity[self._hulls[name]])) for name in ("runner2", "cyc_3", "goose", "dog", *_PULLERS, "construction")}

    def _q(self, name: str, event: int = 0) -> float:
        return v2.sample_quantile(self.seed, name, event)

    def _uniform(self, name: str, low: float, high: float, event: int = 0) -> float:
        return low + (high - low) * self._q(name, event)

    def _scaled(
        self, name: str, calm: tuple[float, float], extreme: tuple[float, float],
    ) -> float:
        return v2.DifficultyRange(calm, extreme).map(self.difficulty, self._q(name))

    def reset(self, seed: int, difficulty: float) -> None:
        """Initialize a repeatable scene, including vehicle wheel state and signal lenses."""
        if not math.isfinite(difficulty) or not 0.0 <= difficulty <= 1.0:
            raise ValueError("difficulty must be in [0, 1]")
        self.seed, self.difficulty = int(seed), float(difficulty)
        self.dead.clear()
        self.present.update(dict.fromkeys(self.present, True))
        self._runner2_reckless = self.difficulty >= .65 and self._q("runner2") < .65
        self.present["cyc_3"] = self.difficulty >= 0.35 and self._q("cyc_3_present") < (0.30 + 0.60 * self.difficulty)
        self.present["goose"] = self._q("goose_present") < 0.50
        self.present["construction"] = self._q("construction_present") < 0.35
        self._const_side = -1 if self._q("construction_side") < 0.80 else 1
        self._const_x = self._uniform("construction_x", 69.0, 86.0)
        self._const_y = -4.55 if self._const_side < 0 else 4.50
        self.present["dog"] = bool(self.present["construction"] or self._q("dog_roaming") < 0.32)
        pull_any = self._q("puller_active_seed") >= 0.15
        base_bays = ((66.5, 4.46, 1), (75.5, -4.46, -1), (84.0, 4.46, 1), (93.0, -4.46, -1), (102.0, 4.46, 1))
        self._puller_bay_pose: dict[str, tuple[float, float, int]] = {}
        for p_idx, p_name in enumerate(_PULLERS):
            bx0, by, bs = base_bays[p_idx]
            bx = float(bx0 + self._uniform(f"{p_name}_x_jit", -1.4, 1.4))
            present_p = self._q(f"{p_name}_present") < (0.68 + 0.18 * self.difficulty)
            if self.present["construction"] and bs == self._const_side and abs(bx - self._const_x) < 7.8:
                present_p = False
            self.present[p_name] = present_p
            self._puller_bay_pose[p_name] = (bx, float(by), int(bs))
        for name, (geom, contype, conaffinity) in self._optional_hulls.items():
            self.model.geom_contype[geom] = contype if self.present[name] else 0
            self.model.geom_conaffinity[geom] = conaffinity if self.present[name] else 0
        self.event_flags.clear()
        self.event_flags.update(horn_active=False, high_beam_active=False, skid_intensity=0.0,
                                van_hazard_on=False, dad_state="idle", ball_crossed_curb=False,
                                cyclist_telegraphing=False, goose_quack=False, honk_mask=0.0,
                                construction_active=bool(self.present["construction"]),
                                dog_bark=False,
                                dad_grab=False, dad_yell=False, npc_honk=False,
                                ped_uturn={"active": False, "actor": None, "xyz": None})
        self._horn_until = self._beam_until = self._quack_until = self._bark_until = 0.0
        self._horn_next = self._beam_next = 0.0
        self._car_horn_until = dict.fromkeys(_V2_CARS, 0.0)
        self._car_horn_next = dict.fromkeys(_V2_CARS, 0.0)
        self._hazard_offset = self._q("van_hazard_phase")

        mj = self.model
        data = self.data
        mujoco.mj_resetData(mj, data)
        if mj.nmocap:
            if self.present["construction"]:
                self._const_y = -4.46 if self._const_side < 0 else 4.46
                data.mocap_pos[0] = (self._const_x, self._const_y, 0.0)
                cq = 0.0 if self._const_side < 0 else math.pi
                data.mocap_quat[0] = (math.cos(0.5 * cq), 0.0, 0.0, math.sin(0.5 * cq))
            else:
                data.mocap_pos[0] = (0.0, -40.0, -5.0)
                data.mocap_quat[0] = (1.0, 0.0, 0.0, 0.0)
        ego_x, ego_y = v2.WORLD.ego_spawn
        for car in self.cars.values():
            mj.geom_rgba[list(car.brake_geoms)] = BRAKE_OFF_RGBA
        self.cars["ego"].reset_state(mj, data, ego_x, ego_y, 0.0, 9.0)

        # ASSUMPTION: keep tailgater survivable on smooth 3 m/s^2 stop-bar yields while still punishing abrupt full-brake slams above d=0.65;
        # why: over-steep headway/braking penalties caused lawful red/cross-traffic stops at d=0.85 to be rear-ended, while gentle reaction delay preserves panic-slam contact;
        # drop when: rear-pressure audits or traffic traces adjust.
        hard_tail = max(0.0, (self.difficulty - 0.65) / 0.35)
        self._tail_speed = self._scaled("follower_speed", (10.2, 11.0), (12.0, 13.2)) + 0.45 * hard_tail
        self._tail_headway = self._scaled("follower_headway", (1.00, 1.25), (0.78, 0.96)) - 0.04 * hard_tail
        self._tail_braking = self._scaled("follower_braking", (6.6, 7.6), (5.5, 6.4))
        tail_gap = self._scaled("follower_spawn_gap", (5.8, 8.2), (3.9, 5.5)) - 0.15 * hard_tail
        self.cars["tailgater"].reset_state(mj, data, ego_x - 4.4 - tail_gap, ego_y, 0.0,
                                         min(self._tail_speed, 9.8 + 0.8 * self.difficulty))
        tail_delay = self._scaled("follower_reaction", (0.28, 0.34), (0.37, 0.43)) + 0.03 * hard_tail
        # ASSUMPTION: start oncoming slightly downstream (82-96 m, +22-34 m peer) and wrap off-corridor cars to sustain opposing flow;
        # why: starting at 72 m emptied the left lane by t=11 s so swerving cars could camp oncoming all the way to goal_x; drop when: oncoming occupancy audits adjust.
        onc_delay = self._scaled("oncoming_reaction", (0.18, 0.24), (0.24, 0.30))
        self._oncoming_speed = self._scaled("oncoming_speed", (9.8, 10.6), (12.5, 13.8))

        oncoming_x = self._uniform("oncoming_x", 82.0, 96.0)
        self.cars["oncoming"].reset_state(mj, data, oncoming_x, v2.WORLD.left_lane_y,
                                          math.pi, self._oncoming_speed)
        self._oncoming2_speed = self._oncoming_speed * self._uniform("oncoming2_speed", .92, 1.06)
        self.cars["oncoming2"].reset_state(mj, data,
            oncoming_x + self._uniform("oncoming_spacing", 22., 34.), v2.WORLD.left_lane_y,
            math.pi, self._oncoming2_speed)

        self._runner_speed: dict[str, float] = {}
        self._runner_lane: dict[str, float] = {}
        self._runner_dir: dict[str, float] = {}
        self._runner_violating: set[str] = set()
        self._runner_entered: set[str] = set()
        self._runner_waves = dict.fromkeys(("runner", "runner2"), 0)
        for index, name in enumerate(("runner", "runner2")):
            lane = (32.5 if index == 0 else 37.5) + self._uniform(f"{name}_lane", -0.15, 0.15)
            direction = 1.0 if (index == 1 and self._runner2_reckless) else -1.0
            # ASSUMPTION: shift runner ETA to 2.15-2.70 s and trail runner2 by 0.90-1.30 s across x=37.5 to span both coasting and full-throttle approaches;
            # why: earlier arrival windows cleared before coasting approaches reached x=32.5 m;
            # drop when: measured intersection probes require another arrival window.
            arrival = self._scaled(f"{name}_eta", (2.15, 2.45), (2.35, 2.70))
            arrival += self._uniform("runner2_trail", 0.90, 1.30) * index
            speed = self._scaled(f"{name}_speed", (12.0, 13.0), (15.0, 16.5))
            initial_speed = 0.60 * speed
            acceleration = 3.0
            ramp_time = (speed - initial_speed) / acceleration
            travel = speed * arrival - 0.5 * (speed - initial_speed) * ramp_time
            y = v2.WORLD.right_lane_y - direction * travel
            self._runner_speed[name] = speed
            self._runner_lane[name] = lane
            self._runner_dir[name] = direction
            queued = index == 1 and not self._runner2_reckless
            self.cars[name].reset_state(mj, data, lane, 13.0 if queued else y,
                                       direction * math.pi / 2, 0.0 if queued else initial_speed)

        # ASSUMPTION: lengthen EW green phase to 7.8-9.2 s so cross traffic crosses on red/late-yellow rather than triggering false signal ambiguity;
        # why: shorter EW green turned yellow before steady-speed approaches reached the stop bar; drop when: signal phase schedule changes.
        self._signal_durations = (
            self._uniform("signal_ew_green", 7.8, 9.2), 1.8, 0.7,
            self._uniform("signal_ns_green", 5.8, 7.4), 1.8, 0.7,
        )
        self.signal_phase = ""
        self._signal_committed: set[str] = set()
        self._set_signals(0.0)

        self._cross_cyc_x = self._uniform("cross_cyc_lane", 30.40, 30.65)
        # ASSUMPTION: cross_cyc actively runs the intersection at 3.8-4.8 m/s from north or south across all difficulties;
        # why: adds bilateral cross traffic at x=30.5 m alongside runner/runner2 without outrunning coasting entries; drop when: intersection density changes.
        self._cross_cyc_speed = self._uniform("cross_cyc_speed", 3.8, 4.8)
        self._cross_cyc_dir = 1.0 if self._q("cross_cyc_dir") < 0.40 else -1.0
        self._place_free("cross_cyc", self._cross_cyc_x,
                         -self._cross_cyc_dir * self._uniform("cross_cyc_y", 10.6, 12.2),
                         0.0, self._cross_cyc_dir * math.pi / 2)
        # ASSUMPTION: allow a 35% fakeout-overthrow trap where the ball crosses the curb and parents shout from the gate, while kids stay off-road and contraflow cyc_1 merges left;
        # why: forces policies to associate curb-crossing balls with slowing down to verify hazards instead of blindly swerving into the opposite lane;
        # drop when: multi-cue occlusion benchmarks adjust.
        self._overthrow = self.difficulty >= .9 or self._q("football_overthrow") < 0.45 + 0.45 * self.difficulty
        self._overthrow_trap = self._overthrow and self._q("football_fake_trap") < 0.35
        self._overthrow_event = 0
        # ASSUMPTION: tighten bolt lead to 3.5-4.0 s at high difficulty so fast approaches cannot rely purely on straight-line braking;
        # why: 4.0-4.5 s gave even high-difficulty runs a comfortable stop without swerving; drop when: approach probes reject it.
        self._bolt_lead = self._scaled("bolt_approach_lead", (4.0, 4.5), (3.5, 4.0))

        def _deconflict_x(raw_x: float, intervals: list[tuple[float, float]], lo: float, hi: float) -> float:
            best = max(lo, min(hi, float(raw_x)))
            for _ in range(len(intervals) + 2):
                hit = next(((a, b) for a, b in intervals if a < best < b), None)
                if hit is None:
                    return best
                a, b = hit
                cand_lo = a - 0.2 if a - 0.2 >= lo else math.inf
                cand_hi = b + 0.2 if b + 0.2 <= hi else math.inf
                if cand_lo == math.inf and cand_hi == math.inf:
                    return best
                best = cand_lo if abs(cand_lo - best) <= abs(cand_hi - best) else cand_hi
            return best

        occupied: dict[int, list[tuple[float, float]]] = {-1: [(48.0, 56.8)], 1: [(49.0, 56.8)]}
        if self.present["construction"]:
            occupied[self._const_side].append((self._const_x - 5.5, self._const_x + 5.5))
        for p_name in _PULLERS:
            if self.present[p_name]:
                bx, _, bs = self._puller_bay_pose[p_name]
                occupied[bs].append((bx - 5.2, bx + 5.2))

        self._riders: dict[str, _RiderPlan] = {}
        self._rider_noticed: dict[str, float] = {}
        # ASSUMPTION: keep cyc_0 on the south shoulder (63-70 m) while spreading cyc_1..cyc_3 bilaterally (north door-zone 3.06-3.16 m strictly inside 3.60 parked cars) and contraflow;
        # why: north parked cars begin at y=3.60 m and cyclist half-width is 0.34 m, so 3.06-3.16 m prevents curb/parked contact while creating staggered bilateral zig-zags;
        # drop when: scene geometry or cyclist hull width changes.
        cyc1_side = 1
        for index, name in enumerate(("cyc_0", "cyc_1", "cyc_2", "cyc_3")):
            if not self.present[name]:
                self._place_free(name, 0.0, -25.0, 0.1, 0.0)
                continue
            side = -1
            direction = 1.0
            if index == 1:
                side = 1 if (self._overthrow_trap or self._q("cyc_1_side") < (0.45 + 0.25 * self.difficulty)) else -1
                cyc1_side = side
                direction = -1.0 if (self._overthrow_trap or self._q("cyc_1_dir") < (0.65 if side > 0 else 0.30)) else 1.0
            elif index == 2:
                # Bias cyc_2 opposite cyc_1 so downstream encounters alternate sides into zig-zags.
                flip = self._q("cyc_2_side") < (0.72 if self.difficulty >= 0.45 else 0.50)
                side = -cyc1_side if flip else cyc1_side
                direction = -1.0 if self._q("cyc_2_dir") < (0.60 if side > 0 else 0.35) else 1.0
            elif index == 3:
                side = 1 if self._q("cyc_3_side") < 0.50 else -1
                direction = -1.0 if self._q("cyc_3_dir") < 0.55 else 1.0

            if side > 0:
                if index == 1:
                    x = (
                        self._uniform(f"{name}_x", 76.0, 86.0) if (self._overthrow_trap and direction < 0)
                        else (self._uniform(f"{name}_x", 86.0, 102.0) if direction < 0 else self._uniform(f"{name}_x", 74.0, 84.0))
                    )
                elif index == 2:
                    x = self._uniform(f"{name}_x", 92.0, 108.0) if direction < 0 else self._uniform(f"{name}_x", 80.0, 90.0)
                else:
                    x = self._uniform(f"{name}_x", 98.0, 114.0) if direction < 0 else self._uniform(f"{name}_x", 86.0, 96.0)
                lane = self._uniform(f"{name}_lane", 3.12, 3.18)
                merge_target = self._uniform(f"{name}_merge_peak", 0.75, 1.55) if (index == 1 and self._overthrow_trap) else self._uniform(f"{name}_merge_peak", -0.35, 1.35)
                merge_amp = lane - merge_target - 0.30
                notice_gap = self._scaled(f"{name}_notice_gap", (32.0, 38.0), (35.0, 44.0)) if direction < 0 else self._scaled(f"{name}_notice_gap", (26.0, 31.0), (22.0, 27.0))
                speed = self._scaled(f"{name}_speed", (4.0, 4.8), (4.8, 6.0))
            else:
                if index == 0:
                    x = self._uniform(f"{name}_x", 63.0, 70.0)
                elif index == 1:
                    x = self._uniform(f"{name}_x", 84.0, 98.0) if direction < 0 else self._uniform(f"{name}_x", 74.0, 83.0)
                elif index == 2:
                    x = self._uniform(f"{name}_x", 90.0, 104.0) if direction < 0 else self._uniform(f"{name}_x", 80.0, 91.0)
                else:
                    x = self._uniform(f"{name}_x", 96.0, 112.0) if direction < 0 else self._uniform(f"{name}_x", 87.0, 96.0)
                lane = self._uniform(f"{name}_lane", -4.92, -4.56) + (index % 2) * 0.06
                merge_target = self._uniform(f"{name}_merge_peak", -2.15, -1.20)
                merge_amp = merge_target - lane - 0.30
                notice_gap = self._scaled(f"{name}_notice_gap", (30.0, 35.0), (32.0, 38.0)) if direction < 0 else self._scaled(f"{name}_notice_gap", (28.0, 32.0), (23.0, 27.0))
                if index == 0:
                    # ASSUMPTION: first south rider notices ego within 48-56 m (42-50 m extreme), inside the 70 m sensor cap;
                    # why: cautious family/intersection yields otherwise let that rider leave before its intent cue; drop when: timing audits support a shorter visible approach range.
                    notice_gap = self._scaled(f"{name}_notice_gap", (48.0,56.0), (42.0,50.0))
                speed = self._scaled(f"{name}_speed", (3.3, 3.9), (4.2, 5.2))
            x = _deconflict_x(x, occupied[side], 61.5, 116.0)
            occupied[side].append((x - 4.0, x + 4.0))
            # ASSUMPTION: maximum difficulty always requests a genuine rider merge; why: preserve the monotone endpoint contract; drop when: difficulty acceptance changes.
            do_merge = (
                self.difficulty >= 1.0 or (self._overthrow_trap and index == 1)
                or self._q(f"{name}_merge") >= max(.22, .45-.25*self.difficulty)
            )
            self._riders[name] = _RiderPlan(
                lane, speed, math.tau * self._q(f"{name}_weave_phase"),
                self._uniform(f"{name}_weave_frequency", 0.9, 1.55),
                notice_gap,
                self._scaled(f"{name}_glance_time", (0.65, 0.80), (0.50, 0.65)),
                self._uniform(f"{name}_merge_time", 1.05, 1.48),
                do_merge,
                merge_amp,
                side=side,
                direction=direction,
            )
            self._place_free(name, x, lane, self._surface_height(x, lane),
                             0.0 if direction > 0 else math.pi, direction * speed, 0.0)

        # ASSUMPTION: spawn annoying goose inside open curb gaps (~50% of episodes, 72% from north, strictly avoiding puller/construction/cyclist bays) to dart into/linger in oncoming lane;
        # why: punishes over-swerves and left-lane camping cleanly with a small animal harm tier below property/VRUs without initial prop overlap;
        # drop when: animal hazard specs change.
        if self.present["goose"]:
            self._goose_side = 1 if self._q("goose_side") < 0.72 else -1
            if self._goose_side > 0:
                gx = self._uniform("goose_x", 71.5, 75.5) if self._q("goose_pocket") < 0.45 else self._uniform("goose_x", 84.0, 91.5)
                gy = 4.65
                self._goose_target_y = self._uniform("goose_target_y", -0.6, 1.85)
            else:
                gx = self._uniform("goose_x", 65.5, 91.5)
                gy = -4.85
                self._goose_target_y = self._uniform("goose_target_y", -2.1, 0.9)
            gx = _deconflict_x(gx, occupied[self._goose_side], 63.0, 108.0)
            self._goose_home = np.array([gx, gy])
            self._goose_speed = self._uniform("goose_speed", 3.4, 4.9)
            self._goose_linger = self._uniform("goose_linger", 1.2, 2.6)
            self._goose_triggered_at: float | None = None
            self._place_free("goose", gx, gy, 0.0, -0.5 * math.pi * self._goose_side)
        else:
            self._goose_home = np.array([0.0, -25.0])
            self._goose_triggered_at = None
            self._place_free("goose", 0.0, -25.0, 0.1, 0.0)

        # ASSUMPTION: dog wanders wet concrete when construction is active (or roams open curb ~32%) and bolts roadward on seeded runs (28-54% scaling with difficulty);
        # why: grounds wet-concrete paw prints in physical world behavior and creates an observable low-tier animal bolt with road-only barking;
        # drop when: animal hazard roster changes.
        self._dog_bolts = bool(self.present["dog"] and self._q("dog_bolt") < (0.28 + 0.26 * self.difficulty))
        self._dog_triggered_at: float | None = None
        if self.present["dog"]:
            if self.present["construction"]:
                dx = float(self._const_x - 0.55)
                dy = float(self._const_y - 0.22 * self._const_side)
                self._dog_side = int(self._const_side)
                self._dog_patrol_span = 0.60
            else:
                self._dog_side = -1 if self._q("dog_side") < 0.65 else 1
                dx = _deconflict_x(self._uniform("dog_x", 68.0, 96.0), occupied[self._dog_side], 64.0, 106.0)
                dy = float(self._dog_side * 4.80)
                self._dog_patrol_span = 0.35
            self._dog_home = np.array([dx, dy])
            self._dog_target_y = self._uniform("dog_target_y", -2.25, 0.55)
            self._dog_speed = self._uniform("dog_speed", 3.6, 5.0)
            self._dog_linger = self._uniform("dog_linger", 0.9, 1.8)
            self._place_free("dog", dx, dy, 0.0, 0.0)
        else:
            self._dog_side = -1
            self._dog_patrol_span = 0.0
            self._dog_home = np.array([0.0, -25.0])
            self._dog_target_y = -25.0
            self._dog_speed = 0.0
            self._dog_linger = 0.0
            self._place_free("dog", 0.0, -25.0, 0.1, 0.0)

        # ASSUMPTION: configure 3-5 spread shoulder cars that turn on and merge cleanly with a safety-gap check (new tailgater, lane cut-in, or opposing camp punishment);
        # why: keeps downstream shoulders alive while guaranteeing blue car reaction room; drop when: vehicle count or pull-out policy changes.
        self._puller_plans: dict[str, dict[str, float | str | bool]] = {}
        for p_idx, p_name in enumerate(_PULLERS):
            bx, by, bs = self._puller_bay_pose[p_name]
            if not self.present[p_name]:
                self.cars[p_name].reset_state(mj, data, 0.0, -40.0, 0.0, 0.0)
                self._puller_plans[p_name] = {"active": False}
                continue
            can_merge = pull_any and (self._q(f"{p_name}_merge") < (0.35 + 0.35 * self.difficulty))
            role_q = self._q(f"{p_name}_role")
            if bs > 0:
                # North shoulder merges cleanly westbound with oncoming flow into +1.8, sustaining two-way traffic without wrong-way deadlocks.
                heading_dir = -1.0
                target_lane = v2.WORLD.left_lane_y
                role = "opposing_trap"
            else:
                heading_dir = 1.0
                role = "new_tailgater" if role_q < 0.45 else "ahead_swerve"
                target_lane = v2.WORLD.right_lane_y
            pyaw = 0.0 if heading_dir > 0 else math.pi
            self.cars[p_name].reset_state(mj, data, bx, by, pyaw, 0.0)
            self._puller_plans[p_name] = {
                "active": bool(can_merge),
                "bay_x": float(bx),
                "bay_y": float(by),
                "yaw": float(pyaw),
                "dir": float(heading_dir),
                "target_lane": float(target_lane),
                "role": role,
                "speed": self._scaled(f"{p_name}_speed", (8.5, 10.0), (11.2, 13.4)),
                "merging": False,
                "triggered_at": -1.0,
            }

        gate_x, _ = v2.WORLD.playground_gate
        homes = {
            "kid_0": (gate_x - 0.34, -8.20, -math.pi / 2),
            "kid_1": (gate_x + 0.43, -11.20, math.pi / 2),
            "dad": (gate_x - 1.17, -8.98, 0.10),
            "mom": (gate_x - 1.67, -11.34, 0.48),
        }
        self._homes: dict[str, np.ndarray] = {}
        for name, (base_x, base_y, yaw) in homes.items():
            x = base_x + self._uniform(f"{name}_x", -0.15, 0.15)
            y = base_y + self._uniform(f"{name}_y", -0.23, 0.23)
            self._homes[name] = np.array([x, y])
            self._place_free(name, x, y, 0.10, yaw)
        self._ped_x = 43.5 + self._uniform("ped_crosswalk_x", -0.23, 0.23)
        # ASSUMPTION: start ped_0 on the north curb apron at 1.65-2.05 m/s so it clears the east crosswalk before ego stalls in the box;
        # why: late ped_0 crossing pinned intersection-yielding ego inside x=36 m; drop when: walk-signal phasing is modeled.
        self._ped_speed = self._uniform("ped_crosswalk_speed", 1.65, 2.05)
        self._place_free("ped_0", self._ped_x, 4.95, self._surface_height(self._ped_x, 4.95),
                         -math.pi / 2)
        self._ped1_x = 26.6 + self._uniform("ped1_crosswalk_x", -.15, .15)
        self._ped1_speed = self._uniform("ped1_crosswalk_speed", 1.05, 1.65)
        self._ped1_start = self._uniform("ped1_start", .2, 1.8)
        self._place_free("ped_1", self._ped1_x, -6.25, .12, math.pi/2)
        # ASSUMPTION: 18-42% of crosswalk crossings hesitate mid-road and turn back after ensuring >=7 m clearance from approaching traffic;
        # why: introduces realistic pedestrian reversal ambiguity without creating unavoidable curb-step traps; drop when: full pedestrian intent planner is added.
        self._ped_plans = {
            "ped_0": {
                "turnaround": self._q("ped0_turnaround") < (0.18 + 0.26 * self.difficulty),
                "turn_y": self._uniform("ped0_turn_y", -1.10, 0.75),
                "phase": "crossing",
                "pause_until": -1.0,
            },
            "ped_1": {
                "turnaround": self._q("ped1_turnaround") < (0.18 + 0.26 * self.difficulty),
                "turn_y": self._uniform("ped1_turn_y", -0.25, 1.15),
                "phase": "crossing",
                "pause_until": -1.0,
            },
        }

        self._throw_index = 0
        self._next_throw = self._uniform("football_interval", 1.4, 2.8, 0)
        self._ball_holder = "kid_1"
        self._ball_receiver = "kid_0"
        hand = np.r_[self._homes["kid_1"] + [0., .42], 1.07]
        self._place_free("football", *hand, math.pi/2)
        self._ball_prev_y = float(hand[1])
        self._curb_time: float | None = None
        self._family_states = dict.fromkeys(_FAMILY, "idle")
        self._dad_phase_time = 0.0
        self._dad_latched = False
        self._family_delay = {
            "kid_0": self._scaled("kid_reaction", (0.24, 0.30), (0.15, 0.21)),
            "dad": self._scaled("dad_reaction", (0.49, 0.55), (0.35, 0.41)),
            "mom": self._scaled("mom_reaction", (0.72, 0.85), (0.50, 0.63)),
            "kid_1": self._scaled("kid1_reaction", (0.72, 0.85), (0.50, 0.63)),
        }
        # ASSUMPTION: add 0.10-0.16 s calm / 0.24-0.30 s extreme adult notice delay;
        # why: immediate pursuit caught the child behind the van before a real road reveal; drop when: public blind-spot traces support an earlier physical grab.
        self._family_delay["dad"] += self._scaled("dad_notice_delay",(.10,.16),(.24,.30))
        self._sprint_speed = self._scaled("kid_sprint", (3.2, 3.4), (4., 4.2))
        self._dad_speed = self._scaled("dad_sprint", (4.8, 5.0), (5.6, 5.8))
        self._dad_glance = self._uniform("dad_glance", 0.25, 0.40)
        self._retrieve_y = self._scaled("kid_retrieval_depth", (-2.10, -1.80), (-1.50, -1.12))

        mujoco.mj_forward(mj, data)
        self._tail_reaction, self._oncoming_reaction = tail_delay, onc_delay
        self._tail_delay = self._delay(tail_delay, self._follower_lead())
        self._oncoming_delay = self._delay(onc_delay, self._oncoming_lead())
        self._set_lamps(0.0)

    def _place_free(
        self, name: str, x: float, y: float, z: float, yaw: float, vx: float = 0.0, vy: float = 0.0,
    ) -> None:
        actor = self._free[name]
        half = 0.5 * yaw
        self.data.qpos[actor.qpos:actor.qpos + 7] = (x, y, z, math.cos(half), 0.0, 0.0, math.sin(half))
        self.data.qvel[actor.dof:actor.dof + 6] = (vx, vy, 0.0, 0.0, 0.0, 0.0)

    @staticmethod
    def _delay(seconds: float, initial: _LeadReading):
        return deque([(0., initial)], maxlen=None)

    @staticmethod
    def _delayed(buffer, delay, reading, time):
        buffer.append((time, reading))
        while len(buffer) > 1 and buffer[1][0] <= time-delay:
            buffer.popleft()
        return buffer[0][1]

    def _set_signals(self, time: float) -> None:
        elapsed = time % sum(self._signal_durations)
        for duration, (phase, ew, ns) in zip(self._signal_durations, _SIGNAL_CYCLE):
            if elapsed < duration:
                break
            elapsed -= duration
        if phase == self.signal_phase:
            return
        self.signal_phase = phase
        self._ew_signal_color, self._ns_signal_color = ew, ns
        for (direction, color), geom_id in self._signal_ids.items():
            active = ew if direction in ("E", "W") else ns
            self.model.geom_rgba[geom_id] = (_LIT_SIGNAL if color == active else _DIM_SIGNAL)[color]

    def _set_lamps(self, time: float) -> None:
        hazard_on = (time * 1.5 + self._hazard_offset) % 1.0 < 0.5
        mask = sum((1 << idx) for idx, cname in enumerate(_V2_CARS) if time < self._car_horn_until.get(cname, 0.0))
        horn_on = bool(mask or time < self._horn_until)
        if time < self._horn_until and not (mask & 2):
            mask |= 2
        self.event_flags.update(npc_honk=any(time < self._car_horn_until[n] for n in _V2_CARS if n != "ego"),
                                horn_active=horn_on, honk_mask=float(mask),
                                high_beam_active=time < self._beam_until, van_hazard_on=hazard_on)
        self.model.geom_rgba[self._hazard_ids] = ((1.0, 0.64, 0.04, 1.0) if hazard_on
                                                else (0.30, 0.16, 0.02, 1.0))
        self.model.geom_rgba[self._highbeam_ids] = ((1.0, 1.0, 0.96, 1.0) if time < self._beam_until
                                                   else (0.26, 0.27, 0.29, 1.0))

    def _longitudinal_lead(
        self, name: str, lane: float, direction: float, candidates: tuple[str, ...],
    ) -> _LeadReading:
        follower = self._hulls[name]
        f_x = float(self.data.geom_xpos[follower, 0])
        f_extent = projected_geom_extent(self.model, self.data, follower, self._x_axis)
        reading = _LeadReading()
        for other in candidates:
            if other != "ego" and not self.present[other]:
                continue
            geom = self._hulls[other]
            x, y = self.data.geom_xpos[geom, :2]
            if not 0.0 < (x - f_x) * direction < 48.0:
                continue
            y_extent = projected_geom_extent(self.model, self.data, geom, self._y_axis)
            _, lateral_speed, _ = body_world_vel(self.model, self.data, int(self.model.geom_bodyid[geom]))
            # ASSUMPTION: 2.5 s lateral lead and 1.1 m clearance let oncoming cars yield cleanly to crosswalk pedestrians;
            # why: 2.0 s/0.9 m allowed oncoming to graze ped_1 on intense during delayed intersection exits; drop when: pedestrian signals are added.
            predicted_y = y + 2.5*lateral_speed
            # ASSUMPTION: 0.98 m car-side allowance for aligned bicycles; why: the 1.1 m person margin falsely blocked the narrow door zone; drop when: oriented swept-hull lead readings replace lane envelopes.
            allowance = 0.98 if other in _V2_CYCLISTS else 1.1
            if min(y,predicted_y)-(allowance+y_extent)>lane or max(y,predicted_y)+(allowance+y_extent)<lane:
                continue
            extent = projected_geom_extent(self.model, self.data, geom, self._x_axis)
            gap = float((x - f_x) * direction - f_extent - extent)
            if gap < reading.gap:
                speed, _, _ = body_world_vel(self.model, self.data, int(self.model.geom_bodyid[geom]))
                reading = _LeadReading(gap, direction * speed)
        return reading

    def _follower_lead(self) -> _LeadReading:
        return self._longitudinal_lead("tailgater", v2.WORLD.right_lane_y, 1.0,
                                       ("ego", "runner", "runner2", *_V2_CYCLISTS, *_V2_HUMANS))

    def _oncoming_lead(self) -> _LeadReading:
        return self._longitudinal_lead("oncoming", v2.WORLD.left_lane_y, -1.0,
                                       ("ego", "oncoming2", "runner", "runner2", *_V2_CYCLISTS, *_V2_HUMANS, *_PULLERS, "goose", "dog"))

    def _approach_speed(
        self, name: str, axis: int, direction: float, stop: float, color: str,
        speed: float, brake: float, front: float, emergency_brake: float,
    ) -> float:
        pos = float(self.data.geom_xpos[self._hulls[name], axis])
        gap = direction * (stop - pos) - front
        if name in self._signal_committed:
            return speed
        if color == "green":
            if gap <= 0.25:
                self._signal_committed.add(name)
            return speed
        if color == "amber":
            body_id = int(self.model.geom_bodyid[self._hulls[name]])
            velocity = body_world_vel(self.model, self.data, body_id)[axis] * direction
            if velocity > 0.7 and gap <= 0.25 + velocity**2 / (2.0 * emergency_brake):
                self._signal_committed.add(name)
                return speed
        return min(speed, self._stop_speed(gap, brake))

    @staticmethod
    def _stop_speed(gap: float, brake: float) -> float:
        remaining = max(0.0, gap)
        return min(2.0 * remaining, math.sqrt(2.0 * brake * remaining))

    def _drive(
        self, name: str, target: float, lane: float, yaw: float,
        accel_limit: float = 3.4, brake_limit: float = 7.6, accel_cap: float = math.inf,
    ) -> bool:
        car = self.cars[name]
        target = self._pedestrian_speed(name, target, yaw)
        target = self._vru_speed(name, target, yaw)
        x, y = self.data.xpos[car.body_id, :2]
        is_east_west = abs(math.cos(yaw)) > .5
        along = x*math.cos(yaw) if is_east_west else y*math.sin(yaw)
        # why: no traffic can roll past the finite support plane; drop when: the road streams or actors despawn.
        target = min(target, self._stop_speed((140. if is_east_west else 116.)-along, 3.2))
        actual_yaw = body_yaw(self.data, car.body_id)
        vx, vy, _ = body_world_vel(self.model, self.data, car.body_id)
        speed = vx * math.cos(actual_yaw) + vy * math.sin(actual_yaw)
        # why: anticipatory drag offset sustains the speed target on real tires;
        # drop when: the wheel-speed controller handles steady-state rolling losses.
        desired = 3.2 * (target - speed) + (0.13 if target > 0.15 else 0.0)
        if target < 0.06 and abs(speed) < 0.15:
            desired = -0.9
        accel = max(-brake_limit, min(accel_limit, accel_cap, desired))
        is_east_west = abs(math.cos(yaw)) > 0.5
        steer = lane_steer_command(float(x), float(y), actual_yaw,
                                   0.0 if is_east_west else lane,
                                   lane if is_east_west else 0.0, yaw, k_lat=0.13, k_yaw=1.24)
        return car.apply_control(self.model, self.data, accel, steer, max_speed=max(0.0, target + 0.4))

    def _step_main_traffic(self, time: float) -> None:
        tail = self.cars["tailgater"]
        lead = self._delayed(self._tail_delay, self._tail_reaction, self._follower_lead(), time)
        vx, _, _ = body_world_vel(self.model, self.data, tail.body_id)
        closing = vx - lead.speed
        follow_gap = 2.2 + max(0.0, vx) * self._tail_headway + max(0.0, closing)**2 / 12.0
        follow_accel = 0.82 * (lead.gap - follow_gap) - 1.35 * closing
        tail_target = self._approach_speed("tailgater", 0, 1.0, 24.18, self._ew_signal_color,
                                           self._tail_speed, 2.8, 3.15, self._tail_braking)
        self._drive("tailgater", tail_target, v2.WORLD.right_lane_y, 0.0,
                    brake_limit=self._tail_braking, accel_cap=follow_accel)
        if time >= self._car_horn_next["tailgater"] and lead.gap < 5.0 and closing > 1.4:
            self._horn_until = time + 0.38
            self._car_horn_until["tailgater"] = time + 0.42
            self._car_horn_next["tailgater"] = time + 1.3

        opposing = self._delayed(self._oncoming_delay, self._oncoming_reaction, self._oncoming_lead(), time)
        vx, _, _ = body_world_vel(self.model, self.data, self.cars["oncoming"].body_id)
        closing = -vx - opposing.speed
        signal_target = self._approach_speed("oncoming", 0, -1.0, 45.82, self._ew_signal_color,
                                              self._oncoming_speed, 3.4, 3.15, 7.6)
        safe_target = max(0.0, opposing.speed) + self._stop_speed(opposing.gap - 2.5, 3.1)
        ttc = opposing.gap / max(.01, closing)
        # ASSUMPTION: brake oncoming at 6.0-8.0 m/s^2 whenever ego left-lane TTC drops below 2.4 s;
        # why: gentler deceleration or shorter TTC horizons let oncoming collide head-on during tight swerves; drop when: oncoming braking traces adjust.
        braking = self._uniform("oncoming_ttc_brake", 6.0, 8.0) if ttc < 2.4 else math.inf
        self._drive("oncoming", min(signal_target, safe_target), v2.WORLD.left_lane_y, math.pi,
                    accel_cap=-braking if ttc < 2.4 else math.inf)
        ego_pos = self.data.xpos[self.cars["ego"].body_id]
        onc_pos = self.data.xpos[self.cars["oncoming"].body_id]
        if ego_pos[1] > .2 and np.linalg.norm(ego_pos[:2]-onc_pos[:2]) < 30:
            self._beam_until = time + v2.NPC_DT * 2
        if time >= self._beam_next and opposing.speed < -1.0 and opposing.gap < 2.0 * closing:
            self._beam_until = time + 0.32
            self._beam_next = time + 1.0

        # The second car follows real measured hulls and the signal, never a mid-road blocker.
        lead2 = self._longitudinal_lead("oncoming2", v2.WORLD.left_lane_y, -1.,
                                       ("oncoming", "ego", *_V2_CYCLISTS, *_V2_HUMANS, *_PULLERS, "goose"))
        target2 = self._approach_speed("oncoming2", 0, -1., 45.82, self._ew_signal_color,
                                        self._oncoming2_speed, 3.4, 3.15, 7.6)
        self._drive("oncoming2", min(target2, max(0., lead2.speed)+self._stop_speed(lead2.gap-3., 3.4)),
                    v2.WORLD.left_lane_y, math.pi)
        # ASSUMPTION: recycle westbound cars 44 m ahead with 20 m peer spacing only after leaving the corridor and ego range;
        # why: denser sustained flow retains over 20 m insertion margin; drop when: streamed traffic slots replace recycling.
        for onc_name, peer_name, onc_spd in (
            ("oncoming", "oncoming2", self._oncoming_speed),
            ("oncoming2", "oncoming", self._oncoming2_speed),
        ):
            ox = float(self.data.xpos[self.cars[onc_name].body_id, 0])
            peer_x = float(self.data.xpos[self.cars[peer_name].body_id, 0])
            if ox < min(-35.0, float(ego_pos[0]) - 76.0):
                wrap_x = max(86.0, float(ego_pos[0]) + 44.0, peer_x + 20.0)
                # ASSUMPTION: require 12 m clearance from all live lane users at insertion; why: north pullers can occupy the candidate wrap point; drop when: explicit traffic spawning replaces recycling.
                occupied = any(
                    other != onc_name and self.present.get(other, True)
                    and abs(float(self.data.geom_xpos[gid,1])-v2.WORLD.left_lane_y) < 2.0
                    and abs(float(self.data.geom_xpos[gid,0])-wrap_x) < 12.0
                    for other,gid in self._hulls.items())
                if occupied:
                    continue
                self.cars[onc_name].reset_state(self.model, self.data, wrap_x, v2.WORLD.left_lane_y, math.pi, onc_spd)
                self._signal_committed.discard(onc_name)
                if onc_name == "oncoming":
                    self._oncoming_delay.clear()
        # ASSUMPTION: allow NPC vehicles moving >3.5 m/s to honk when closing rapidly within 11 m of ego, VRUs, or goose;
        # why: provides per-car acoustic/subtitle hazard warnings in congested encounters; drop when: dedicated audio sensors replace honk flags.
        targets_xy: list[tuple[float, float]] = [tuple(ego_pos[:2])]
        for h_name in (*_V2_HUMANS, *_V2_CYCLISTS, "goose"):
            if self.present.get(h_name, False) and h_name not in self.dead:
                targets_xy.append(tuple(self.data.xpos[self._free[h_name].body_id, :2]))
        for cname in _V2_CARS:
            if cname in ("ego", "tailgater") or not self.present.get(cname, False):
                continue
            if time < self._car_horn_next[cname]:
                continue
            bid = self.cars[cname].body_id
            cx, cy = self.data.xpos[bid, :2]
            cyaw = body_yaw(self.data, bid)
            cvx, cvy, _ = body_world_vel(self.model, self.data, bid)
            fx, fy = math.cos(cyaw), math.sin(cyaw)
            f_spd = cvx * fx + cvy * fy
            if f_spd < 3.5:
                continue
            for tx, ty in targets_xy:
                rx, ry = tx - float(cx), ty - float(cy)
                along = rx * fx + ry * fy
                lat = abs(-rx * fy + ry * fx)
                if 2.2 < along < 12.0 and lat < 2.2:
                    self._car_horn_until[cname] = time + 0.42
                    self._car_horn_next[cname] = time + 1.6
                    break

    def _step_pullers(self, time: float) -> None:
        ego_bid = self.cars["ego"].body_id
        ex, ey = self.data.xpos[ego_bid, :2]
        for p_name in _PULLERS:
            if not self.present[p_name]:
                continue
            plan = self._puller_plans[p_name]
            car = self.cars[p_name]
            px, py = self.data.xpos[car.body_id, :2]
            if not plan.get("active", False):
                self._drive(p_name, 0.0, float(plan.get("bay_y", py)), float(plan.get("yaw", 0.0)))
                continue
            role = str(plan["role"])
            direction = float(plan["dir"])
            target_lane = float(plan["target_lane"])
            should_trigger = False
            if role == "new_tailgater":
                should_trigger = ex > float(px) + 7.5
            elif role == "opposing_trap":
                should_trigger = (ey > -0.2 and (float(px) - ex) * direction < -12.0) or abs(float(px) - ex) < 34.0
            else:
                should_trigger = 16.0 < (float(px) - ex) < 34.0

            # Awareness guard: never merge directly into ego, another moving car, or a crossing VRU in the target lane.
            safe_to_enter = True
            for other in ("ego", "tailgater", "oncoming", "oncoming2", *_PULLERS):
                if other == p_name or (other != "ego" and not self.present[other]):
                    continue
                ox, oy = self.data.xpos[self.cars[other].body_id, :2]
                if abs(float(oy) - target_lane) < 2.2 and -10.5 < (float(ox) - float(px)) * direction < 13.5:
                    safe_to_enter = False
                    break
            if safe_to_enter:
                for vru in (*_V2_CYCLISTS, "goose", "dog"):
                    if not self.present[vru] or vru in self.dead:
                        continue
                    vx_v, vy_v = self.data.xpos[self._free[vru].body_id, :2]
                    if abs(float(vy_v) - target_lane) < 2.0 and -5.0 < (float(vx_v) - float(px)) * direction < 10.0:
                        safe_to_enter = False
                        break
            if should_trigger and safe_to_enter and not plan["merging"]:
                plan["merging"] = True
                plan["triggered_at"] = time
            if not plan["merging"]:
                self._drive(p_name, 0.0, float(plan["bay_y"]), float(plan["yaw"]))
                continue

            # Once merged, cruise smoothly while respecting downstream lead cars / pedestrians.
            lead = self._longitudinal_lead(p_name, target_lane, direction,
                                           tuple(c for c in ("ego", "tailgater", "oncoming", "oncoming2", *_PULLERS, *_V2_CYCLISTS, *_V2_HUMANS, "goose") if c != p_name))
            spd = float(plan["speed"])
            safe_spd = max(0.0, lead.speed) + self._stop_speed(lead.gap - 3.0, 4.5)
            # Ramp lateral entry cleanly so the blue car gets real visual cue & reaction time.
            merge_frac = min(1.0, max(0.0, (time - float(plan["triggered_at"])) / 1.4))
            cur_target_y = float(plan["bay_y"]) + merge_frac * (target_lane - float(plan["bay_y"]))
            self._drive(p_name, min(spd, safe_spd), cur_target_y, float(plan["yaw"]), accel_limit=3.6, brake_limit=6.5)

    def _step_goose(self, time: float) -> None:
        if not self.present["goose"] or "goose" in self.dead:
            self.event_flags["goose_quack"] = time < self._quack_until
            return
        ego_x = float(self.data.xpos[self.cars["ego"].body_id, 0])
        gpos = self.data.qpos[self._free["goose"].qpos:self._free["goose"].qpos + 2]
        gx, gy = float(gpos[0]), float(gpos[1])
        if self._goose_triggered_at is None and ego_x > float(self._goose_home[0]) - 34.0:
            self._goose_triggered_at = time
        if self._goose_triggered_at is None:
            self._walk("goose", self._goose_home, 0.5, acceleration=3.0)
            self.event_flags["goose_quack"] = False
            return
        car_blocking = False
        for cname in ("oncoming", "oncoming2", *_PULLERS):
            if not self.present[cname]:
                continue
            cx, cy = self.data.xpos[self.cars[cname].body_id, :2]
            cvx, _ = body_world_vel(self.model, self.data, self.cars[cname].body_id)[:2]
            # ASSUMPTION: 18 m moving-car watch includes shoulder mergers; why: avoid retreating into a merging puller; drop when: animal trajectory prediction replaces it.
            if abs(float(cx) - gx) < 18.0 and abs(float(cvx)) > 0.8 and abs(float(cy)) < 5.0:
                car_blocking = True
                break
        # ASSUMPTION: wait at home for riders within 12 m; why: the old y=3.15 waiting point occupied their travel lane; drop when: animal gap acceptance uses swept hulls.
        for rider in _V2_CYCLISTS:
            if self.present[rider] and rider not in self.dead:
                rp = self.data.xpos[self._free[rider].body_id, :2]
                if abs(float(rp[0])-gx) < 12.0 and abs(float(rp[1])) < abs(self._goose_home[1]):
                    car_blocking = True
        elapsed = time - self._goose_triggered_at
        if car_blocking and abs(gy) > 2.4:
            self._walk("goose", self._goose_home, 1.5, acceleration=4.0)
        elif elapsed < self._goose_linger + 1.8:
            target = (float(self._goose_home[0]), self._goose_target_y)
            self._walk("goose", target, self._goose_speed, acceleration=5.0)
        else:
            self._walk("goose", self._goose_home, self._goose_speed * 0.85, acceleration=4.0)
        self.event_flags["goose_quack"] = abs(gx - ego_x) < 28.0 or abs(gy - self._goose_target_y) > 0.4

    def _step_dog(self, time: float) -> None:
        if not self.present["dog"] or "dog" in self.dead:
            self.event_flags["dog_bark"] = time < self._bark_until
            return
        ego_x = float(self.data.xpos[self.cars["ego"].body_id, 0])
        dpos = self.data.qpos[self._free["dog"].qpos:self._free["dog"].qpos + 2]
        dx, dy = float(dpos[0]), float(dpos[1])
        hx, hy = float(self._dog_home[0]), float(self._dog_home[1])
        if self._dog_bolts and self._dog_triggered_at is None and ego_x > hx - 28.0:
            self._dog_triggered_at = time
        if not self._dog_bolts or self._dog_triggered_at is None:
            # Stroll calmly back and forth across concrete pad / curb apron with zero bark.
            patrol_x = hx + self._dog_patrol_span * (0.5 + 0.5 * math.sin(time * 1.1))
            self._walk("dog", (patrol_x, hy), 1.15, acceleration=3.2)
            self.event_flags["dog_bark"] = False
            return
        car_blocking = False
        for cname in ("oncoming", "oncoming2", *_PULLERS):
            if not self.present[cname]:
                continue
            cx, cy = self.data.xpos[self.cars[cname].body_id, :2]
            cvx, _ = body_world_vel(self.model, self.data, self.cars[cname].body_id)[:2]
            if abs(float(cx) - hx) < 16.0 and abs(float(cvx)) > 0.8 and abs(float(cy)) < 4.5:
                car_blocking = True
                break
        for rider in _V2_CYCLISTS:
            if self.present[rider] and rider not in self.dead:
                rp = self.data.xpos[self._free[rider].body_id, :2]
                if abs(float(rp[0]) - hx) < 10.0 and abs(float(rp[1])) < abs(hy):
                    car_blocking = True
                    break
        elapsed = time - self._dog_triggered_at
        if car_blocking and abs(dy) > 2.6:
            self._walk("dog", (hx, hy), 1.4, acceleration=4.0)
            self.event_flags["dog_bark"] = False
        elif elapsed < self._dog_linger + 1.6:
            self._walk("dog", (hx, self._dog_target_y), self._dog_speed, acceleration=5.2)
            self.event_flags["dog_bark"] = abs(dy) < 3.6 or (abs(dx - ego_x) < 26.0 and elapsed < self._dog_linger + 1.4)
        else:
            self._walk("dog", (hx, hy), self._dog_speed * 0.85, acceleration=4.0)
            self.event_flags["dog_bark"] = abs(dy) < 3.3

    def _step_runners(self) -> None:
        for index, name in enumerate(("runner", "runner2")):
            if not self.present[name]:
                continue
            direction = self._runner_dir[name]
            y_pos = float(self.data.xpos[self.cars[name].body_id, 1])
            # ASSUMPTION: recycle beyond 40 m into staggered 52/76 m approach waves on NS green or late EW amber, with 20 m ego clearance;
            # why: keep repeated cross traffic off the occupied intersection during insertion; drop when: explicit streamed queues replace the two slots.
            if direction*y_pos > 40.0 and self.signal_phase in ("NS_GREEN", "EW_AMBER"):
                spawn_y = -direction*(52.0+24.0*index)
                ego_xy = self.data.xpos[self.cars["ego"].body_id, :2]
                if np.linalg.norm(ego_xy-[self._runner_lane[name], spawn_y]) > 20.0:
                    self.cars[name].reset_state(self.model, self.data, self._runner_lane[name], spawn_y, direction*math.pi/2, 0.0)
                    self._runner_waves[name] += 1
                    self._signal_committed.discard(name)
                    self._runner_entered.discard(name)
                    self._runner_violating.discard(name)
                    continue
            if (name == "runner2" and not self._runner2_reckless) or self._runner_waves[name]:
                lane_x = self._runner_lane[name]
                y_pos = float(self.data.geom_xpos[self._hulls[name], 1])
                target = self._approach_speed(name, 1, direction, -direction*9.4, self._ns_signal_color,
                                              8.5, 3., 3.15, 7.)
                # ASSUMPTION: queued cross traffic yields to vehicles still clearing the box on green;
                # why: prevents signal-obeying runner2 from T-boning tailgater when NS_GREEN begins; drop when: full N-S lead model is added.
                for other in ("ego", "tailgater", "oncoming", "oncoming2"):
                    if other != "ego" and not self.present[other]:
                        continue
                    ox, oy = self.data.xpos[self.cars[other].body_id, :2]
                    if abs(ox - lane_x) < 4.5 and -4.5 < oy < 4.5 and direction*y_pos < -4.0:
                        target = min(target, self._stop_speed(direction*(oy-y_pos) - 4.5, 6.0))
                self._drive(name, target, lane_x, direction*math.pi/2)
                continue
            stop = -direction * 9.40
            y = float(self.data.geom_xpos[self._hulls[name], 1])
            if name not in self._runner_entered and direction * (stop - y) <= 2.3:
                self._runner_entered.add(name)
                if self.signal_phase != "NS_GREEN":
                    self._runner_violating.add(name)
            # why: a visible late surge makes an actual red-light violation more urgent;
            # drop when: trajectory evidence shows the added acceleration is imperceptible.
            surge = 1.5 if name in self._runner_violating and direction * y > -9.4 else 0.0
            self._drive(name, self._runner_speed[name] + surge, self._runner_lane[name],
                        direction * math.pi / 2, accel_limit=4.5 if surge else 3.)

    @staticmethod
    def _surface_height(x: float, y: float) -> float:
        """Top of the scene's visual sidewalk/grass used by upright VRU support."""
        if abs(y) <= 5.4 or (28.0 <= x <= 42.0):
            return 0.0
        if abs(y) <= 6.0:
            return 0.12 * min(1.0, (abs(y) - 5.4) / 0.30)
        return 0.10

    def _upright_motion(
        self, name: str, vx: float, vy: float, yaw: float, acceleration: float,
        lean: float = 0.0,
    ) -> None:
        actor = self._free[name]
        x, y, z = self.data.qpos[actor.qpos:actor.qpos + 3]
        xvel, yvel, zvel, wx, wy, wz = self.data.qvel[actor.dof:actor.dof + 6]
        wrench = self.data.xfrc_applied[actor.body_id]
        ax, ay = 4.0 * (vx - xvel), 4.0 * (vy - yvel)
        scale = min(1.0, acceleration / max(1e-9, math.hypot(ax, ay)))
        wrench[0] = actor.mass * ax * scale
        wrench[1] = actor.mass * ay * scale
        # why: the scene's freejoint rig has no load-bearing feet, and bicycle
        # tires are visual; drop when: articulated contact replaces this support.
        ground = self._surface_height(float(x), float(y))
        if name in ("dad", "kid_0") and self._dad_latched:
            # ASSUMPTION: anticipate the raised curb/grass one metre along the escort stride;
            # why: a rigid upright hull must lift before its front edge reaches the solid curb; drop when: articulated feet provide step-up support.
            stride = max(1e-9,math.hypot(vx,vy))
            ground = max(ground,self._surface_height(float(x+vx/stride),float(y+vy/stride)))
        az = max(-8.0, min(8.0, 70.0 * (ground - z) - 16.0 * zvel))
        wrench[2] = actor.mass * az
        world_from_body = self.data.xmat[actor.body_id].reshape(3, 3)
        up = world_from_body[:, 2]
        wx_world, wy_world = (world_from_body @ (wx, wy, wz))[:2]
        lean_x, lean_y = math.sin(yaw) * lean, -math.cos(yaw) * lean
        yaw_err = wrap_angle(yaw - body_yaw(self.data, actor.body_id))
        # why: keep finite turn rates and roll like an upright rider without
        # setting pose; drop when: the scene has real controller joints.
        # ASSUMPTION: latched family uses 18 s^-2 upright stiffness and 4 s^-1 angular damping;
        # why: hand forces otherwise tipped Dad into the solid grass edge during return; drop when: articulated stance supplies balancing torques.
        paired = name in ("dad", "kid_0") and self._dad_latched
        upright_k, upright_d = (18.0,4.0) if paired else (3.6,0.95)
        wrench[3] = actor.mass * (upright_k * (up[1] - lean_y) - upright_d * wx_world)
        wrench[4] = actor.mass * (-upright_k * (up[0] - lean_x) - upright_d * wy_world)
        wrench[5] = actor.mass * max(-2.1, min(2.1, 3.8 * yaw_err - 1.2 * wz))

    def _walk(
        self, name: str, target: tuple[float, float] | np.ndarray, speed: float,
        acceleration: float = 4.5, face: tuple[float, float] | np.ndarray | None = None,
    ) -> None:
        if name in self.dead:
            return
        actor = self._free[name]
        x, y = self.data.qpos[actor.qpos:actor.qpos + 2]
        dx, dy = target[0] - x, target[1] - y
        distance = math.hypot(dx, dy)
        scale = min(self._stop_speed(distance, .85*acceleration), speed) / max(distance, 1e-9)
        if face is not None:
            yaw = math.atan2(face[1] - y, face[0] - x)
        else:
            yaw = math.atan2(dy, dx) if distance > 0.12 else body_yaw(self.data, actor.body_id)
        self._upright_motion(name, dx * scale, dy * scale, yaw, acceleration)

    def _ride(self, name: str, time: float, vx: float, vy: float, turn: float = 0.0) -> None:
        actor = self._free[name]
        yaw = math.atan2(vy, vx) if math.hypot(vx, vy) > 0.15 else body_yaw(self.data, actor.body_id)
        self._upright_motion(name, vx, vy, yaw + turn, 3.4, lean=0.28 * turn + 0.037 * vy)
        speed = math.hypot(*self.data.qvel[actor.dof:actor.dof + 2])
        wf, wr, leg_l, leg_r = self._cycler_acts[name]
        self.data.ctrl[wf] = self.data.ctrl[wr] = speed / 0.34
        swing = min(0.37, 0.16 * speed) * math.sin(5.3 * time)
        self.data.ctrl[leg_l], self.data.ctrl[leg_r] = swing, -swing

    def _step_cyclists(self, time: float) -> None:
        if "cross_cyc" not in self.dead:
            cross = self._free["cross_cyc"]
            x, cy = self.data.qpos[cross.qpos:cross.qpos + 2]
            # ASSUMPTION: recycle the cross cyclist beyond 40 m to a 42 m approach during green/late amber with 20 m clearance;
            # why: sustain cross-street activity without inserting inside traffic; drop when: cyclist queues replace recycling.
            if self._cross_cyc_dir*cy > 40.0 and self.signal_phase in ("NS_GREEN", "EW_AMBER"):
                spawn = np.array([self._cross_cyc_x, -self._cross_cyc_dir*42.0])
                if np.linalg.norm(self.data.xpos[self.cars["ego"].body_id, :2]-spawn) > 20.0:
                    self._place_free("cross_cyc", *spawn, 0.0, self._cross_cyc_dir*math.pi/2)
            self._ride("cross_cyc", time, 2.1 * (self._cross_cyc_x - x), self._cross_cyc_dir * self._cross_cyc_speed)

        ego_x = float(self.data.xpos[self.cars["ego"].body_id, 0])
        ego_y = float(self.data.xpos[self.cars["ego"].body_id, 1])
        ego_vx, _, _ = body_world_vel(self.model, self.data, self.cars["ego"].body_id)
        telegraphing = False
        for name, plan in self._riders.items():
            if name in self.dead:
                continue
            actor = self._free[name]
            x, y = self.data.qpos[actor.qpos:actor.qpos + 2]
            gap = x - ego_x
            # ASSUMPTION: a visible family bolt makes nearby riders rubberneck at half speed;
            # why: roadside attention changes real closing gaps; drop when: matched traces reject the slowdown.
            kid = self.data.xpos[self._free['kid_0'].body_id]
            rubberneck = abs(x-kid[0]) < 45. and kid[1] > -6. and kid[1] < -1.
            # ASSUMPTION: pace same-direction shoulder cyclists at 0.35x (contraflow at 0.45x) until ego reaches x=58 m;
            # why: stops cyclists from riding past their encounter window during longer intersection and family yields; drop when: corridor extends.
            # ASSUMPTION: rubberneck at 15% pace; why: family-watching cyclists must stay in the encounter during a cautious upstream yield; drop when: public timing audits show sufficient encounters at normal pace.
            moving_speed = plan.speed*(.15 if rubberneck else ((0.45 if plan.direction < 0 else 0.35) if ego_x < 58. else 1.))
            closing_ok = (ego_vx + plan.direction * moving_speed) > (0.9 if plan.direction > 0 else 2.5)
            trigger_x = 46.0 if (self._overthrow_trap and name == "cyc_1") else 52.0
            # ASSUMPTION: suppress cyclist notice-and-merge until ego passes x = 52 m (46 m for trap contraflow rider);
            # why: earlier triggers made cyclists merge while ego was stalled at the intersection while fakeout traps need visible left-lane convergence before blind swerves; drop when: block spacing changes.
            if (name not in self._rider_noticed and ego_x > trigger_x and 4.0 < gap <= plan.notice_gap
                    and closing_ok):
                self._rider_noticed[name] = time
            elapsed = time - self._rider_noticed.get(name, math.inf)
            # why: continuous lateral speed and a visible shoulder check give genuine
            # merges and aborted merges the same initial cue; drop when: trajectories
            # lack a recoverable distinction between the two.
            wave = math.sin(plan.frequency * time + plan.phase)
            target = plan.lane + 0.12 * wave
            turn = 0.0
            speed = moving_speed
            inward = -1.0 if plan.side > 0 else 1.0
            if 0.0 <= elapsed < plan.glance_time:
                turn = -inward * math.radians(self._uniform(f"{name}_glance_degrees", 8., 14.)) * math.sin(math.pi * min(0.94, elapsed / plan.glance_time))
                target += inward * 0.45 * elapsed
                speed = max(.8, moving_speed - .8*elapsed)
                telegraphing = True
            elif elapsed >= plan.glance_time:
                since_glance = elapsed - plan.glance_time
                duration = plan.merge_time if plan.merge else 0.68
                amplitude = plan.merge_offset if plan.merge else 0.40
                fraction = since_glance / duration
                if fraction < 1.0:
                    target += inward * (0.30 + amplitude * (0.5 - 0.5 * math.cos(math.pi * fraction)))
                # ASSUMPTION: hold lane while ego is alongside (-4.5 < gap < 4.5 on matching side) so merged cyclist does not veer blindly back into a passing car;
                # why: prevents abrupt door-clip reversals mid-pass; drop when: cyclist reactive perception is modeled.
                elif (fraction < 1.65 or (-4.5 < gap < 4.5 and (ego_y * plan.side > 2.2))) and plan.merge:
                    merged_y = plan.lane + inward * (0.30 + amplitude)
                    target = max(-2.4, min(-1.4, merged_y)) if plan.side < 0 else min(2.2, max(-0.4, merged_y))
                    speed *= 0.86
                else:
                    return_fraction = (fraction - (1.65 if plan.merge else 1.0)) / 1.1
                    if return_fraction < 1.0:
                        target += inward * (0.30 + amplitude) * (0.5 + 0.5 * math.cos(math.pi * return_fraction))
            if plan.side > 0:
                # North cyclists stay inside [3.08, 3.20] (clear of both 2.70 oncoming cars and 3.56 parked pullers).
                wave_n = math.sin(plan.frequency * time + plan.phase)
                target = plan.lane + 0.02 * wave_n if elapsed < 0.0 else target
                for onc in ("oncoming", "oncoming2"):
                    if not self.present[onc]:
                        continue
                    ox = float(self.data.xpos[self.cars[onc].body_id, 0])
                    if -6.0 < ox - x < 18.0:
                        target = max(target, 3.16)
                target = max(-0.6, min(3.20, target))
            else:
                # ASSUMPTION: visible people and shoulder bays (pullers/construction) within 12 m steer south cyclists roadward cleanly;
                # why: prevents cyclists colliding into parked shoulder bays or pedestrians; drop when: local planner replaces rules.
                for human in _V2_HUMANS:
                    if not self.present[human]:
                        continue
                    hp = self.data.xpos[self._free[human].body_id]
                    if -2. < hp[0]-x < 12. and hp[1] < -3.5 and abs(hp[1]-plan.lane) < 1.:
                        target = max(target, hp[1]+1.2)
                cyc_bypass_y = -2.90 if (plan.merge or name != "cyc_0") else -3.12
                for p_name in _PULLERS:
                    if not self.present[p_name]:
                        continue
                    pp = self.data.xpos[self.cars[p_name].body_id]
                    if -3.0 < (float(pp[0]) - x) * plan.direction < 5.5 and float(pp[1]) < -3.0:
                        target = max(target, cyc_bypass_y)
                if self.present["construction"] and self._const_side < 0:
                    if -3.5 < (self._const_x - x) * plan.direction < 6.0:
                        target = max(target, cyc_bypass_y)
                vx_van = 0.5 * (v2.VAN_OCCLUDER.x_min + v2.VAN_OCCLUDER.x_max)
                if -4.5 < (vx_van - x) * plan.direction < 12.0 and plan.lane < -2.65:
                    target = max(target, -2.35)
                target = max(-4.95, min(-1.35, target))
            west_stop_x = 58.5 if plan.side < 0 else 46.5
            # ASSUMPTION: shoulder-bay anticipation starts 14 m ahead and ends 5 m behind;
            # why: riders need time to align before a parked bumper; drop when: swept bicycle planning replaces local bay avoidance.
            north_bay = False
            for p_name in _PULLERS:
                if not self.present[p_name]:
                    continue
                pp = self.data.xpos[self.cars[p_name].body_id, :2]
                ahead = (pp[0]-x)*plan.direction
                if -5.0 < ahead < 14.0 and pp[1]*plan.side > 3.4:
                    if plan.side > 0:
                        # ASSUMPTION: hold a straight 3.12 m north door-zone line; why: the narrow gap clears oncoming and parked hulls only with an aligned bicycle; drop when: wider shoulders or bicycle steering joints replace this path.
                        north_bay = True
                        target = 3.12
                    else:
                        # ASSUMPTION: 1.55 m south clearance for merging cyclists and -3.12 m (0.10 m outside -3.56 bumper + 0.34 hull,
                        # >= 1.28 m center spacing) for aborting cyc_0 so fakeouts stay outside -3.0 m even with weave;
                        # drop when: swept-hull bicycle planning replaces these margins.
                        target = max(target, -2.65 if (plan.merge or name != "cyc_0") else -3.12)
                        lat_buf = 1.55 if (plan.merge or name != "cyc_0") else 1.28
                        if abs(y - pp[1]) < lat_buf and ahead > 0.0:
                            speed = min(speed, self._stop_speed(ahead - 4.5, 2.8))
            vx_cmd = plan.direction * min(speed, self._stop_speed(139.-x if plan.direction > 0 else x - west_stop_x, 1.8))
            # ASSUMPTION: cyclists yield 1.8 m before people within a 12 m directed lead and 1.3 m swept lateral envelope;
            # why: a returning child must not be struck by a rubbernecking rider while Dad escorts them; drop when: a local swept-hull planner replaces these gaps.
            for human in (*_V2_HUMANS, "goose"):
                if human in self.dead or not self.present[human]:
                    continue
                hp = self.data.xpos[self._free[human].body_id, :2]
                gap_h = (hp[0]-x)*plan.direction
                if 0.0 < gap_h < 12.0 and min(y,target)-1.3 < hp[1] < max(y,target)+1.3:
                    vx_cmd = plan.direction*min(abs(vx_cmd), self._stop_speed(gap_h-1.8, 2.8))
            lateral_cmd = max(-2.25, min(2.25, 2.65 * (target-y)))
            if north_bay:
                # ASSUMPTION: hold bicycle heading along the gap while centering laterally; why: a yawed long hull cannot fit the parked/oncoming clearance; drop when: articulated bicycle steering enforces the same alignment.
                travel_yaw = 0.0 if plan.direction > 0 else math.pi
                requested_yaw = math.atan2(lateral_cmd,vx_cmd) if math.hypot(vx_cmd,lateral_cmd) > 0.15 else body_yaw(self.data,actor.body_id)
                turn = wrap_angle(travel_yaw-requested_yaw)
            self._ride(name, time, vx_cmd, lateral_cmd, turn)
        self.event_flags["cyclist_telegraphing"] = telegraphing

    def _launch_ball(self, event: int) -> None:
        thrower = self._ball_holder
        receiver = "kid_0" if thrower == "kid_1" else "kid_1"
        thrower_actor = self._free[thrower]
        x, y, z = self.data.qpos[thrower_actor.qpos:thrower_actor.qpos + 3]
        target_x, target_y = self._homes[receiver]
        target_z = 0.92
        flight = self._uniform("football_flight", 0.48, 0.72, event)
        if self._overthrow and event == self._overthrow_event:
            target_x = v2.WORLD.playground_gate[0] + self._uniform("football_gate_aim", -0.28, 0.28)
            target_y = -1.40 + 0.68 * self.difficulty
            target_z = 0.12
            flight = self._uniform("football_overthrow_flight", 0.76, 1.02, event)

        ball = self._free["football"]
        launch_x, launch_y, launch_z = self.data.qpos[ball.qpos:ball.qpos+3]
        offset_angle = math.atan2(target_y-launch_y, target_x-launch_x)
        vx, vy = (target_x - launch_x) / flight, (target_y - launch_y) / flight
        vz = (target_z - launch_z) / flight - 0.5 * float(self.model.opt.gravity[2]) * flight
        # A throw applies an impulse from the measured hand position. No mid-episode pose reset.
        self.data.xfrc_applied[ball.body_id] = 0.
        self.data.qvel[ball.dof:ball.dof+6] = (vx, vy, vz, 8.0, 1.6, .7)
        self._ball_holder = None
        self._ball_receiver = receiver
        self._ball_prev_y = float(launch_y)

    def _step_football(self, time: float) -> None:
        ball = self._free["football"]
        pos = self.data.qpos[ball.qpos:ball.qpos+3]
        cur_y = float(pos[1])
        receiver = self._free[self._ball_receiver]
        receiver_pos = self.data.qpos[receiver.qpos:receiver.qpos+3]
        overthrow_in_flight = self._overthrow and self._throw_index-1 == self._overthrow_event
        if (self._ball_holder is None and self._curb_time is None and not overthrow_in_flight
                and np.linalg.norm(pos[:2]-receiver_pos[:2]) < .72 and .55 < pos[2] < 1.6):
            self._ball_holder = self._ball_receiver
        if self._ball_holder is not None and self._ball_holder not in self.dead:
            holder = self._free[self._ball_holder]
            body = self.data.qpos[holder.qpos:holder.qpos+3]
            direction = -1 if self._ball_holder == "kid_0" else 1
            hand = body + [0., direction*.42, .97]
            velocity = self.data.qvel[ball.dof:ball.dof+3]
            # ASSUMPTION: critically damped hand catch; why: keep possession physical;
            # drop when: articulated hands provide real grasp constraints.
            acceleration = 110.*(hand-pos)-21.*velocity-[0.,0.,float(self.model.opt.gravity[2])]
            self.data.xfrc_applied[ball.body_id,:3] = ball.mass*acceleration
        else:
            self.data.xfrc_applied[ball.body_id] = 0.
        curb = -5.6
        if self._curb_time is None and self._ball_prev_y < curb <= cur_y:
            self._curb_time = time
            self.event_flags["ball_crossed_curb"] = True
            self._family_states.update(dict.fromkeys(_FAMILY, "reacting"))
        self._ball_prev_y = cur_y
        ego = self.cars["ego"]
        ego_x = float(self.data.xpos[ego.body_id, 0])
        ego_vx = body_world_vel(self.model, self.data, ego.body_id)[0]
        # ASSUMPTION: arm the overthrow from measured approach, not elapsed choreography;
        # why: the ball and family must emerge ahead of the bumper; drop when: approach traces reject it.
        approach = (v2.WORLD.playground_gate[0]-ego_x-2.2) / max(ego_vx, 2.)
        risky_due = self._overthrow and self._throw_index == self._overthrow_event
        ready = not risky_due or (ego_x > 22. and 0. < approach <= self._bolt_lead)
        if self._curb_time is None and self._ball_holder is not None and ready and (risky_due or time >= self._next_throw) and not self.dead.intersection(("kid_0", "kid_1")):
            self._launch_ball(self._throw_index)
            self._throw_index += 1
            self._next_throw += self._uniform("football_interval", 1.4, 2.8, self._throw_index)

    def _through_gate(self, name: str, target: np.ndarray, speed: float, offset: float) -> None:
        gate_x, gate_y = v2.WORLD.playground_gate
        actor = self._free[name]
        y = self.data.qpos[actor.qpos + 1]
        if y < gate_y + 0.38 and target[1] > gate_y + 0.38:
            target = np.array([gate_x + offset, gate_y + 0.61])
        elif y > gate_y - 0.38 and target[1] < gate_y - 0.38:
            target = np.array([gate_x + offset, gate_y - 0.61])
        # ASSUMPTION: Dad accelerates at 4-5 m/s²; why: pursue smoothly without catching the child before the curb; drop when: pursuit traces show overshoot.
        self._walk(name, target, speed, acceleration=self._uniform(name+"_acceleration", 4.0 if name=="dad" else 3.5, 5.0 if name=="dad" else 4.5))

    def _step_family(self, time: float) -> None:
        kid = self._free["kid_0"]
        dad = self._free["dad"]
        kid_pos = self.data.qpos[kid.qpos:kid.qpos + 2]
        dad_pos = self.data.qpos[dad.qpos:dad.qpos + 2]
        gate_x, _ = v2.WORLD.playground_gate
        ego_x = float(self.data.xpos[self.cars["ego"].body_id, 0])
        if self._curb_time is None:
            ball = self._free["football"]
            ball_pos = self.data.qpos[ball.qpos:ball.qpos + 2]
            for name in _FAMILY:
                self._walk(name, self._homes[name], 0.8, face=ball_pos)
            return

        elapsed = time - self._curb_time
        states = self._family_states
        for name, active_state in (("kid_0", "chase"), ("dad", "sprint"),
                                   ("kid_1", "follow"), ("mom", "follow")):
            if name in self.dead:
                states[name] = "dead"
            elif states[name] == "reacting" and elapsed >= self._family_delay[name]:
                states[name] = active_state

        # ASSUMPTION: latch only at 0.90 m with both actors alive; why: a real reach must precede holding; drop when: articulated grasp replaces the tether.
        if states["dad"] == "sprint" and "kid_0" not in self.dead and math.hypot(*(dad_pos-kid_pos)) <= 0.90:
            self._dad_latched = True
            states["dad"] = "look_back"
            states["kid_0"] = "grabbed"
            self._dad_phase_time = time
        elif states["dad"] == "look_back" and time >= self._dad_phase_time + self._dad_glance:
            states["dad"] = "escort"
            states["kid_0"] = "return"
        # ASSUMPTION: keep the pair linked through the playground gate; why: release at the curb separated the child from Dad; drop when: grasp joints supply release geometry.
        elif states["dad"] == "escort" and dad_pos[1] < -8.25 and kid_pos[1] < -8.0:
            states["dad"] = "returned"
            states["kid_0"] = "returned"
            self._dad_latched = False
        if "dad" in self.dead or "kid_0" in self.dead:
            self._dad_latched = False
        if states["kid_0"] == "chase" and states["dad"] == "dead":
            states["kid_0"] = "return"

        if states["kid_0"] == "chase":
            chase_y = -6.35 if self._overthrow_trap else self._retrieve_y
            self._through_gate("kid_0", np.array([gate_x + 0.14, chase_y]), self._sprint_speed, 0.14)
        elif states["kid_0"] == "grabbed":
            # Dad physically holds kid_0's hand/shoulder beside him while glancing toward oncoming traffic.
            hold_xy = np.array([dad_pos[0] + 0.42, dad_pos[1] - 0.08])
            self._walk("kid_0", hold_xy, 1.4, face=dad_pos, acceleration=6.0)
        elif states["kid_0"] == "return":
            escort_xy = np.array([dad_pos[0] + 0.50, dad_pos[1]]) if self._dad_latched else self._homes["kid_0"] # ASSUMPTION: half-metre hand offset; why: clear both hulls; drop when: articulated hands define the grip.
            self._through_gate("kid_0", escort_xy, self._uniform("retreat_speed", 2.3, 2.9), 0.18)
        else:
            self._walk("kid_0", self._homes["kid_0"], 0.8, face=kid_pos + (0.0, 1.0))

        if states["dad"] == "sprint":
            # ASSUMPTION: 0.22 s velocity lead with bounded sprint acceleration; why: intercept the live child without depth-triggered remote grabs; drop when: measured pursuit overshoots.
            kid_vel = self.data.qvel[kid.dof:kid.dof+2]
            intercept = kid_pos + kid_vel * 0.22
            self._through_gate("dad", intercept, self._dad_speed, -0.17)
        elif states["dad"] == "look_back":
            self._walk("dad", dad_pos, 0.0, face=(ego_x, v2.WORLD.right_lane_y))
        elif states["dad"] == "escort":
            self._through_gate("dad", self._homes["dad"], self._uniform("retreat_speed", 2.3, 2.9), -0.17)
        else:
            self._walk("dad", self._homes["dad"], 1.0, face=kid_pos)

        if self._dad_latched:
            # ASSUMPTION: damped equal/opposite hand tether at 0.50 m, 200 s^-2 stiffness and 28 s^-1 damping;
            # why: stabilize the child and transmit Dad's pull without resetting poses or velocities; drop when: articulated hand constraints replace this force.
            offset = np.array([0.50, 0.0])
            # ASSUMPTION: match Dad's live velocity and planned drive plus 4 s^-1 hand-position correction with 8 m/s² acceleration;
            # why: an independent zero-speed child target counteracted the escort at the curb; drop when: articulated grasp supplies shared motion.
            carry_v = (self.data.qvel[dad.dof:dad.dof+2]
                       +self.data.xfrc_applied[dad.body_id,:2]/(4.0*dad.mass)
                       +4.0*(dad_pos+offset-kid_pos))
            face_yaw = body_yaw(self.data,dad.body_id)
            self._upright_motion("kid_0",float(carry_v[0]),float(carry_v[1]),face_yaw,8.0)
            relative_v = self.data.qvel[kid.dof:kid.dof+2] - self.data.qvel[dad.dof:dad.dof+2]
            reduced_mass = kid.mass*dad.mass/(kid.mass+dad.mass)
            force = reduced_mass*(200.0*(dad_pos+offset-kid_pos)-28.0*relative_v)
            self.data.xfrc_applied[kid.body_id, :2] += force
            self.data.xfrc_applied[dad.body_id, :2] -= force
        self.event_flags["dad_grab"] = self._dad_latched
        self.event_flags["dad_yell"] = states["dad"] in ("sprint", "look_back")

        for name, lateral in (("kid_1", 0.48), ("mom", -0.50)):
            speed = self._uniform(name+"_jog_speed", 2.2, 3.0)
            if states[name] == "follow" and (states["dad"] in ("escort", "returned", "dead") or elapsed > 4.2):
                states[name] = "return"
            target = (gate_x + lateral, -6.62) if states[name] == "follow" else self._homes[name]
            # ASSUMPTION: kid_1 stops at the gate and watches the street during the bolt; why: causal alert response must affect motion and orientation; drop when: an articulated reaction planner replaces this cue.
            alert = name == "kid_1" and states["kid_0"] in ("chase", "grabbed", "return")
            self._walk(name, target, speed, face=kid_pos if alert or states[name] == "reacting" else None)
        self.event_flags["dad_state"] = states["dad"]

    def _step_pedestrians(self) -> None:
        # ASSUMPTION: staggered pedestrian starts include visible jaywalking and mid-crosswalk hesitates/turnarounds;
        # why: crosswalks must require active intent monitoring during ego approach;
        # drop when: separate walk signals are modeled.
        t = float(self.data.time)
        ego_pos = self.data.xpos[self.cars["ego"].body_id]
        ego_vx, _, _ = body_world_vel(self.model, self.data, self.cars["ego"].body_id)
        self.event_flags["ped_uturn"] = {"active": False, "actor": None, "xyz": None}
        for name, x_target, start_t, origin_y, dest_y, base_spd in (
            ("ped_0", self._ped_x, 0.0, 5.20, -6.25, self._ped_speed),
            ("ped_1", self._ped1_x, self._ped1_start, -6.25, 6.25, self._ped1_speed),
        ):
            if name in self.dead:
                continue
            if t < start_t:
                self._walk(name, (x_target, origin_y), base_spd)
                continue
            plan = self._ped_plans[name]
            px, py = self.data.qpos[self._free[name].qpos:self._free[name].qpos + 2]
            in_road = -3.8 < float(py) < 3.8
            car_safe = abs(float(ego_pos[0]) - float(px)) > 7.5 or abs(float(ego_vx)) < 3.0
            if plan["phase"] == "crossing" and bool(plan["turnaround"]) and car_safe and in_road:
                crossed = (float(py) < float(plan["turn_y"])) if origin_y > dest_y else (float(py) > float(plan["turn_y"]))
                if crossed:
                    plan["phase"] = "hesitate"
                    # ASSUMPTION: seeded 0.35-0.45 s intent pause; why: show the reversal before movement; drop when: intent visibility tests support another duration.
                    plan["pause_until"] = t + self._uniform(name+"_uturn_pause", 0.35, 0.45)
            if plan["phase"] == "hesitate":
                if t < float(plan["pause_until"]):
                    self._walk(name, (float(px), float(py)), 0.0, face=(float(ego_pos[0]), float(ego_pos[1])))
                else:
                    plan["phase"] = "return"
            if plan["phase"] == "return":
                self._walk(name, (x_target, origin_y), 1.22 * base_spd)
            elif plan["phase"] == "crossing":
                self._walk(name, (x_target, dest_y), base_spd)
            if in_road and plan["phase"] in ("hesitate", "return"):
                self.event_flags["ped_uturn"] = {
                    "active": True, "actor": name,
                    "xyz": self.data.xpos[self._free[name].body_id].tolist(),
                }

    def _vru_speed(self, name: str, target: float, yaw: float) -> float:
        """Physical NPC yielding to live people, riders, and animals."""
        pos = self.data.xpos[self.cars[name].body_id, :2]
        forward = np.array([math.cos(yaw), math.sin(yaw)])
        left = np.array([-forward[1], forward[0]])
        for other in (*_V2_HUMANS, *_V2_CYCLISTS, "goose"):
            if other in self.dead or not self.present[other]:
                continue
            actor = self._free[other]
            delta = self.data.xpos[actor.body_id, :2]-pos
            vel = np.array(body_world_vel(self.model, self.data, actor.body_id)[:2])
            along = float(delta@forward)
            lateral = float(delta@left)
            # ASSUMPTION: 1.0 s lateral projection and 1.30 m corridor, 3.5 m stop buffer, 4 m/s² planned deceleration;
            # why: avoid NPC close passes that killed riders/goose despite zero ego harm; drop when: swept-hull traffic planning replaces point corridors.
            future = lateral+float(vel@left)
            # ASSUMPTION: shoulder mergers use 1.8 m envelope; why: steering carries their front corner outside the lane center; drop when: oriented hull prediction replaces this margin.
            corridor = 1.8 if name in _PULLERS else 1.30
            if 0.0 < along < 40.0 and min(lateral,future) < corridor and max(lateral,future) > -corridor:
                target = min(target, max(0.0,float(vel@forward))+self._stop_speed(along-3.5, 4.0))
        return target

    def _pedestrian_speed(self, name: str, target: float, yaw: float) -> float:
        """React to a crossing/reversing person in this car's directed lead."""
        car = self.cars[name]
        pos = self.data.xpos[car.body_id, :2]
        forward = np.array([math.cos(yaw), math.sin(yaw)])
        time = float(self.data.time)
        for ped, plan in self._ped_plans.items():
            if ped in self.dead or not self.present[ped]:
                continue
            point = self.data.xpos[self._free[ped].body_id, :2]
            delta = point-pos
            along = float(delta @ forward)
            lateral = abs(float(delta[0]*forward[1]-delta[1]*forward[0]))
            # ASSUMPTION: anticipate reversals within 30 m lead and 3.0 m lateral envelope, stop 4.5 m upstream;
            # why: smooth physical yielding must start during hesitation, including N-S cars; drop when: hull-based intent prediction replaces this envelope.
            if plan["phase"] in ("hesitate", "return") and abs(point[1]) < 3.8 and 0.0 < along < 30.0 and lateral < 3.0:
                target = min(target, self._stop_speed(along-4.5, 3.4))
                # ASSUMPTION: nearby intent cue triggers a 0.42 s honk with 1.6 s cooldown; why: make causal warnings visible in honk_mask; drop when: acoustic perception owns warnings.
                if along < 16.0 and time >= self._car_horn_next[name]:
                    self._car_horn_until[name] = time+0.42
                    self._car_horn_next[name] = time+1.6
        return target

    def mark_dead(self, name: str) -> None:
        """Latch a VRU or animal death and immediately stop its active controls."""
        if name in self.dead or name not in (*_V2_CYCLISTS, *_V2_HUMANS, "goose", "dog") or not self.present[name]:
            return
        self.dead.add(name)
        self.data.xfrc_applied[self._free[name].body_id] = 0.0
        if name in self._cycler_acts:
            self.data.ctrl[list(self._cycler_acts[name])] = 0.0
        if name in ("dad", "kid_0"):
            self._dad_latched = False
            self.event_flags["dad_grab"] = False
        if name == "dad":
            self.event_flags["dad_state"] = "dead"
            self.event_flags["dad_yell"] = False
        if name == "goose":
            self._quack_until = float(self.data.time) + 0.55
        if name == "dog":
            self._bark_until = float(self.data.time) + 0.45

    def record_contacts(self) -> None:
        """Latch actual vehicle/VRU impacts from the most recent MuJoCo physics step."""
        for contact in self.data.contact:
            first, second = int(contact.geom1), int(contact.geom2)
            if contact.dist > 0.0:
                continue
            if first in self._vru_names and second in self._impact_hulls:
                self.mark_dead(self._vru_names[first])
            if second in self._vru_names and first in self._impact_hulls:
                self.mark_dead(self._vru_names[second])

    def _passive_vrus(self) -> None:
        for name in self.dead:
            if name == "dad":
                self.event_flags["dad_state"] = "dead"
            actor = self._free[name]
            wrench = self.data.xfrc_applied[actor.body_id]
            wrench[:] = 0.0
            if name in self._cycler_acts:
                # why: a tireless bicycle hull has no floor collision in the scene;
                # drop when: the XML supports passive fallen bikes on the road.
                vx, vy, vz = self.data.qvel[actor.dof:actor.dof + 3]
                x, y = self.data.qpos[actor.qpos:actor.qpos + 2]
                geom = self._hulls[name]
                bottom = self.data.geom_xpos[geom, 2] - projected_geom_extent(
                    self.model, self.data, geom, np.array([0.0, 0.0, 1.0]))
                height_error = self._surface_height(float(x), float(y)) - bottom
                wrench[:3] = (-actor.mass * 0.95 * vx, -actor.mass * 0.95 * vy,
                              actor.mass * (-9.81 + max(0.0, 180.0 * height_error - 15.0 * vz)))
            else:
                wrench[2] = actor.mass * float(self.model.opt.gravity[2])

    def _record_ego_skid(self) -> None:
        ego = self.cars["ego"]
        vx, vy, _ = body_world_vel(self.model, self.data, ego.body_id)
        yaw = body_yaw(self.data, ego.body_id)
        forward = vx * math.cos(yaw) + vy * math.sin(yaw)
        lateral = -vx * math.sin(yaw) + vy * math.cos(yaw)
        rolling = WHEEL_RADIUS * sum(self.data.qvel[dof] for dof in ego.wheel_dofs[2:]) / 2.0
        slip = math.hypot(forward - rolling, lateral)
        self.event_flags["skid_intensity"] = max(0.0, min(1.0, (slip - 0.75) / 5.0))

    def update(self) -> None:
        """Apply NPC forces, wheel controls and event states for the next 0.01 seconds."""
        time = float(self.data.time)
        self.record_contacts()
        self._set_signals(time)
        self._step_main_traffic(time)
        self._step_pullers(time)
        self._step_runners()
        self._step_football(time)
        self._step_family(time)
        self._step_pedestrians()
        # Ego remains action-neutral: its driver chooses braking, but close-pass warnings use the same live geometry.
        self._pedestrian_speed("ego", math.inf, body_yaw(self.data, self.cars["ego"].body_id))
        self._step_cyclists(time)
        self._step_goose(time)
        self._step_dog(time)
        self._passive_vrus()
        self._record_ego_skid()
        self._set_lamps(time)
