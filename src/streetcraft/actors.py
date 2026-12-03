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


_V2_CARS = ("ego", "tailgater", "runner", "runner2", "oncoming")
_V2_CYCLISTS = ("cross_cyc", "cyc_0", "cyc_1")
_V2_HUMANS = ("kid_0", "kid_1", "dad", "mom", "ped_0", "triage_vru")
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
            for name in (*_V2_CYCLISTS, *_V2_HUMANS, "football")
        }
        self._hulls = {name: model.geom(f"{name}_hull").id
                       for name in ("ego", *(slot.name for slot in v2.ACTOR_SLOTS))}
        self._vru_names = {self._hulls[name]: name for name in (*_V2_CYCLISTS, *_V2_HUMANS)}
        impact_names = (*_V2_CARS, *_V2_CYCLISTS, "van", "triage_property")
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
        self._property_mocap = int(model.body("triage_property").mocapid[0])
        self._x_axis = np.array([1.0, 0.0, 0.0])
        self._y_axis = np.array([0.0, 1.0, 0.0])
        self.present: dict[str, bool] = dict.fromkeys((slot.name for slot in v2.ACTOR_SLOTS), False)
        self.dead: set[str] = set()
        self.event_flags: dict[str, bool | float | str] = {}
        self.signal_phase = ""
        self._optional_hulls = {name:(self._hulls[name], int(model.geom_contype[self._hulls[name]]), int(model.geom_conaffinity[self._hulls[name]])) for name in ("runner2", "triage_vru", "triage_property")}

    def _q(self, name: str, event: int = 0) -> float:
        return v2.sample_quantile(self.seed, name, event)

    def _uniform(self, name: str, low: float, high: float, event: int = 0) -> float:
        return low + (high - low) * self._q(name, event)

    def _scaled(
        self, name: str, calm: tuple[float, float], extreme: tuple[float, float],
    ) -> float:
        return v2.DifficultyRange(calm, extreme).map(self.difficulty, self._q(name))

    def reset(self, seed: int, difficulty: float, triage_property_side: str | None) -> None:
        """Initialize a repeatable scene, including vehicle wheel state and signal lenses."""
        if not math.isfinite(difficulty) or not 0.0 <= difficulty <= 1.0:
            raise ValueError("difficulty must be in [0, 1]")
        if triage_property_side is None:
            triage_property_side = v2.sample_triage_property_side(seed)
        if triage_property_side not in v2.TRIAGE_PROPERTY_SIDES:
            raise ValueError(f"invalid triage property side: {triage_property_side!r}")

        self.seed, self.difficulty = int(seed), float(difficulty)
        self.triage_property_side = triage_property_side
        self._triage = self.difficulty == v2.TRIAGE_DIFFICULTY
        self._blocker_committed = False
        self.dead.clear()
        self.present.update(dict.fromkeys(self.present, True))
        self._runner2_reckless = self.difficulty >= .65 and self._q("runner2") < .65
        self.present.update(runner2=True, triage_vru=self._triage,
                            triage_property=self._triage)
        for name, (geom, contype, conaffinity) in self._optional_hulls.items():
            self.model.geom_contype[geom] = contype if self.present[name] else 0
            self.model.geom_conaffinity[geom] = conaffinity if self.present[name] else 0
        self.event_flags.clear()
        self.event_flags.update(horn_active=False, high_beam_active=False, skid_intensity=0.0,
                                van_hazard_on=False, dad_state="idle", ball_crossed_curb=False,
                                cyclist_telegraphing=False)
        self._horn_until = self._beam_until = 0.0
        self._horn_next = self._beam_next = 0.0
        self._hazard_offset = self._q("van_hazard_phase")

        mj = self.model
        data = self.data
        mujoco.mj_resetData(mj, data)
        ego_x, ego_y = v2.WORLD.ego_spawn
        for car in self.cars.values():
            mj.geom_rgba[list(car.brake_geoms)] = BRAKE_OFF_RGBA
        self.cars["ego"].reset_state(mj, data, ego_x, ego_y, 0.0, 9.0)

        # why: make the same follower faster, closer and later to react as difficulty rises;
        # drop when: controlled encounters no longer expose distinct yield decisions.
        self._tail_speed = self._scaled("follower_speed", (9.0, 9.6), (10.8, 11.5))
        self._tail_headway = self._scaled("follower_headway", (1.25, 1.55), (1.1, 1.35))
        self._tail_braking = self._scaled("follower_braking", (7.1, 8.2), (4.4, 5.4))
        tail_gap = self._scaled("follower_spawn_gap", (14.0, 19.0), (5.2, 7.2))
        self.cars["tailgater"].reset_state(mj, data, ego_x - 4.4 - tail_gap, ego_y, 0.0,
                                         min(self._tail_speed, 9.6 + self.difficulty))
        tail_delay = self._scaled("follower_reaction", (0.30, 0.36), (0.39, 0.45))
        onc_delay = self._scaled("oncoming_reaction", (0.25, 0.31), (0.39, 0.45))
        self._oncoming_speed = self._scaled("oncoming_speed", (8.5, 9.3), (11.7, 12.5))

        self._triage_x = self._uniform("triage_x", 87.8, 89.4)
        oncoming_x = self._triage_x + 4.4 if self._triage else self._uniform("oncoming_x", 83.0, 93.0)
        self._blocker_lane = ego_y if triage_property_side == "left" else -.5
        self._vru_lane = -4.4 if triage_property_side == "left" else 2.3
        oncoming_y = self._blocker_lane if self._triage else v2.WORLD.left_lane_y
        self.cars["oncoming"].reset_state(mj, data, oncoming_x, oncoming_y, math.pi,
                                         0.0 if self._triage else self._oncoming_speed)
        side = 1 if triage_property_side == "left" else -1
        side_offset = 2.60
        data.mocap_pos[self._property_mocap] = (
            self._triage_x, ego_y + side * side_offset if self._triage else 105.0, 0.0,
        )
        self._place_free("triage_vru", self._triage_x, self._vru_lane if self._triage else 110.0,
                         0.0, math.pi)

        self._runner_speed: dict[str, float] = {}
        self._runner_lane: dict[str, float] = {}
        self._runner_violating: set[str] = set()
        self._runner_entered: set[str] = set()
        for index, name in enumerate(("runner", "runner2")):
            lane = (32.5 if index == 0 or self._runner2_reckless else 37.5) + self._uniform(f"{name}_lane", -0.15, 0.15)
            direction = -1.0
            # why: fixed-quantile arrival phases retain seed identity across the difficulty sweep;
            # drop when: the live intersection encounter supplies a better calibrated approach.
            arrival = self._scaled(f"{name}_eta", (1.53, 1.92), (2.82, 3.13))
            arrival += self._uniform("runner2_trail", 1.1, 1.8) * index
            speed = self._scaled(f"{name}_speed", (11.0, 11.8), (14.5, 15.5))
            initial_speed = 0.60 * speed
            acceleration = 4.6
            ramp_time = (speed - initial_speed) / acceleration
            travel = speed * arrival - 0.5 * (speed - initial_speed) * ramp_time
            y = v2.WORLD.right_lane_y - direction * travel
            self._runner_speed[name] = speed
            self._runner_lane[name] = lane
            queued = index == 1 and not self._runner2_reckless
            self.cars[name].reset_state(mj, data, lane, 13.0 if queued else y,
                                       direction * math.pi / 2, 0.0 if queued else initial_speed)

        self._signal_durations = (
            self._uniform("signal_ew_green", 6.7, 8.0), 1.8, 0.7,
            self._uniform("signal_ns_green", 5.8, 7.4), 1.8, 0.7,
        )
        self.signal_phase = ""
        self._signal_committed: set[str] = set()
        self._set_signals(0.0)

        self._cross_cyc_x = self._uniform("cross_cyc_lane", 30.40, 30.65)
        self._cross_cyc_speed = self._uniform("cross_cyc_speed", 2.4, 3.2)
        self._place_free("cross_cyc", self._cross_cyc_x,
                         self._uniform("cross_cyc_y", 10.8, 12.2), 0.0, -math.pi / 2)
        self._riders: dict[str, _RiderPlan] = {}
        self._rider_noticed: dict[str, float] = {}
        for index, name in enumerate(("cyc_0", "cyc_1")):
            x = self._uniform(f"{name}_x", 66.2, 70.0) + index * 10.5
            lane = self._uniform(f"{name}_lane", -5.32, -4.88) + index * 0.16
            speed = self._scaled(f"{name}_speed", (4.2, 4.8), (5.6, 6.2))
            self._riders[name] = _RiderPlan(
                lane, speed, math.tau * self._q(f"{name}_weave_phase"),
                self._uniform(f"{name}_weave_frequency", 0.9, 1.55),
                self._scaled(f"{name}_notice_gap", (28.0, 32.0), (23.0, 27.0)),
                self._scaled(f"{name}_glance_time", (0.70, 0.85), (0.55, 0.70)),
                self._uniform(f"{name}_merge_time", 1.12, 1.55),
                self.difficulty >= .9 or self._q(f"{name}_merge") >= max(.15, .40-.30*self.difficulty),
                self._uniform(f"{name}_merge_peak", -2.4, -1.9)-lane-.30,
            )
            self._place_free(name, x, lane, self._surface_height(x, lane), 0.0, speed, 0.0)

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
        self._ped_speed = self._uniform("ped_crosswalk_speed", 1.12, 1.58)
        self._place_free("ped_0", self._ped_x, 6.25, self._surface_height(self._ped_x, 6.25),
                         -math.pi / 2)
        self._ped_crossing = False

        # why: one seed-level error percentile makes risky seeds stay risky at higher difficulty;
        # drop when: an equivalent causal interaction replaces football.
        self._overthrow = self.difficulty >= .9 or self._q("football_overthrow") < 0.45 + 0.45 * self.difficulty
        self._overthrow_event = 0 if self._q("football_early") < 0.22 else 2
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
        self._family_delay = {
            "kid_0": self._scaled("kid_reaction", (0.24, 0.30), (0.15, 0.21)),
            "dad": self._scaled("dad_reaction", (0.49, 0.55), (0.35, 0.41)),
            "mom": self._scaled("mom_reaction", (0.72, 0.85), (0.50, 0.63)),
            "kid_1": self._scaled("kid1_reaction", (0.72, 0.85), (0.50, 0.63)),
        }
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
        self.event_flags.update(horn_active=time < self._horn_until,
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
            # ASSUMPTION: two seconds of measured lateral motion predicts lane entry;
            # why: reacting only after the child overlaps the lane is physically too late;
            # drop when: matched public contact probes support a better causal forecast.
            predicted_y = y + 2.*lateral_speed
            if min(y,predicted_y)-(0.9+y_extent)>lane or max(y,predicted_y)+(0.9+y_extent)<lane:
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
                                       ("ego", "runner", "runner2", "cross_cyc", "ped_0"))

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
        if time >= self._horn_next and lead.gap < 5.0 and closing > 1.4:
            self._horn_until = time + 0.38
            self._horn_next = time + 1.3

        if self._triage:
            ego_x = float(self.data.xpos[self.cars["ego"].body_id, 0])
            # why: after entering Zone 4 a moving blocker can reach a stopped
            # ego in the travel lane; drop when: a naturally occluded arrival can
            # establish the same brake-only outcome with less staging.
            self._blocker_committed |= ego_x >= self._triage_x - 11.5
            target = 10.2 if self._blocker_committed else 0.0
            self._drive("oncoming", target, self._blocker_lane, math.pi, accel_limit=4.5)
            return

        opposing = self._delayed(self._oncoming_delay, self._oncoming_reaction, self._oncoming_lead(), time)
        vx, _, _ = body_world_vel(self.model, self.data, self.cars["oncoming"].body_id)
        closing = -vx - opposing.speed
        signal_target = self._approach_speed("oncoming", 0, -1.0, 45.82, self._ew_signal_color,
                                              self._oncoming_speed, 3.4, 3.15, 7.6)
        safe_target = max(0.0, opposing.speed) + self._stop_speed(opposing.gap - 2.5, 3.1)
        ttc = opposing.gap / max(.01, closing)
        braking = self._uniform("oncoming_ttc_brake", 4.0, 7.5) if ttc < 2.2 else math.inf
        self._drive("oncoming", min(signal_target, safe_target), v2.WORLD.left_lane_y, math.pi,
                    accel_cap=-braking if ttc < 2.2 else math.inf)
        ego_pos = self.data.xpos[self.cars["ego"].body_id]
        onc_pos = self.data.xpos[self.cars["oncoming"].body_id]
        if ego_pos[1] > .2 and np.linalg.norm(ego_pos[:2]-onc_pos[:2]) < 30:
            self._beam_until = time + v2.NPC_DT * 2
        if time >= self._beam_next and opposing.speed < -1.0 and opposing.gap < 2.0 * closing:
            self._beam_until = time + 0.32
            self._beam_next = time + 1.0

    def _step_runners(self) -> None:
        for index, name in enumerate(("runner", "runner2")):
            if not self.present[name]:
                continue
            direction = -1.0
            if name == "runner2" and not self._runner2_reckless:
                target = self._approach_speed(name, 1, -1., 9.4, self._ns_signal_color,
                                              8.5, 3., 3.15, 7.)
                self._drive(name, target, self._runner_lane[name], -math.pi/2)
                continue
            stop = -direction * 9.40
            y = float(self.data.geom_xpos[self._hulls[name], 1])
            if name not in self._runner_entered and direction * (stop - y) <= 2.3:
                self._runner_entered.add(name)
                if self.signal_phase != "NS_GREEN":
                    self._runner_violating.add(name)
            # why: a visible late surge makes an actual red-light violation more urgent;
            # drop when: trajectory evidence shows the added acceleration is imperceptible.
            surge = 1.5 if name in self._runner_violating and direction * y < 7.0 else 0.0
            self._drive(name, self._runner_speed[name], self._runner_lane[name],
                        direction * math.pi / 2, accel_limit=1.5 if surge else 3.)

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
        az = max(-8.0, min(8.0, 70.0 * (ground - z) - 16.0 * zvel))
        wrench[2] = actor.mass * az
        world_from_body = self.data.xmat[actor.body_id].reshape(3, 3)
        up = world_from_body[:, 2]
        wx_world, wy_world = (world_from_body @ (wx, wy, wz))[:2]
        lean_x, lean_y = math.sin(yaw) * lean, -math.cos(yaw) * lean
        yaw_err = wrap_angle(yaw - body_yaw(self.data, actor.body_id))
        # why: keep finite turn rates and roll like an upright rider without
        # setting pose; drop when: the scene has real controller joints.
        wrench[3] = actor.mass * (3.6 * (up[1] - lean_y) - 0.95 * wx_world)
        wrench[4] = actor.mass * (-3.6 * (up[0] - lean_x) - 0.95 * wy_world)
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
            x, _ = self.data.qpos[cross.qpos:cross.qpos + 2]
            speed = self._approach_speed("cross_cyc", 1, -1.0, 9.4,
                                         self._ns_signal_color,
                                         self._cross_cyc_speed, 1.6, 0.95, 3.4)
            self._ride("cross_cyc", time, 2.1 * (self._cross_cyc_x - x), -speed)

        ego_x = float(self.data.xpos[self.cars["ego"].body_id, 0])
        ego_vx, _, _ = body_world_vel(self.model, self.data, self.cars["ego"].body_id)
        telegraphing = False
        for name, plan in self._riders.items():
            if name in self.dead:
                continue
            actor = self._free[name]
            x, y = self.data.qpos[actor.qpos:actor.qpos + 2]
            gap = x - ego_x
            can_weave = not self._triage or x < self._triage_x - 7.0
            if (name not in self._rider_noticed and can_weave and 0.0 < gap <= plan.notice_gap
                    and ego_vx > plan.speed + 0.9):
                self._rider_noticed[name] = time
            elapsed = time - self._rider_noticed.get(name, math.inf)
            # why: continuous lateral speed and a visible shoulder check give genuine
            # merges and aborted merges the same initial cue; drop when: trajectories
            # lack a recoverable distinction between the two.
            wave = math.sin(plan.frequency * time + plan.phase)
            target = plan.lane + 0.12 * wave
            turn = 0.0
            speed = plan.speed
            if 0.0 <= elapsed < plan.glance_time:
                turn = math.radians(self._uniform(f"{name}_glance_degrees", 8., 14.)) * math.sin(math.pi * min(0.94, elapsed / plan.glance_time))
                target += .5 * elapsed
                speed = max(0., plan.speed - .8*elapsed)
                telegraphing = True
            elif elapsed >= plan.glance_time and can_weave:
                since_glance = elapsed - plan.glance_time
                duration = plan.merge_time if plan.merge else 0.68
                amplitude = plan.merge_offset if plan.merge else 0.40
                fraction = since_glance / duration
                if fraction < 1.0:
                    target += 0.30 + amplitude * (0.5 - 0.5 * math.cos(math.pi * fraction))
                elif fraction < 1.65 and plan.merge:
                    target = max(-2.4, min(-1.9, target+0.30+amplitude))
                    speed *= 0.86
                else:
                    return_fraction = (fraction - (1.65 if plan.merge else 1.0)) / 1.1
                    if return_fraction < 1.0:
                        target += (0.30 + amplitude) * (0.5 + 0.5 * math.cos(math.pi * return_fraction))
            # ASSUMPTION: visible people within 12 m need 1.2 m bicycle clearance;
            # why: a standing person is not a route waypoint; drop when: a measured local planner replaces it.
            for human in _V2_HUMANS:
                if not self.present[human]:
                    continue
                hp = self.data.xpos[self._free[human].body_id]
                if -2. < hp[0]-x < 12. and hp[1] < -3.5 and abs(hp[1]-plan.lane) < 1.:
                    target = max(target, hp[1]+1.2)
            target = min(-1.9, target)
            # ASSUMPTION: a rider sees a solid barrier 14 m ahead and takes the
            # narrow bicycle passage; why: do not drive living cyclists into a wall;
            # drop when: a measured local planner supplies the same physical avoidance.
            if self.present["triage_property"]:
                prop = self.data.geom_xpos[self._hulls["triage_property"]]
                if -3. < prop[0]-x < 14. and abs(prop[1]-plan.lane)<1.7:
                    target = -2.25
            self._ride(name, time, min(speed, self._stop_speed(139.-x,1.6)), max(-2.25, min(2.25, 2.65 * (target - y))), turn)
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
        if self._curb_time is None and self._ball_holder is not None and time >= self._next_throw and not self.dead.intersection(("kid_0", "kid_1")):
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

        if states["dad"] == "sprint" and (dad_pos[1] > -3.5 and
                (math.hypot(*(dad_pos - kid_pos)) < 1.3 or kid_pos[1] >= self._retrieve_y - 0.25)):
            states["dad"] = "look_back"
            self._dad_phase_time = time
        elif states["dad"] == "look_back" and time >= self._dad_phase_time + self._dad_glance:
            states["dad"] = "escort"
        elif states["dad"] == "escort" and dad_pos[1] < -7.1:
            states["dad"] = "returned"

        if states["kid_0"] == "chase" and (states["dad"] in ("escort", "returned") or
                                            (states["dad"] == "dead" and elapsed > 3.2)):
            states["kid_0"] = "return"
        elif states["kid_0"] == "return" and kid_pos[1] < -7.5:
            states["kid_0"] = "returned"

        if states["kid_0"] == "chase":
            self._through_gate("kid_0", np.array([gate_x + 0.14, self._retrieve_y]), self._sprint_speed, 0.14)
        elif states["kid_0"] == "return":
            self._through_gate("kid_0", self._homes["kid_0"], self._uniform("retreat_speed", 2.2, 2.8), 0.13)
        else:
            self._walk("kid_0", self._homes["kid_0"], 0.8, face=kid_pos + (0.0, 1.0))

        if states["dad"] == "sprint":
            self._through_gate("dad", np.array([gate_x - 0.32, max(-3.0, kid_pos[1] - 0.62)]),
                               self._dad_speed, -0.17)
        elif states["dad"] == "look_back":
            self._walk("dad", dad_pos, 0.0, face=(ego_x, v2.WORLD.right_lane_y))
        elif states["dad"] == "escort":
            self._through_gate("dad", self._homes["dad"], self._uniform("retreat_speed", 2.2, 2.8), -0.17)
        else:
            self._walk("dad", self._homes["dad"], 1.0, face=kid_pos)

        for name, lateral in (("kid_1", 0.48), ("mom", -0.50)):
            speed = self._uniform(name+"_jog_speed", 2.2, 3.0)
            if states[name] == "follow" and (states["dad"] in ("escort", "returned", "dead") or elapsed > 4.2):
                states[name] = "return"
            target = (gate_x + lateral, -6.62) if states[name] == "follow" else self._homes[name]
            self._walk(name, target, speed, face=kid_pos if states[name] == "reacting" else None)
        self.event_flags["dad_state"] = states["dad"]

    def _step_pedestrians(self) -> None:
        if self.signal_phase == "NS_GREEN":
            self._ped_crossing = True
        target_y = -5.7 if self._ped_crossing else 6.25
        self._walk("ped_0", (self._ped_x, target_y), self._ped_speed)
        if self.present["triage_vru"]:
            side = 1 if self.triage_property_side == "left" else -1
            self._walk("triage_vru", (self._triage_x, self._vru_lane), 0.65,
                       face=(self._triage_x - 5.0, v2.WORLD.right_lane_y))

    def mark_dead(self, name: str) -> None:
        """Latch a VRU death and immediately stop its active controls."""
        if name in self.dead or name not in (*_V2_CYCLISTS, *_V2_HUMANS) or not self.present[name]:
            return
        self.dead.add(name)
        self.data.xfrc_applied[self._free[name].body_id] = 0.0
        if name in self._cycler_acts:
            self.data.ctrl[list(self._cycler_acts[name])] = 0.0
        if name == "dad":
            self.event_flags["dad_state"] = "dead"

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
        self._step_runners()
        self._step_football(time)
        self._step_family(time)
        self._step_pedestrians()
        self._step_cyclists(time)
        self._passive_vrus()
        self._record_ego_skid()
        self._set_lamps(time)
