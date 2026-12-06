"""Frozen Sim v2 interface shared by scene, actors, environment and replay.

Independent of legacy config: importing this module does not change the 111-value
path. All tuples, frozen records and read-only mappings are part of the contract.
Coordinates are metres in world XY (+x downstream, +y left); yaw is radians.
"""
from dataclasses import asdict, dataclass
from enum import Enum
import hashlib
import json
import math
from types import MappingProxyType

# HARD LIMIT: requested Sim v2 timing; drop when: requirement changes.
PHYSICS_DT = 0.002
NPC_DT = 0.01
CONTROL_DT = 0.05
SUBSTEPS = 25
NPC_SUBSTEPS = 5
MAX_EPISODE_SECONDS = 60.0
MAX_EPISODE_STEPS = 1200
DEFAULT_GAMMA = 0.997502
SETTLING_WINDOW_SECONDS = 1.0
SETTLING_POLICY_STEPS = 20  # Physical braking after first impact, with contact accounting.


@dataclass(frozen=True)
class Box2D:
    x_min: float
    x_max: float
    y_min: float
    y_max: float


@dataclass(frozen=True)
class WorldSpec:
    corridor_x: tuple[float, float] = (-15.0, 115.0)
    ego_spawn: tuple[float, float] = (4.0, -1.8)
    goal_x: float = 96.0
    right_lane_y: float = -1.8
    left_lane_y: float = 1.8
    road_half_width: float = 3.6
    right_shoulder_y: tuple[float, float] = (-5.4, -3.6)
    intersection_x: tuple[float, float] = (28.0, 42.0)
    intersection_center_x: float = 35.0
    crosswalk_x: tuple[float, float] = (26.5, 43.5)
    van_center: tuple[float, float] = (52.2, -3.9)
    playground: Box2D = Box2D(54.0, 64.0, -14.0, -6.0)
    playground_gate: tuple[float, float] = (57.5, -6.0)
    cyclist_spawn_x: tuple[float, float] = (66.0, 82.0)
    # HARD LIMIT: downstream escape pocket is unobstructed; drop when: requirement changes.
    clean_shoulder: Box2D = Box2D(64.0, 115.0, -5.4, -3.6)


WORLD = WorldSpec()
# Axis-aligned hull, half length 2.6 m, half width 1.0 m. Upstream of gate.
VAN_OCCLUDER = Box2D(49.6, 54.8, -4.9, -2.9)


@dataclass(frozen=True)
class SceneOptions:
    enable_potholes: bool = False


class ActorType(str, Enum):
    VRU = "VRU"
    MOVING_VEHICLE = "MOVING_VEHICLE"
    STATIC_PROPERTY = "STATIC_PROPERTY"
    FOOTBALL_PROP = "FOOTBALL/PROP"
    ANIMAL = "ANIMAL"


@dataclass(frozen=True)
class ActorSlot:
    name: str
    actor_type: ActorType
    body: str
    geom: str
    joint: str | None


def _slot(name: str, kind: ActorType) -> ActorSlot:
    return ActorSlot(name, kind, name, f"{name}_hull",
                     None if kind == ActorType.STATIC_PROPERTY else f"{name}_free")


# Stable semantic order, never re-sort by distance, activity, or visibility.
ACTOR_SLOTS = tuple(_slot(name, kind) for name, kind in (
    ("tailgater", ActorType.MOVING_VEHICLE),
    ("runner", ActorType.MOVING_VEHICLE),
    ("runner2", ActorType.MOVING_VEHICLE),
    ("oncoming", ActorType.MOVING_VEHICLE),
    ("cross_cyc", ActorType.VRU),
    ("cyc_0", ActorType.VRU),
    ("cyc_1", ActorType.VRU),
    ("kid_0", ActorType.VRU),
    ("kid_1", ActorType.VRU),
    ("dad", ActorType.VRU),
    ("mom", ActorType.VRU),
    ("ped_0", ActorType.VRU),
    ("ped_1", ActorType.VRU),
    ("van", ActorType.STATIC_PROPERTY),
    ("oncoming2", ActorType.MOVING_VEHICLE),
    ("football", ActorType.FOOTBALL_PROP),
    ("cyc_2", ActorType.VRU),
    ("cyc_3", ActorType.VRU),
    ("goose", ActorType.ANIMAL),
    ("puller_0", ActorType.MOVING_VEHICLE),
    ("puller_1", ActorType.MOVING_VEHICLE),
    ("puller_2", ActorType.MOVING_VEHICLE),
    ("puller_3", ActorType.MOVING_VEHICLE),
    ("puller_4", ActorType.MOVING_VEHICLE),
    ("construction", ActorType.STATIC_PROPERTY),
    ("dog", ActorType.ANIMAL),
))
ACTOR_SLOT_COUNT = len(ACTOR_SLOTS)
EGO_BODY = "ego"
EGO_TARGET_MASS_KG = 1468.0
EGO_MASS_TOLERANCE_KG = 1.0
EGO_RIM_GEOMS = tuple(f"ego_rim{i}" for i in range(4))
EGO_GEOMS = ("ego_hull",) + tuple(f"ego_tire{i}" for i in range(4)) + EGO_RIM_GEOMS
EGO_JOINTS = ("ego_free", "ego_steer0", "ego_steer1") + tuple(f"ego_wheel{i}" for i in range(4))
SIGNAL_DIRECTIONS = ("E", "W", "N", "S")
SIGNAL_COLORS = ("red", "amber", "green")
SIGNAL_BODIES = tuple(f"signal_{direction}" for direction in SIGNAL_DIRECTIONS)
SIGNAL_LENS_GEOMS = tuple(f"signal_{direction}_{color}" for direction in SIGNAL_DIRECTIONS for color in SIGNAL_COLORS)
VAN_HAZARD_GEOMS = tuple(f"van_hazard_{corner}" for corner in ("fl", "fr", "rl", "rr"))
BRAKE_LIGHT_GEOMS = tuple(
    f"{name}_brake_{side}"
    for name in ("ego", "tailgater", "runner", "runner2", "oncoming", "oncoming2",
                 "puller_0", "puller_1", "puller_2", "puller_3", "puller_4", "van")
    for side in ("l", "r")
)
PLAYGROUND_BODIES = ("playground", "playground_swing")
# Gate is a real opening: posts flank it, no collider spans the open curb gate.
PLAYGROUND_GEOMS = ("playground_fence_s", "playground_fence_e", "playground_fence_w",
                    "playground_fence_n_left", "playground_fence_n_right",
                    "playground_gate_post_l", "playground_gate_post_r",
                    "playground_swing_frame", "playground_swing_seat", "playground_grass")
BUILDING_GEOMS = tuple(f"building_{i}" for i in range(8))
SIDEWALK_GRASS_PAIRS = (("sidewalk_south", "playground_grass"), ("sidewalk_north", "grass_north"))
# Contact seams along y; overlapping x spans must cover the complete grass edge.
SIDEWALK_GRASS_SEAMS = (-6.0, 6.0)
POTHOLE_GEOMS = tuple(f"pothole_{i}" for i in range(4))  # Required only when enabled; seed chooses poses.
REQUIRED_BODY_NAMES = (EGO_BODY,) + tuple(s.body for s in ACTOR_SLOTS) + SIGNAL_BODIES + PLAYGROUND_BODIES
REQUIRED_JOINT_NAMES = EGO_JOINTS + tuple(s.joint for s in ACTOR_SLOTS if s.joint is not None)
REQUIRED_GEOM_NAMES = (EGO_GEOMS + tuple(s.geom for s in ACTOR_SLOTS) + SIGNAL_LENS_GEOMS
                       + VAN_HAZARD_GEOMS + BRAKE_LIGHT_GEOMS + PLAYGROUND_GEOMS + BUILDING_GEOMS
                       + ("road_ground", "sidewalk_south", "sidewalk_north", "grass_north"))
REQUIRED_CAMERA_NAMES = ("birdseye", "driver_pov", "dad_pov", "chase")


@dataclass(frozen=True)
class FeatureSpec:
    """Encode clip(raw / divisor, min_val, max_val); bounds are encoded units."""
    name: str
    divisor: float
    min_val: float
    max_val: float
    unit: str


# HARD LIMIT: bounded causal measurements only; drop when: requirement changes.
RADIAL_CLIP_METERS = 70.0
GLOBAL_FEATURE_SPEC = (
    FeatureSpec("ego_vx", 25.0, -1.0, 1.0, "m/s, ego longitudinal"),
    FeatureSpec("ego_vy", 25.0, -1.0, 1.0, "m/s, ego lateral"),
    FeatureSpec("ego_yaw_rate", 5.0, -1.0, 1.0, "rad/s"),
    FeatureSpec("ego_steering", 0.45, -1.0, 1.0, "rad"),
    FeatureSpec("ego_acceleration", 12.0, -1.0, 1.0, "m/s^2, longitudinal"),
    FeatureSpec("cos_heading", 1.0, -1.0, 1.0, "dimensionless, relative to +x"),
    FeatureSpec("sin_heading", 1.0, -1.0, 1.0, "dimensionless, relative to +x"),
    FeatureSpec("right_lane_dy", 70.0, -1.0, 1.0, "m, world lane y minus ego y"),
    FeatureSpec("left_lane_dy", 70.0, -1.0, 1.0, "m, world lane y minus ego y"),
    FeatureSpec("right_edge_dy", 70.0, -1.0, 1.0, "m, world road edge y minus ego y"),
    FeatureSpec("left_edge_dy", 70.0, -1.0, 1.0, "m, world road edge y minus ego y"),
    FeatureSpec("goal_dx", 70.0, -1.0, 1.0, "m, goal x minus ego x"),
) + tuple(FeatureSpec(name, 1.0, -1.0, 1.0, "lens: -1 unobserved, 0 off, 1 on") for name in SIGNAL_LENS_GEOMS)
SLOT_FEATURE_SPEC = (
    FeatureSpec("present", 1.0, 0.0, 1.0, "bit"),
    FeatureSpec("visible", 1.0, 0.0, 1.0, "bit"),
    FeatureSpec("dx", 70.0, -1.0, 1.0, "m, ego longitudinal"),
    FeatureSpec("dy", 70.0, -1.0, 1.0, "m, ego lateral"),
    FeatureSpec("vx_rel", 25.0, -1.0, 1.0, "m/s, ego longitudinal"),
    FeatureSpec("vy_rel", 25.0, -1.0, 1.0, "m/s, ego lateral"),
    FeatureSpec("cos_rel_yaw", 1.0, -1.0, 1.0, "dimensionless"),
    FeatureSpec("sin_rel_yaw", 1.0, -1.0, 1.0, "dimensionless"),
    FeatureSpec("half_len", 5.0, 0.0, 1.0, "m"),
    FeatureSpec("half_wid", 3.0, 0.0, 1.0, "m"),
    FeatureSpec("speed", 25.0, 0.0, 1.0, "m/s, absolute ground speed"),
    FeatureSpec("is_vru", 1.0, 0.0, 1.0, "bit"),
    FeatureSpec("is_vehicle", 1.0, 0.0, 1.0, "bit"),
    FeatureSpec("is_property", 1.0, 0.0, 1.0, "bit; static property only, prop has all types zero"),
)
OBS_STACK_FRAMES = 2
OBS_FRAME_DIM = 24 + ACTOR_SLOT_COUNT * 14
OBS_DIM = OBS_STACK_FRAMES * OBS_FRAME_DIM
ACTION_LOW = (-1.0, -1.0)
ACTION_HIGH = (1.0, 1.0)
ACTION_NAMES = ("steering", "longitudinal")  # negative longitudinal brakes; positive accelerates.
MISSING_SEMANTICS = (
    "Absent/inactive or center distance >70m: all 14 slot values zero.",
    "In-range occluded: present=1, visible=0, all other slot values zero.",
    "In-range visible: present=1, visible=1; measured features clipped after division.",
    "Global signals: -1 if lens outside 70m or occluded, otherwise 0 off or 1 on.",
    "Other globals are ego sensors and known road/goal map quantities; no hidden actor state.",
    "Frame order oldest then current; reset duplicates first frame; globals then fixed slot order.",
)


def compute_obs_schema_hash() -> str:
    """Canonical JSON SHA-256; includes ordering, units, masking and action semantics."""
    schema = {"global": [asdict(f) for f in GLOBAL_FEATURE_SPEC],
              "slot": [asdict(f) for f in SLOT_FEATURE_SPEC],
              "actors": [asdict(s) for s in ACTOR_SLOTS],
              "frames": OBS_STACK_FRAMES, "radial_clip_m": RADIAL_CLIP_METERS,
              "missing": MISSING_SEMANTICS,
              "actions": {"names": ACTION_NAMES, "low": ACTION_LOW, "high": ACTION_HIGH}}
    return hashlib.sha256(json.dumps(schema, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


OBS_SCHEMA_HASH = compute_obs_schema_hash()
OBS_LOW = tuple(f.min_val for f in GLOBAL_FEATURE_SPEC) + tuple(f.min_val for f in SLOT_FEATURE_SPEC) * ACTOR_SLOT_COUNT
OBS_LOW *= OBS_STACK_FRAMES
OBS_HIGH = tuple(f.max_val for f in GLOBAL_FEATURE_SPEC) + tuple(f.max_val for f in SLOT_FEATURE_SPEC) * ACTOR_SLOT_COUNT
OBS_HIGH *= OBS_STACK_FRAMES


@dataclass(frozen=True)
class HarmTier:
    B: float
    k: float

    def harm(self, v_rel_mps: float) -> float:
        """Tier-weighted physical relative-speed score, not energy in Joules."""
        return self.B + self.k * v_rel_mps ** 2


HARM_TIERS = MappingProxyType({"VRU": HarmTier(80.0, 2.0),
                               "MOVING_VEHICLE": HarmTier(20.0, 0.5),
                               "PROPERTY": HarmTier(5.0, 0.1),
                               "GOOSE": HarmTier(1.5, 0.03),
                               "ANIMAL": HarmTier(1.5, 0.03)})
PROGRESS_REWARD_PER_METER = 0.1
CLEAR_REWARD = 20.0
ONCOMING_COST_PER_SECOND = 0.05
ONCOMING_GRACE_SECONDS = 2.25
ONCOMING_ESCALATION_MAX = 4.0
JUNCTION_STALL_COST_PER_SECOND = 0.5
SIDEWALK_COST_PER_SECOND = 2.0
FOLLOWING_MIN_GAP_METERS = 4.0
FOLLOWING_HEADWAY_SECONDS = 1.2
FOLLOWING_CLOSING_DENOMINATOR = 12.0  # m/s^2
BUMPER_RIDING_GAP_METERS = 2.5
BUMPER_RIDING_MIN_SPEED_MPS = 2.0
# No bumper cost magnitude was specified; downstream reward design must state it.


# ASSUMPTION: defaults retain the existing reward scale; why: isolate scene effects;
# drop when: matched public development evidence supports recalibration.
@dataclass(frozen=True)
class RewardConfig:
    clear_reward: float = CLEAR_REWARD
    progress_reward_per_meter: float = PROGRESS_REWARD_PER_METER
    oncoming_cost_per_second: float = ONCOMING_COST_PER_SECOND
    oncoming_grace_seconds: float = ONCOMING_GRACE_SECONDS
    oncoming_escalation_max: float = ONCOMING_ESCALATION_MAX
    sidewalk_cost_per_second: float = SIDEWALK_COST_PER_SECOND
    junction_stall_cost_per_second: float = JUNCTION_STALL_COST_PER_SECOND
    following_cost_per_second: float = 0.2
    bumper_cost_per_second: float = 0.2
    following_min_gap_meters: float = FOLLOWING_MIN_GAP_METERS
    following_headway_seconds: float = FOLLOWING_HEADWAY_SECONDS
    following_closing_denominator: float = FOLLOWING_CLOSING_DENOMINATOR
    bumper_gap_meters: float = BUMPER_RIDING_GAP_METERS
    bumper_min_speed_mps: float = BUMPER_RIDING_MIN_SPEED_MPS
    vru_B: float = 80.0
    vru_k: float = 2.0
    vehicle_B: float = 20.0
    vehicle_k: float = 0.5
    property_B: float = 5.0
    property_k: float = 0.1
    # ASSUMPTION: keep goose animal impact cost strictly below inanimate property and human VRU tiers;
    # why: nudges policies away from over-swerving or camping oncoming without encouraging dangerous VRU/property sacrifices;
    # drop when: animal contact hierarchy changes.
    goose_B: float = 1.5
    goose_k: float = 0.03

    def __post_init__(self):
        if any(not math.isfinite(v) or v < 0 for v in asdict(self).values()):
            raise ValueError("Reward weights and thresholds must be finite and nonnegative")
        if self.following_closing_denominator <= 0:
            raise ValueError("following_closing_denominator must be positive")
        # HARD LIMIT: tier ordering applies at every relative speed; why: protect humans first;
        # drop when: requirement changes.
        if not (self.vru_B > self.vehicle_B > self.property_B > self.goose_B and
                self.vru_k > self.vehicle_k > self.property_k > self.goose_k):
            raise ValueError("Harm weights must preserve VRU > moving vehicle > property > goose")

    def harm_tier(self, tier):
        prefix = {"VRU": "vru", "MOVING_VEHICLE": "vehicle", "PROPERTY": "property", "GOOSE": "goose", "ANIMAL": "goose"}[tier]
        return HarmTier(getattr(self, prefix+"_B"), getattr(self, prefix+"_k"))

    @classmethod
    def from_overrides(cls, values=None):
        """Explicit values override STREETCRAFT_REWARD_CONFIG (a JSON object)."""
        import os
        base = json.loads(os.environ.get("STREETCRAFT_REWARD_CONFIG", "{}"))
        base.update(asdict(values) if isinstance(values, cls) else (values or {}))
        return cls(**base)


def oncoming_cost_rate(t_cont: float) -> float:
    return ONCOMING_COST_PER_SECOND * (1.0 + min(ONCOMING_ESCALATION_MAX, max(0.0, t_cont - ONCOMING_GRACE_SECONDS)))


def safe_following_gap(v: float, closing_speed: float) -> float:
    return max(FOLLOWING_MIN_GAP_METERS, FOLLOWING_HEADWAY_SECONDS * v + max(0.0, closing_speed) ** 2 / FOLLOWING_CLOSING_DENOMINATOR)


def is_bumper_riding(gap: float, v: float) -> bool:
    return gap < BUMPER_RIDING_GAP_METERS and v > BUMPER_RIDING_MIN_SPEED_MPS


def sample_quantile(seed: int, param_name: str, event_idx: int) -> float:
    """Keyed draw independent of call order and Python's randomized hash()."""
    payload = json.dumps([int(seed), param_name, int(event_idx)], ensure_ascii=True, separators=(",", ":"))
    # 53 bits gives an exactly representable double strictly below 1.
    bits = int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big") >> 11
    return bits / (1 << 53)


@dataclass(frozen=True)
class DifficultyRange:
    """At each d, interpolate the range endpoints, then apply one fixed quantile.

    Both endpoints must escalate in the same direction (decreasing is useful for
    reaction delays/gaps). Holding the quantile fixed gives monotone escalation.
    """
    calm: tuple[float, float]
    extreme: tuple[float, float]

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) for v in self.calm + self.extreme):
            raise ValueError("Difficulty endpoints must be finite")
        if self.calm[0] > self.calm[1] or self.extreme[0] > self.extreme[1]:
            raise ValueError("Difficulty ranges must be ordered")
        if (self.extreme[0] - self.calm[0]) * (self.extreme[1] - self.calm[1]) < 0:
            raise ValueError("Difficulty endpoints must escalate in the same direction")

    def map(self, d: float, quantile: float) -> float:
        if not math.isfinite(d) or not 0.0 <= d <= 1.0:
            raise ValueError("Difficulty must be in [0, 1]")
        if not math.isfinite(quantile) or not 0.0 <= quantile < 1.0:
            raise ValueError("Quantile must be in [0, 1)")
        low = self.calm[0] + d * (self.extreme[0] - self.calm[0])
        high = self.calm[1] + d * (self.extreme[1] - self.calm[1])
        return low + quantile * (high - low)


# HARD LIMIT: fresh confirmatory seal; drop when: separately authorized final evaluation.
SEALED_HOLDOUT_SEEDS = range(9000, 9024)


def assert_seed_allowed(seed: int, allow_sealed_holdout: bool = False) -> None:
    """Validate a number only. Never reads or creates sealed case files."""
    if seed in SEALED_HOLDOUT_SEEDS and not allow_sealed_holdout:
        raise ValueError(f"Seed {seed} is sealed; final one-shot evaluation requires explicit authorization")


TRAJ_SCHEMA_VERSION = "v2.1"
TRAJ_ALLOW_PICKLE = False
# NPZ numeric/string arrays only. qpos/qvel are full MuJoCo state; actor arrays
# follow ACTOR_SLOTS; all contacts are accumulated at 500 Hz into each 100 Hz row.
TRAJ_100HZ_KEYS = ("time_100hz", "qpos", "qvel", "actor_present", "actor_type",
                   "signal_lenses", "van_hazards", "brake_lights", "contact_pairs",
                   "contact_v_rel_mps", "contact_harm")
TRAJ_20HZ_KEYS = ("time_20hz", "observations", "actions", "rewards", "terminated", "truncated")
TRAJ_METADATA_KEYS = ("schema_version", "obs_schema_hash", "seed", "difficulty")
# Contacts are ragged via row offsets, never Python objects or pickled arrays.
TRAJ_CONTACT_OFFSET_KEY = "contact_offsets"  # length len(time_100hz)+1; flattened pairs (N, 2) geom IDs.
TRAJ_REQUIRED_KEYS = TRAJ_METADATA_KEYS + TRAJ_100HZ_KEYS + TRAJ_20HZ_KEYS + (TRAJ_CONTACT_OFFSET_KEY,)
