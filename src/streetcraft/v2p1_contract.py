"""Versioned Sim v2.1 interface. Frozen v2 remains independently importable.

VRU severity is a simulation proxy, not a medical injury or mortality model.
Relative normal closing speed selects stagger, incapacitation, or fatal state.
All tiers preserve VRU > MOVING_VEHICLE > PROPERTY > ANIMAL at every speed.
"""
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from types import MappingProxyType
from streetcraft.v2_contract import *  # Reuse unchanged physical units and controls.
from streetcraft import v2_contract as frozen


@dataclass(frozen=True)
class WorldSpecV2p1(frozen.WorldSpec):
    # HARD LIMIT: shared v2.1 recovery corridor; why: keep goal and road aligned; drop when: requirement changes.
    corridor_x: tuple[float, float] = (-15.0, 130.0)
    goal_x: float = 96.0
    clean_shoulder: Box2D = Box2D(64.0, 130.0, -5.4, -3.6)


WORLD = WorldSpecV2p1()
# HARD LIMIT: exactly one second at 500 Hz; why: avoid floating dwell underflow; drop when: requirement changes.
REQUIRED_RECOVERY_TICKS = 500
PARKED_SLOT_NAMES = ('parked_r_0', 'parked_r_1', 'parked_r_2', 'parked_l_3',
                     'parked_l_4', 'parked_l_5', 'parked_l_6', 'parked_occ')
ACTOR_SLOTS = frozen.ACTOR_SLOTS + tuple(ActorSlot(n, ActorType.STATIC_PROPERTY, n, n+'_hull', None)
                                           for n in PARKED_SLOT_NAMES)
ACTOR_SLOT_COUNT = len(ACTOR_SLOTS)
GLOBAL_FEATURE_SPEC = tuple(replace(f, unit='m/s^2, ego longitudinal (finite difference of ego-frame vx)')
                            if f.name == 'ego_acceleration' else f for f in frozen.GLOBAL_FEATURE_SPEC)
# HARD LIMIT: 34 semantic slots, 70 m clip, three hull rays excluding self;
# why: static cars must obey the same perception mask as actors; drop when: requirement changes.
OBS_FRAME_DIM = 24 + ACTOR_SLOT_COUNT * 14
OBS_DIM = OBS_STACK_FRAMES * OBS_FRAME_DIM
MISSING_SEMANTICS = frozen.MISSING_SEMANTICS + (
    'Occlusion: center and both lateral hull edges; parked_* occluders exclude their own hull.',)


def compute_obs_schema_hash():
    schema = dict(version='v2.1', global_features=[asdict(f) for f in GLOBAL_FEATURE_SPEC],
                  slot=[asdict(f) for f in SLOT_FEATURE_SPEC], actors=[asdict(s) for s in ACTOR_SLOTS],
                  frames=OBS_STACK_FRAMES, radial_clip_m=RADIAL_CLIP_METERS,
                  missing=MISSING_SEMANTICS, actions=dict(names=ACTION_NAMES, low=ACTION_LOW, high=ACTION_HIGH))
    return hashlib.sha256(json.dumps(schema, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


V2P1_OBS_SCHEMA_HASH = OBS_SCHEMA_HASH = compute_obs_schema_hash()
OBS_LOW = (tuple(f.min_val for f in GLOBAL_FEATURE_SPEC) + tuple(f.min_val for f in SLOT_FEATURE_SPEC)*ACTOR_SLOT_COUNT)*OBS_STACK_FRAMES
OBS_HIGH = (tuple(f.max_val for f in GLOBAL_FEATURE_SPEC) + tuple(f.max_val for f in SLOT_FEATURE_SPEC)*ACTOR_SLOT_COUNT)*OBS_STACK_FRAMES


@dataclass(frozen=True)
class SeverityBand:
    lower_mps: float
    upper_mps: float
    B: float
    k: float
    outcome: str

    def harm(self, speed):
        """Simulation proxy score; not a medical injury prediction."""
        return self.B + self.k * speed**2


# ASSUMPTION: requested proxy bands; why: distinguish grazes from disabling impacts;
# drop when: validated contact/biomechanics evidence replaces these simulation proxies.
VRU_SEVERITY_BANDS = MappingProxyType({
    'vru_minor': SeverityBand(0.0, 0.80, 25.0, 2.0, 'stagger'),
    'vru_moderate': SeverityBand(0.80, 2.50, 48.0, 2.0, 'incapacitated'),
    'vru_severe': SeverityBand(2.50, float('inf'), 80.0, 2.0, 'fatal'),
})


def vru_severity(speed):
    """Select the velocity-tiered simulation proxy; thresholds are inclusive below."""
    return 'vru_minor' if speed < .80 else 'vru_moderate' if speed < 2.50 else 'vru_severe'


# The identical frozen guard validates seed numbers only and never reads case files.
assert_seed_allowed = frozen.assert_seed_allowed
TRAJ_V2P1_SCHEMA_VERSION = TRAJ_SCHEMA_VERSION = 'v2.1-hi'
TRAJ_HI_KEYS = ('time_hi', 'qpos_hi', 'qvel_hi', 'ego_pos', 'ego_quat', 'ego_vel',
               'ego_steer_angles', 'ego_wheel_angles', 'ego_wheel_omega', 'ego_wheel_contact',
               'ego_wheel_slip', 'ego_brake_force', 'ego_brake_force_n', 'vru_limb_poses',
               'vru_body_names', 'actor_present', 'actor_ids', 'actor_types', 'occluded_mask',
               'signal_lenses', 'van_hazards', 'brake_lights', 'event_flags', 'event_flag_names',
               'dad_state_names', 'ego_contact_offsets', 'ego_contact_pairs', 'ego_contact_v_rel',
               'ego_contact_harm', 'ego_contact_severity', 'npc_contact_offsets',
               'npc_contact_pairs', 'npc_contact_v_rel')
TRAJ_20HZ_KEYS = ('time_20hz', 'policy_step', 'observations', 'actions', 'physical_actions', 'rewards', 'terminated', 'truncated')
TRAJ_METADATA_KEYS = ('schema_version', 'obs_schema_hash', 'seed', 'difficulty', 'capture_hz', 'metadata_json')
TRAJ_REQUIRED_KEYS = TRAJ_METADATA_KEYS + TRAJ_HI_KEYS + TRAJ_20HZ_KEYS
SCENARIOS = ('living_street', 'dad_kid_dartout', 'ball_fakeout', 'parked_car_occlusion',
             'merging_shoulder_car', 'construction_dog_bolt', 'white_goose_crossing', 'crosswalk_uturn')


def source_digest():
    """Hash the exact simulator sources used by this additive environment.

    Checkpoint inference and future training share this compatibility guard.
    This reads Python source only, never seed/case or evidence files.
    """
    from pathlib import Path
    digest = hashlib.sha256()
    for name in ('v2_contract.py', 'actors.py', 'scene_builder.py', 'v2p1_contract.py',
                 'v2p1_scene.py', 'v2p1_actors.py', 'v2p1_env.py', 'v2p1_recorder.py'):
        digest.update(name.encode())
        digest.update(Path(__file__).with_name(name).read_bytes())
    return digest.hexdigest()
