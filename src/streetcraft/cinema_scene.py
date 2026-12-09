"""World-space Cinema rendering of one immutable Sim v2 trajectory."""

import json
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from streetcraft import v2_contract as c
from streetcraft.cinema_meshes import build_cinema_scene_xml
from streetcraft.scene_builder import build_v2_scene_xml

CAMERAS = ("birdseye", "driver_pov", "dad_pov", "chase", "director")


@dataclass(frozen=True)
class RenderMode:
    """Offscreen MuJoCo and FFmpeg settings for a rendering performance preset."""

    shadowsize: int
    offsamples: int
    shadows: bool
    reflections: bool
    rearview: bool
    max_render_size: tuple[int, int] | None
    ffmpeg_preset: str
    ffmpeg_crf: int


# ASSUMPTION: three presets trade off shadows/MSAA/rearview/FFmpeg speed cleanly while keeping
# full HUD, Q-fan, rays, and Art-of-Rally geometry; why: default fast previews without blocking
# iteration or headless CPU GL; drop when: hardware-accelerated pipelines supersede CPU/offscreen trade-offs.
RENDER_MODES = MappingProxyType(
    {
        "fast": RenderMode(
            shadowsize=512,
            offsamples=0,
            shadows=False,
            reflections=False,
            rearview=False,
            max_render_size=(480, 270),
            ffmpeg_preset="ultrafast",
            ffmpeg_crf=23,
        ),
        "balanced": RenderMode(
            shadowsize=2048,
            offsamples=2,
            shadows=True,
            reflections=False,
            rearview=True,
            max_render_size=(640, 360),
            ffmpeg_preset="fast",
            ffmpeg_crf=20,
        ),
        "quality": RenderMode(
            shadowsize=4096,
            offsamples=4,
            shadows=True,
            reflections=True,
            rearview=True,
            max_render_size=None,
            ffmpeg_preset="slow",
            ffmpeg_crf=17,
        ),
    }
)


def resolve_render_mode(mode: str) -> RenderMode:
    if mode not in RENDER_MODES:
        raise ValueError(f"Unknown render mode {mode!r}; expected one of {tuple(RENDER_MODES)}")
    return RENDER_MODES[mode]


def _resolve_render_size(width: int, height: int, mode: str) -> tuple[int, int]:
    if mode == "quality":
        return width, height
    if mode == "balanced":
        if width >= 1280 and width % 2 == 0 and height % 2 == 0:
            return 640, 360
        if width > 640:
            return 480, 270
        return width, height
    # fast mode caps internal GL buffer at 480x270 (preserving aspect ratio).
    max_w, max_h = RENDER_MODES["fast"].max_render_size
    if width <= max_w and height <= max_h:
        return width, height
    scale = min(max_w / width, max_h / height)
    rw = max(2, (int(round(width * scale)) // 2) * 2)
    rh = max(2, (int(round(height * scale)) // 2) * 2)
    return rw, rh
# The critic expects Gym actions. Recorded steering and acceleration use rad and m/s².
FAN_STEER = np.linspace(-1, 1, 7, dtype=np.float32)
FAN_DRIVE = (-1.0, 0.0, 1.0)
FAN_ACTIONS = np.array([(s, a) for a in FAN_DRIVE for s in FAN_STEER], np.float32)

_CAR_NAMES = (
    "ego",
    "tailgater",
    "runner",
    "runner2",
    "oncoming",
    "oncoming2",
    "puller_0",
    "puller_1",
    "puller_2",
    "puller_3",
    "puller_4",
)
_CYC_NAMES = ("cross_cyc", "cyc_0", "cyc_1", "cyc_2", "cyc_3")
_PEOPLE_VRU = ("dad", "mom", "kid_0", "kid_1", "ped_0", "ped_1")


def _rotate_about_pivot(model, base_pos, base_quat, gid, pivot, q):
    """Rotate one mesh/capsule geom around an explicit anatomical pivot point."""
    model.geom_pos[gid] = pivot + rotate(q, base_pos[gid] - pivot)
    model.geom_quat[gid] = mul_quat(q, base_quat[gid])


class ReplayGait:
    """Visual limb, tail, wing, action-pose, and construction motion; never runs in RL."""

    def __init__(self, model):
        self.model = model
        self.base_pos = model.geom_pos.copy()
        self.base_quat = model.geom_quat.copy()
        self.base_rgba = model.geom_rgba.copy()
        self.people = [
            s.name
            for s in c.ACTOR_SLOTS
            if (s.actor_type in (c.ActorType.VRU, c.ActorType.ANIMAL) or s.name == "goose")
            and s.name not in _CYC_NAMES
        ]
        self.jack_ids = [
            model.geom(g).id
            for g in (
                "const_jackhammer_body",
                "const_jackhammer_bit",
                "const_jackhammer_bar",
                "const_worker_torso",
                "const_worker_head",
                "const_worker_hat",
            )
        ]
        self.manager_arms = model.geom("const_manager_arms").id
        self.goose_wings = (model.geom("goose_wing_l_mesh").id, model.geom("goose_wing_r_mesh").id)
        self.dog_tail = model.geom("dog_tail_mesh").id
        self.dog_legs = (
            ("dog_leg_l_visual", 1.0),
            ("dog_leg_r_visual", -1.0),
            ("dog_shoe_l_visual", -1.0),
            ("dog_shoe_r_visual", 1.0),
        )
        self.bystander_geoms = {}
        for who in ("mom", "kid_1", "ped_0", "ped_1"):
            prefix = who + "_"
            self.bystander_geoms[who] = [
                g
                for g in range(model.ngeom)
                if (model.geom(g).name or "").startswith(prefix)
                and not (model.geom(g).name or "").endswith("_hull")
                and "_leg_" not in (model.geom(g).name or "")
                and "_shoe_" not in (model.geom(g).name or "")
            ]

        self.limb_pivots = {}
        for name in self.people:
            for side in ("l", "r"):
                leg = model.geom(f"{name}_leg_{side}_visual").id
                shoe = model.geom(f"{name}_shoe_{side}_visual").id
                pivot_z = float(self.base_pos[leg, 2] + model.geom_size[leg, 2])
                if name in ("goose", "dog"):
                    pivot = np.array([self.base_pos[leg, 0], self.base_pos[leg, 1], pivot_z])
                else:
                    pivot = np.array([self.base_pos[leg, 0], self.base_pos[leg, 1], max(0.76, pivot_z)])
                self.limb_pivots[leg] = pivot
                self.limb_pivots[shoe] = pivot
                model.geom_sameframe[leg] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE
                model.geom_sameframe[shoe] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE

        self.pose_groups = {
            "dad_base": [model.geom(n).id for n in ("dad_torso_base", "dad_arms_base")],
            "dad_head_base": [model.geom(n).id for n in ("dad_head_base", "dad_hair_base")],
            "dad_sprint": [model.geom(n).id for n in ("dad_sprint_torso", "dad_sprint_arms")],
            "dad_grab": [model.geom("dad_grab_arms").id],
            "dad_lookback": [model.geom(n).id for n in ("dad_head_lookback", "dad_hair_lookback")],
            "kid_0_base": [model.geom(n).id for n in ("kid_0_torso_base", "kid_0_arms_base")],
            "kid_0_grab": [model.geom(n).id for n in ("kid_0_grab_torso", "kid_0_grab_arms")],
            "ped_0_base": [model.geom(n).id for n in ("ped_0_torso_base", "ped_0_arms_base", "ped_0_head_base", "ped_0_hair_base")],
            "ped_0_startled": [model.geom(n).id for n in ("ped_0_startled_torso", "ped_0_startled_arms", "ped_0_startled_head", "ped_0_startled_hair")],
            "ped_1_base": [model.geom(n).id for n in ("ped_1_torso_base", "ped_1_arms_base", "ped_1_head_base", "ped_1_hair_base")],
            "ped_1_startled": [model.geom(n).id for n in ("ped_1_startled_torso", "ped_1_startled_arms", "ped_1_startled_head", "ped_1_startled_hair")],
        }
        self.uturn_prop_body = model.body("cinema_uturn_props").id
        self.uturn_prop_geoms = [
            model.geom(n).id for n in ("uturn_phone_body", "uturn_phone_screen", "uturn_coffee_body", "uturn_coffee_lid")
        ]
        for gid in (
            *self.jack_ids,
            self.manager_arms,
            *self.goose_wings,
            self.dog_tail,
            *(g for ids in self.bystander_geoms.values() for g in ids),
        ):
            model.geom_sameframe[gid] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE

    def _set_group_alpha(self, group_key, visible):
        alpha = 1.0 if visible else 0.0
        for gid in self.pose_groups[group_key]:
            self.model.geom_rgba[gid, 3] = alpha

    def apply(
        self,
        data,
        *,
        dad_state="watch",
        dad_grab=False,
        ped_uturn=False,
        goose_quack=False,
        dog_bark=False,
        const_active=True,
        ego_xy=None,
        ego_speed=0.0,
    ):
        self.model.geom_pos[:] = self.base_pos
        self.model.geom_quat[:] = self.base_quat

        # Construction jackhammer oscillation & manager startled reaction when dog bolts.
        if const_active:
            bounce = 0.024 * math.sin(data.time * 48.0)
            for gid in self.jack_ids:
                self.model.geom_pos[gid, 2] += bounce
        if dog_bark:
            wave = 0.55 * math.sin(data.time * 14.0)
            q_wave = np.array([math.cos(0.5 * wave), 0.0, -math.sin(0.5 * wave), 0.0])
            _rotate_about_pivot(self.model, self.base_pos, self.base_quat, self.manager_arms, np.array([-0.1, 0.0, 1.38]), q_wave)
            self.model.geom_pos[self.manager_arms, 2] += 0.14

        # Action pose visibility swaps (strictly visual alphas, zero physics changes).
        is_sprint = dad_state == "sprint" and not dad_grab
        is_look = dad_state == "look_back"
        self._set_group_alpha("dad_base", not (is_sprint or dad_grab))
        self._set_group_alpha("dad_sprint", is_sprint)
        self._set_group_alpha("dad_grab", dad_grab)
        if dad_grab:
            self.model.geom_rgba[self.pose_groups["dad_base"][0], 3] = 1.0
        self._set_group_alpha("dad_head_base", not is_look)
        self._set_group_alpha("dad_lookback", is_look)
        self._set_group_alpha("kid_0_base", not dad_grab)
        self._set_group_alpha("kid_0_grab", dad_grab)

        # Startled U-turn pedestrian pose + dropped phone/coffee beside the active ped.
        show_ped0_uturn = False
        show_ped1_uturn = False
        if ped_uturn:
            d0 = abs(data.qpos[self.model.joint("ped_0_free").qposadr[0]] - (ego_xy[0] if ego_xy is not None else 36.0))
            d1 = abs(data.qpos[self.model.joint("ped_1_free").qposadr[0]] - (ego_xy[0] if ego_xy is not None else 36.0))
            show_ped0_uturn = d0 <= d1
            show_ped1_uturn = not show_ped0_uturn
        self._set_group_alpha("ped_0_base", not show_ped0_uturn)
        self._set_group_alpha("ped_0_startled", show_ped0_uturn)
        self._set_group_alpha("ped_1_base", not show_ped1_uturn)
        self._set_group_alpha("ped_1_startled", show_ped1_uturn)
        if show_ped0_uturn or show_ped1_uturn:
            pname = "ped_0" if show_ped0_uturn else "ped_1"
            p_adr = self.model.joint(pname + "_free").qposadr[0]
            px, py = float(data.qpos[p_adr]), float(data.qpos[p_adr + 1])
            self.model.body_pos[self.uturn_prop_body] = np.array([px + 0.45, py + 0.35, 0.04])
            for gid in self.uturn_prop_geoms:
                self.model.geom_rgba[gid, 3] = 1.0
        else:
            for gid in self.uturn_prop_geoms:
                self.model.geom_rgba[gid, 3] = 0.0

        # Leg gaits (humans bipedal around true hip socket, dog 4-leg trot + tail wag, goose wings).
        for name in self.people:
            j = self.model.joint(name + "_free").id
            q, d = self.model.jnt_qposadr[j], self.model.jnt_dofadr[j]
            speed = float(np.linalg.norm(data.qvel[d : d + 2]))
            upright = abs(data.qpos[q + 4]) + abs(data.qpos[q + 5]) < 0.35
            if name == "dog":
                angle = min(0.55, 0.28 * speed) * math.sin(data.time * (9.0 + min(speed, 6.0))) if upright else 0.0
                for gname, sign in self.dog_legs:
                    gid = self.model.geom(gname).id
                    theta = sign * angle
                    rot = np.array([math.cos(0.5 * theta), 0.0, math.sin(0.5 * theta), 0.0])
                    _rotate_about_pivot(self.model, self.base_pos, self.base_quat, gid, self.limb_pivots[gid], rot)
                wag_freq = 22.0 if dog_bark else 11.0
                wag = (0.52 if dog_bark else 0.32) * math.sin(data.time * wag_freq)
                q_wag = np.array([math.cos(0.5 * wag), math.sin(0.5 * wag) * 0.65, 0.0, math.sin(0.5 * wag) * 0.76])
                _rotate_about_pivot(
                    self.model, self.base_pos, self.base_quat, self.dog_tail, np.array([-0.25, 0.0, 0.34]), q_wag
                )
                continue

            cadence = 6.0 + min(speed, 5.0)
            angle = min(0.65, 0.38 * speed) * math.sin(data.time * cadence) if upright else 0.0
            for side, sign in (("l", 1.0), ("r", -1.0)):
                leg = self.model.geom(name + "_leg_" + side + "_visual").id
                shoe = self.model.geom(name + "_shoe_" + side + "_visual").id
                theta = sign * angle
                rot = np.array([math.cos(0.5 * theta), 0.0, -math.sin(0.5 * theta), 0.0])
                _rotate_about_pivot(self.model, self.base_pos, self.base_quat, leg, self.limb_pivots[leg], rot)
                _rotate_about_pivot(self.model, self.base_pos, self.base_quat, shoe, self.limb_pivots[shoe], rot)
            if name == "goose":
                flap = (0.48 * math.sin(data.time * 24.0) + 0.25) if goose_quack else 0.08 * math.sin(data.time * 6.0)
                for wid, sign in zip(self.goose_wings, (1.0, -1.0)):
                    q_flap = np.array([math.cos(0.5 * flap), sign * math.sin(0.5 * flap), 0.0, 0.0])
                    _rotate_about_pivot(
                        self.model, self.base_pos, self.base_quat, wid, np.array([-0.06, sign * 0.09, 0.36]), q_flap
                    )

        # Bystanders gently turn their upper bodies/heads toward fast-passing ego.
        if ego_xy is not None and ego_speed > 4.5:
            for who in ("mom", "kid_1", "ped_0", "ped_1"):
                if who == "ped_0" and show_ped0_uturn or who == "ped_1" and show_ped1_uturn:
                    continue
                j = self.model.joint(who + "_free").id
                q = self.model.jnt_qposadr[j]
                if abs(data.qpos[q + 4]) + abs(data.qpos[q + 5]) >= 0.35:
                    continue
                pos = data.qpos[q : q + 2]
                delta = ego_xy - pos
                dist = float(np.linalg.norm(delta))
                if 1.0 < dist < 14.0:
                    qw, qx, qy, qz = data.qpos[q + 3 : q + 7]
                    body_yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
                    rel_yaw = math.atan2(float(delta[1]), float(delta[0])) - body_yaw
                    rel_yaw = (rel_yaw + math.pi) % (2.0 * math.pi) - math.pi
                    turn = float(np.clip(rel_yaw, -0.55, 0.55)) * min(1.0, (14.0 - dist) / 5.0)
                    q_turn = np.array([math.cos(0.5 * turn), 0.0, 0.0, math.sin(0.5 * turn)])
                    pivot = np.array([0.0, 0.0, 1.0])
                    for gid in self.bystander_geoms[who]:
                        _rotate_about_pivot(self.model, self.base_pos, self.base_quat, gid, pivot, q_turn)


@lru_cache
def ego_dof(potholes):
    model = mujoco.MjModel.from_xml_string(build_v2_scene_xml(potholes))
    return int(model.joint("ego_free").dofadr[0])


def safe_input(path):
    def guard(candidate):
        if "holdout" in str(candidate).lower() or "sealed" in str(candidate).lower():
            raise ValueError("Holdout paths are excluded from cinema")
        for token in re.findall(r"(?<!\d)\d{4}(?!\d)", str(candidate)):
            c.assert_seed_allowed(int(token))

    path = Path(path)
    guard(path)
    guard(path.resolve())
    return path


class Trajectory:
    """Materialize each numeric member once. Random-access frames have no playback state."""

    def __init__(self, path):
        self.path = safe_input(path)
        with np.load(self.path, allow_pickle=False) as z:
            self.seed = int(z["seed"])
            c.assert_seed_allowed(self.seed)
            schema_version = str(z["schema_version"])
            if schema_version != c.TRAJ_SCHEMA_VERSION:
                if schema_version == "v2.1-hi":
                    raise ValueError(
                        "Archive schema mismatch: streetcraft-render supports Sim v2 ('v2.1') archives only, "
                        "not v2.1/v2.2 ('v2.1-hi') recordings"
                    )
                raise ValueError(
                    f"Archive schema mismatch: expected {c.TRAJ_SCHEMA_VERSION!r}, got {schema_version!r}"
                )
            if str(z["obs_schema_hash"]) != c.OBS_SCHEMA_HASH:
                raise ValueError("Archive schema mismatch: observation schema hash differs")
            self.meta = json.loads(str(z["metadata_json"]))
            self.ego_dof = ego_dof(self.meta.get("enable_potholes", False))
            self.difficulty = float(z["difficulty"])
            self.times = z["time_100hz"]
            self.policy_ends = z["time_20hz"]
            for key in (
                "qpos",
                "qvel",
                "actions",
                "observations",
                "geom_rgba",
                "actor_present",
                "occluded_mask",
                "slot_names",
                "dad_state_names",
                "contact_offsets",
                "contact_v_rel_mps",
                "contact_harm",
                "van_hazards",
            ):
                setattr(self, key, z[key])
            self.flags = dict(zip(z["event_flag_names"], z["event_flags"].T, strict=True))
            self.total = float(z["rewards"].sum())
            term, trunc = z["terminated"], z["truncated"]
        if not len(self.times) or np.any(np.diff(self.times) < 0):
            raise ValueError("Missing or unordered visual clock")
        if len(self.contact_harm):
            self.outcome = "CONTACT"
        elif len(term) and term[-1]:
            self.outcome = "CLEAR"
        elif len(trunc) and trunc[-1]:
            self.outcome = "TIMEOUT"
        else:
            self.outcome = "INCOMPLETE"
        self.label = (
            "RLPD / STRUCTURED OBS"
            if self.meta.get("policy") == "rlpd"
            else "WITNESS / PRIVILEGED"
            if self.meta.get("witness")
            else "RECORDED ROLLOUT"
        )

    def index(self, t):
        return max(0, self.times.searchsorted(t + 1.0e-9, side="right") - 1)

    def policy_index(self, t):
        return min(self.policy_ends.searchsorted(t + 1.0e-9, side="right"), len(self.policy_ends) - 1)

    def action(self, t):
        return self.actions[self.policy_index(t)] if len(self.actions) else np.zeros(2)

    def check_checkpoint(self, meta):
        if c.RewardConfig.from_overrides(self.meta.get("reward_config")) != c.RewardConfig.from_overrides(
            meta["config"]["reward_config"]
        ) or any(self.meta.get(k, meta[k]) != meta[k] for k in ("inference_hash", "model_sha256")):
            raise ValueError("Trajectory and checkpoint fingerprints or reward config differ")

    def score(self, checkpoint):
        if checkpoint is None:
            return None
        from streetcraft.sac_rlpd import score_action_fan

        model, meta = checkpoint
        self.check_checkpoint(meta)
        values = np.array([score_action_fan(model, obs, FAN_ACTIONS) for obs in self.observations])
        if not values.size or not np.isfinite(values).all():
            raise ValueError("Missing or nonfinite critic scores")
        return values


def unit(v):
    return v / max(float(np.linalg.norm(v)), 1.0e-9)


def rotate(quat, points):
    """Rotate vectors with MuJoCo wxyz quaternions (also accepts batches)."""
    cross = 2 * np.cross(quat[..., 1:], points)
    return points + quat[..., :1] * cross + np.cross(quat[..., 1:], cross)


class Projection:
    """Perspective transform from MuJoCo's averaged mono GL camera and frustum."""

    def __init__(self, scene, width, height):
        cam = mujoco.mjv_averageCamera(*scene.camera)
        self.eye = cam.pos.copy()
        self.axes = np.stack([unit(np.cross(cam.forward, cam.up)), unit(cam.up), unit(cam.forward)])
        self.focal = height * cam.frustum_near / (cam.frustum_top - cam.frustum_bottom)
        self.center = np.array(
            [width / 2, height * cam.frustum_top / (cam.frustum_top - cam.frustum_bottom)]
        )

    def __call__(self, xyz):
        camera = self.axes @ (xyz - self.eye)
        if camera[2] <= 0.01:
            return None
        return tuple(self.center + self.focal * camera[:2] * [1, -1] / camera[2])


def shadow_polygons(sensor):
    """Extrude the van's far hull edges away from the real front sensor to its range."""
    box = c.VAN_OCCLUDER
    corners = np.array(
        [[box.x_min, box.y_min], [box.x_max, box.y_min], [box.x_max, box.y_max], [box.x_min, box.y_max]]
    )
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        edge = b - a
        if (sensor - a) @ [edge[1], -edge[0]] >= 0:
            continue
        near = np.linspace(a, b, 13)
        far = [sensor + unit(p - sensor) * c.RADIAL_CLIP_METERS for p in near]
        for p, q, u, v in zip(near[:-1], near[1:], far[:-1], far[1:]):
            if (
                np.linalg.norm(p - sensor) < c.RADIAL_CLIP_METERS
                and np.linalg.norm(q - sensor) < c.RADIAL_CLIP_METERS
            ):
                yield [p, q, v, u]


def draw_line(draw, a, b, fill, dashed=False):
    if a is None or b is None:
        return
    if not dashed:
        draw.line([a, b], fill, width=1)
        return
    start = np.array(a)
    delta = np.array(b) - start
    length = np.linalg.norm(delta)
    if length:
        for offset in np.arange(0.0, length, 10.0):
            draw.line(
                [
                    tuple(start + delta * offset / length),
                    tuple(start + delta * min(offset + 5, length) / length),
                ],
                fill,
            )


def director_time_map(tr, fps=10, duration_s=60.0, scores=None):
    """Build monotonic (out_times, tr_times) with brief slow-mo on close calls and crashes."""
    end = min(duration_s, float(tr.times[-1]))
    if len(tr.times) < 4 or end <= 0.1:
        return None
    sample_dt = 0.05
    grid = np.arange(0.0, end + 1.0e-9, sample_dt)
    if grid[-1] < end:
        grid = np.append(grid, end)
    rates = np.ones_like(grid)

    # Identify peak close-call / impact moments to dilate cleanly (0.38x speed).
    focal_times = []
    contacts = np.flatnonzero(np.diff(tr.contact_offsets))
    if len(contacts):
        focal_times.append(float(tr.times[contacts[0]]))
    skid = tr.flags.get("skid_intensity")
    if skid is not None and float(np.max(skid)) > 0.45:
        focal_times.append(float(tr.times[int(np.argmax(skid))]))
    if scores is not None and len(scores):
        spread = np.ptp(scores, axis=1)
        if len(spread):
            focal_times.append(float(tr.policy_ends[int(np.argmax(spread))]))

    for tf in focal_times[:2]:
        dist = np.abs(grid - tf)
        # Smooth bell slow-down within +/- 0.85 s of peak drama.
        slow = 0.38 + 0.62 * np.clip(dist / 0.85, 0.0, 1.0)
        rates = np.minimum(rates, slow)

    dt_out = np.diff(grid) / (0.5 * (rates[:-1] + rates[1:]))
    out_grid = np.concatenate([[0.0], np.cumsum(dt_out)])
    if out_grid[-1] > duration_s:
        out_grid *= duration_s / out_grid[-1]
    return out_grid, grid


class ReplayScene:
    def __init__(self, trajectory, width, height, scores=None, *, mode="fast"):
        self.tr = trajectory
        self.width, self.height = width, height
        self.scores = scores
        self.render_mode = mode
        self._render_cfg = resolve_render_mode(mode)
        if scores is not None:
            self.q_range = (float(scores.min()), float(scores.max()))
        enable_potholes = trajectory.meta.get("enable_potholes", False)
        m = self.model = mujoco.MjModel.from_xml_string(
            build_cinema_scene_xml(
                enable_potholes,
                shadowsize=self._render_cfg.shadowsize,
                offsamples=self._render_cfg.offsamples,
            )
        )
        sim_m = mujoco.MjModel.from_xml_string(build_v2_scene_xml(enable_potholes))
        self.data = mujoco.MjData(m)
        self.gait = ReplayGait(m)
        if m.nmocap and "mocap_pos" in trajectory.meta:
            self.data.mocap_pos[:] = trajectory.meta["mocap_pos"]
            self.data.mocap_quat[:] = trajectory.meta["mocap_quat"]

        self.ego = m.body("ego").id
        joint = m.joint("ego_free")
        self.pose = trajectory.qpos[:, joint.qposadr[0] : joint.qposadr[0] + 7]
        self.vel = trajectory.qvel[:, joint.dofadr[0] : joint.dofadr[0] + 6]
        mounts = [m.body_pos[m.body_parentid[m.geom_bodyid[m.geom(f"ego_tire{k}").id]]] for k in range(4)]
        self.wheels = self.pose[:, None, :3] + rotate(self.pose[:, None, 3:], np.array(mounts))
        self.wheels[..., 2] = 0.012
        self.gids = [m.geom(str(n) + "_hull").id for n in trajectory.slot_names]
        order = [s.name for s in c.ACTOR_SLOTS]
        self.present = trajectory.actor_present[:, [order.index(n) for n in trajectory.slot_names]]

        self._init_material_sync(m, sim_m)
        self._init_lighting_mood(m, trajectory.difficulty)
        self._init_dad_gaze(m, trajectory)
        self._analyze_episode(m, sim_m, trajectory)

        self.shell = np.flatnonzero((m.geom_bodyid == self.ego) & (m.geom_contype == 0))
        m.geom_sameframe[self.shell] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE
        self.font = ImageFont.load_default(size=14)
        self.small = ImageFont.load_default(size=12)
        self.comic = self._load_comic_font(16)

        # Internal MuJoCo resolution is scaled by the active render performance mode.
        self.render_w, self.render_h = _resolve_render_size(width, height, mode)
        m.vis.global_.offwidth, m.vis.global_.offheight = self.render_w, self.render_h
        self.renderer = mujoco.Renderer(m, height=self.render_h, width=self.render_w)

    def _init_material_sync(self, m, sim_m):
        sim_names = {sim_m.geom(idx).name: idx for idx in range(sim_m.ngeom) if sim_m.geom(idx).name}
        copy_src, copy_dst = [], []
        for idx in range(m.ngeom):
            name = m.geom(idx).name or ""
            if not name or name not in sim_names:
                continue
            if (
                name.startswith("signal_")
                or name.startswith("van_hazard_")
                or name.endswith("_brake_l")
                or name.endswith("_brake_r")
                or name.endswith("_headlight_l")
                or name.endswith("_headlight_r")
                or name.startswith("oncoming_highbeam_")
            ):
                copy_src.append(sim_names[name])
                copy_dst.append(idx)
        self._sync_src = np.array(copy_src, dtype=int)
        self._sync_dst = np.array(copy_dst, dtype=int)

        self._car_meshes = {}
        for cname in _CAR_NAMES:
            brake_idx = sim_names.get(f"{cname}_brake_l")
            headlight_idx = sim_names.get(f"{cname}_headlight_l")
            hull_idx = sim_names.get(f"{cname}_hull")
            self._car_meshes[cname] = {
                "sim_brake": brake_idx,
                "sim_headlight": headlight_idx,
                "sim_hull": hull_idx,
                "intact": [m.geom(f"{cname}_mesh_{part}").id for part in ("body", "glass", "trim")],
                "wreck": [m.geom(f"{cname}_wreck_{part}").id for part in ("body", "glass", "trim")],
                "headlamps": m.geom(f"{cname}_mesh_headlamps").id,
                "taillamps": m.geom(f"{cname}_mesh_taillamps").id,
            }
        self._cyc_meshes = {}
        for cname in _CYC_NAMES:
            self._cyc_meshes[cname] = {
                "sim_hull": sim_names.get(f"{cname}_hull"),
                "intact": [
                    m.geom(f"{cname}_mesh_{part}").id for part in ("frame", "trim", "torso", "head", "helmet")
                ],
                "wreck": [m.geom(f"{cname}_wreck_{part}").id for part in ("frame", "wheels")],
            }
        self._van_hazards_mesh = m.geom("van_hazards_mesh").id
        self._beacons = [m.geom(f"const_beacon_{k}").id for k in range(4)]
        self._debris_body = m.body("cinema_debris").id
        self._debris_chunks = [m.geom(f"debris_chunk_{k}").id for k in range(3)]
        self._debris_rubble = m.geom("debris_rubble_0").id
        self._debris_crack = m.geom("debris_wall_crack").id
        for gid in (*self._debris_chunks, self._debris_rubble, self._debris_crack):
            m.geom_sameframe[gid] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE
            m.geom_rgba[gid, 3] = 0.0

    def _init_lighting_mood(self, m, difficulty):
        self.dusk_mode = difficulty >= 0.78
        if difficulty <= 0.35:
            # Crisp daytime sun.
            m.light_dir[0] = unit(np.array([-0.25, -0.35, -0.90]))
            m.light_diffuse[0] = [0.95, 0.92, 0.88]
            m.light_ambient[0] = [0.30, 0.31, 0.34]
            m.vis.rgba.fog[:] = [0.76, 0.85, 0.94, 1.0]
        elif difficulty < 0.78:
            # Warm late-afternoon golden hour casting long crosswalk shadows.
            m.light_dir[0] = unit(np.array([-0.74, 0.42, -0.40]))
            m.light_diffuse[0] = [1.05, 0.74, 0.44]
            m.light_ambient[0] = [0.27, 0.20, 0.16]
            m.vis.rgba.fog[:] = [0.86, 0.68, 0.48, 1.0]
        else:
            # Tense overcast dusk where glowing headlights, tails, and beacons pop.
            m.light_dir[0] = unit(np.array([0.22, -0.32, -0.68]))
            m.light_diffuse[0] = [0.42, 0.46, 0.56]
            m.light_ambient[0] = [0.16, 0.19, 0.25]
            m.vis.rgba.fog[:] = [0.22, 0.27, 0.36, 1.0]

    def _init_dad_gaze(self, m, trajectory):
        def xyz(name):
            start = m.joint(name + "_free").qposadr[0]
            return trajectory.qpos[:, start : start + 3]

        dad, kid = xyz("dad"), xyz("kid_0")
        states = trajectory.dad_state_names[trajectory.flags["dad_state"].astype(int)]
        target = np.where(
            (states == "look_back")[:, None], self.pose[:, :3] + [0, 0, 0.85], kid + [0, 0, 1.28]
        )
        delta = target - (dad + [0, 0, 1.66])
        raw_elev = np.arctan2(delta[:, 2], np.linalg.norm(delta[:, :2], axis=1))
        clamped_elev = np.where(
            states == "look_back", np.clip(raw_elev, -0.22, 0.25), np.clip(raw_elev, -0.14, 0.20)
        )
        angles = np.stack([np.unwrap(np.arctan2(delta[:, 1], delta[:, 0])), clamped_elev], axis=1)
        self.gaze = angles.copy()
        for j, dt in enumerate(np.diff(trajectory.times), 1):
            self.gaze[j] = self.gaze[j - 1] + (-np.expm1(-dt / 0.08)) * (angles[j] - self.gaze[j - 1])
        self.dad_vel = trajectory.qvel[:, m.joint("dad_free").dofadr[0] : m.joint("dad_free").dofadr[0] + 2]

    def _analyze_episode(self, m, sim_m, tr):
        self.ego_wreck_i = None
        self.car_wreck_i = {}
        self.cyc_wreck_i = {}
        self.wall_wreck = None
        self.first_contact_i = None
        self.max_harm = float(tr.contact_harm.max()) if len(tr.contact_harm) else 0.0

        # Peak G and closest active VRU/animal pass metrics for near-miss tags & diorama.
        spd = np.linalg.norm(self.vel[:, :2], axis=1)
        if len(tr.times) > 2:
            dt = np.maximum(0.01, np.diff(tr.times))
            dv = np.linalg.norm(np.diff(self.vel[:, :2], axis=0), axis=1)
            self.peak_g = float(np.max(dv / dt) / 9.81)
        else:
            self.peak_g = 0.0

        actor_pos = {}
        for slot in c.ACTOR_SLOTS:
            jname = slot.name + "_free"
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid >= 0:
                adr = m.jnt_qposadr[jid]
                actor_pos[slot.name] = tr.qpos[:, adr : adr + 3]
            else:
                bid = m.body(slot.name).id
                actor_pos[slot.name] = np.broadcast_to(m.body_pos[bid], (len(tr.times), 3))

        self.min_clearance_m = 999.0
        self.min_clearance_i = len(tr.times) // 2
        self.min_clearance_actor = ""
        vru_animals = [s.name for s in c.ACTOR_SLOTS if s.actor_type in (c.ActorType.VRU, c.ActorType.ANIMAL) or s.name == "goose"]
        order = [s.name for s in c.ACTOR_SLOTS]
        for step_i in range(len(tr.times)):
            exy = self.pose[step_i, :2]
            for name in vru_animals:
                sidx = order.index(name)
                if not tr.actor_present[step_i, sidx]:
                    continue
                d = float(np.linalg.norm(actor_pos[name][step_i, :2] - exy)) - 1.35
                if d < self.min_clearance_m:
                    self.min_clearance_m = max(0.0, d)
                    self.min_clearance_i = step_i
                    self.min_clearance_actor = name

        # Map collision events cleanly onto post-hoc wreckage swaps & debris sites.
        for ci in np.flatnonzero(np.diff(tr.contact_offsets)):
            if self.first_contact_i is None:
                self.first_contact_i = int(ci)
            events = slice(tr.contact_offsets[ci], tr.contact_offsets[ci + 1])
            harm = float(np.max(tr.contact_harm[events]))
            v_rel = float(np.max(tr.contact_v_rel_mps[events]))
            if harm < 12.0 and v_rel < 2.5:
                continue
            if self.ego_wreck_i is None and (harm >= 18.0 or v_rel >= 3.0):
                self.ego_wreck_i = int(ci)
            exy = self.pose[ci, :2]
            hit_any_actor = False
            for cname in _CAR_NAMES[1:]:
                if cname in self.car_wreck_i:
                    continue
                if np.linalg.norm(actor_pos[cname][ci, :2] - exy) < 4.5:
                    self.car_wreck_i[cname] = int(ci)
                    hit_any_actor = True
            for cname in _CYC_NAMES:
                if cname in self.cyc_wreck_i:
                    continue
                if np.linalg.norm(actor_pos[cname][ci, :2] - exy) < 2.6:
                    self.cyc_wreck_i[cname] = int(ci)
                    hit_any_actor = True
            if self.wall_wreck is None and not hit_any_actor and (abs(exy[1]) > 5.0 or harm >= 20.0):
                self.wall_wreck = (int(ci), self.pose[ci, :3].copy())

        # Deterministic director camera shot timeline derived purely from trajectory events.
        dad_states = tr.dad_state_names[tr.flags["dad_state"].astype(int)]
        sprint_indices = np.flatnonzero((dad_states == "sprint") | (dad_states == "look_back"))
        self._dad_window = None
        if len(sprint_indices):
            s0 = float(tr.times[sprint_indices[0]])
            self._dad_window = (s0, min(float(tr.times[-1]), s0 + 2.3))
        drama_t = float(tr.times[self.first_contact_i if self.first_contact_i is not None else self.min_clearance_i])
        self._birdseye_window = (max(0.0, drama_t - 1.25), min(float(tr.times[-1]), drama_t + 1.45))

    def _director_shot(self, t):
        if t >= float(self.tr.times[-1]) - 0.8 and float(self.tr.times[-1]) > 2.5:
            return "birdseye"
        b0, b1 = self._birdseye_window
        if b0 <= t <= b1:
            return "birdseye"
        if self._dad_window is not None:
            d0, d1 = self._dad_window
            if d0 <= t <= d1:
                return "dad_pov"
        ex = float(self.pose[self.tr.index(t), 0])
        if ex > 62.0:
            return "chase"
        return "driver_pov"

    def _sync_visuals(self, i, t):
        m, tr = self.model, self.tr
        if len(self._sync_dst):
            m.geom_rgba[self._sync_dst] = tr.geom_rgba[i, self._sync_src]
        for b in self._beacons:
            m.geom_rgba[b, 3] = 1.0

        # Van amber hazards mesh glow synced with hazard phase.
        haz = tr.van_hazards[i]
        haz_on = bool(tr.flags["van_hazard_on"][i] > 0.5)
        m.geom_rgba[self._van_hazards_mesh] = [
            float(haz[0, 0]),
            float(haz[0, 1]),
            float(haz[0, 2]),
            1.0 if haz_on else 0.35,
        ]
        # Construction flashing amber beacons alternate smoothly in pairs.
        for k, gid in enumerate(self._beacons):
            pulse = 0.45 + 0.55 * max(0.0, math.sin(t * 7.5 + k * 1.57))
            m.geom_rgba[gid] = [1.0 * pulse, 0.55 * pulse, 0.08, 1.0]

        # Vehicle headlights, taillamps, and collision wreckage swaps.
        for cname, info in self._car_meshes.items():
            wrecked = (
                (cname == "ego" and self.ego_wreck_i is not None and i >= self.ego_wreck_i)
                or (cname in self.car_wreck_i and i >= self.car_wreck_i[cname])
            )
            for gid in info["intact"]:
                m.geom_rgba[gid, 3] = 0.0 if wrecked else 1.0
            for gid in info["wreck"]:
                m.geom_rgba[gid, 3] = 1.0 if wrecked else 0.0

            sb = info["sim_brake"]
            braking = sb is not None and float(tr.geom_rgba[i, sb, 0]) > 0.70
            m.geom_rgba[info["taillamps"]] = (
                [1.0, 0.16, 0.12, 1.0] if braking and not wrecked else [0.55, 0.10, 0.10, 0.0 if wrecked else 0.9]
            )
            sh = info["sim_headlight"]
            hb = sh is not None and float(tr.geom_rgba[i, sh, 0]) > 0.85
            lit = (self.dusk_mode or hb) and not wrecked
            m.geom_rgba[info["headlamps"]] = [1.0, 0.96, 0.80, 1.0] if lit else [0.85, 0.88, 0.92, 0.0 if wrecked else 0.8]

        for cname, info in self._cyc_meshes.items():
            wrecked = cname in self.cyc_wreck_i and i >= self.cyc_wreck_i[cname]
            for gid in info["intact"]:
                m.geom_rgba[gid, 3] = 0.0 if wrecked else 1.0
            for gid in info["wreck"]:
                m.geom_rgba[gid, 3] = 1.0 if wrecked else 0.0

        # Debris chunks + masonry rubble + building impact crack revealed after hard contact.
        hit_i = self.ego_wreck_i
        if hit_i is not None and i >= hit_i:
            age = max(0.0, float(t - tr.times[hit_i]))
            origin = self.wall_wreck[1] if self.wall_wreck is not None else self.pose[hit_i, :3]
            m.body_pos[self._debris_body] = np.array([origin[0], origin[1], 0.0])
            for idx, gid in enumerate(self._debris_chunks):
                ang = (idx * 2.1) + 0.4
                r = min(2.8, 0.5 + age * 4.5) * (0.7 + 0.25 * idx)
                z = max(0.06, 0.45 * age - 4.9 * max(0.0, age - 0.15) ** 2 + 0.08)
                m.geom_pos[gid] = np.array([math.cos(ang) * r, math.sin(ang) * r, z])
                m.geom_quat[gid] = np.array([math.cos(age * 4), math.sin(age * 4), 0.3, 0.0])
                m.geom_rgba[gid, 3] = 1.0
            m.geom_pos[self._debris_rubble] = np.array([0.8, 0.2, 0.05])
            m.geom_rgba[self._debris_rubble, 3] = 1.0 if self.wall_wreck is not None else 0.0
            m.geom_pos[self._debris_crack] = np.array([0.0, 0.45 * math.copysign(1.0, origin[1]), 0.35])
            m.geom_rgba[self._debris_crack, 3] = 1.0 if self.wall_wreck is not None else 0.0
        else:
            for gid in (*self._debris_chunks, self._debris_rubble, self._debris_crack):
                m.geom_rgba[gid, 3] = 0.0

    @staticmethod
    def _load_comic_font(size):
        for candidate in (
            "/System/Library/Fonts/Supplemental/ChalkboardSE.ttc",
            "/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf",
            "/System/Library/Fonts/Supplemental/Impact.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ):
            if Path(candidate).is_file():
                try:
                    return ImageFont.truetype(candidate, size=size)
                except OSError:
                    pass
        return ImageFont.load_default(size=size)

    def _draw_callout(self, draw, project, world_xyz, text, bg_fill, border_fill, text_fill):
        pt = project(np.asarray(world_xyz, dtype=np.float64))
        if pt is None:
            return
        px, py = float(pt[0]), float(pt[1])
        if not (24.0 < px < self.width - 24.0 and 52.0 < py < self.height - 28.0):
            return
        box = draw.textbbox((0, 0), text, font=self.comic)
        tw, th = box[2] - box[0], box[3] - box[1]
        pad_x, pad_y = 9, 5
        rx0 = max(6.0, min(self.width - tw - 2 * pad_x - 6.0, px - tw / 2.0 - pad_x))
        rx1 = rx0 + tw + 2 * pad_x
        ry1 = max(50.0 + th + 2 * pad_y, py - 10.0)
        ry0 = ry1 - th - 2 * pad_y
        draw.rounded_rectangle((rx0 + 2, ry0 + 2, rx1 + 2, ry1 + 2), radius=8, fill=(10, 14, 20, 165))
        draw.polygon([(px - 5, ry1 - 1), (px + 5, ry1 - 1), (px, min(self.height - 22.0, ry1 + 8))], fill=bg_fill)
        draw.rounded_rectangle((rx0, ry0, rx1, ry1), radius=8, fill=bg_fill, outline=border_fill, width=2)
        draw.text(
            (rx0 + pad_x - box[0], ry0 + pad_y - box[1]),
            text,
            font=self.comic,
            fill=text_fill,
            stroke_width=1,
            stroke_fill=(16, 20, 26, 230),
        )

    def close(self):
        self.renderer.close()

    def lamp(self, pos, size, rgba, matrix=None):
        scene = self.renderer.scene
        if scene.ngeom >= scene.maxgeom:
            return
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            geom,
            mujoco.mjtGeom.mjGEOM_ELLIPSOID,
            np.asarray(size),
            pos,
            (np.eye(3) if matrix is None else matrix).ravel(),
            np.array(rgba, np.float32),
        )
        scene.ngeom += 1

    def effects(self, i):
        tr, d = self.tr, self.data
        t = tr.times[i]
        # Persistent 6-second asphalt skid marks (4-arg lamp call preserved for wheel-pose tests).
        start = tr.times.searchsorted(t - 6.0)
        for a in range(((start + 4) // 5) * 5, i, 5):
            b = min(a + 5, i)
            strength = tr.flags["skid_intensity"][a:b].max() * (1.0 - (t - tr.times[a]) / 6.0)
            if strength <= 0.005:
                continue
            for p, q in zip(self.wheels[a], self.wheels[b]):
                delta = q - p
                length = np.linalg.norm(delta)
                if length < 0.008:
                    continue
                x = delta / length
                axes = np.column_stack((x, [-x[1], x[0], 0], [0, 0, 1]))
                self.lamp(
                    (p + q) / 2,
                    [length * 0.58, 0.135, 0.008],
                    [0.014, 0.014, 0.018, min(0.92, strength * 1.45)],
                    axes,
                )

        # Note: use keyword `matrix=` / 3-arg calls below so positional skid-track tests stay clean.
        skid_now = float(tr.flags["skid_intensity"][i])
        if skid_now > 0.25:
            axes_ego = d.body("ego").xmat.reshape(3, 3)
            for wk in (2, 3):
                for pstep in range(3):
                    phase = (pstep * 0.35 + (t * 6.0) % 1.0)
                    puff = self.wheels[i, wk] - axes_ego[:, 0] * (0.3 + phase * 0.9) + np.array([0.0, 0.0, 0.12 + phase * 0.38])
                    rad = 0.14 + phase * 0.24
                    alpha = max(0.0, 0.48 * skid_now * (1.0 - phase * 0.65))
                    self.lamp(puff, [rad, rad, rad * 0.78], [0.88, 0.89, 0.91, alpha])

        # Wreck smoke plume after collision.
        if self.ego_wreck_i is not None and i >= self.ego_wreck_i:
            age = max(0.0, float(t - tr.times[self.ego_wreck_i]))
            hood = d.xpos[self.ego] + d.body("ego").xmat.reshape(3, 3) @ np.array([1.2, 0.0, 0.75])
            for k in range(4):
                p = ((t * 1.3 + k * 0.25) % 1.0)
                pos = hood + np.array([-0.4 * p, 0.18 * math.sin(k + t * 3.0), 0.25 + p * 1.6])
                rad = 0.18 + p * 0.45
                self.lamp(pos, [rad, rad, rad * 0.85], [0.22, 0.23, 0.26, 0.55 * (1.0 - p) * min(1.0, age * 3 + 0.3)])

        if tr.flags["van_hazard_on"][i]:
            for n, color in zip(c.VAN_HAZARD_GEOMS, tr.van_hazards[i]):
                self.lamp(d.geom_xpos[self.model.geom(n).id], [0.14, 0.18, 0.14], [*color[:3], 0.44])

        # Dusk lighting glow pools: flat ground-hugging beam pools (zero glowing spheres in driver windshield).
        if self.dusk_mode and (self.ego_wreck_i is None or i < self.ego_wreck_i):
            axes = d.body("ego").xmat.reshape(3, 3)
            for side_y in (-0.64, 0.64):
                head_p = d.xpos[self.ego] + axes @ np.array([2.24, side_y, 0.44])
                for k in range(1, 6):
                    beam_c = head_p + axes[:, 0] * (k * 2.4)
                    beam_c[2] = 0.018
                    self.lamp(beam_c, [1.55, 0.24 + k * 0.24, 0.014], [1.0, 0.95, 0.76, 0.13 - k * 0.02], matrix=axes)

        if tr.flags["high_beam_active"][i]:
            axes = d.body("oncoming").xmat.reshape(3, 3)
            for side in ("l", "r"):
                pos = d.geom(f"oncoming_highbeam_{side}").xpos
                self.lamp(pos, [0.18, 0.22, 0.16], [1, 1, 0.83, 0.6])
                for k in range(1, 6):
                    center = pos + axes[:, 0] * (k * 1.5)
                    self.lamp(
                        center,
                        [1.25, 0.20 + k * 0.18, 0.12 + k * 0.045],
                        [1, 1, 0.85, 0.08 - k * 0.009],
                        matrix=axes,
                    )

    def _apply_render_flags(self):
        flags = self.renderer.scene.flags
        flags[mujoco.mjtRndFlag.mjRND_SHADOW] = int(self._render_cfg.shadows)
        flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = int(self._render_cfg.reflections)

    def camera(self, view, i, pitch, roll, jolt=0.0):
        d = self.data
        ego = d.xpos[self.ego]
        if view == "birdseye":
            cam = mujoco.MjvCamera()
            cam.lookat[:] = [ego[0] + 6, ego[1], 0.1]
            cam.azimuth, cam.elevation, cam.distance = 90, -79, 38
            self.renderer.update_scene(d, camera=cam)
            self._apply_render_flags()
            return
        if view == "chase":
            cam = mujoco.MjvCamera()
            axes = d.xmat[self.ego].reshape(3, 3)
            cam.lookat[:] = ego + axes @ np.array([4.5, 0.0, 0.8 + 0.06 * jolt])
            yaw_deg = math.degrees(math.atan2(float(axes[1, 0]), float(axes[0, 0])))
            cam.azimuth, cam.elevation, cam.distance = yaw_deg, -18, 7.6
            self.renderer.update_scene(d, camera=cam)
            self._apply_render_flags()
            return

        self.renderer.update_scene(d, camera=view)
        self._apply_render_flags()
        if view == "dad_pov":
            dad = d.body("dad").xpos
            yaw, elevation = self.gaze[i]
            direction = np.array([math.cos(yaw), math.sin(yaw)])
            dad_spd = float(np.linalg.norm(self.dad_vel[i]))
            bob = min(0.035, 0.007 * dad_spd) * math.sin(self.tr.times[i] * 11.0)
            eye = dad + np.r_[direction * 0.24, 1.66 + bob]
            forward = np.r_[direction * math.cos(elevation), math.sin(elevation)]
            up = np.array([0, 0, 1.0])
        elif view == "rearview":
            axes = d.xmat[self.ego].reshape(3, 3)
            eye = ego + axes @ [-0.25, 0.0, 1.18]
            forward = unit(axes @ [-1.0, 0.0, -0.05])
            up = axes @ [0.0, 0.0, 1.0]
        else:
            axes = d.xmat[self.ego].reshape(3, 3)
            eye = ego + axes @ [0.98, 0.22, 0.95 + 0.035 * jolt]
            forward = unit(axes @ [1.0, 0.0, -0.115 - pitch + 0.025 * jolt])
            up = axes @ [0.0, -math.sin(roll), math.cos(roll)]
        right = unit(np.cross(forward, up))
        for cam in self.renderer.scene.camera:
            cam.pos[:] = eye
            cam.forward[:] = forward
            cam.up[:] = unit(np.cross(right, forward))

    def _render_rearview_inset(self, frame, i, pitch, roll):
        d = self.data
        self.camera("rearview", i, pitch, roll)
        raw = Image.fromarray(self.renderer.render()).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        rw, rh = raw.size
        crop = raw.crop((int(rw * 0.14), int(rh * 0.24), int(rw * 0.86), int(rh * 0.72)))
        mw = max(136, int(self.width * 0.27))
        mh = max(44, int(self.height * 0.145))
        mirror = crop.resize((mw, mh), Image.Resampling.NEAREST)
        x0 = (self.width - mw) // 2
        y0 = 48
        draw = ImageDraw.Draw(frame, "RGBA")
        draw.rounded_rectangle((x0 - 3, y0 - 3, x0 + mw + 3, y0 + mh + 13), radius=6, fill=(14, 20, 26, 236), outline=(92, 118, 134, 240), width=2)
        frame.paste(mirror, (x0, y0))
        draw.text((x0 + 6, y0 + mh + 1), "REARVIEW", font=self.small, fill="#bfe8df")

    def frame(self, t, view):
        if view not in CAMERAS:
            raise ValueError(f"Unknown camera {view}")
        resolved_view = self._director_shot(t) if view == "director" else view
        tr, m, d = self.tr, self.model, self.data
        i = tr.index(t)
        d.qpos[:], d.qvel[:], d.time = tr.qpos[i], tr.qvel[i], tr.times[i]
        self._sync_visuals(i, d.time)

        steer, accel = tr.action(d.time)
        speed = float(np.linalg.norm(self.vel[i, :2]))
        dad_state = str(tr.dad_state_names[int(tr.flags["dad_state"][i])])
        dad_grab = bool(tr.flags.get("dad_grab", np.zeros(1))[min(i, len(tr.times) - 1)] > 0.5) if "dad_grab" in tr.flags else False
        ped_uturn = bool(tr.flags.get("ped_uturn_active", np.zeros(1))[min(i, len(tr.times) - 1)] > 0.5) if "ped_uturn_active" in tr.flags else False
        quack = bool(tr.flags.get("goose_quack", np.zeros(1))[min(i, len(tr.times) - 1)] > 0.5) if "goose_quack" in tr.flags else False
        bark = bool(tr.flags.get("dog_bark", np.zeros(1))[min(i, len(tr.times) - 1)] > 0.5) if "dog_bark" in tr.flags else False
        const_on = bool(tr.flags.get("construction_active", np.ones(len(tr.times)))[min(i, len(tr.times) - 1)] > 0.5)

        self.gait.apply(
            d,
            dad_state=dad_state,
            dad_grab=dad_grab,
            ped_uturn=ped_uturn,
            goose_quack=quack,
            dog_bark=bark,
            const_active=const_on,
            ego_xy=self.pose[i, :2],
            ego_speed=speed,
        )

        # ASSUMPTION: why: compress commanded load into small body angles; drop when: measured suspension telemetry.
        load = accel if accel >= 0 else accel * math.tanh(speed)
        pitch = -0.085 * math.tanh(load / 4.5)
        roll = 0.095 * math.tanh((speed * self.vel[i, 5] + speed * steer) / 4.5)
        tilt = np.empty(4)
        mujoco.mju_euler2Quat(tilt, np.array([roll, pitch, 0.0]), "xyz")
        m.geom_pos[self.shell] = rotate(tilt, self.gait.base_pos[self.shell])
        m.geom_quat[self.shell] = np.array([mul_quat(tilt, q) for q in self.gait.base_quat[self.shell]])

        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_camlight(m, d)

        # Subtle camera tremor during emergency slam braking or first ~0.2s of crash impact.
        jolt = 0.0
        if self.first_contact_i is not None and 0.0 <= t - tr.times[self.first_contact_i] <= 0.22:
            dt_hit = t - tr.times[self.first_contact_i]
            jolt = math.sin(dt_hit * 80.0) * math.exp(-dt_hit * 14.0)
        elif accel < -6.2 and speed > 2.0:
            jolt = 0.25 * math.sin(t * 42.0)

        self.camera(resolved_view, i, pitch, roll, jolt=jolt)
        self.effects(i)
        raw = Image.fromarray(self.renderer.render())
        if (self.render_w, self.render_h) != (self.width, self.height):
            frame = raw.resize((self.width, self.height), Image.Resampling.NEAREST)
        else:
            frame = raw

        if resolved_view == "driver_pov" and self._render_cfg.rearview:
            self._render_rearview_inset(frame, i, pitch, roll)

        draw = ImageDraw.Draw(frame, "RGBA")
        if resolved_view == "birdseye":
            self.technical(draw, i)
        self.subtitles(draw, i, resolved_view)
        if resolved_view == "driver_pov":
            self._draw_dash(draw, speed, accel, pitch, roll)
        if t >= tr.times[-1] - 1.0e-6 and tr.outcome in ("CLEAR", "CONTACT", "TIMEOUT") and view in ("director", "birdseye"):
            self._draw_diorama_summary(draw, i)
        self.header(draw, i, resolved_view if view != "director" else f"director/{resolved_view}")
        return frame

    def _draw_dash(self, draw, speed, accel, pitch, roll):
        h, w = self.height, self.width
        rise = int(0.08 * w * math.sin(roll))
        lip = h - 22 + int(pitch * h * 0.22)
        draw.polygon(
            [(0, lip + rise), (w * 0.24, lip - 5), (w * 0.56, lip - 2 - rise), (w * 0.64, h), (0, h)],
            fill=(18, 25, 32, 232),
        )
        draw.line(
            [(0, lip + rise), (w * 0.24, lip - 5), (w * 0.56, lip - 2 - rise), (w * 0.64, h)],
            fill=(66, 86, 102, 210),
            width=2,
        )
        brake_f = max(0.0, min(1.0, -accel / 8.0))
        throt_f = max(0.0, min(1.0, accel / 3.0))
        draw.text((12, h - 20), f"{speed * 3.6:04.1f} km/h", font=self.small, fill="#bfe8df")
        draw.rectangle((86, h - 15, 136, h - 10), fill="#36454f")
        if brake_f > 0:
            draw.rectangle((86, h - 15, 86 + int(50 * brake_f), h - 10), fill="#ff7b54")
        elif throt_f > 0:
            draw.rectangle((86, h - 15, 86 + int(50 * throt_f), h - 10), fill="#4ed9b4")
        draw.text(
            (144, h - 20),
            "BRK" if brake_f > 0.05 else "THR" if throt_f > 0.05 else "CST",
            font=self.small,
            fill="#ffd0bf" if brake_f > 0.05 else "#b8efe2",
        )

    def _draw_diorama_summary(self, draw, i):
        project = Projection(self.renderer.scene, self.width, self.height)
        pts = []
        for s_idx in range(0, len(self.pose), max(1, len(self.pose) // 90)):
            p = project(np.array([self.pose[s_idx, 0], self.pose[s_idx, 1], 0.16]))
            if p is None:
                continue
            _, acc = self.tr.action(self.tr.times[s_idx])
            col = (255, 86, 68, 225) if acc < -1.2 else (255, 198, 72, 225) if acc < 0.6 else (72, 232, 168, 225)
            pts.append((p, col))
        for (p0, _), (p1, col) in zip(pts, pts[1:]):
            draw.line([p0, p1], fill=col, width=4)

        w, h = self.width, self.height
        x0, y0 = w - 214, h - 108
        draw.rounded_rectangle((x0, y0, w - 10, h - 50), radius=6, fill=(10, 18, 26, 232), outline=(85, 219, 194, 220), width=1)
        clr = f"{self.min_clearance_m:.2f} m" if self.min_clearance_m < 90 else ">50 m"
        draw.text((x0 + 8, y0 + 5), f"MIN CLEARANCE: {clr}", font=self.small, fill="#9ce4d8")
        draw.text((x0 + 8, y0 + 21), f"PEAK G: {self.peak_g:.2f} g", font=self.small, fill="#ffe08a")
        draw.text(
            (x0 + 8, y0 + 37),
            f"HARM: {self.max_harm:.1f}  ({self.tr.outcome})",
            font=self.small,
            fill="#ff927a" if self.max_harm > 0 else "#a5f2b4",
        )

    def subtitles(self, draw, i, view="birdseye"):
        tr, d = self.tr, self.data
        project = Projection(self.renderer.scene, self.width, self.height)
        quack_flag = tr.flags.get("goose_quack")
        if quack_flag is not None and float(quack_flag[i]) > 0.5:
            pos = d.xpos[self.model.body("goose").id] + np.array([0.0, 0.0, 1.05])
            self._draw_callout(
                draw, project, pos, "QUACK!", (255, 252, 240, 245), (242, 118, 22, 255), (242, 110, 16, 255)
            )
        bark_flag = tr.flags.get("dog_bark")
        if bark_flag is not None and float(bark_flag[i]) > 0.5:
            pos = d.xpos[self.model.body("dog").id] + np.array([0.0, 0.0, 0.95])
            self._draw_callout(
                draw, project, pos, "WOOF!", (255, 244, 214, 245), (168, 88, 32, 255), (140, 62, 18, 255)
            )
        yell_flag = tr.flags.get("dad_yell")
        dad_s = str(tr.dad_state_names[int(tr.flags["dad_state"][i])])
        if (yell_flag is not None and float(yell_flag[i]) > 0.5) or dad_s == "sprint":
            pos = d.xpos[self.model.body("dad").id] + np.array([0.0, 0.0, 1.95])
            self._draw_callout(
                draw, project, pos, "HEY!", (255, 92, 64, 240), (255, 232, 178, 255), (255, 252, 240, 255)
            )
        if float(tr.flags["skid_intensity"][i]) > 0.58:
            pos = d.xpos[self.ego] + np.array([-1.5, 0.0, 1.2])
            self._draw_callout(
                draw, project, pos, "SKRRRRT!", (34, 42, 52, 235), (255, 138, 101, 255), (255, 186, 128, 255)
            )
        honk_mask_arr = tr.flags.get("honk_mask")
        mask = int(round(float(honk_mask_arr[i]))) if honk_mask_arr is not None else 0
        if mask == 0 and float(tr.flags["horn_active"][i]) > 0.5:
            mask = 2
        for idx, cname in enumerate(_CAR_NAMES):
            if mask & (1 << idx):
                pos = d.xpos[self.model.body(cname).id] + np.array([0.0, 0.0, 1.78])
                self._draw_callout(
                    draw, project, pos, "HONK!", (255, 214, 64, 242), (190, 42, 22, 255), (204, 34, 18, 255)
                )

    def technical(self, draw, i):
        tr, d = self.tr, self.data
        project = Projection(self.renderer.scene, self.width, self.height)
        ego = d.xpos[self.ego, :2]
        forward = unit(d.xmat[self.ego].reshape(3, 3)[:2, 0])
        side = np.array([-forward[1], forward[0]])
        sensor = ego + 2.2 * forward

        def ground(p):
            return project(np.r_[p, 0.12])

        for polygon in shadow_polygons(sensor):
            points = [ground(p) for p in polygon]
            if all(p is not None for p in points):
                draw.polygon(points, fill=(232, 158, 57, 49))
        for active, hidden, gid in zip(self.present[i], tr.occluded_mask[i], self.gids):
            target = d.geom_xpos[gid, :2]
            if active and np.linalg.norm(target - ego) <= c.RADIAL_CLIP_METERS:
                draw_line(
                    draw,
                    ground(sensor),
                    ground(target),
                    (255, 191, 88, 175) if hidden else (39, 225, 202, 156),
                    bool(hidden),
                )
        h = self.height
        steer, accel = tr.action(tr.times[i])
        chosen_s = int(np.argmin(np.abs(FAN_STEER - np.clip(steer / 0.45, -1.0, 1.0))))
        drive_norm = accel / 3.0 if accel >= 0.0 else accel / 8.0
        chosen_d = int(np.argmin(np.abs(np.array(FAN_DRIVE) - np.clip(drive_norm, -1.0, 1.0))))
        chosen_k = chosen_d * len(FAN_STEER) + chosen_s
        if self.scores is None:
            label = "Q FAN: NO CHECKPOINT"
        else:
            scores = self.scores[tr.policy_index(tr.times[i])]
            low, high = self.q_range
            cell = 37
            x0 = self.width - 7 * cell - 49
            draw.rectangle((x0 - 6, 45, self.width, 116), fill=(12, 21, 29, 224))
            draw.text(
                (x0, 46), "Q(s,a)    steer right (-1)  to  left (+1)", font=self.small, fill="#dceae9"
            )
            for row, name in enumerate(("Brake", "Coast", "Drive")):
                draw.text((x0, 63 + 17 * row), name, font=self.small, fill="#cbdce0")
            for k, (s_val, drive) in enumerate(FAN_ACTIONS):
                radius = 3.5 + 2.4 * (drive + 1)
                angle = s_val * 0.58
                xy = [
                    ground(sensor + r * (math.cos(a) * forward + math.sin(a) * side))
                    for r, a in (
                        (radius - 0.95, angle - 0.085),
                        (radius + 0.95, angle - 0.085),
                        (radius + 0.95, angle + 0.085),
                        (radius - 0.95, angle + 0.085),
                    )
                ]
                value = (scores[k] - low) / (high - low) if high > low else 0.5
                color = (int(236 - 186 * value), int(84 + 132 * value), int(70 + 100 * value), 215)
                row, column = divmod(k, len(FAN_STEER))
                txt = f"{scores[k]:.2f}" if abs(scores[k]) < 100 else f"{scores[k]:.1f}"
                draw.text(
                    (x0 + 42 + column * cell, 63 + 17 * row),
                    txt,
                    font=self.small,
                    fill=(255, 255, 255, 255) if k == chosen_k else (*color[:3], 255),
                )
                if all(p is not None for p in xy):
                    draw.polygon(xy, fill=color, outline=(255, 255, 255, 240) if k == chosen_k else (12, 21, 29, 130))
            label = f"Critic Q  {scores.min():+.2f} to {scores.max():+.2f}    |    brake / coast / drive (outward)"

        draw.rectangle((0, h - 45, self.width, h), fill=(12, 21, 29, 224))
        draw.text((8, h - 44), label, font=self.small, fill="white")
        for k, (name, fraction, color) in enumerate(
            (("BRAKE", max(0, -accel / 8), "#ff926b"), ("THROTTLE", max(0, accel / 3), "#4ed9b4"))
        ):
            x = 8 + k * 100
            draw.text((x, h - 26), name, font=self.small, fill="#cbdce0")
            draw.rectangle((x, h - 10, x + 82, h - 6), fill="#42515c")
            if fraction > 0:
                draw.rectangle((x, h - 10, x + 82 * min(1, fraction), h - 6), fill=color)
        draw.text((211, h - 26), "70 m rays   visible / dashed hidden", font=self.small, fill="#9ce4d8")
        badges = []
        if tr.flags["horn_active"][i] > 0.5:
            badges.append(("HORN", "#ffcf56"))
        if tr.flags["high_beam_active"][i] > 0.5:
            badges.append(("BEAM", "#fff2a6"))
        if tr.flags["skid_intensity"][i] > 0.15:
            badges.append(("SKID", "#ff8a65"))
        bx = 445
        for tag, col in badges:
            draw.text((bx, h - 26), tag, font=self.small, fill=col)
            bx += 46

    def header(self, draw, i, view):
        tr = self.tr
        draw.rectangle((0, 0, self.width, 44), fill=(12, 21, 29, 225))
        draw.text(
            (8, 3),
            f"{view.upper().replace('_', ' ')}   {tr.label}   |   SEED {tr.seed}",
            font=self.font,
            fill="white",
        )
        draw.text((8, 24), f"D {tr.difficulty:.2f}   0", font=self.small, fill="#dceae9")
        x = 67
        draw.rectangle((x, 30, x + 61, 34), fill="#45555d")
        draw.rectangle((x, 30, x + 61 * tr.difficulty, 34), fill="#55dbc2")
        draw.text((132, 24), "1", font=self.small, fill="#dceae9")
        draw.text(
            (152, 24),
            f"{tr.outcome}   R {tr.total:+.2f}   |   {tr.times[i]:.2f} s",
            font=self.small,
            fill="#dde7e9",
        )
        if tr.meta.get("node_id"):
            draw.text(
                (350, 24),
                f"{tr.meta['node_id']}  /  {tr.meta['timesteps']} steps",
                font=self.small,
                fill="#bbcdd6",
            )
        if view == "dad_pov":
            state = tr.dad_state_names[int(tr.flags["dad_state"][i])]
            draw.text(
                (8, self.height - 22),
                str(state).upper(),
                font=self.font,
                fill="white",
                stroke_width=1,
                stroke_fill="black",
            )


def mul_quat(a, b):
    result = np.empty(4)
    mujoco.mju_mulQuat(result, a, b)
    return result
