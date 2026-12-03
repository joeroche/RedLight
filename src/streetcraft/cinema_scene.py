"""World-space rendering of one immutable Sim v2 trajectory."""

import json
import math
import re
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from streetcraft import v2_contract as c
from streetcraft.scene_builder import build_v2_scene_xml


class ReplayGait:
    """Visual limb motion from recorded speed; never runs during RL simulation."""

    def __init__(self, model):
        self.model = model
        self.base_pos, self.base_quat = model.geom_pos.copy(), model.geom_quat.copy()
        self.people = [
            s.name
            for s in c.ACTOR_SLOTS
            if s.actor_type == c.ActorType.VRU and s.name not in ("cyc_0", "cyc_1", "cross_cyc")
        ]

    def apply(self, data):
        self.model.geom_pos[:] = self.base_pos
        self.model.geom_quat[:] = self.base_quat
        for name in self.people:
            j = self.model.joint(name + "_free").id
            q, d = self.model.jnt_qposadr[j], self.model.jnt_dofadr[j]
            # ASSUMPTION: measured speed drives stride amplitude and cadence;
            # why: avoid sliding figures without changing physics; drop when: articulated human rigs replace replay gait.
            speed = float(np.linalg.norm(data.qvel[d : d + 2]))
            upright = abs(data.qpos[q + 4]) + abs(data.qpos[q + 5]) < 0.35
            angle = (
                min(0.65, 0.38 * speed) * math.sin(data.time * (6.0 + min(speed, 5.0))) if upright else 0.0
            )
            for side, sign in (("l", 1), ("r", -1)):
                leg = self.model.geom(name + "_leg_" + side + "_visual").id
                shoe = self.model.geom(name + "_shoe_" + side + "_visual").id
                theta = sign * angle
                half = self.model.geom_size[leg, 1]
                self.model.geom_pos[leg, 0] += half * math.sin(theta)
                self.model.geom_pos[leg, 2] += half * (1.0 - math.cos(theta))
                self.model.geom_quat[leg] = [math.cos(theta / 2), 0.0, -math.sin(theta / 2), 0.0]
                self.model.geom_pos[shoe, 0] += 2 * half * math.sin(theta)
                self.model.geom_pos[shoe, 2] += 2 * half * (1.0 - math.cos(theta))


CAMERAS = ("birdseye", "driver_pov", "dad_pov")
# The critic expects Gym actions. Recorded steering and acceleration use rad and m/s².
FAN_STEER = np.linspace(-1, 1, 7, dtype=np.float32)
FAN_DRIVE = (-1.0, 0.0, 1.0)
FAN_ACTIONS = np.array([(s, a) for a in FAN_DRIVE for s in FAN_STEER], np.float32)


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
            if (
                str(z["obs_schema_hash"]) != c.OBS_SCHEMA_HASH
                or str(z["schema_version"]) != c.TRAJ_SCHEMA_VERSION
            ):
                raise ValueError("Archive schema mismatch")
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
        # Recorder labels transitions with their end time and stores the pre-action state.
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
        # Sample the curved radial boundary behind each far edge.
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


class ReplayScene:
    def __init__(self, trajectory, width, height, scores=None):
        self.tr = trajectory
        self.width, self.height = width, height
        self.scores = scores
        if scores is not None:
            self.q_range = (float(scores.min()), float(scores.max()))
        m = self.model = mujoco.MjModel.from_xml_string(
            build_v2_scene_xml(trajectory.meta.get("enable_potholes", False))
        )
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

        # Bake Dad's gaze on the archive clock so cuts, seeks and FPS changes agree.
        def xyz(name):
            start = m.joint(name + "_free").qposadr[0]
            return trajectory.qpos[:, start : start + 3]

        dad, kid = xyz("dad"), xyz("kid_0")
        states = trajectory.dad_state_names[trajectory.flags["dad_state"].astype(int)]
        # Aim slightly above kid's torso so sprint/escort keeps the street horizon and approaching cars in frame,
        # while look_back locks onto ego's hood/windshield.
        target = np.where(
            (states == "look_back")[:, None], self.pose[:, :3] + [0, 0, 0.85], kid + [0, 0, 1.28]
        )
        delta = target - (dad + [0, 0, 1.66])
        raw_elev = np.arctan2(delta[:, 2], np.linalg.norm(delta[:, :2], axis=1))
        # Clamp downward pitch in non-look_back states so Dad POV never stares straight into asphalt.
        clamped_elev = np.where(states == "look_back", np.clip(raw_elev, -0.22, 0.25), np.clip(raw_elev, -0.14, 0.20))
        angles = np.stack(
            [
                np.unwrap(np.arctan2(delta[:, 1], delta[:, 0])),
                clamped_elev,
            ],
            axis=1,
        )
        self.gaze = angles.copy()
        for j, dt in enumerate(np.diff(trajectory.times), 1):
            # ASSUMPTION: why: brief head turn avoids cutting on phase boundaries; drop when: recorded head pose.
            self.gaze[j] = self.gaze[j - 1] + (-np.expm1(-dt / 0.08)) * (angles[j] - self.gaze[j - 1])
        self.dad_vel = trajectory.qvel[:, m.joint("dad_free").dofadr[0] : m.joint("dad_free").dofadr[0] + 2]
        self.shell = np.flatnonzero((m.geom_bodyid == self.ego) & (m.geom_contype == 0))
        # MuJoCo normally skips rotation for body-aligned static visuals. The replay
        # shells change orientation after compilation, so use their actual transforms.
        m.geom_sameframe[self.shell] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE
        self.font = ImageFont.load_default(size=14)
        self.small = ImageFont.load_default(size=12)
        # Only the replay model owns this framebuffer. Allocate just the requested resolution.
        m.vis.global_.offwidth, m.vis.global_.offheight = width, height
        self.renderer = mujoco.Renderer(m, height=height, width=width)

    def close(self):
        self.renderer.close()

    def lamp(self, pos, size, rgba, matrix=None):
        scene = self.renderer.scene
        if scene.ngeom >= scene.maxgeom:
            raise ValueError("Replay effects exceed scene geometry capacity")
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
        # ASSUMPTION: why: six seconds of tire residue reads in moving views; drop when: calibrated asphalt decay.
        t = tr.times[i]
        start = tr.times.searchsorted(t - 6.0)
        # Fixed archive-relative sampling makes seeks and different render rates identical.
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
        if tr.flags["van_hazard_on"][i]:
            for n, color in zip(c.VAN_HAZARD_GEOMS, tr.van_hazards[i]):
                self.lamp(d.geom_xpos[self.model.geom(n).id], [0.14, 0.18, 0.14], [*color[:3], 0.44])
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
                        axes,
                    )

    def camera(self, view, i, pitch, roll):
        d = self.data
        ego = d.xpos[self.ego]
        if view == "birdseye":
            cam = mujoco.MjvCamera()
            cam.lookat[:] = [ego[0] + 6, ego[1], 0.1]
            cam.azimuth, cam.elevation, cam.distance = 90, -79, 38
            self.renderer.update_scene(d, camera=cam)
            return
        self.renderer.update_scene(d, camera=view)
        if view == "dad_pov":
            dad = d.body("dad").xpos
            yaw, elevation = self.gaze[i]
            direction = np.array([math.cos(yaw), math.sin(yaw)])
            dad_spd = float(np.linalg.norm(self.dad_vel[i]))
            # Subtle stride bob during sprint/escort, grounded purely on recorded time/speed.
            bob = min(0.035, 0.007 * dad_spd) * math.sin(self.tr.times[i] * 11.0)
            eye = dad + np.r_[direction * 0.24, 1.66 + bob]
            forward = np.r_[direction * math.cos(elevation), math.sin(elevation)]
            up = np.array([0, 0, 1.0])
        else:
            axes = d.xmat[self.ego].reshape(3, 3)
            eye = ego + axes @ [0.98, 0.22, 0.95]
            forward = unit(axes @ [1.0, 0.0, -0.115 - pitch])
            up = axes @ [0.0, -math.sin(roll), math.cos(roll)]
        right = unit(np.cross(forward, up))
        for cam in self.renderer.scene.camera:
            cam.pos[:] = eye
            cam.forward[:] = forward
            cam.up[:] = unit(np.cross(right, forward))

    def frame(self, t, view):
        if view not in CAMERAS:
            raise ValueError(f"Unknown camera {view}")
        tr, m, d = self.tr, self.model, self.data
        i = tr.index(t)
        d.qpos[:], d.qvel[:], d.time = tr.qpos[i], tr.qvel[i], tr.times[i]
        m.geom_rgba[:] = tr.geom_rgba[i]
        self.gait.apply(d)
        steer, accel = tr.action(d.time)
        # ASSUMPTION: why: compress commanded load into small body angles; drop when: measured suspension telemetry.
        speed = np.linalg.norm(self.vel[i, :2])
        # A held brake has little load transfer once the recorded car has stopped.
        load = accel if accel >= 0 else accel * math.tanh(speed)
        pitch = -0.085 * math.tanh(load / 4.5)
        roll = 0.095 * math.tanh((speed * self.vel[i, 5] + speed * steer) / 4.5)
        tilt = np.empty(4)
        mujoco.mju_euler2Quat(tilt, np.array([roll, pitch, 0.0]), "xyz")
        m.geom_pos[self.shell] = rotate(tilt, self.gait.base_pos[self.shell])
        m.geom_quat[self.shell] = np.array([mul_quat(tilt, q) for q in self.gait.base_quat[self.shell]])
        # Forward kinematics alone suffices for camera, geometry and lighting transforms.
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_camlight(m, d)
        self.camera(view, i, pitch, roll)
        self.effects(i)
        frame = Image.fromarray(self.renderer.render())
        draw = ImageDraw.Draw(frame, "RGBA")
        if view == "birdseye":
            self.technical(draw, i)
        if view == "driver_pov":
            # Sleek dashboard cowl + live telemetry pill aligned with post-hoc pitch/roll.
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
            draw.text((144, h - 20), "BRK" if brake_f > 0.05 else "THR" if throt_f > 0.05 else "CST", font=self.small, fill="#ffd0bf" if brake_f > 0.05 else "#b8efe2")
        self.header(draw, i, view)
        return frame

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
            # Numeric key uses the same colors as the projected candidate cells.
            cell = 37
            x0 = self.width - 7 * cell - 49
            draw.rectangle((x0 - 6, 45, self.width, 116), fill=(12, 21, 29, 224))
            draw.text(
                (x0, 46), "Q(s,a)    steer right (-1)  to  left (+1)", font=self.small, fill="#dceae9"
            )
            for row, name in enumerate(("Brake", "Coast", "Drive")):
                draw.text((x0, 63 + 17 * row), name, font=self.small, fill="#cbdce0")
            for k, (s_val, drive) in enumerate(FAN_ACTIONS):
                # Concentric bands encode brake / coast / drive. Positive steer points left.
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
