"""Post-production views of a recorded Sim v2.1 encounter. No simulation stepping."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import json
import math
from pathlib import Path
import subprocess
import tempfile

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import cinema_audio_v2p1 as audio
from .cinema_v2p1_scene import build_cinema_v2p1_scene_xml, MANIFEST, attachments, HUMANS
from .v2p1_contract import SIGNAL_LENS_GEOMS

ROOT_OUT = Path('.viz/cinema-opener')
BRAND_LOGO_PATH = Path(__file__).resolve().parents[2] / '.viz/cinema-opener/branding/redlight_logo.png'
BEATS = ('beat1_dad_pov', 'beat2_driver_pov', 'beat3_tech_pov', 'beat4_title_cut', 'beat5_multi_ghost')
# ASSUMPTION: fallback durations and source ranges when a custom hero lacks ball_crossed_curb;
# why: dynamic beat_spec anchors cuts relative to recorded curb-cross & recovery events; drop when: fixed multi-cut manifest is supplied.
DURATIONS = (4.2, 4.8, 8., 2.4, 7.5)
RANGES = ((3.15, 4.20), (2.40, 7.20), (2.20, 5.40), (5.40, 5.40), (2.80, 8.00))
SLIP_ONSET, TRAIL_SECONDS = .18, 6.
GHOST_COLOR = {'crash': (.93, .12, .19), 'near_miss': (1., .59, .10), 'clean': (.08, .9, .69)}
CORNER_SIGNS = np.array(list(product((-1., 1.), repeat=3)))
EDGES = [(i, i ^ bit) for i in range(8) for bit in (1, 2, 4) if i < (i ^ bit)]
IDENTITY = np.eye(3).ravel()
G = mj.mjtGeom


def provenance_label(provenance):
    if provenance['kind'] == 'behavior_cloning':
        return 'BC + Classical'
    if provenance['kind'] == 'classical':
        return 'Classical'
    if provenance['kind'] == 'scripted_reference':
        return 'SCRIPTED REFERENCE'
    if provenance['kind'] == 'checkpoint':
        digest = provenance.get('checkpoint_sha256')
        return 'LEARNED CHECKPOINT' + (f' ({digest[:10]})' if digest else '')
    raise ValueError(f"Unrecognized controller provenance {provenance['kind']!r}")


def replay_facts(meta):
    """Read wrapper outcomes without replacing the archived native outcome.

    Older recorders overwrote caller outcome; comparison/explicit legal flags
    retain wrapper truth. NPC casualties remain separate from ego recovery.
    """
    facts = dict(meta)
    facts.update(meta.get('comparison', {}))
    physical = facts.get('physical_goal')
    valid = facts.get('valid_clear')
    if physical is True and valid is False and (facts.get('red_entry') or facts.get('outcome') == 'illegal_goal'):
        facts['outcome'] = 'illegal_goal'
    elif valid is True:
        facts['outcome'] = 'valid_clear'
    return facts


def category(meta):
    facts = replay_facts(meta)
    if facts.get('ego_harm', facts.get('harm', 0)) > 0 or facts['outcome'] in ('collision', 'crash'):
        return 'crash'
    if facts['outcome'] == 'illegal_goal':
        return 'illegal_goal'
    recovered = facts.get('valid_clear', facts.get('outcome') in ('goal_reached', 'valid_clear'))
    active_npc = any(e.get('harm', 0) > 0 or e.get('v_rel_mps', 0) > 0
                     for e in facts.get('npc_contacts', []))
    unknown_npc = 'npc_contacts' not in facts and facts.get('npc_collision_count', 0) > 0
    if recovered and (facts.get('clean_recovered') is False or active_npc or unknown_npc
                      or facts.get('dead_vrus') or facts.get('incapacitated_vrus')):
        return 'npc_incident'
    # HARD LIMIT: why: brief defines near-miss by signed hull distance; drop when: requirement changes.
    if facts.get('min_clearance_m', float('inf')) < .35 or not recovered:
        return 'near_miss'
    return 'clean'


@dataclass
class Ghost:
    time: np.ndarray
    pos: np.ndarray
    quat: np.ndarray
    outcome: str
    label: str
    impact_t: float | None = None
    rear_impact: bool = False
    name: str = ""
    color: tuple[float, float, float] | None = None


def car_models_overlap(position_a,axes_a,position_b,axes_b):
    half=np.array([2.3,.95])
    a,b=np.asarray(axes_a)[:2,:2],np.asarray(axes_b)[:2,:2]
    delta=np.asarray(position_b)[:2]-np.asarray(position_a)[:2]
    for axis in (a[:,0],a[:,1],b[:,0],b[:,1]):
        radius_a=sum(half[k]*abs(float(a[:,k]@axis))for k in range(2))
        radius_b=sum(half[k]*abs(float(b[:,k]@axis))for k in range(2))
        if abs(float(delta@axis))>=radius_a+radius_b:return False
    return True


def load_ghosts(directory):
    files = sorted(Path(directory).glob('*.npz'))
    if not files:
        raise ValueError(f'No ghost trajectories in {directory}')
    ghosts = []
    for path in files:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z['metadata_json']))
            impact_t = None
            if 'ego_contact_offsets' in z:
                offs = np.asarray(z['ego_contact_offsets'])
                if 'ego_contact_harm' in z:
                    ch = np.asarray(z['ego_contact_harm'])
                    for k in range(len(offs) - 1):
                        a, b = int(offs[k]), int(offs[k + 1])
                        if b > a and float(np.sum(ch[a:b])) > 0.0:
                            impact_t = float(z['time_hi'][k])
                            break
                if impact_t is None and 'ego_contact_harm' not in z:
                    nz = np.flatnonzero(np.diff(offs) > 0)
                    if len(nz):
                        impact_t = float(z['time_hi'][nz[0]])
            rear_hit = any(tok in path.stem for tok in ('tailgater', 'rear')) and float(meta.get('ego_harm', 0.0)) < 45.0
            ghosts.append(Ghost(z['time_hi'], z['ego_pos'], z['ego_quat'], category(meta),
                                provenance_label(meta['controller_provenance']), impact_t, rear_hit, path.stem))
    return ghosts


def terminal_time(ghost):
    """End a failed trace at harmful contact or the first sustained stop."""
    if ghost.outcome == 'crash' and ghost.impact_t is not None:
        return ghost.impact_t
    if ghost.outcome != 'clean':
        # ASSUMPTION: why: <0.2 m over 0.5 s after launch identifies recorded washout;
        # drop when: explicit stall telemetry supplies a causal terminal event.
        for i in range(np.searchsorted(ghost.time, 1.), len(ghost.time), 25):
            j = np.searchsorted(ghost.time, ghost.time[i] + .5)
            if j < len(ghost.time) and np.max(np.linalg.norm(ghost.pos[i:j+1, :2] - ghost.pos[i, :2], axis=1)) < .2:
                return float(ghost.time[j])
    return float(ghost.time[-1])


def montage_batches(tr, ghosts, batch_dirs=None):
    """Curate real trajectories; generation numbers are editorial scripted tier names."""
    if batch_dirs:
        if len(batch_dirs) != 4:
            raise ValueError('--batch-dirs requires exactly four chronological rollout buckets')
        groups = [load_ghosts(d) for d in batch_dirs]
    else:
        groups = [[g for g in ghosts if 's1_' in g.name],
                  [g for g in ghosts if 's2_' in g.name],
                  [g for g in ghosts if 's3_' in g.name or 's4_recovery' in g.name],
                  [g for g in ghosts if 's5_formation' in g.name]]
        if any(not group for group in groups):
            raise ValueError('Missing montage tier: record --montage-additions-only or supply --batch-dirs')
    result = []
    end = float(tr.time_hi[-1])
    # ASSUMPTION: why: highlight in-points omit repeated uneventful travel in a 4-tier montage;
    # drop when: a new public scenario or checkpoint bucket needs different editorial in-points.
    for idx, (group, start, rate) in enumerate(zip(groups, (0., 4.5, 7.3, 0.), (1., 1.25, 1.25, 1.))):
        stop = max(terminal_time(g) for g in group)
        if idx == 3:
            stop = min(stop, end - 2.)
        if stop <= start:
            raise ValueError(f'Batch {idx+1} has no moving footage after highlight in-point {start}')
        labels = sorted({g.label for g in group})
        provenance = ('SCRIPTED TRAINING MONTAGE' if labels == ['SCRIPTED REFERENCE'] else
                      labels[0] if len(labels) == 1 else 'MIXED CONTROLLER TIER')
        label = ('GEN 01', 'GEN 12', 'GEN 45', 'GEN 120')[idx] if provenance == 'SCRIPTED TRAINING MONTAGE' else f'TIER {idx+1:02d}'
        result.append(dict(label=label, provenance=provenance, source_start=start, source_end=stop,
                           rate=rate, controller_labels=labels, ghosts=group))
    result.append(dict(label='SOLO HERO', provenance=tr.label, source_start=result[-1]['source_end'],
                       source_end=end, rate=1., ghosts=[]))
    return result


class Recording:
    def __init__(self, path, require_opener=True):
        with np.load(path, allow_pickle=False) as z:
            self.meta = json.loads(str(z['metadata_json']))
            for key in ('time_hi qpos_hi qvel_hi actor_present actor_ids slot_names occluded_mask '
                        'ego_pos ego_quat ego_vel ego_wheel_angles ego_steer_angles ego_wheel_contact '
                        'ego_wheel_slip ego_brake_force signal_lenses van_hazards vru_limb_poses '
                        'vru_body_names event_flags event_flag_names').split():
                setattr(self, key, z[key])
            for opt in ('time_20hz', 'observations', 'actions', 'physical_actions'):
                setattr(self, opt, z[opt] if opt in z.files else None)
            self.difficulty = float(z['difficulty']) if 'difficulty' in z.files else float(self.meta.get('difficulty', 0.55))
            prov = self.meta.get('controller_provenance', {})
            self.rain = bool(self.meta.get('rain', prov.get('rain', False)))
            self.puddle_zones = list(self.meta.get('puddle_zones', prov.get('puddles', [])))
        if not len(self.time_hi) or not np.isfinite(self.time_hi).all():
            raise ValueError('Recording has no finite replay clock')
        if require_opener and self.time_hi[-1] < 2.0:
            raise ValueError('Hero recording is too short for five-beat opener')
        self.mask_slot = {n: i for i, n in enumerate(self.slot_names)}
        self.events = dict(zip(self.event_flag_names, self.event_flags.T, strict=True))
        self.slip = np.maximum(self.ego_wheel_slip.max(axis=1), self.events['skid_intensity'])
        self.label = provenance_label(self.meta['controller_provenance'])

    def index(self, t):
        return min(len(self.time_hi)-1, int(np.searchsorted(self.time_hi, t, side='left')))


def _curb_time(tr):
    hits = np.flatnonzero(tr.events['ball_crossed_curb'] > 0.5)
    if len(hits):
        return float(tr.time_hi[hits[0]])
    return float(min(3.1, 0.35 * tr.time_hi[-1]))


def _piecewise_knots(tr, beat_idx):
    """Return (out_knots, src_knots) for a single beat so normal speed, super-close slow-mo, and rewinds lock cleanly."""
    tc = _curb_time(tr)
    te = float(tr.time_hi[-1])
    if beat_idx == 1:
        s0 = 0.0 if tc >= 4.5 else max(0.0, tc - 1.50)
        s3 = min(te, tc + 2.75)
        s1 = min(s3 - 0.80, max(s0 + 0.40, tc + 0.65))
        s2 = min(s3 - 0.25, max(s1 + 0.30, tc + 2.05))
        d0 = max(0.20, s1 - s0)              # 1.0x normal speed through yard catch & long throw
        d1 = max(0.30, (s2 - s1) / 0.30)     # ~0.30x slow-mo ONLY when blue car is super close
        d2 = max(0.25, (s3 - s2) / 0.65)     # complete full swerve & dad grab smoothly before cut
        return [0.0, d0, d0 + d1, d0 + d1 + d2], [s0, s1, s2, s3]
    if beat_idx == 2:
        s0 = max(0.0, tc - 0.90)
        s1 = min(te, tc + 2.65)
        dur = max(0.60, s1 - s0)             # 1.0x real-time cockpit through kid swerve & lane return
        return [0.0, dur], [s0, s1]
    if beat_idx == 3:
        s0 = max(0.0, tc - 2.60)
        s1 = min(te, tc + 2.30)
        return [0.0, 7.8], [s0, s1]
    if beat_idx == 4:
        s_hold = min(te, tc + 1.80)
        return [0.0, 2.4], [s_hold, s_hold]
    # Beat 5: replay ENTIRE continuous gauntlet from start (0.0 -> te) with 3D RL clones + navigated paths
    s0 = 0.0
    s_mid = min(te * 0.45, max(s0 + 0.5, 1.25))
    s1 = te
    d_lead = max(0.45, (s_mid - s0) / 1.20)  # brisk launch showing upstream fallen bike + hidden tailgater
    d_act = max(0.80, (s1 - s_mid) / 1.08)   # smooth continuous pursuit through all 4 gauntlet stages to recovery
    return [0.0, d_lead, d_lead + d_act], [s0, s_mid, s1]


def timeline(tr, fps, smoke=False, batches=None):
    # ASSUMPTION: why: smoke mode samples each beat in four frames; drop when: longer preview requested.
    specs = [_piecewise_knots(tr, b) for b in range(1, 6)]
    if smoke:
        counts = [4] * 5
        specs = [([0.0, 4.0 / fps], [sk[0], sk[-1]]) for _, sk in specs]
    else:
        counts = [max(1, round(ok[-1] * fps)) for ok, _ in specs]
    segments = []
    if batches:
        cursor = 0
        for batch in batches:
            n = 1 if smoke else max(1, round((batch['source_end']-batch['source_start']) / batch['rate'] * fps))
            segments.append({k:v for k,v in batch.items() if k != 'ghosts'} |
                            dict(start=cursor/fps, end=(cursor+n)/fps, frame_count=n,
                                 trajectories=[g.name for g in batch['ghosts']]))
            cursor += n
        counts[4] = cursor
        specs[4] = ([0., cursor/fps], [segments[0]['source_start'], segments[-1]['source_end']])
    cuts = (np.r_[0, np.cumsum(counts)] / fps).tolist()
    beats = [dict(beat=i + 1, start=cuts[i], end=cuts[i + 1]) for i in range(5)]

    out_all, src_all, overrides = [0.0], [specs[0][1][0]], []
    for idx, ((ok, sk), b) in enumerate(zip(specs, beats, strict=True)):
        scale = (b['end'] - b['start']) / max(1e-6, ok[-1])
        seg_out = [b['start'] + o * scale for o in ok]
        if idx == 0:
            out_all.extend(seg_out[1:])
            src_all.extend(sk[1:])
        else:
            out_all.extend(seg_out[1:])
            src_all.extend(sk[1:])
        for a, z, sa, sz in zip(seg_out[:-1], seg_out[1:], sk[:-1], sk[1:]):
            overrides.append(dict(start=a, end=z, source_start=sa, source_end=sz))

    if segments:
        overrides = [o for o in overrides if o['start'] < cuts[4]]
        overrides.extend(dict(start=cuts[4]+s['start'], end=cuts[4]+s['end'],
                              source_start=s['source_start'], source_end=s['source_end']) for s in segments)
    event = [dict(name='batch_reset', time=cuts[4]+s['start'], clock='output') for s in segments[1:4]]
    for name, flag in [('car_horn', 'horn_active')]:
        starts = np.flatnonzero(np.diff(np.r_[0, tr.events[flag] > 0].astype(int)) == 1)
        event.extend(dict(name=name, time=float(tr.time_hi[k]), clock='source', origin=flag) for k in starts)
    b3_s0, b3_s1 = specs[2][1][0], specs[2][1][-1]
    window = (tr.time_hi >= b3_s0) & (tr.time_hi <= b3_s1)
    if np.any(window):
        k = np.flatnonzero(window)[np.argmax(tr.slip[window])]
        event.append(dict(name='tire_screech', time=float(tr.time_hi[k]), clock='source', origin='peak recorded slip'))
    if not any(e['name'] == 'car_horn' for e in event):
        grab = np.flatnonzero(tr.events['dad_grab'])
        if len(grab):
            event.append(dict(name='car_horn', time=float(tr.time_hi[grab[0]]), clock='source',
                              origin='editorial near-miss cue at recorded grab'))
    return dict(batch_segments=segments, duration=cuts[-1], beats=beats, frame_counts=counts, fps=fps, events=event,
                beat_curves=[dict(beat=i + 1, out_knots=ok, src_knots=sk) for i, (ok, sk) in enumerate(specs)],
                time_map=dict(output_times=out_all, source_times=src_all),
                source_overrides=overrides)


def unit(v):
    return v / np.linalg.norm(v)


class Projection:
    """Pixel centers use integer coordinates. OpenGL looks along forward with +Y up."""
    def __init__(self, scene, width, height):
        cam = mj.mjv_averageCamera(*scene.camera)
        f = height*cam.frustum_near / (cam.frustum_top-cam.frustum_bottom)
        self.K = np.array([[f, 0, (width-1)/2], [0, f, (height-1)/2], [0, 0, 1.]])
        right = unit(np.cross(cam.forward, cam.up))
        R = np.stack([right, -unit(np.cross(right, cam.forward)), unit(cam.forward)])
        self.Rt = np.column_stack((R, -R @ cam.pos))
        self.P = self.K @ self.Rt

    def __call__(self, points):
        pts = np.asarray(points)
        uvw = pts @ self.P[:, :3].T + self.P[:, 3]
        return uvw[..., :2] / uvw[..., 2:3]


def view_from(eye, target):
    forward = np.asarray(target) - eye
    cam = mj.MjvCamera()
    cam.lookat[:] = target
    cam.distance = np.linalg.norm(forward)
    cam.elevation = np.degrees(np.arctan2(forward[2], np.linalg.norm(forward[:2])))
    cam.azimuth = np.degrees(np.arctan2(forward[1], forward[0]))
    return cam


def mat(q):
    out = np.empty(9)
    mj.mju_quat2Mat(out, q)
    return out.reshape(3, 3)


def extra(scene, kind, size, pos, rgba, axes=IDENTITY):
    if scene.ngeom >= scene.maxgeom:
        raise ValueError('Replay geoms exceed allocated scene capacity')
    g = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(g, kind, np.asarray(size, float), np.asarray(pos, float),
                    np.ascontiguousarray(axes, dtype=float).ravel(), np.asarray(rgba, np.float32))
    g.category = mj.mjtCatBit.mjCAT_DECOR
    # HARD LIMIT: replay decorations have no native model object or segmentation ID;
    # why: mjv_initGeom retains these fields and reused slots can crash segmentation;
    # drop when: decorations receive a separate supported segmentation namespace.
    g.objtype = mj.mjtObj.mjOBJ_UNKNOWN
    g.objid = -1
    g.segid = -1
    scene.ngeom += 1
    return g


def line3(scene, a, b, radius, color):
    g = extra(scene, G.mjGEOM_CAPSULE, (radius, radius, radius), a, color)
    mj.mjv_connector(g, G.mjGEOM_CAPSULE, radius, a, b)


class Replay:
    def __init__(self, tr, width, height,live_fast=False):
        self.tr, self.width, self.height = tr, width, height
        self.m = mj.MjModel.from_xml_string(build_cinema_v2p1_scene_xml(tr.meta['enable_potholes']))
        if live_fast:
            # HARD LIMIT: why: live latency over antialiasing; drop when: requirement changes.
            self.m.vis.quality.offsamples=0
            self.m.vis.quality.shadowsize=0
        self.d = mj.MjData(self.m)
        self.d.mocap_pos[:] = tr.meta['mocap_pos']
        self.d.mocap_quat[:] = tr.meta['mocap_quat']
        self.r = mj.Renderer(self.m, height=height, width=width, max_geom=16000)
        self.rgba = self.m.geom_rgba.copy()
        self.actor_geoms = []
        for name in tr.actor_ids:
            members = {self.m.body(str(name)).id}
            for bid, parent in enumerate(self.m.body_parentid):
                if parent in members:
                    members.add(bid)
            self.actor_geoms.append(np.flatnonzero(np.isin(self.m.geom_bodyid, list(members))))
        self.lenses = [self.m.geom(n).id for n in SIGNAL_LENS_GEOMS]
        self.hazards = self.m.geom('van__van_hazards').id
        self.brakes = self.m.geom('ego__ego_taillamps').id
        self.wheel_q = [self.m.joint(f'ego_wheel{i}').qposadr[0] for i in range(4)]
        self.steer_q = [self.m.joint(f'ego_steer{i}').qposadr[0] for i in range(2)]
        self.limb_ids = np.array([self.m.body(str(n)).id for n in tr.vru_body_names])
        self.limb_index = {n: i for i, n in enumerate(tr.vru_body_names)}

        self.limb_mounts = []
        meshes = {a['name']: a for a in json.loads(MANIFEST.read_text())['assets']}
        for owner, family in HUMANS.items():
            if owner == 'mom':
                continue
            for mesh, pivot, _ in attachments(meshes, family):
                part = mesh[len(family)+1:]
                if not part.endswith(('_l', '_r')):
                    continue
                segment = part.replace('shoe_', 'shin_')
                limb = owner+'_'+segment
                gid = self.m.geom(limb+'__'+mesh).id
                self.limb_mounts.append((owner, mesh, gid, limb, meshes[mesh]['attachment'], family))
        self.mesh_offsets = self.m.mesh_pos.copy()
        self.mesh_axes = np.array([mat(q) for q in self.m.mesh_quat])
        self.ghost_parts = (
            (self.m.mesh('ego_chassis').id, 2 * int(self.m.mesh('ego_chassis').id),
             self.m.geom('ego__ego_chassis').size.copy(), np.array([0., 0., -.50]), None, 0.48),
            *((self.m.mesh(name).id, 2 * int(self.m.mesh(name).id),
               self.m.geom('ego__'+name).size.copy(),np.array([0.,0.,-.50]),rgb,1.)
              for name,rgb in (('ego_interior',(.045,.05,.06)),('ego_headlamps',(.95,.95,.72)))),
            (self.m.mesh('ego_glass').id, 2 * int(self.m.mesh('ego_glass').id),
             self.m.geom('ego__ego_glass').size.copy(), np.array([0., 0., -.50]), (.09, .15, .23), 0.56),
            *((self.m.mesh('ego_tire').id, 2 * int(self.m.mesh('ego_tire').id),
               self.m.geom('ego_wheel0__ego_tire').size.copy(), np.array([wx, wy, -.165]), (.11, .12, .14), 0.68)
              for wx in (-1.35, 1.35) for wy in (-.82, .82)),
        )
        self._tracks()
        self.dad_geoms = self.actor_geoms[list(tr.actor_ids).index('dad')]
        self.kid0_geoms = self.actor_geoms[list(tr.actor_ids).index('kid_0')]
        self.dist_line = np.zeros(6)
        self.current_distance = 0.
        self.rain = bool(getattr(tr, 'rain', False))
        if self.rain:
            # Darken wet asphalt and cool overcast sky for rainy triage encounters.
            mat_id = self.m.material('asphalt_mat').id
            self.m.mat_rgba[mat_id] = [0.68, 0.72, 0.78, 1.0]
            self.m.mat_specular[mat_id] = 0.65
            self.m.mat_shininess[mat_id] = 0.75
            self.m.light_diffuse[:] *= 0.78
            self.rgba = self.m.geom_rgba.copy()

    def _tracks(self):
        tr = self.tr
        m, d = self.m, self.d
        self.active = (tr.slip[:, None] > SLIP_ONSET) & tr.ego_wheel_contact
        self.patches = np.full((*self.active.shape,3), np.nan)
        wheels = {m.geom(f'ego_tire{k}').id:k for k in range(4)}
        for i in np.flatnonzero(self.active.any(axis=1)):
            d.qpos[:] = tr.qpos_hi[i]
            d.qvel[:] = tr.qvel_hi[i]
            if i:
                mj.mj_integratePos(m, d.qpos, d.qvel, -m.opt.timestep)
            mj.mj_forward(m,d)
            points = [[] for _ in range(4)]
            for contact in d.contact:
                if contact.dist > 0:
                    continue
                for gid,other in ((contact.geom1,contact.geom2),(contact.geom2,contact.geom1)):
                    if gid in wheels:
                        surface = m.geom(int(other)).name or ''
                        if surface == 'road_ground' or (surface.startswith(('sidewalk','grass'))
                                                        and abs(contact.frame[2]) > .7):
                            points[wheels[gid]].append(contact.pos.copy())
            for k in np.flatnonzero(self.active[i]):
                if not points[k]:
                    raise ValueError(f'Recorded tyre contact missing at sample {i}, wheel {k}')
                self.patches[i,k] = np.mean(points[k],axis=0)
                # ASSUMPTION: why: place rubber above the existing painted road layers;
                # drop when: the renderer can apply a depth-biased surface decal.
                self.patches[i,k,2] += .016
        # ASSUMPTION: why: 25 Hz leaves sub-wheelbase distances between adjacent marks;
        # drop when: measured camera motion resolves shorter segments.
        self.stride = max(1, round(.04 / np.median(np.diff(tr.time_hi))))
        self.mark_segments = []
        for wheel, active in enumerate(self.active.T):
            edges = np.diff(np.r_[False, active, False].astype(int))
            for first, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
                knots = np.unique(np.r_[np.arange(first, stop, self.stride), stop-1])
                self.mark_segments.extend((a, b, wheel) for a,b in zip(knots, knots[1:]))

    def pose(self, i):
        tr, m, d = self.tr, self.m, self.d
        d.qpos[:] = tr.qpos_hi[i]
        d.qvel[:] = tr.qvel_hi[i]
        d.qpos[self.wheel_q] = tr.ego_wheel_angles[i]
        d.qpos[self.steer_q] = tr.ego_steer_angles[i]
        d.time = tr.time_hi[i]
        # mj_step records integrated qpos and pre-integration Cartesian transforms.
        # Reverse its single position integration, including ticks with a fresh actor update.
        if i and tr.time_hi[i] != tr.time_hi[i-1]:
            mj.mj_integratePos(m, d.qpos, d.qvel, -m.opt.timestep)
        mj.mj_forward(m, d)
        # HARD LIMIT: why: reference positions and rotations were stored as float32;
        # drop when: recording precision or integration order changes.
        known = tr.vru_limb_poses[i]
        if not (np.allclose(d.xpos[self.limb_ids], known[:, :3], rtol=2e-6, atol=2e-6)
                and np.allclose(d.xquat[self.limb_ids], known[:, 3:], rtol=2e-6, atol=2e-6)):
            raise ValueError(f'Recorded limb transforms disagree with forward kinematics at {d.time:g} s')
        m.geom_rgba[:] = self.rgba
        colors = np.tile([[1., .07, .035], [1., .63, .06], [.06, .94, .48]], (4, 1))
        m.geom_rgba[self.lenses, :3] = colors * np.where(tr.signal_lenses[i, :, None] > 0, 1., .095)
        m.geom_rgba[self.hazards] = tr.van_hazards[i, 0]
        m.geom_rgba[self.brakes, :3] *= .62 + .38*tr.ego_brake_force[i]
        for gids, present in zip(self.actor_geoms, tr.actor_present[i], strict=True):
            if not present:
                m.geom_rgba[gids, 3] = 0
        # Recorder takes limb world transforms at the last kinematics pass before integration.
        # Assemble the visual chain at the recorded angles, starting from the current root.
        puts = {}
        cache = {}
        for owner, mesh, gid, limb, attachment, family in self.limb_mounts:
            if m.geom_rgba[gid, 3] == 0:
                continue
            key = owner, attachment['parent']
            if key not in puts:
                root = m.body(owner).id
                axes = d.xmat[root].reshape(3, 3)
                mesh_id = m.mesh(family+'_torso').id
                torso = m.geom(owner+'__'+family+'_torso').id
                puts[key] = (d.geom_xpos[torso]-axes @ self.mesh_offsets[mesh_id], axes)
            origin, parent_axes = puts[key]
            pos = origin + parent_axes @ attachment['pos']
            if limb not in cache:
                cache[limb] = mat(tr.vru_limb_poses[i, self.limb_index[limb], 3:].astype(float))
            axes = cache[limb]
            puts[owner, mesh] = (pos, axes)
            mid = m.geom_dataid[gid]
            d.geom_xpos[gid] = pos + axes @ self.mesh_offsets[mid]
            d.geom_xmat[gid] = (axes @ self.mesh_axes[mid]).ravel()
        # ASSUMPTION: +0.34 m visual carry lift during dad_grab after kinematics check;
        # why: visually tuck kid_0 into Dad's arms without altering recorded physics transforms;
        # drop when: articulated hand constraints replace visual carry lift.
        if 'dad_grab' in tr.events and tr.events['dad_grab'][i] > 0.5:
            for gid in self.kid0_geoms:
                d.geom_xpos[gid, 2] += 0.34
        self.current_distance = mj.mj_geomDistance(m, d, m.geom('ego_hull').id,
                                                  m.geom('kid_0_hull').id, 1e4, self.dist_line)

    def camera(self, beat, t=0.0):
        d, m = self.d, self.m
        pos = lambda name: d.xpos[m.body(name).id]
        ego, kid0, kid1, dad = pos('ego'), pos('kid_0'), pos('kid_1'), pos('dad')
        ball = d.geom_xpos[m.geom('football_hull').id]
        if beat == 1:
            # First-person Dad POV at eye level looking slightly south-east over the yard catch then up the street
            dad_axes = d.xmat[m.body('dad').id].reshape(3, 3)
            eye = dad + dad_axes @ np.array([-0.85, -0.75, 1.56])
            tc = _curb_time(self.tr)
            u = float(np.clip((t - tc) / 0.45, 0.0, 1.0))
            blend = u * u * (3.0 - 2.0 * u)
            catch_look = 0.42 * (kid0 + [0, 0, .48]) + 0.36 * (kid1 + [0, 0, .58]) + 0.22 * ball
            danger_look = 0.46 * (kid0 + [0, 0, .62]) + 0.42 * (ego + [0, 0, .48]) + 0.12 * ball
            target = (1.0 - blend) * catch_look + blend * danger_look
            return view_from(eye, target)
        if beat == 2:
            return 'driver_pov'
        if beat == 3:
            focus = .39 * ego + .46 * kid0 + .15 * pos('parked_occ') + [0, -1.1, 0]
            spread = abs(kid0[0] - ego[0])
            return view_from(focus + [.45, -7.4, 9.4 + .49 * spread], focus + [0, 0, .35])
        # Beat 5: low helicopter street-canyon pursuit inside |-6m| buildings framing tailgater + full 4-stage gauntlet ahead
        x_track = float(np.clip(ego[0], -2.0, 102.0))
        focus = np.array([x_track + 6.0, -1.2, 0.50])
        eye = np.array([x_track - 21.5, -2.5, 9.6])
        if t < 3.2:
            bicycle = pos('cyc_0') + [0,0,.35]
            close_eye = bicycle + [-12.,-7.,8.]
            u = float(np.clip((t-1.9)/1.3,0.,1.));u=u*u*(3.-2.*u)
            return view_from(close_eye*(1-u)+eye*u,bicycle*(1-u)+focus*u)
        return view_from(eye, focus)

    def tyre_fx(self, i):
        t, sc = self.tr.time_hi, self.r.scene
        start = np.searchsorted(t, t[i]-TRAIL_SECONDS)
        step = self.stride
        for k, last, wheel in self.mark_segments:
            if last <= start or k >= i:
                continue
            end = min(last, i)
            a, b = self.patches[[k, end], wheel].copy()
            delta = b-a
            length = np.linalg.norm(delta[:2])
            if length == 0:
                continue
            ux, uy = delta[:2]/length
            axes = np.array([[ux, -uy, 0], [uy, ux, 0], [0, 0, 1]])
            mark_col = (.035,.045,.060,.55) if self.rain else (.055,.050,.046,.72)
            extra(sc, G.mjGEOM_BOX, (length/2, .075, .002), (a+b)/2, mark_col, axes)
            age = t[i]-t[k]
            # ASSUMPTION: why: sparse puffs keep the contact patch visible; drop when: measured spray replaces them.
            if wheel >= 2 and age < .65 and (k//step) % 2 == 0:
                if self.rain:
                    in_pud = any(x0 <= a[0] <= x1 and y0 <= a[1] <= y1 for x0, x1, y0, y1 in self.tr.puddle_zones)
                    scale = 1.65 if in_pud else 1.0
                    center = a + [0, np.sin(k)*0.11*scale, .10+.45*age*scale]
                    rad = (.08+.26*age)*scale
                    extra(sc, G.mjGEOM_ELLIPSOID, (rad*1.5, rad*.85, rad*.85), center,
                          (.72,.84,.96,.28*(1-age/.65)))
                else:
                    center = a + [0, np.sin(k)*.07, .12+.38*age]
                    rad = .09+.22*age
                    extra(sc, G.mjGEOM_ELLIPSOID, (rad*1.4, rad, rad*.75), center,
                          (.78,.77,.74,.16*(1-age/.65)))
        self.water_spray(i)

    def water_spray(self, i):
        """Post-hoc wet contact spray; never alter recorded traction or motion."""
        if not self.rain:
            return
        speed=float(np.linalg.norm(self.tr.ego_vel[i,3:]))
        # ASSUMPTION: why: stationary wet tires do not throw water; drop when: measured spray calibration exists.
        if speed < 1.0:
            return
        axes=self.d.xmat[self.m.body('ego').id].reshape(3,3)
        forward,side=axes[:,0],axes[:,1]
        t=float(self.tr.time_hi[i])
        for wheel in range(4):
            if not self.tr.ego_wheel_contact[i,wheel]:
                continue
            p=self.d.geom_xpos[self.m.geom(f'ego_tire{wheel}').id].copy()
            in_pool=any(x0<=p[0]<=x1 and y0<=p[1]<=y1 for x0,x1,y0,y1 in self.tr.puddle_zones)
            # ASSUMPTION: why: six short-lived droplets show contact without hiding actors;
            # drop when: measured water particles replace deterministic replay dressing.
            for j in range(6):
                phase=(t*7.+j/6.+wheel*.17)%1.
                age=phase*.28
                sign=-1. if wheel in (0,2) else 1.
                spread=(.55 if in_pool else .20)*phase
                center=p-forward*(speed*age*.65)+side*sign*spread
                center[2]=.13+(1.9 if in_pool else .65)*age-3.5*age*age
                radius=(.035+.06*phase)*(1.4 if in_pool else .65)
                extra(self.r.scene,G.mjGEOM_ELLIPSOID,(radius*1.5,radius,radius*.65),center,
                      (.68,.82,.94,(.43 if in_pool else .15)*(1.-phase)))

    def puddle_fx(self):
        """Dress nominal puddle zones; effective contact friction needs separate verification."""
        if not self.rain or not self.tr.puddle_zones:
            return
        sc = self.r.scene
        for x0, x1, y0, y1 in self.tr.puddle_zones:
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            sx, sy = 0.48 * (x1 - x0), 0.48 * (y1 - y0)
            extra(sc, G.mjGEOM_ELLIPSOID, (sx, sy, 0.003), (cx, cy, 0.119), (0.16, 0.24, 0.32, 0.65))
            extra(sc, G.mjGEOM_ELLIPSOID, (sx * 0.72, sy * 0.68, 0.0035), (cx + 0.4, cy - 0.15, 0.120), (0.32, 0.42, 0.50, 0.35))
            # ASSUMPTION: why: broken sky highlights read as water in the flat-shaded street;
            # drop when: measured reflections or a water material replace replay dressing.
            for j in range(4):
                extra(sc,G.mjGEOM_ELLIPSOID,(sx*(.19+.035*j),sy*.035,.002),
                      (cx+sx*(.08*np.sin(j)),cy+sy*(-.47+.25*j),.125),(.47,.59,.66,.25))

    def ensemble(self, t, ghosts, opacity=1.):
        """Opaque mesh cars; remove a failed run at contact, with no group wreckage.

        Coincident cars share the same space at reset. Show one complete model
        until paths separate, rather than inventing offsets or blending ghosts.
        """
        sc = self.r.scene
        occupied = []
        for g_idx, ghost in enumerate(ghosts):
            if (ghost.impact_t is not None and t >= ghost.impact_t) or t > ghost.time[-1]:
                continue
            j = min(len(ghost.time)-1, np.searchsorted(ghost.time, t))
            axes = mat(ghost.quat[j].astype(float))
            pos_j = ghost.pos[j].astype(float)
            if any(car_models_overlap(pos_j,axes,other,other_axes)for other,other_axes in occupied):
                continue
            occupied.append((pos_j,axes))
            body_rgb = ghost.color if ghost.color is not None else ((.04,.29,.76),(.19,.39,.66),(.48,.54,.63),(.09,.19,.34))[g_idx % 4]
            for mid, mjv_did, part_sz, local_off, fixed_rgb, _ in self.ghost_parts:
                part_rgb = body_rgb if fixed_rgb is None else fixed_rgb
                part_pos = pos_j + axes @ (local_off + self.mesh_offsets[mid])
                geom = extra(sc, G.mjGEOM_MESH, part_sz, part_pos, (*part_rgb, 1.), axes @ self.mesh_axes[mid])
                geom.dataid = mjv_did

    def frame(self, beat, t, ghosts=(), montage=None, opacity=1.):
        if beat == 4:
            img = Image.new('RGB', (self.width, self.height), (11, 13, 18))
            title(img, self.tr.label)
            return img
        i = self.tr.index(t)
        self.pose(i)
        if beat == 1:
            self.m.geom_rgba[self.dad_geoms, 3] = 0
        if beat == 2:
            self.m.geom_rgba[self.m.geom('ego__ego_glass').id, 3] = 0
        if beat == 5 and ghosts:
            # Hide the reference ego until the solo finale: one visible population per tier.
            members = {self.m.body('ego').id}
            for bid, parent in enumerate(self.m.body_parentid):
                if parent in members:
                    members.add(bid)
            self.m.geom_rgba[np.isin(self.m.geom_bodyid, list(members)), 3] = 0
        self.m.vis.global_.fovy = 72 if beat == 1 else 48
        self.r.update_scene(self.d, camera=self.camera(beat, t))
        self.puddle_fx()
        if beat != 5 or not ghosts:
            self.tyre_fx(i)
        if beat == 5:
            self.ensemble(t, ghosts, opacity)
        img = Image.fromarray(self.r.render())
        if self.rain:
            img = draw_rain_overlay(img, t)
        if beat == 3:
            technical(img, self, i, Projection(self.r.scene, self.width, self.height))
        if beat == 5 and montage:
            pill(img, (img.width*.03, img.height*.055), montage['label'], scale=.032)
            pill(img, (img.width*.03, img.height*.112), montage['provenance'], scale=.015)
        elif beat == 5:
            distribution(img, ghosts)
        if beat >= 3 and not montage:
            label = self.tr.label
            if beat == 5:
                labels = {g.label for g in ghosts}
                label = next(iter(labels)) if len(labels) == 1 else 'MIXED CONTROLLERS'
            # ASSUMPTION: why: two long pills overlap in thumbnail views; drop when: vector UI can reflow.
            if beat == 5 and self.width < 600:
                pill(img, (img.width*.028, img.height*.15), label, scale=.015)
            else:
                badge(img, label)
        return img


@lru_cache(maxsize=None)
def font(size, bold=False, face_pref='arial'):
    if face_pref == 'futura':
        path = Path('/System/Library/Fonts/Supplemental/Futura.ttc')
        if path.exists():
            return ImageFont.truetype(str(path), size, index=2 if bold else 0)
    if face_pref == 'avenir':
        path = Path('/System/Library/Fonts/Avenir Next.ttc')
        if path.exists():
            return ImageFont.truetype(str(path), size, index=2 if bold else 5)
    face = 'Arial Bold.ttf' if bold else 'Arial.ttf'
    path = Path('/System/Library/Fonts/Supplemental') / face
    try:
        return ImageFont.truetype(str(path) if path.exists() else ('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'), size)
    except OSError:
        return ImageFont.load_default(size=size)


def pill(img, xy, label, color=(235, 240, 243), anchor='la', scale=.018):
    draw = ImageDraw.Draw(img, 'RGBA')
    h = img.height
    f = font(max(8, round(scale*h)), True)
    rect = draw.textbbox(xy, label, font=f, anchor=anchor)
    px, py = max(3, round(h*.010)), max(3, round(h*.007))
    draw.rounded_rectangle((rect[0]-px, rect[1]-py, rect[2]+px, rect[3]+py),
                           radius=py, fill=(15, 23, 32, 222), outline=(190,205,210,105))
    draw.text(xy, label, font=f, anchor=anchor, fill=(*color,255))


def badge(img, label):
    pill(img, (img.width*.973, img.height*.046), label, anchor='ra', scale=.015)


def distribution(img, ghosts):
    counts = Counter(g.outcome for g in ghosts)
    msg = (f"{len(ghosts)} RECORDED RUNS / {counts['crash']} CRASH / "
           f"{counts['illegal_goal']} ILLEGAL GOAL / {counts['npc_incident']} NPC INCIDENT / "
           f"{counts['near_miss']} NEAR MISS / {counts['clean']} CLEAN")
    pill(img, (img.width*.029, img.height*.046), msg, scale=.012)


def title(img, label):
    w, h = img.size
    dr = ImageDraw.Draw(img)
    title_font = font(max(18, round(h * 0.118)), bold=True, face_pref='futura')
    q_font = font(max(8, round(h * 0.030)), bold=False, face_pref='avenir')

    logo_size = max(18, round(h * 0.122))
    gap = max(6, round(w * 0.018)) if BRAND_LOGO_PATH.is_file() else 0
    tb = dr.textbbox((0, 0), 'RedLight', font=title_font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    total_w = (logo_size + gap if BRAND_LOGO_PATH.is_file() else 0) + tw
    x0 = round((w - total_w) * 0.5)
    lock_cy = round(h * 0.43)

    if BRAND_LOGO_PATH.is_file():
        logo = Image.open(BRAND_LOGO_PATH).convert('RGBA').resize((logo_size, logo_size), Image.Resampling.LANCZOS)
        img.paste(logo, (x0, round(lock_cy - logo_size * 0.5)), logo)
        tx = x0 + logo_size + gap
    else:
        tx = x0

    dr.text((tx, lock_cy), 'RedLight', fill=(244, 246, 250), anchor='lm', font=title_font)
    dr.text(
        (w * 0.5, round(lock_cy + max(th, logo_size) * 0.5 + h * 0.065)),
        'Can autonomous vehicles model uncertainty in high stakes situations?',
        fill=(156, 163, 175), anchor='mm', font=q_font,
    )


def corners(replay, name):
    m, d = replay.m, replay.d
    gid = m.geom(name+'_hull').id
    size = m.geom_size[gid].copy()
    if m.geom_type[gid] == G.mjGEOM_CYLINDER:
        size = size[[0, 0, 1]]
    return d.geom_xpos[gid] + (CORNER_SIGNS*size) @ d.geom_xmat[gid].reshape(3, 3).T


def outline(draw, pts, color, width, dashed=False):
    for a, b in EDGES:
        start, end = pts[a], pts[b]
        if dashed:
            n = max(1, int(np.linalg.norm(end-start) / (width*5)))
            for j in range(n):
                draw.line([tuple(start+(end-start)*j/n), tuple(start+(end-start)*(j+.58)/n)],
                          fill=color, width=width)
        else:
            draw.line([tuple(start), tuple(end)], fill=color, width=width)


def shadow_and_ray(img, project, sensor, box, target, width):
    """The observation uses two-dimensional slab intersections in the road plane."""
    xy = np.unique(box[:, :2], axis=0)
    heading = np.arctan2(*(xy.mean(axis=0)-sensor[:2])[::-1])
    rays = xy-sensor[:2]
    angles = np.angle(np.exp(1j*(np.arctan2(rays[:, 1], rays[:, 0])-heading)))
    a, b = xy[np.argmin(angles)], xy[np.argmax(angles)]
    far_a, far_b = a+unit(a-sensor[:2])*15, b+unit(b-sensor[:2])*15
    pts = np.c_[[a, b, far_b, far_a], np.full(4, .09)]
    dr = ImageDraw.Draw(img, 'RGBA')
    dr.polygon([tuple(p) for p in project(pts)], fill=(245,159,55,44))
    delta = target[:2]-sensor[:2]
    low, high = xy.min(axis=0), xy.max(axis=0)
    near, far = 0., 1.
    for axis in (0, 1):
        if delta[axis] == 0:
            if not low[axis] <= sensor[axis] <= high[axis]:
                return
        else:
            hits = sorted(((low[axis]-sensor[axis])/delta[axis], (high[axis]-sensor[axis])/delta[axis]))
            near, far = max(near, hits[0]), min(far, hits[1])
    if near <= far:
        end = sensor + near*(target-sensor)
        dr.line([tuple(p) for p in project([sensor, end])], fill=(255,167,68,235), width=width)


def technical(img, rp, i, project, *, stage=False):
    tr, m, d = rp.tr, rp.m, rp.d
    w, h = img.size
    width = max(1, round(h*.0023))
    dr = ImageDraw.Draw(img, 'RGBA')
    gold, aqua = (255,189,86), (116,246,225)
    is_hidden = lambda n: tr.occluded_mask[i, tr.mask_slot[n]]
    kid_hidden = is_hidden('kid_0')
    box = corners(rp, 'parked_occ')
    ego = m.body('ego').id
    sensor = d.xpos[ego] + d.xmat[ego].reshape(3, 3) @ [2.2, 0, 0]
    if any(is_hidden(n) for n in ('kid_0','kid_1','football','dad')):
        target = next(n for n in ('kid_0','dad','kid_1','football') if is_hidden(n))
        shadow_and_ray(img, project, sensor, box, d.geom_xpos[m.geom(target+'_hull').id], width)
        projected = project(box)
        outline(dr, projected, (*gold,210), width)
        anchor = projected.mean(axis=0)
        label = np.array([np.clip(anchor[0]-.08*w, .12*w, .88*w), np.clip(projected[:,1].max()+.052*h, .17*h, .74*h)])
        dr.line([tuple(anchor), tuple(label)], fill=(*gold,200), width=width)
        pill(img, tuple(label), 'PARKED CAR BLIND SPOT', gold, anchor='ma', scale=.016)
    for n in ('kid_1', 'football', 'dad', 'kid_0'):
        if is_hidden(n) or n == 'kid_0':
            outline(dr, project(corners(rp, n)), (*gold, 165) if is_hidden(n) else (*aqua, 255),
                    width, dashed=bool(is_hidden(n)))
    if not kid_hidden:
        kid = m.body('kid_0').id
        velocity = np.empty(6)
        mj.mj_objectVelocity(m,d,mj.mjtObj.mjOBJ_BODY,kid,velocity,0)
        kid_center = d.geom_xpos[m.geom('kid_0_hull').id]
        for ends, color in [(rp.dist_line.reshape(2, 3), gold),
                            ([kid_center, kid_center+velocity[3:]*.48], aqua),
                            ([d.xpos[ego], d.xpos[ego]+tr.ego_vel[i, 3:]*.34], aqua)]:
            a, b = project(ends)
            dr.line([tuple(a),tuple(b)], fill=color, width=2*width)
            dr.ellipse((b[0]-2*width,b[1]-2*width,b[0]+2*width,b[1]+2*width), fill=color)
    if stage:
        pill(img, (w*.03,h*.046), 'Occluded' if kid_hidden else 'Visible', gold if kid_hidden else aqua, anchor='la')
        return
    pill(img, (w*.03,h*.046), 'POLICY SEES  /  REALITY', anchor='la')
    # The lower third leaves image-space ray endpoints and the actors unobstructed.
    dr.rounded_rectangle((w*.019,h*.831,w*.981,h*.974), radius=h*.012, fill=(13,22,29,224))
    dr.rectangle((w*.034,h*.854,w*.038,h*.95), fill=gold if kid_hidden else aqua)
    def txt(x, y, text, size, color, bold=False):
        dr.text((w*x,h*y), text, anchor='lm', font=font(max(7,round(h*size)),bold), fill=color)
    txt(.05,.87,'POLICY: OCCLUDED' if kid_hidden else 'UNMASKED — REACTION WINDOW',.024,gold if kid_hidden else aqua,True)
    txt(.05,.924,'REALITY: DART APPROACH' if kid_hidden else
        f"MIN CLEARANCE: {tr.meta['min_clearance_m']:.2f} m    ·    {tr.meta['ego_harm']:.1f} HARM",
        .019,(232,236,238))
    for x, name, value, fraction, color in [
        (.51,'SPEED',f'{np.linalg.norm(tr.ego_vel[i,3:])*3.6:.0f} km/h',None,aqua),
        (.66,'STEERING',f'{np.degrees(tr.ego_steer_angles[i].mean()):+.1f}°',
         abs(tr.ego_steer_angles[i].mean())/.45,aqua),
        (.82,'TIRE SLIP',f'{max(0.0, float(tr.slip[i])):.2f} m/s',
         max(0.0, float(tr.slip[i]))/max(1e-6, float(np.max(tr.slip))),gold)]:
        txt(x,.869,name,.016,(175,194,201),True)
        txt(x,.916,value,.024,(248,247,239),True)
        if fraction is not None:
            fill_frac = min(1.0, max(0.0, float(fraction))) if np.isfinite(fraction) else 0.0
            dr.rectangle((w*x,h*.948,w*(x+.115),h*.953), fill=(95,106,112))
            if fill_frac > 0.0:
                dr.rectangle((w*x,h*.948,w*(x+.115*fill_frac),h*.953),fill=color)


FAN_STEER = np.array([-1.0, -0.66, -0.33, 0.0, 0.33, 0.66, 1.0], dtype=np.float32)
FAN_DRIVE = (-1.0, 0.0, 1.0)
FAN_ACTIONS = np.array([(float(s), float(d)) for d in FAN_DRIVE for s in FAN_STEER], dtype=np.float32)


def score_v2p1_q_fan(model, observations: np.ndarray) -> tuple[np.ndarray, tuple[float, float]] | tuple[None, None]:
    """Query an SB3 SAC critic across the 7x3 steering/drive fan on recorded 1000-dim observations."""
    if model is None or not hasattr(model, 'policy') or not hasattr(model.policy, 'critic') or observations is None:
        return None, None
    import torch
    obs_arr = np.asarray(observations, dtype=np.float32)
    scores = np.empty((len(obs_arr), len(FAN_ACTIONS)), dtype=np.float32)
    policy = model.policy
    with torch.inference_mode():
        scaled = torch.as_tensor(policy.scale_action(FAN_ACTIONS), dtype=torch.float32, device=policy.device)
        for k, obs in enumerate(obs_arr):
            state, _ = policy.obs_to_tensor(obs)
            q0, q1 = policy.critic(state.expand(len(FAN_ACTIONS), -1), scaled)
            scores[k] = torch.minimum(q0, q1).flatten().cpu().float().numpy()
    return scores, (float(np.percentile(scores, 5)), float(np.percentile(scores, 98)))


def draw_rain_overlay(img: Image.Image, t: float) -> Image.Image:
    """Apply subtle deterministic falling rain streaks and overcast contrast tint."""
    w, h = img.size
    overlay = Image.new('RGBA', (w, h), (18, 28, 42, 26))
    dr = ImageDraw.Draw(overlay, 'RGBA')
    rng = np.random.default_rng(int(round(t * 60.0)) % 100000)
    xs = rng.uniform(-0.05 * w, 1.05 * w, size=180)
    ys = rng.uniform(0.0, h, size=180)
    lens = rng.uniform(0.022 * h, 0.048 * h, size=180)
    alphas = rng.integers(55, 130, size=180)
    for x0, y0, ln, al in zip(xs, ys, lens, alphas):
        dr.line([(float(x0), float(y0)), (float(x0 - ln * 0.16), float(y0 + ln))],
                fill=(205, 224, 245, int(al)), width=1)
    return Image.alpha_composite(img.convert('RGBA'), overlay).convert('RGB')


def draw_q_fan_overlay(img, rp, i, project, *, scores=None, q_range=None, difficulty=None, show_rays=True):
    """Render asphalt Critic Q(s,a) Risk Fan, 70 m visibility rays, and optional difficulty indicator."""
    tr, m, d = rp.tr, rp.m, rp.d
    w, h = img.size
    dr = ImageDraw.Draw(img, 'RGBA')
    ego = m.body('ego').id
    yaw_mat = d.xmat[ego].reshape(3, 3)
    forward, side = yaw_mat[:2, 0], yaw_mat[:2, 1]
    sensor = d.xpos[ego, :2] + 2.2 * forward
    ground = lambda p: project(np.array([[p[0], p[1], 0.14]]))[0]

    # 70 m causal visibility rays across active actors
    for idx_slot, (present, hidden) in (enumerate(zip(tr.actor_present[i], tr.occluded_mask[i])) if show_rays else ()):
        if not present:
            continue
        name = str(tr.actor_ids[idx_slot])
        gid = m.geom(name + '_hull').id if name != 'ego' else None
        if gid is None:
            continue
        target = d.geom_xpos[gid, :2]
        # HARD LIMIT: why: frozen structured perception range is 70 m; drop when: sensor contract changes.
        if np.linalg.norm(target - sensor) <= 70.0:
            p0, p1 = ground(sensor), ground(target)
            col = (255, 189, 86, 170) if hidden else (116, 246, 225, 150)
            if hidden:
                n = max(1, int(np.linalg.norm(p1 - p0) / 14))
                for j in range(n):
                    dr.line([tuple(p0 + (p1 - p0) * j / n), tuple(p0 + (p1 - p0) * (j + 0.55) / n)], fill=col, width=max(1, round(h * 0.002)))
            else:
                dr.line([tuple(p0), tuple(p1)], fill=col, width=max(1, round(h * 0.002)))

    # Project Q(s,a) risk fan onto asphalt ahead of ego
    if scores is not None and tr.time_20hz is not None and len(scores):
        p_idx = min(len(scores) - 1, int(np.searchsorted(tr.time_20hz, tr.time_hi[i], side='left')))
        s_row = scores[p_idx]
        low, high = q_range if q_range is not None else (float(s_row.min()), float(s_row.max()))
        act = tr.actions[min(len(tr.actions) - 1, p_idx)] if tr.actions is not None else np.zeros(2)
        chosen_s = int(np.argmin(np.abs(FAN_STEER - float(act[0]))))
        chosen_d = int(np.argmin(np.abs(np.array(FAN_DRIVE) - float(act[1]))))
        chosen_k = chosen_d * len(FAN_STEER) + chosen_s
        for k, (s_val, drive) in enumerate(FAN_ACTIONS):
            radius = 3.5 + 2.4 * (drive + 1.0)
            angle = s_val * 0.58
            pts = [ground(sensor + r * (math.cos(a) * forward + math.sin(a) * side))
                   for r, a in ((radius - 0.9, angle - 0.08), (radius + 0.9, angle - 0.08),
                                (radius + 0.9, angle + 0.08), (radius - 0.9, angle + 0.08))]
            val = float(np.clip((s_row[k] - low) / max(1e-6, high - low), 0.0, 1.0))
            col = (int(239 - 175 * val), int(68 + 150 * val), int(58 + 115 * val), 195)
            dr.polygon([tuple(p) for p in pts], fill=col,
                       outline=(244, 246, 250, 245) if k == chosen_k else (11, 13, 18, 120))
        pill(img, (w * 0.03, h * 0.11), f'Q(s,a) VALUE ESTIMATE   {s_row.min():+.1f}..{s_row.max():+.1f}', (116, 246, 225), anchor='la', scale=0.015)
        pill(img, (w * 0.03, h * 0.15), '70 m STRUCTURED PERCEPTION / AMBER: OCCLUDED TRUTH / NOT PROBABILITY',
             (178, 197, 208), anchor='la', scale=0.012)

    if difficulty is not None:
        bw = round(w * 0.16)
        bx, by = round(w * 0.81), round(h * 0.045)
        dr.rounded_rectangle((bx - 14, by - 10, bx + bw + 14, by + 34), radius=8, fill=(11, 13, 18, 210))
        dr.text((bx, by - 2), f'DIFFICULTY  {difficulty:.2f}', font=font(max(11, round(h * 0.016)), True), fill=(244, 246, 250))
        dr.rectangle((bx, by + 20, bx + bw, by + 26), fill=(48, 54, 65))
        fill_col = (64, 195, 138) if difficulty < 0.35 else (235, 198, 72) if difficulty < 0.7 else (239, 59, 45)
        dr.rectangle((bx, by + 20, bx + round(bw * np.clip(difficulty, 0.0, 1.0)), by + 26), fill=fill_col)


def ff(*args):
    subprocess.run([audio.ffmpeg_path(), '-nostdin', '-hide_banner','-loglevel','error','-y',
                    *map(str,args)], check=True)


def render(hero, ghost_dir, out_dir, fps=60, width=1920, height=1080, smoke=False, batch_dirs=None):
    hero, ghost_dir, out = Path(hero), Path(ghost_dir), Path(out_dir)
    if width%2 or height%2 or fps <= 0:
        raise ValueError('H.264 4:2:0 requires even dimensions and positive fps')
    if not (hero.parent/'rollouts_manifest.json').is_file():
        raise FileNotFoundError(hero.parent/'rollouts_manifest.json')
    if out.resolve().is_relative_to(hero.parent.resolve()) or out.resolve().is_relative_to(ghost_dir.resolve()):
        raise ValueError('Output overlaps the recording directory')
    tr, ghosts = Recording(hero), load_ghosts(ghost_dir)
    batches = montage_batches(tr, ghosts, batch_dirs)
    plan = timeline(tr, fps, smoke, batches)
    out.mkdir(parents=True, exist_ok=True)
    sheets = out/'contact_sheets'
    sheets.mkdir(exist_ok=True)
    (out/'timeline.json').write_text(json.dumps(plan, indent=2)+'\n')
    stems = {name:audio.decode_stem(path) for name,path in audio.discover_stems(audio.DEFAULT_STEM_DIR).items()}
    # Recorder uses [angular, linear]. Pass linear speed explicitly to the sound mixer.
    telemetry = dict(time_hi=tr.time_hi, speed=np.linalg.norm(tr.ego_vel[:,3:],axis=1),
                     ego_wheel_slip=tr.ego_wheel_slip, skid_intensity=tr.events['skid_intensity'])
    mix = audio.mix_audio(stems, plan, telemetry, include_dad_yell=False)
    audio.write_wav(out/'audio_mix.wav', mix)
    shots = ((.12,.56,.94),(.15,.405,.89),(.23,.465,.84),(.5,),(.26,.68))
    names = {(1,1):'beat1_key', (2,1):'beat2_key', (3,0):'beat3_occ',
             (3,1):'beat3_swerve', (5,1):'beat5_key'}
    cells = []
    rp = Replay(tr,width,height)
    try:
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            temp = Path(tmp)
            for beat, (name, count, curve) in enumerate(zip(BEATS, plan['frame_counts'], plan['beat_curves'], strict=True), 1):
                ok = np.asarray(curve['out_knots'], dtype=float)
                sk = np.asarray(curve['src_knots'], dtype=float)
                print(f"Beat {beat}: {count} frames ({ok[-1]:.2f}s out), source {sk[0]:.2f}–{sk[-1]:.2f} s", flush=True)
                silent = temp/(name+'.mp4')
                cmd = [audio.ffmpeg_path(),'-nostdin','-loglevel','error','-y','-f','rawvideo',
                       '-pixel_format','rgb24','-video_size',f'{width}x{height}','-framerate',str(fps),
                       '-i','pipe:0','-an','-c:v','libx264','-threads','2','-preset','veryfast','-crf','17',
                       '-pix_fmt','yuv420p',str(silent)]
                keys = [min(count-1, round((count if smoke else count-1)*f)) for f in shots[beat-1]]
                title_frame = None
                with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc:
                    try:
                        for j in range(count):
                            u_out = ok[-1] * j / max(1, count - 1) if count > 1 else 0.0
                            source = float(np.interp(u_out, ok, sk))
                            active, selected, opacity = None, ghosts, 1.
                            if beat == 5:
                                local = j / fps
                                bi = next((k for k,s in enumerate(plan['batch_segments']) if local < s['end']), len(batches)-1)
                                active = plan['batch_segments'][bi]
                                source = active['source_start'] + (local-active['start']) * (active['source_end']-active['source_start'])/(active['end']-active['start'])
                                selected = batches[bi]['ghosts']
                                if bi == 3:
                                    # ASSUMPTION: why: 0.25 s dissolve hands the formation to the real solo;
                                    # drop when: editorial timing changes.
                                    opacity = min(1., (active['end']-local)/.25)
                            img = title_frame if title_frame is not None else rp.frame(beat,source,selected,active,opacity)
                            if beat == 4:
                                title_frame = img
                            enc.stdin.write(img.tobytes())
                            for idx, frame in enumerate(keys):
                                if frame == j:
                                    if (beat,idx) in names:
                                        img.save(sheets/(names[beat,idx]+'.png'))
                                    cell = img.resize((384,216),Image.Resampling.LANCZOS)
                                    cells.append((beat,idx,source,cell))
                    finally:
                        enc.stdin.close()
                    if enc.wait():
                        raise RuntimeError(f'Video encoder failed for {name}')
                b = plan['beats'][beat-1]
                ff('-i',silent,'-ss',f"{b['start']:.9f}",'-t',f"{b['end']-b['start']:.9f}",
                   '-i',out/'audio_mix.wav','-map','0:v:0','-map','1:a:0','-c:v','copy',
                   '-c:a','aac','-b:a','192k','-movflags','+faststart',out/(name+'.mp4'))
            (temp/'concat.txt').write_text(''.join(f"file '{name}.mp4'\n" for name in BEATS))
            ff('-f','concat','-safe','0','-i',temp/'concat.txt','-i',out/'audio_mix.wav',
               '-map','0:v:0','-map','1:a:0','-c:v','copy','-c:a','aac','-b:a','192k',
               '-movflags','+faststart',out/'master_opener_1080p60.mp4')
            # Standalone Dad -> cockpit edit, retaining the frame-exact original audio slice.
            pov_duration = plan['beats'][1]['end']
            fade = min(.45, pov_duration/2)
            (temp/'pov_concat.txt').write_text("file 'beat1_dad_pov.mp4'\nfile 'beat2_driver_pov.mp4'\n")
            ff('-f','concat','-safe','0','-i',temp/'pov_concat.txt', '-i',out/'audio_mix.wav',
               '-t',f'{pov_duration:.9f}', '-map','0:v:0','-map','1:a:0',
               '-vf',f'fade=t=out:st={pov_duration-fade-1/fps:.9f}:d={fade:.9f}:color=0x0B0D12',
               '-af',f'afade=t=out:st={pov_duration-fade:.9f}:d={fade:.9f}',
               '-c:v','libx264','-threads','2','-preset','veryfast','-crf','17',
               '-pix_fmt','yuv420p','-c:a','aac','-b:a','192k','-movflags','+faststart',
               out/'cold_open_pov_1080p60.mp4')
            # Branded Cold Open: Beat 1 (Dad 1st-person) -> Beat 2 (Driver 1st-person) -> Beat 5 (Clones from t=0) -> fade into RedLight Logo
            story_order = ('beat1_dad_pov', 'beat2_driver_pov', 'beat5_multi_ghost')
            b_story_idx = (0, 1, 4)
            b_story_silent = temp / 'b125.mp4'
            (temp / 'b125_concat.txt').write_text(''.join(f"file '{n}.mp4'\n" for n in story_order))
            ff('-f', 'concat', '-safe', '0', '-i', temp / 'b125_concat.txt', '-c', 'copy', b_story_silent)
            b125_dur = sum(plan['beats'][idx]['end'] - plan['beats'][idx]['start'] for idx in b_story_idx)
            b4_dur = plan['beats'][3]['end'] - plan['beats'][3]['start']
            fade_d = min(0.75, 0.35 * b125_dur, 0.45 * b4_dur)
            hold_logo = (3.0 if not smoke else b4_dur) + fade_d
            offset = max(0.05, b125_dur - fade_d)
            logo_ext = temp / 'logo_hold.mp4'
            ff('-stream_loop', '-1', '-i', temp / 'beat4_title_cut.mp4', '-t', f'{hold_logo:.6f}',
               '-c:v', 'libx264', '-threads', '2', '-preset', 'veryfast', '-crf', '17', '-pix_fmt', 'yuv420p',
               '-an', logo_ext)
            cold_silent = temp / 'cold_silent.mp4'
            ff('-i', b_story_silent, '-i', logo_ext, '-filter_complex',
               f'[0:v]settb=AVTB,fps={fps}[v0];[1:v]settb=AVTB,fps={fps}[v1];[v0][v1]xfade=transition=fade:duration={fade_d:.6f}:offset={offset:.6f},format=yuv420p[v]',
               '-map', '[v]', '-c:v', 'libx264', '-threads', '2', '-preset', 'veryfast', '-crf', '17',
               '-pix_fmt', 'yuv420p', cold_silent)
            # Match audio slices cleanly for beat1 + beat2 + beat5 -> beat4 58Hz title resonance
            story_aud = temp / 'story_audio.wav'
            a_segs = []
            for idx in b_story_idx:
                seg_p = temp / f'aud_{idx}.wav'
                b_info = plan['beats'][idx]
                ff('-ss', f"{b_info['start']:.9f}", '-t', f"{b_info['end']-b_info['start']:.9f}",
                   '-i', out / 'audio_mix.wav', '-c:a', 'pcm_s16le', seg_p)
                a_segs.append(seg_p)
            b4_info = plan['beats'][3]
            seg_b4 = temp / 'aud_b4.wav'
            ff('-ss', f"{b4_info['start']:.9f}", '-t', f"{b4_info['end']-b4_info['start']:.9f}",
               '-i', out / 'audio_mix.wav', '-c:a', 'pcm_s16le', seg_b4)
            a_segs.append(seg_b4)
            (temp / 'aud_concat.txt').write_text(''.join(f"file '{p.name}'\n" for p in a_segs))
            ff('-f', 'concat', '-safe', '0', '-i', temp / 'aud_concat.txt', '-c', 'copy', story_aud)
            cold_total = b125_dur + (hold_logo - fade_d)
            afade_d = min(1.0, 0.5 * (hold_logo - fade_d))
            ff('-i', cold_silent, '-t', f'{cold_total:.6f}', '-i', story_aud,
               '-map', '0:v:0', '-map', '1:a:0',
               '-af', f'apad=whole_dur={cold_total:.6f},afade=t=out:st={max(0.0, cold_total-afade_d):.6f}:d={afade_d:.6f}',
               '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart',
               out/'cold_open_logo_1080p60.mp4')
    finally:
        rp.r.close()
    sheet = Image.new('RGB',(4*384,3*245),(19,25,32))
    dr = ImageDraw.Draw(sheet)
    for k,(beat,idx,source,cell) in enumerate(sorted(cells,key=lambda c:(c[0],c[1]))):
        x,y = (k%4)*384,(k//4)*245
        sheet.paste(cell,(x,y))
        label = ('Dad · roadside','Driver · cockpit','Perception replay','Title','Rollout ensemble')[beat-1]
        dr.text((x+10,y+223), f'{label}   /   {source:.3f} s' if beat != 4 else label,
                font=font(14,True),fill=(229,233,233))
    sheet.save(sheets/'opener_keyframes_sheet.jpg',quality=94)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hero', type=Path, default=ROOT_OUT/'rollouts/hero.npz')
    p.add_argument('--ghost-dir', type=Path, default=ROOT_OUT/'rollouts/ghosts')
    p.add_argument('--batch-dirs', type=Path, nargs=4, help='Four chronological rollout buckets; provenance is read from each NPZ')
    p.add_argument('--out-dir', type=Path, default=ROOT_OUT)
    p.add_argument('--fps',type=int,default=60)
    p.add_argument('--width',type=int,default=1920)
    p.add_argument('--height',type=int,default=1080)
    p.add_argument('--smoke',action='store_true')
    args = p.parse_args(argv)
    render(**vars(args))


if __name__ == '__main__':
    main()
