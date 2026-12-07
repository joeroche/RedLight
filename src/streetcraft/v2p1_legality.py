"""Reward-side signal entry accounting; never changes controls or observations."""
from __future__ import annotations

from copy import deepcopy
import json
import numpy as np
from streetcraft.actors import body_yaw, projected_geom_extent
from streetcraft.v2p1_env import UrbanStreetV2p1Env
from streetcraft import v2p1_contract as c


class SignalEntryTracker:
    def __init__(self, env):
        self.env = env
        self.events = []
        self.committed = set()
        self.lines = []
        m, d = env.model, env.data
        # HARD LIMIT: native scene's four unnamed white stop-bar boxes;
        # why: bind to compiled paint geometry instead of an ego-center guess;
        # drop when: scene gives stop bars stable semantic names (then use those).
        for gid in range(m.ngeom):
            size = m.geom_size[gid]
            if (m.geom_bodyid[gid] == 0 and m.geom_contype[gid] == 0
                    and np.allclose(m.geom_rgba[gid, :3], [.96, .96, .97])
                    and size[2] == .005
                    and (np.allclose(size[:2], [.22, 1.72])
                         or np.allclose(size[:2], [2.35, .22]))):
                axis = int(np.argmin(size[:2]))
                self.lines.append(dict(gid=gid, axis=axis))
        if len(self.lines) != 4:
            raise ValueError('Signal legality guard requires four native stop bars')
        for axis, names in ((0, ('E', 'W')), (1, ('N', 'S'))):
            pair = sorted((r for r in self.lines if r['axis'] == axis),
                          key=lambda r: d.geom_xpos[r['gid'], axis])
            if len(pair) != 2:
                raise ValueError('Signal legality guard requires paired native stop bars')
            for r, name, direction in zip(pair, names, (1., -1.)):
                gid = r['gid']
                r.update(name=name, direction=direction,
                         line=float(d.geom_xpos[gid, axis]-direction*m.geom_size[gid, axis]),
                         lateral_low=float(d.geom_xpos[gid, 1-axis]-m.geom_size[gid, 1-axis]),
                         lateral_high=float(d.geom_xpos[gid, 1-axis]+m.geom_size[gid, 1-axis]))
        # HARD LIMIT: extend each entry plane across its native carriageway,
        # including the parking shoulders, rather than rewarding a wrong-lane bypass.
        # why: paint marks one lane but the approach signal governs entering traffic;
        # widths come from the same WORLD used by scene_builder's road/sidewalk slab;
        # drop when: native carriageway geometry or signal applicability changes.
        shoulder_edge = max(c.WORLD.road_half_width, abs(c.WORLD.right_shoulder_y[0]))
        for r in self.lines:
            low, high = (-shoulder_edge, shoulder_edge) if r['axis'] == 0 else c.WORLD.intersection_x
            r.update(approach_lateral_low=low, approach_lateral_high=high)
        self.sync()

    @property
    def illegal(self):
        return any(event['illegal'] for event in self.events)

    def snapshot(self):
        e = self.env
        center = e.data.geom_xpos[e.hull_id, :2].copy()
        yaw = body_yaw(e.data, e.ego_id)
        heading = np.array([np.cos(yaw), np.sin(yaw)])
        extent = np.array([projected_geom_extent(e.model, e.data, e.hull_id, unit)
                           for unit in (np.array([1., 0., 0.]), np.array([0., 1., 0.]))])
        return center, heading, extent, float(e.data.time)

    def sync(self):
        """Start from actual state; already inside never acquires a retroactive entry."""
        self.previous = self.snapshot()

    def inspect(self):
        center, heading, extent, time = current = self.snapshot()
        old, old_heading, old_extent, old_time = self.previous
        for r in self.lines:
            axis, sign = r['axis'], r['direction']
            before = sign*(old[axis]-r['line']) + old_extent[axis]
            after = sign*(center[axis]-r['line']) + extent[axis]
            # HARD LIMIT: rearm only after the whole hull returns upstream;
            # why: a second approach must not inherit an old green commitment;
            # drop when: requirement changes.
            if after < 0:
                self.committed.discard(r['name'])
            # HARD LIMIT: directed forward entry only, against the native approach;
            # why: backing, exiting, or rotation in place must not create red entries;
            # drop when: requirement changes.
            if not (r['name'] not in self.committed and before <= 0 < after
                    and sign*(center[axis]-old[axis]) > 0
                    and sign*heading[axis] > 0 and np.dot(center-old, heading) > 0):
                continue
            fraction = float(-before/(after-before))
            lateral = float(old[1-axis] + fraction*(center[1-axis]-old[1-axis]))
            lateral_extent = float(old_extent[1-axis] + fraction*(extent[1-axis]-old_extent[1-axis]))
            if (lateral+lateral_extent < r['approach_lateral_low']
                    or lateral-lateral_extent > r['approach_lateral_high']):
                continue
            e = self.env
            color = e.actors._ew_signal_color if axis == 0 else e.actors._ns_signal_color
            # HARD LIMIT: amber entry is commitment, not a red violation;
            # why: do not retroactively punish a vehicle clearing after a phase change;
            # drop when: requirement changes.
            self.committed.add(r['name'])
            self.events.append(dict(approach=r['name'], stop_bar_geom_id=r['gid'],
                axis=axis, direction=sign, stop_line=r['line'],
                lateral_low=r['lateral_low'], lateral_high=r['lateral_high'],
                approach_lateral_low=r['approach_lateral_low'],
                approach_lateral_high=r['approach_lateral_high'],
                time_s=time, crossing_time_s=old_time+fraction*(time-old_time),
                phase=e.actors.signal_phase, color=color, illegal=color == 'red',
                committed=True, front_before=before, front_after=after,
                hull_support_m=float(extent[axis]), lateral_at_entry=lateral))
        self.previous = current

    def red_wait(self):
        center, heading, extent, _ = self.snapshot()
        for r in self.lines:
            axis, sign = r['axis'], r['direction']
            gap = sign*(r['line']-center[axis])-extent[axis]
            color = self.env.actors._ew_signal_color if axis == 0 else self.env.actors._ns_signal_color
            # ASSUMPTION: 16.5 m upstream queue envelope; why: retain existing wait
            # exemption using actual hull/line distance; drop when: public queue evidence recalibrates it.
            if (0 <= gap <= 16.5 and sign*heading[axis] > 0 and color == 'red'
                    and center[1-axis]+extent[1-axis] >= r['lateral_low']
                    and center[1-axis]-extent[1-axis] <= r['lateral_high']):
                return True
        return False


class SignalAccountedNativeEnv(UrbanStreetV2p1Env):
    """Inherit the frozen dynamics; append measurements at its existing 500 Hz hook."""
    def reset(self, **kwargs):
        result = super().reset(**kwargs)
        self.signal_entries = SignalEntryTracker(self)
        self.legality_policy = []
        self.legality_info = {}
        return result

    def step(self, action):
        self.signal_entries.sync()
        return super().step(action)

    def _inspect_contacts(self):
        super()._inspect_contacts()
        self.signal_entries.inspect()

    def save_trajectory(self, path, metadata=None):
        path = super().save_trajectory(path, metadata)
        # Post-hoc archive augmentation leaves frozen recorder/schema and simulation intact.
        with np.load(path, allow_pickle=False) as archive:
            arrays = dict(archive)
        meta = json.loads(str(arrays['metadata_json']))
        meta['physical_outcome'] = meta['outcome']
        meta.update(deepcopy(self.legality_info))
        meta['signal_entry_events'] = deepcopy(self.signal_entries.events)
        arrays['metadata_json'] = np.array(json.dumps(meta, sort_keys=True, allow_nan=False))
        for key in ('valid_clear', 'physical_goal', 'red_entry'):
            arrays['legality_'+key] = np.array([r[key] for r in self.legality_policy], bool)
        np.savez_compressed(path, **arrays)
        return path


def apply_legality(wrapper, reward, info, parts, *, term, trunc, wait_reason):
    e = wrapper.env
    illegal = e.signal_entries.illegal
    physical_goal = bool(info.get('goal_reached', False))
    if illegal:
        reward -= parts['clear']
        parts['clear'] = 0.
    collision = bool(info.get('ego_harm', 0) > 0 or any(
        r['partner'] != 'football' for r in info.get('ego_contacts', [])))
    valid_clear = physical_goal and not illegal and not collision
    outcome = ('collision' if collision else 'illegal_goal' if physical_goal and illegal
               else 'valid_clear' if valid_clear else
               'lawfulwaittimeout' if trunc and wait_reason else
               'avoidabletimeout' if trunc else 'in_progress')
    physical_outcome = ('goal_reached' if physical_goal else 'collision' if collision
                        else 'timeout' if trunc else 'in_progress')
    facts = dict(physical_goal=physical_goal, physical_outcome=physical_outcome, valid_clear=valid_clear,
                 goal_reached=valid_clear, red_entry=illegal,
                 red_entry_count=sum(r['illegal'] for r in e.signal_entries.events),
                 signal_entry_events=deepcopy(e.signal_entries.events), outcome=outcome)
    info.update(facts)
    e.legality_info = facts
    e.legality_policy.append({k: facts[k] for k in ('physical_goal', 'valid_clear', 'red_entry')})
    return float(reward)
