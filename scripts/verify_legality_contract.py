"""Public, deliberately traffic-isolated red-light reward counterexample.

This diagnostic changes runtime state only; it is not a policy evaluation.
"""
import hashlib
import json
from pathlib import Path
import time

import mujoco
import numpy as np

from streetcraft import v2p1_contract as c
from streetcraft.actors import projected_geom_extent
from streetcraft.v2p1_unified import UnifiedDifficultyV2p1Env
from streetcraft.v2p2_triage import TriageRainV2p2Env


OUT = Path('.viz/legal-contract/corrected-final-v2')
SOURCES = [Path('src/streetcraft') / n for n in (
    'v2p1_env.py', 'v2p1_unified.py', 'v2p2_triage.py', 'v2p1_contract.py',
    'v2_contract.py', 'scene_builder.py', 'actors.py', 'v2p1_actors.py', 'v2p1_legality.py')]


def hashes():
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in SOURCES}


def run(kind, mode):
    w = UnifiedDifficultyV2p1Env() if kind == 'unified' else TriageRainV2p2Env(rain=False)
    w.reset(seed=6000, options={'difficulty': .15, 'record_trajectory': True, 'capture_hz': 250})
    e = w.env
    # Explicit fixture: no actor collision geometry or actor controller updates.
    # Retain road, solid buildings/curbs, native lamps and native signal timing.
    disabled = []
    for gid in range(e.model.ngeom):
        bid = int(e.model.geom_bodyid[gid])
        while bid and bid not in e.actor_ids.values():
            bid = int(e.model.body_parentid[bid])
        if bid:
            e.model.geom_contype[gid] = 0
            e.model.geom_conaffinity[gid] = 0
            disabled.append(gid)
    e.actors.present.update(dict.fromkeys(e.actors.present, False))
    e.data.qvel[:] = 0
    e.actors.update = lambda: e.actors._set_signals(float(e.data.time))
    # Start legally upstream: front 23.9 < stop bar upstream edge 24.18.
    e.actors.cars['ego'].reset_state(e.model, e.data, 21.7, -1.8, 0., 0.)
    t0 = sum(e.actors._signal_durations[:3]) + .1
    e.data.time = t0
    e.actors._set_signals(t0)
    mujoco.mj_forward(e.model, e.data)
    frame = e._frame()
    e._last_frame = frame.copy()
    e._policy_obs = w.last_obs = np.concatenate([frame, frame])
    e._last_vx = 0.
    initial = {'qpos_sha256': hashlib.sha256(e.data.qpos.tobytes()).hexdigest(),
               'qvel_sha256': hashlib.sha256(e.data.qvel.tobytes()).hexdigest(),
               'obs_sha256': hashlib.sha256(w.last_obs.tobytes()).hexdigest(),
               'x': float(e.data.xpos[e.ego_id, 0]), 'time': t0,
               'phase': e.actors.signal_phase, 'signal_durations': list(e.actors._signal_durations),
               'disabled_actor_geom_count': len(disabled),
               'signal_lenses': {n: e.data.geom_xpos[e.model.geom(n).id].tolist() for n in c.SIGNAL_LENS_GEOMS}}
    events = []
    last_front = [float(e.data.geom_xpos[e.hull_id, 0]) + float(e.model.geom_size[e.hull_id, 0])]
    update_recovery = e._update_recovery

    def inspect():
        update_recovery()
        front = float(e.data.geom_xpos[e.hull_id, 0]) + projected_geom_extent(
            e.model, e.data, e.hull_id, np.array([1., 0., 0.]))
        for boundary in (24.18, 24.40, 24.62, 28.):
            if last_front[0] <= boundary < front:
                events.append({'boundary_x': boundary, 'time': float(e.data.time),
                               'elapsed': float(e.data.time)-t0, 'front_x': front,
                               'ego_x': float(e.data.xpos[e.ego_id, 0]),
                               'ew_color': e.actors._ew_signal_color, 'phase': e.actors.signal_phase})
        last_front[0] = front

    e._update_recovery = inspect
    rows = []
    released = mode == 'cross_red'
    for k in range(700):
        released = released or e.actors._ew_signal_color == 'green'
        waiting = not released
        vx = e._ego_longitudinal_velocity()
        # Same simple straight speed command in both branches after waiting.
        acceleration = 0. if waiting else float(np.clip((8.-vx)/3., -1., 1.))
        obs, r, term, trunc, info = w.step(np.array([0., acceleration], np.float32))
        rows.append(dict(step=k+1, elapsed=float(e.data.time)-t0, reward=r,
                         x=info['ego_x'], phase=e.actors.signal_phase, speed=e._ego_longitudinal_velocity(),
                         waiting=waiting, wait_reason=info['wait_reason'],
                         reward_parts=info['reward_parts'], goal_reached=info['goal_reached'],
                         terminated=term, truncated=trunc,
                         physical_goal=info.get('physical_goal', info['goal_reached']),
                         valid_clear=info.get('valid_clear'), outcome=info.get('outcome'),
                         red_entry=info.get('red_entry'),
                         signal_entry_events=info.get('signal_entry_events', []),
                         qpos_sha256=hashlib.sha256(e.data.qpos.tobytes()).hexdigest(),
                         qvel_sha256=hashlib.sha256(e.data.qvel.tobytes()).hexdigest(),
                         physical_actions=e.recorder.policy[-1]['physical_actions'].tolist(),
                         observation_sha256=hashlib.sha256(obs.tobytes()).hexdigest(),
                         action=[0., acceleration]))
        if term or trunc:
            break
    result = dict(kind=kind, mode=mode, initial=initial, diagnostic_crossings=events,
                  return_total=sum(r['reward'] for r in rows),
                  return_first_6s=sum(r['reward'] for r in rows[:120]),
                  discounted_return_gamma_0999=sum(.999**k*r['reward'] for k, r in enumerate(rows)),
                  final=rows[-1], clear_reward_total=sum(r['reward_parts']['clear'] for r in rows),
                  contacts=info['contacts'], npc_collision_count=info['npc_collision_count'],
                  info_keys=sorted(info), actor_event_flag_keys=sorted(e.actors.event_flags),
                  episode_return=info['episode_return'], lawful_red_wait_s=info['lawful_red_wait_s'])
    (OUT / f'{kind}-{mode}-trace.json').write_text(json.dumps(rows, indent=2))
    result['wrapper_semantics'] = w.semantics
    for row, policy in zip(rows, e.recorder.policy):
        assert abs(row['reward']-sum(row['reward_parts'].values())) < 1e-9
        assert row['reward'] == policy['rewards']
        assert (row['terminated'], row['truncated']) == (policy['terminated'], policy['truncated'])
    assert abs(result['return_total']-info['episode_return']) < 1e-8
    archive_path = w.save_trajectory(OUT / f'{kind}-{mode}.npz')
    with np.load(archive_path, allow_pickle=False) as z:
        meta = json.loads(str(z['metadata_json']))
        assert abs(float(z['rewards'].sum())-info['episode_return']) < 1e-8
        if info.get('outcome'):
            assert meta['outcome'] == info['outcome']
            assert meta['physical_goal'] == info['physical_goal']
            assert bool(z['legality_valid_clear'][-1]) == info['valid_clear']
            assert meta['wrapper_semantics'] == w.semantics
            assert meta['signal_entry_events'] == info['signal_entry_events']

    w.close()
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', action='store_true')
    args = parser.parse_args()
    if args.baseline:
        import sys, types
        for name in ('v2p1_unified', 'v2p2_triage'):
            module = types.ModuleType('streetcraft.'+name)
            module.__file__ = str(Path('.viz/legal-contract/baseline-source', name+'.py').resolve())
            sys.modules[module.__name__] = module
            exec(Path(module.__file__).read_text(), module.__dict__)
        UnifiedDifficultyV2p1Env = sys.modules['streetcraft.v2p1_unified'].UnifiedDifficultyV2p1Env
        TriageRainV2p2Env = sys.modules['streetcraft.v2p2_triage'].TriageRainV2p2Env
        OUT = Path('.viz/legal-contract/baseline-final-v2')
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    results = [run(kind, mode) for kind in ('unified', 'triage_dry')
               for mode in ('cross_red', 'wait_until_green')]
    for kind in ('unified', 'triage_dry'):
        red, wait = [r for r in results if r['kind'] == kind]
        assert red['initial'] == wait['initial']
        assert not red['contacts'] and not wait['contacts']
        assert red['diagnostic_crossings'][0]['ew_color'] == 'red'
        assert wait['diagnostic_crossings'][0]['ew_color'] == 'green'
        if not args.baseline:
            assert red['clear_reward_total'] == 0.
            assert red['final']['outcome'] == 'illegal_goal'
            assert red['final']['physical_goal'] and not red['final']['goal_reached']
            assert wait['final']['valid_clear']
            assert wait['discounted_return_gamma_0999'] > red['discounted_return_gamma_0999']
    loaded_sources = hashes()
    if args.baseline:
        loaded_sources.pop('src/streetcraft/v2p1_legality.py')
        for name in ('v2p1_unified.py', 'v2p2_triage.py'):
            loaded_sources['src/streetcraft/'+name] = hashlib.sha256(
                Path('.viz/legal-contract/baseline-source', name).read_bytes()).hexdigest()
    report = dict(seed=6000, difficulty=.15, source_hashes=loaded_sources, wall_seconds=time.monotonic()-start,
                  fixture_disclosure=__doc__, results=results)
    (OUT / 'results.json').write_text(json.dumps(report, indent=2))
    for r in results:
        print(json.dumps({k: r[k] for k in ('kind', 'mode', 'return_total',
              'discounted_return_gamma_0999', 'clear_reward_total', 'lawful_red_wait_s')}))
