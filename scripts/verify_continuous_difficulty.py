#!/usr/bin/env python3
"""Local public-dev evidence only; no training, network, or sealed inputs."""
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
from gymnasium.utils.env_checker import check_env
from streetcraft import v2p1_contract as c
from streetcraft.v2p1_unified import UnifiedDifficultyV2p1Env, unified_reset_options
from streetcraft.v2p2_triage import TriageRainV2p2Env

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / '.viz/cinema-opener/overnight/continuous-difficulty'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location('reference', ROOT / 'scripts/record_v2p1.py')
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    result = dict(base_digest=c.source_digest(), obs_schema_hash=c.OBS_SCHEMA_HASH,
                  obs_dim=c.OBS_DIM, boundary=[], episodes=[], gym_checks=[],
                  controller='privileged geometric scripted reference_action(clean); no checkpoint')
    for cls in (UnifiedDifficultyV2p1Env, TriageRainV2p2Env):
        env = cls()
        try:
            check_env(env, skip_render_check=True)
            result['gym_checks'].append(dict(wrapper=cls.__name__, status='passed', semantics=env.semantics))
        finally:
            env.close()
    env = UnifiedDifficultyV2p1Env()
    try:
        for seed in range(6000, 6012):
            rows = []
            for d in (.299, .300, .301):
                obs, _ = env.reset(seed=seed, options={'difficulty': d})
                e, a = env.env, env.env.actors
                rows.append(dict(seed=seed, difficulty=d, options=unified_reset_options(d),
                    ego_xyz=e.data.xpos[e.ego_id].tolist(),
                    actor_xyz={name:e.data.xpos[bid].tolist() for name,bid in e.actor_ids.items()},
                    present=dict(a.present), tail_speed=a._tail_speed, tail_headway=a._tail_headway,
                    tail_braking=a._tail_braking, oncoming_speed=a._oncoming_speed,
                    runner_speed=a._runner_speed, signal_durations=list(a._signal_durations),
                    qpos=e.data.qpos.tolist(), observation_sha256=hashlib.sha256(obs.tobytes()).hexdigest()))
            result['boundary'].append(dict(seed=seed, rows=rows,
                presence_changes=[n for n in rows[0]['present'] if rows[0]['present'][n] != rows[-1]['present'][n]],
                max_qpos_delta=float(np.max(np.abs(np.array(rows[-1]['qpos'])-rows[0]['qpos'])))))
        for seed in (6000, 6001, 6002):
            for d in (0., .10, .15, .25, .299, .301):
                record = seed == 6000 and d == .15
                obs, _ = env.reset(seed=seed, options=dict(difficulty=d, record_trajectory=record,
                    capture_hz=250, controller_provenance={'kind':'scripted_reference',
                    'name':'privileged geometric reference:clean', 'checkpoint_sha256':None}))
                started = time.perf_counter()
                term = trunc = False
                total = error = 0.
                steps = 0
                while not (term or trunc):
                    obs, reward, term, trunc, info = env.step(ref.reference_action(env.env))
                    total += reward
                    error = max(error, abs(reward-sum(info['reward_parts'].values())))
                    steps += 1
                elapsed = time.perf_counter()-started
                row = dict(seed=seed, difficulty=d, goal_reached=info['goal_reached'],
                           terminated=term, truncated=trunc, time_s=info['time_s'],
                           ego_contacts=list(env.env.ego_contacts), npc_collision_count=info['npc_collision_count'],
                           ego_harm=info['ego_harm'], episode_return=info['episode_return'],
                           summed_reward=total, max_reward_parts_error=error,
                           lawful_wait_s=info['lawful_wait_s'], open_road_stall_s=info['open_road_stall_s'],
                           steps=steps, wall_s=elapsed, transitions_per_s=steps/elapsed)
                result['episodes'].append(row)
                print(json.dumps(row), flush=True)
                if record:
                    env.save_trajectory(OUT / 'public-6000-d015.npz')
    finally:
        env.close()
    result['summary'] = dict(cases=len(result['episodes']),
        clears=sum(bool(x['goal_reached']) for x in result['episodes']),
        contact_episodes=sum(bool(x['ego_contacts']) for x in result['episodes']),
        timeouts=sum(x['truncated'] for x in result['episodes']),
        boundary_presence_change_seeds=[x['seed'] for x in result['boundary'] if x['presence_changes']],
        boundary_max_qpos_delta=max(x['max_qpos_delta'] for x in result['boundary']))
    (OUT / 'public-witnesses.json').write_text(json.dumps(result, indent=2, sort_keys=True))
    print(json.dumps(result['summary']), flush=True)


if __name__ == '__main__':
    main()
