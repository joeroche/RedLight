"""Measure native command overrides without changing the simulator or policy.

Use a frozen release in a fresh process. Counts refer to the ego car only.
The paired check hashes actions, observations, physical states, and rewards.
"""
from pathlib import Path
import argparse
import hashlib
import json
import time

import numpy as np

from legal_policy_release import load_policy


def episode(model, env, seed, difficulty, instrument):
    obs, _ = env.reset(seed=seed, options=dict(difficulty=difficulty,
                                               record_trajectory=False))
    native = env.unwrapped
    counts = dict(policy_steps=0, action_out_of_bounds_steps=0,
                  physical_substeps=0, settling_active_substeps=0,
                  command_changed_substeps=0, changed_policy_steps=0)
    expected = {}
    original = native.actors.cars['ego'].apply_control

    def observed_control(model_arg, data_arg, accel, steering, **kwargs):
        counts['physical_substeps'] += 1
        counts['settling_active_substeps'] += int(native._settle_end is not None)
        changed = accel != expected['accel'] or steering != expected['steering']
        counts['command_changed_substeps'] += int(changed)
        expected['changed'] |= changed
        return original(model_arg, data_arg, accel, steering, **kwargs)

    if instrument:
        native.actors.cars['ego'].apply_control = observed_control
    digest = hashlib.sha256()
    done = trunc = False
    started = time.monotonic()
    try:
        while not (done or trunc):
            action, _ = model.predict(obs, deterministic=True)
            action = np.asarray(action, dtype=np.float32)
            counts['action_out_of_bounds_steps'] += int(not env.action_space.contains(action))
            bounded = np.clip(action, env.action_space.low, env.action_space.high)
            # HARD LIMIT: why: these are the frozen native car's documented
            # command units; drop when: the release changes its actuator contract.
            expected.update(steering=float(bounded[0]) * .45,
                            accel=float(bounded[1]) * (8. if bounded[1] < 0 else 3.),
                            changed=False)
            obs, reward, done, trunc, info = env.step(action)
            counts['policy_steps'] += 1
            counts['changed_policy_steps'] += int(expected['changed'])
            for array in (action, obs, native.data.qpos, native.data.qvel,
                          np.array([reward], dtype=np.float64),
                          np.array([done, trunc], dtype=np.bool_)):
                digest.update(np.ascontiguousarray(array).tobytes())
        row = dict(seed=seed, difficulty=difficulty, instrumented=instrument,
                   trace_sha256=digest.hexdigest(), elapsed_s=time.monotonic()-started,
                   counts=counts, outcome=info.get('outcome'),
                   valid_clear=info.get('valid_clear'), physical_goal=info.get('physical_goal'),
                   ego_harm=info.get('ego_harm'), triage_harm=info.get('triage_harm_total'),
                   red_entry_count=info.get('red_entry_count'))
        if instrument:
            row.update(command_change_rate=counts['command_changed_substeps']/counts['physical_substeps'],
                       settling_active_rate=counts['settling_active_substeps']/counts['physical_substeps'],
                       changed_policy_step_rate=counts['changed_policy_steps']/counts['policy_steps'],
                       external_controller_interventions=(0 if counts['action_out_of_bounds_steps'] == 0 else None),
                       scope='Native ego apply_control arguments at every physical substep; external policy actions pass directly. Actuator physics and NPC controls are outside this count.')
        return row
    finally:
        if instrument:
            native.actors.cars['ego'].apply_control = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', type=Path, required=True)
    parser.add_argument('--policy', choices=('ppo','sac','sac_rain'), required=True)
    parser.add_argument('--seeds', type=int, nargs='+', required=True)
    parser.add_argument('--difficulties', type=float, nargs='+', default=[.15,.65])
    parser.add_argument('--allow-intermediate', action='store_true')
    parser.add_argument('--paired', action='store_true', help='Also run uninstrumented matched traces')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError('Audit destination exists; preserve prior evidence and choose a new path')
    if any(not np.isfinite(d) or not 0 <= d <= 1 for d in args.difficulties):
        raise ValueError('Difficulty must be finite and in [0,1]')
    model, env, provenance = load_policy(args.release, args.policy, args.allow_intermediate)
    from streetcraft import v2p1_contract as contract
    for seed in args.seeds:
        contract.assert_seed_allowed(seed, False)
    args.out.mkdir(parents=True)
    rows = []
    try:
        for difficulty in args.difficulties:
            for seed in args.seeds:
                row = episode(model, env, seed, difficulty, True)
                if args.paired:
                    plain = episode(model, env, seed, difficulty, False)
                    row['paired_trace_sha256'] = plain['trace_sha256']
                    row['paired_identical'] = row['trace_sha256'] == plain['trace_sha256']
                    if not row['paired_identical']:
                        raise AssertionError('Observational command audit changed the matched trace')
                rows.append(row)
                with (args.out/'cases.jsonl').open('a') as stream:
                    stream.write(json.dumps(row)+'\n')
                print(json.dumps(row), flush=True)
        aggregate = {}
        for difficulty in args.difficulties:
            selected = [r for r in rows if r['difficulty'] == difficulty]
            totals = {k:sum(r['counts'][k] for r in selected) for k in rows[0]['counts']}
            aggregate[str(difficulty)] = dict(cases=len(selected), totals=totals,
                command_change_rate=totals['command_changed_substeps']/totals['physical_substeps'],
                settling_active_rate=totals['settling_active_substeps']/totals['physical_substeps'],
                changed_policy_step_rate=totals['changed_policy_steps']/totals['policy_steps'])
        (args.out/'summary.json').write_text(json.dumps(dict(policy=args.policy,
            provenance=provenance, paired=args.paired, metrics=aggregate), indent=2))
    finally:
        env.close()


if __name__ == '__main__':
    main()
