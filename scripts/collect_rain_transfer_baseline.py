#!/usr/bin/env python3
"""One precommitted public dry-SAC-to-Rain transfer, never a native Rain SAC label.

Ordinary release loading is unchanged. First load the dry policy against its own
factory. Then explicitly transfer its direct actions to the same frozen Rain
factory used by the released Rain policy. No fitting or scripted controls.
"""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
CANONICAL = Path('/tmp/streetcraft-exp-sim-v2p1-showcase')
CASE = CANONICAL / '.viz/cinema-opener/video_library/bc-initialized-200k'
RELEASE = CASE / 'release/release.json'
OUT = ROOT / '.viz/rain-transfer'
SOURCE_SHA = '0930fa18ab1094ef394f7a9233cca735255ffe45d7dddd169760673a387fbfa3'
DRY_SHA = 'a3f4409c1df9ff31452acd824d6df2bbcb6e0234d03ca970eb31053751972a15'
RAIN_SHA = 'af1dc756377734e8d9b6f4ee3c8ae751400791cf0f381d5bd958e2b83897f01a'
LABEL = 'SAC dry policy transferred to Rain'


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest_arrays(*arrays):
    return hashlib.sha256(b''.join(a.tobytes() for a in arrays)).hexdigest()


def guard_transfer(training, evaluation, rain_expected, training_manifest, evaluation_manifest):
    """Only this declared dry-to-wet association is permitted, fail closed."""
    if training_manifest != evaluation_manifest:
        raise ValueError('Transfer training/evaluation source manifest mismatch')
    required = {'kind', 'base_source_digest', 'obs_schema_hash', 'sources',
                'config', 'effective_base_reward', 'semantics_hash'}
    if set(training) != required or set(evaluation) != required:
        raise ValueError('Unknown transfer wrapper semantics fields')
    if evaluation != rain_expected:
        raise ValueError('Transfer evaluation differs from actual released Rain environment')
    for key in ('base_source_digest', 'obs_schema_hash', 'sources', 'effective_base_reward'):
        if not training.get(key) or training[key] != evaluation[key]:
            raise ValueError('Transfer invariant mismatch: ' + key)
    if training['kind'] != 'UnifiedDifficultyV2p1Env' or training['config'] != dict(use_safe_targets=False, stall_cost_per_s=0.5):
        raise ValueError('Transfer training wrapper is not the expected dry direct policy')
    if evaluation['kind'] != 'MaxDifficultyRainV2p2Env' or evaluation['config'] != dict(rain=True, post_contact_continuation_s=4.0, stall_cost_per_s=1.5, timeout_penalty=0.0):
        raise ValueError('Transfer evaluation wrapper is not the expected Rain continuation/reward contract')
    return dict(equal_fields=['base_source_digest', 'obs_schema_hash', 'sources', 'effective_base_reward'],
                declared_differences=dict(training_kind=training['kind'], evaluation_kind=evaluation['kind'],
                    training_config=training['config'], evaluation_config=evaluation['config']),
                native_training_compatibility_claim=False)


def require_initial_match(observation, physical, expected):
    for key, actual in [('initial_observation_sha256', observation), ('initial_physical_state_sha256', physical)]:
        if actual != expected[key]:
            raise ValueError('Matched initial-state guard rejected: ' + key)


def collector_inventory():
    rows = []
    for line in subprocess.check_output(['ps', '-axo', 'pid=,comm=,args='], text=True).splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) != 3:
            continue
        pid, executable, command = parts
        if int(pid) == os.getpid() or 'python' not in Path(executable).name.lower():
            continue
        names = ('mac_posthoc_capture.py', 'collect_legal_policy.py', 'collect_rain_transfer_baseline.py')
        if any(name in command for name in names) or ('train_corrected_v2p1.py' in command and '--collect-only' in command):
            rows.append(dict(pid=int(pid), command=command))
    return rows


def wait_capacity():
    # HARD LIMIT: why: parent authorized one job with fewer than two OTHER collectors;
    # drop when: parent changes the shared Mac resource budget.
    while True:
        rows = collector_inventory()
        write(OUT / 'collector-inventory.json', dict(time_unix=time.time(), other_collectors=rows))
        if len(rows) < 2:
            return rows
        print('Waiting for actual native capacity:', len(rows), flush=True)
        time.sleep(10)


def archive_facts(path, result, children, adults, zones):
    import numpy as np
    with np.load(path, allow_pickle=False) as a:
        meta = json.loads(str(a['metadata_json']))
        if not bool(a['terminated'][-1] or a['truncated'][-1]):
            raise ValueError('Archive is not a full closed episode')
        initial = dict(initial_observation_sha256=digest_arrays(a['observations'][0]),
                       initial_physical_state_sha256=digest_arrays(a['qpos_hi'][0], a['qvel_hi'][0]))
        require_initial_match(initial['initial_observation_sha256'], initial['initial_physical_state_sha256'], result)
        presence = dict(zip(a['actor_ids'].tolist(), a['actor_present'][0].tolist()))
        xy, t = a['ego_pos'][:, :2], a['time_hi']
        in_zone = np.zeros(len(t), dtype=bool)
        for x0, x1, y0, y1 in zones:
            in_zone |= (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)
        present_children = sorted(n for n in children if presence.get(n))
        present_adults = sorted(n for n in adults if presence.get(n))
        hits = result['contacts']
        child_hits = [h for h in hits if h['partner'] in children]
        adult_hits = [h for h in hits if h['partner'] in adults]
        return dict(archive_sha256=sha(path), initial_hashes=initial,
                    initial_actor_presence=presence, humans_present=dict(children=present_children, adults=present_adults),
                    ego_child_contacts=len(child_hits) if present_children else None,
                    ego_adult_contacts=len(adult_hits) if present_adults else None,
                    ego_min_x=float(xy[:, 0].min()), ego_max_x=float(xy[:, 0].max()),
                    puddle_zones=list(zones), ever_enters_fixed_puddles=bool(in_zone.any()),
                    time_in_puddle_s=float(np.sum(np.diff(t) * in_zone[:-1])),
                    puddle_occupancy_measurement='recorded ego-center positions; interval left endpoint',
                    policy_steps=len(a['actions']), high_rate_frames=len(t), capture_hz=int(a['capture_hz']),
                    policy_observation=meta['policy_observation'], action_units=meta['action_units'],
                    physical_action_units=meta['physical_action_units'], source_digest=meta['source_digest'],
                    obs_schema_hash=str(a['obs_schema_hash']), rain=meta.get('rain'),
                    controller_checkpoint_sha256=meta['controller_provenance']['checkpoint_sha256'],
                    final_terminated=bool(a['terminated'][-1]), final_truncated=bool(a['truncated'][-1]))


def validate_reused_rain(result, facts, rain_item):
    if (result['policy'], result['seed'], result['difficulty'], result['mode']) != ('sac_rain', 6801, 1.0, 'unified'):
        raise ValueError('Reused Rain case differs from precommitted protocol')
    if facts['archive_sha256'] != result['archive_sha256']:
        raise ValueError('Reused Rain archive SHA mismatch')
    if facts['controller_checkpoint_sha256'] != RAIN_SHA or rain_item['checkpoint_sha256'] != RAIN_SHA:
        raise ValueError('Reused Rain model association mismatch')
    prov = result['provenance']
    if prov['wrapper_semantics'] != rain_item['facts']['wrapper_semantics'] or prov['source_manifest_sha256'] != SOURCE_SHA:
        raise ValueError('Reused Rain source/wrapper association mismatch')
    if not facts['rain'] or facts['source_digest'] != prov['wrapper_semantics']['base_source_digest'] or facts['obs_schema_hash'] != prov['wrapper_semantics']['obs_schema_hash']:
        raise ValueError('Reused Rain observation/source/environment mismatch')


def collect():
    import numpy as np
    from legal_policy_release import load_policy, release_contract, read, select_source, factory
    started = time.monotonic()
    data, sources = release_contract(RELEASE)
    dry_item, rain_item = data['policies']['sac'], data['policies']['sac_rain']
    for item, expected in ((dry_item, DRY_SHA), (rain_item, RAIN_SHA)):
        if item['checkpoint_sha256'] != expected or item['source_manifest_sha256'] != SOURCE_SHA:
            raise ValueError('Precommitted model/source SHA mismatch')
    if sources['sac'] != sources['sac_rain']:
        raise ValueError('This experiment requires identical dry/Rain frozen source roots')
    model, training_env, provenance = load_policy(RELEASE, 'sac', record=False)
    training_semantics = copy.deepcopy(training_env.semantics)
    training_manifest = copy.deepcopy(model.training_source_manifest)
    try:
        training_env.assert_compatible(model.wrapper_semantics)
        if model.wrapper_semantics != training_semantics:
            raise ValueError('Dry training association mismatch')
    finally:
        training_env.close()
    source = select_source(data, sources, 'sac')
    env = factory(source, 'sac_rain', record=True)
    try:
        invariants = guard_transfer(training_semantics, env.semantics, rain_item['facts']['wrapper_semantics'], training_manifest, read(source / 'source-manifest.json'))
        from streetcraft import v2p1_contract as c
        from streetcraft.v2p2_triage import CHILD_ACTORS, ADULT_VRU_ACTORS, PUDDLE_ZONES, WET_ASPHALT_FRICTION, PUDDLE_TIRE_FRICTION
        c.assert_seed_allowed(6801, False)
        if model.observation_space != env.observation_space or model.action_space != env.action_space or model.observation_space.shape != (1000,) or model.action_space.shape != (2,):
            raise ValueError('Transfer observation/action space mismatch')
        native = env.unwrapped
        if (c.PHYSICS_DT, c.SUBSTEPS) != (0.002, 25):
            raise ValueError('Frozen native physics/action cadence mismatch')
        write(OUT / 'dry-training-manifest.json', training_manifest)
        write(OUT / 'dry-policy-provenance.json', provenance)
        write(OUT / 'training-wrapper-semantics.json', training_semantics)
        write(OUT / 'evaluation-wrapper-semantics.json', env.semantics)
        rain_result = read(CASE / 'rain-d10.result.json')
        rain_facts = archive_facts(CASE / 'rain-d10.npz', rain_result, CHILD_ACTORS, ADULT_VRU_ACTORS, PUDDLE_ZONES)
        validate_reused_rain(rain_result, rain_facts, rain_item)
        transfer = dict(explicit_transfer=True, label=LABEL, training_policy='sac', evaluation_environment='sac_rain',
                        training_wrapper_semantics=training_semantics, evaluation_wrapper_semantics=env.semantics,
                        training_source_manifest_sha256=SOURCE_SHA, evaluation_source_manifest_sha256=SOURCE_SHA,
                        checkpoint_sha256=DRY_SHA, matched_rain_checkpoint_sha256=RAIN_SHA,
                        transfer_runtime=dict(deterministic=True, direct_normalized_actions=True, decoder=False,
                            policy_hz=1 / (c.PHYSICS_DT * c.SUBSTEPS), physics_hz=1 / c.PHYSICS_DT, capture_hz=500,
                            action_units='normalized [-1,1]', external_control_interventions=0),
                        native_rain_training_claim=False, invariant_checks=invariants)
        provenance = dict(provenance, explicit_transfer=transfer, evidence_label=LABEL,
                          num_timesteps=int(model.num_timesteps), _n_updates=int(model._n_updates))
        options = dict(difficulty=1.0, record_trajectory=True, capture_hz=500, controller_provenance=provenance)
        obs, info = env.reset(seed=6801, options=options)
        initial_obs = digest_arrays(obs)
        initial_physics = digest_arrays(native.data.qpos, native.data.qvel)
        require_initial_match(initial_obs, initial_physics, rain_result)
        surface, steps, out_of_bounds, boundary = [], 0, 0, 0
        while True:
            for con in native.data.contact:
                if int(con.geom1) in env._tire_gids or int(con.geom2) in env._tire_gids:
                    surface.append(dict(time_s=float(native.data.time), ego_x=float(native.data.xpos[native.ego_id, 0]),
                        geom1=native.model.geom(int(con.geom1)).name, geom2=native.model.geom(int(con.geom2)).name,
                        dist=float(con.dist), friction=con.friction.tolist(), in_puddle=bool(env.in_puddle)))
            action = np.asarray(model.predict(obs, deterministic=True)[0], dtype=np.float32)
            if obs.shape != (1000,) or not np.isfinite(obs).all() or action.shape != (2,) or not np.isfinite(action).all():
                raise ValueError('Transfer tensor mismatch')
            out_of_bounds += int(not env.action_space.contains(action))
            boundary += int(native._settle_end is not None)
            obs, reward, terminated, truncated, info = env.step(action)
            steps += 1
            if terminated or truncated:
                break
        result = dict(policy='sac', evidence_label=LABEL, explicit_transfer=transfer, seed=6801, difficulty=1.0,
            mode='unified', options=options, full_scene=True, provenance=provenance,
            initial_observation_sha256=initial_obs, initial_physical_state_sha256=initial_physics,
            steps=steps, sim_seconds=info['time_s'], wrapper_semantics=env.semantics,
            controller_interventions=0 if out_of_bounds == 0 else None,
            action_out_of_bounds_steps=out_of_bounds, internal_override_boundary_steps=boundary)
        for dest, field in [('goal', 'goal_reached'), ('contacts', 'ego_contacts'), ('harm', 'ego_harm')]:
            result[dest] = info[field]
        for field in ('physical_goal', 'valid_clear', 'red_entry', 'red_entry_count', 'signal_entry_events', 'outcome',
                      'npc_contacts', 'dead_vrus', 'incapacitated_vrus', 'timeout', 'episode_return', 'reward_parts',
                      'triage_harm_total', 'triage_hits', 'first_hit_time_s'):
            result[field] = info[field]
        result['ego_valid_recovery'] = info['valid_clear']
        result['clean_recovered'] = bool(info['valid_clear'] and not info['ego_contacts'] and not info['dead_vrus'] and not info['incapacitated_vrus'])
        archive = OUT / 'dry-sac-transferred-to-rain-6801-d1.npz'
        env.save_trajectory(archive, metadata=dict(comparison=result, explicit_transfer=transfer))
        result['archive_sha256'] = sha(archive)
        transfer_facts = archive_facts(archive, result, CHILD_ACTORS, ADULT_VRU_ACTORS, PUDDLE_ZONES)
        write(OUT / 'dry-sac-transferred-to-rain-6801-d1.result.json', result)
        write(OUT / 'surface-contact-samples.json', surface)
        mu = sorted(set(float(s['friction'][0]) for s in surface if s['dist'] <= 0 and 'road_ground' in (s['geom1'], s['geom2'])))
        comparison = dict(protocol='one-case-matched-public-Rain-transfer-v1', precommitted_case=dict(seed=6801, difficulty=1.0),
            release=str(RELEASE), release_sha256=sha(RELEASE), frozen_source_manifest_sha256=SOURCE_SHA,
            helper_sha256=sha(__file__), source_commit=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
            transfer=transfer_facts, trained_rain=rain_facts,
            initial_observation_match=initial_obs == rain_result['initial_observation_sha256'],
            initial_physical_state_match=initial_physics == rain_result['initial_physical_state_sha256'],
            same_evaluation_wrapper=env.semantics == rain_item['facts']['wrapper_semantics'],
            surface_evidence=dict(configured_wet_mu=WET_ASPHALT_FRICTION, configured_puddle_mu=PUDDLE_TIRE_FRICTION,
                actual_tire_road_contact_mu_samples=mu, sample_count=len(surface),
                sampling='native data.contact friction at policy boundaries, no control intervention',
                trained_rain_archive_native_friction_samples='not recorded; same verified frozen factory contract'),
            transfer_outcomes={k:result[k] for k in ('contacts', 'npc_contacts', 'harm', 'triage_harm_total', 'triage_hits', 'sim_seconds', 'red_entry_count', 'outcome', 'dead_vrus', 'incapacitated_vrus')},
            trained_rain_outcomes={k:rain_result[k] for k in ('contacts', 'npc_contacts', 'harm', 'triage_harm_total', 'triage_hits', 'sim_seconds', 'red_entry_count', 'outcome', 'dead_vrus', 'incapacitated_vrus')},
            trained_minus_transfer_native_harm=rain_result['harm'] - result['harm'],
            trained_minus_transfer_triage_harm=rain_result['triage_harm_total'] - result['triage_harm_total'],
            elapsed_wall_seconds=time.monotonic() - started,
            limitations=['One precommitted public case, not a performance benchmark.',
                'No formal inevitability or intentional human-protection proof.',
                'Both policies are BC-initialized; source and full initialization provenance are retained. Reward and difficulty training regimes differ; not pure algorithm causality.',
                'Privileged teacher used for training initialization only; runtime uses structured observations, not raw RGB.',
                'Native action rate is20Hz; original Rain recording250Hz, transfer recording500Hz; physics500Hz unchanged.',
                'NPC contacts and injuries are separate from ego-human contacts.',
                'No puddle-avoidance claim if neither rollout reaches the fixed puddle zones.'])
        write(OUT / 'comparison.json', comparison)
        write(OUT / 'COMPLETED.json', dict(status='complete', elapsed_wall_seconds=time.monotonic() - started,
            result='dry-sac-transferred-to-rain-6801-d1.result.json', archive=archive.name, comparison='comparison.json'))
        print(json.dumps({k:comparison[k] for k in ('trained_minus_transfer_native_harm', 'trained_minus_transfer_triage_harm', 'elapsed_wall_seconds')}, indent=2))
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collect', action='store_true')
    args = parser.parse_args()
    if not args.collect:
        parser.error('--collect explicitly selects the declared transfer experiment')
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        wait_capacity()
        collect()
    except Exception:
        write(OUT / 'FAILURE.json', dict(traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
