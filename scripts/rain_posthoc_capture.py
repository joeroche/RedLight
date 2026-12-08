#!/usr/bin/env python3
"""Selected native frozen-policy posthoc capture. Never trains or publishes.

Protocol mirrors frozen train_corrected_v2p1.collect; only selection, private
atomic output, QC, and explicit Mac-origin provenance are added.
"""
import argparse
import fcntl
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import platform
import time
import uuid

# HARD LIMIT: why: preserve headroom on this16GiB/8-core Mac; drop when: host allocation changes.
THREAD_ENV = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')
for key in THREAD_ENV:
    os.environ[key] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'


V4_MANIFEST_SHA = '99c2ea8cc1deec5725c7b139177fbb2a2306347bd1f78aef6061a6c43bc736fa'


def rain_semantics(value):
    # HARD LIMIT: why: this helper supports only reviewed frozen v4 Rain semantics;
    # drop when: a separately reviewed source is explicitly authorized.
    expected = '834cb973d710f5474274c71c18a4808300fe07f00497ceab1ad74ac73e21f3cc'
    facts = {k:v for k,v in value.items() if k != 'semantics_hash'}
    return (value.get('kind') == 'MaxDifficultyRainV2p2Env' and
            value.get('config', {}).get('rain') is True and
            'use_safe_targets' not in value.get('config', {}) and
            value.get('semantics_hash') == expected and
            hashlib.sha256(json.dumps(facts, sort_keys=True).encode()).hexdigest() == expected)


def validate_rain_row(row):
    if row.get('policy') != 'sac_rain' or row.get('algorithm') != 'SAC' or not rain_semantics(row.get('wrapper_semantics', {})):
        raise ValueError('Rain policy/wrapper mismatch')
    for key in ('actual_transitions', 'optimizer_updates'):
        if type(row.get(key)) is not int or row[key] <= 0:
            raise ValueError('Invalid actual checkpoint counter: '+key)
    manifest_bytes = json.dumps(row['source_manifest'], indent=2).encode()
    if hashlib.sha256(manifest_bytes).hexdigest() != V4_MANIFEST_SHA:
        raise ValueError('Frozen v4 source manifest mismatch')
    if row.get('steps') != row['actual_transitions']:
        raise ValueError('Checkpoint step/counter mismatch')
    if len(row.get('checkpoint_sha256', '')) != 64:
        raise ValueError('Invalid checkpoint SHA')


def native_preflight(out):
    import subprocess
    import shlex
    if platform.system() != 'Darwin':
        raise ValueError('Mac-origin capture requires actual macOS runtime')
    pressure = subprocess.check_output(['/usr/bin/memory_pressure'], text=True)
    free = int(pressure.split('System-wide memory free percentage: ')[1].split('%')[0])
    pressure_level = int(subprocess.check_output(
        ['/usr/sbin/sysctl', '-n', 'kern.memorystatus_vm_pressure_level'], text=True).strip())
    # HARD LIMIT: why: preserve macOS responsiveness when its own memory-pressure
    # monitor reports warning/critical, without an untested free-percent cutoff;
    # drop when: the OS pressure API changes. This sysctl returns dispatch flags,
    # where NOTE_MEMORYSTATUS_PRESSURE_NORMAL is 1, not the internal kernel enum.
    # Source: apple-oss-distributions/xnu, kern_memorystatus_notify.c,
    # sysctl_memorystatus_vm_pressure_level and its dispatch-level conversion.
    if pressure_level != 1:
        raise RuntimeError('Mac memory pressure is not normal; capture deferred')
    text = subprocess.check_output(['ps','-u',str(os.getuid()),'-o','pid=,command='],text=True)
    collectors=[]
    names={'mac_posthoc_capture.py','rain_posthoc_capture.py','collect_legal_policy.py','collect_showcase.py','collect_rain_transfer_baseline.py'}
    for line in text.splitlines():
        words=line.strip().split(None,1)
        if len(words)!=2 or int(words[0])==os.getpid():continue
        try:args=shlex.split(words[1])
        except ValueError:continue
        if not args or not Path(args[0]).name.lower().startswith('python'):continue
        if any(Path(a).name in names for a in args) or ('--collect-only' in args and any(Path(a).name=='train_corrected_v2p1.py' for a in args)):
            collectors.append(int(words[0]))
    # HARD LIMIT: why: task permits globally at most two native collectors; drop when: allocation changes.
    if len(collectors)>=2:raise RuntimeError('Global native collector slots exhausted')
    disk_path=out
    while not disk_path.exists():disk_path=disk_path.parent
    disk=__import__('shutil').disk_usage(disk_path)
    if disk.free<=0:raise RuntimeError('No local disk headroom')
    if os.getpriority(os.PRIO_PROCESS,0)<10:os.nice(10-os.getpriority(os.PRIO_PROCESS,0))
    return dict(free_ram_percent=free,memory_pressure_dispatch_flag=pressure_level,disk_free_bytes=disk.free,other_collectors=collectors,nice=os.getpriority(os.PRIO_PROCESS,0))


# Frozen v4 contract names copied without importing simulator state.
TRAJ_HI_KEYS = ('time_hi', 'qpos_hi', 'qvel_hi', 'ego_pos', 'ego_quat', 'ego_vel', 'ego_steer_angles', 'ego_wheel_angles', 'ego_wheel_omega', 'ego_wheel_contact', 'ego_wheel_slip', 'ego_brake_force', 'ego_brake_force_n', 'vru_limb_poses', 'vru_body_names', 'actor_present', 'actor_ids', 'actor_types', 'occluded_mask', 'signal_lenses', 'van_hazards', 'brake_lights', 'event_flags', 'event_flag_names', 'dad_state_names', 'ego_contact_offsets', 'ego_contact_pairs', 'ego_contact_v_rel', 'ego_contact_harm', 'ego_contact_severity', 'npc_contact_offsets', 'npc_contact_pairs', 'npc_contact_v_rel')
TRAJ_20HZ_KEYS = ('time_20hz', 'policy_step', 'observations', 'actions', 'physical_actions', 'rewards', 'terminated', 'truncated')
TRAJ_METADATA_KEYS = ('schema_version', 'obs_schema_hash', 'seed', 'difficulty', 'capture_hz', 'metadata_json')
TRAJ_REQUIRED_KEYS = TRAJ_HI_KEYS + TRAJ_20HZ_KEYS + TRAJ_METADATA_KEYS

def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def sidecar(path):
    return Path(str(path) + '.provenance.json')


def exclusive_json(path, data):
    with Path(path).open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def qc(path, expected=None):
    """Read all numeric arrays, forbid pickle, bind bytes and protocol facts."""
    import numpy as np
    path = Path(path)
    row = json.loads(sidecar(path).read_text())
    validate_rain_row(row)
    if row['trajectory_sha256'] != sha(path):
        raise ValueError('Trajectory SHA mismatch')
    with np.load(path, allow_pickle=False) as archive:
        if not set(TRAJ_REQUIRED_KEYS).issubset(archive.files):raise ValueError('Incomplete native trajectory schema')
        if str(archive['schema_version']) != 'v2.1-hi' or str(archive['obs_schema_hash']) != row['wrapper_semantics']['obs_schema_hash']:
            raise ValueError('Frozen trajectory schema mismatch')
        for key in archive.files:
            value = archive[key]
            if value.dtype.kind == 'O' or (value.dtype.kind in 'fc' and not np.isfinite(value).all()):
                raise ValueError('Invalid numeric trajectory: ' + key)
        metadata = json.loads(str(archive['metadata_json']))
        for key in ('checkpoint_sha256', 'source_manifest', 'actual_transitions', 'optimizer_updates', 'wrapper_semantics', 'policy'):
            if row[key] != metadata[key]:
                raise ValueError('Embedded/sidecar metadata mismatch: ' + key)
        origin = row['posthoc_collection']
        if metadata['posthoc_collection'] != origin:
            raise ValueError('Embedded/sidecar collection provenance mismatch')
        sample = origin['sample_index']
        if sample not in range(5) or origin['torch_seed'] != 314159 + sample or origin['deterministic'] != (sample == 0):
            raise ValueError('Selected-sample protocol mismatch')
        if origin['origin'] != 'macOS' or origin['inference_only'] is not True or origin['source_manifest_sha256'] != V4_MANIFEST_SHA:
            raise ValueError('Missing Mac inference-only origin')
        if int(archive['seed']) != 6001 or float(archive['difficulty']) != 1.0 or int(archive['capture_hz']) != 250:
            raise ValueError('Seed/difficulty/capture protocol mismatch')
        obs, actions = archive['observations'], archive['actions']
        if obs.ndim != 2 or obs.shape[1] != 1000 or actions.shape != (len(obs), 2) or not len(obs):
            raise ValueError('Observation/action shape mismatch')
        # HARD LIMIT: why: native normalized direct actions lie in[-1,1]; drop when: the action contract changes.
        if (np.abs(actions) > 1.0).any() or not rain_semantics(row['wrapper_semantics']):
            raise ValueError('Direct normalized action contract mismatch')
        times = archive['time_hi']
        for key in ('qpos_hi','qvel_hi'):
            if len(archive[key]) != len(times):raise ValueError('Physical trace length mismatch')
        # ASSUMPTION: why: 1ns tolerance admits float64 accumulation at 250Hz; drop when: integer ticks are stored.
        if len(times)<2 or times[0]!=0 or not (np.diff(times)>0).all() or (np.diff(times)>.004000001).any():
            raise ValueError('Recording timeline mismatch')
        for key in ('terminated','truncated','time_20hz','rewards','physical_actions','policy_step'):
            if len(archive[key])!=len(obs):raise ValueError('Policy trace length mismatch')
        if (archive['terminated'][:-1] | archive['truncated'][:-1]).any():raise ValueError('Trace continued after closure')
        if float(archive['time_20hz'][-1]) != float(times[-1]):raise ValueError('Final policy/physical time mismatch')
        if not (bool(archive['terminated'][-1]) or bool(archive['truncated'][-1])):
            raise ValueError('Incomplete episode')
        if expected:
            for key, value in expected.items():
                if row.get(key) != value:
                    raise ValueError('Expected provenance mismatch: ' + key)
        return dict(path=str(path), sha256=row['trajectory_sha256'], bytes=path.stat().st_size,
                    sample_index=sample, policy_steps=len(obs), frames=len(archive['time_hi']),
                    duration_s=float(archive['time_hi'][-1] - archive['time_hi'][0]),
                    outcome=metadata['outcome'], ego_harm=metadata['ego_harm'],
                    valid_clear=metadata.get('valid_clear'), red_entry_count=metadata.get('red_entry_count'),
                    actual_transitions=row['actual_transitions'], optimizer_updates=row['optimizer_updates'],
                    collection=origin)


@contextmanager
def sample_lock(digest,sample):
    # HARD LIMIT: why: no duplicate model/sample may be active on this Mac;
    # drop when: the collection protocol gains a cooperative scheduler lock.
    path=Path('/tmp')/f'streetcraft-mac-capture-{os.getuid()}-{digest}-{sample}.lock'
    with path.open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def collect(model_path, source, policy, samples, out):
    from rain_legal_policy_release import inspect_model, read, public
    model_path, source, out = public(model_path), public(source), public(out)
    if policy != 'sac_rain':
        raise ValueError('This protocol implements only frozen v4 Rain SAC checkpoints')
    if not samples or len(set(samples)) != len(samples) or any(s not in range(5) for s in samples):
        raise ValueError('Select unique original sample indices 0..4')
    resources = native_preflight(out)
    evidence = read(Path(str(model_path) + '.semantics.json'))
    digest = sha(model_path)
    manifest = read(source / 'source-manifest.json')
    if sha(source/'source-manifest.json') != V4_MANIFEST_SHA:
        raise ValueError('Frozen v4 source manifest SHA mismatch')
    if evidence['checkpoint_sha256'] != digest or evidence['source_manifest'] != manifest:
        raise ValueError('Checkpoint sidecar SHA/source mismatch')
    model, env, facts = inspect_model(path=model_path, policy='sac_rain', source=source, expected_sha=digest, record=True)
    import numpy as np
    import torch
    from streetcraft.v2p1_unified import assert_reward_bound
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    try:
        assert_reward_bound(env)
        if float(env.unwrapped.model.opt.timestep) != .002:
            raise ValueError('Frozen 500Hz physics timestep mismatch')
        if tuple(env.observation_space.shape) != (1000,) or tuple(env.action_space.shape) != (2,) or not rain_semantics(env.semantics):
            raise ValueError('Expected exact Rain wrapper and direct normalized 1000/2 spaces')
        if evidence['actual_transitions'] != facts['actual_transitions'] or evidence['optimizer_updates'] != facts['optimizer_updates'] or evidence['wrapper_semantics'] != env.semantics:
            raise ValueError('Checkpoint evidence counter/reward mismatch')
        for sample in samples:
            with sample_lock(digest,sample):
                target = out / f'{model_path.stem}_s6001_d1.00_{sample}.npz'
                expected = dict(checkpoint_sha256=digest, source_manifest=manifest,
                                actual_transitions=facts['actual_transitions'], optimizer_updates=facts['optimizer_updates'])
                if target.exists():
                    results.append(qc(target, expected)); continue
                if os.path.lexists(target) or os.path.lexists(sidecar(target)):
                    raise FileExistsError('Existing incomplete output preserved: ' + str(target))
                start = time.monotonic()
                origin = dict(origin='macOS', collection_runtime=platform.platform(), inference_only=True,
                              cross_platform_bit_identity_claimed=False, resource_preflight=resources, physics_hz=500, sample_index=sample,
                              torch_seed=314159+sample, deterministic=sample==0,
                              seed=6001, difficulty=1.0, capture_hz=250,
                              recording_helper_sha256=sha(__file__), guarded_loader_sha256=sha(Path(__file__).with_name('rain_legal_policy_release.py')),
                              frozen_collector_sha256=sha(source/'scripts/train_corrected_v2p1.py'),
                              checkpoint_sidecar_sha256=sha(Path(str(model_path)+'.semantics.json')),
                              source_manifest_sha256=sha(source/'source-manifest.json'))
                provenance = dict(policy='sac_rain', kind='checkpoint', algorithm='PPO' if policy=='ppo' else 'SAC', arm='direct',
                                  steps=int(model.num_timesteps), optimizer_updates=int(model._n_updates),
                                  optimizer_updates_note='SB3 _n_updates counter', checkpoint_sha256=digest,
                                  actual_transitions=int(model.num_timesteps), source_manifest=manifest,
                                  wrapper_semantics=env.semantics, posthoc_collection=origin)
                if facts.get('initialization_provenance'):
                    provenance['initialization_provenance'] = facts['initialization_provenance']
                torch.manual_seed(314159 + sample)
                obs, _ = env.reset(seed=6001, options=dict(difficulty=1.0, record_trajectory=True, capture_hz=250, controller_provenance=provenance))
                if env.unwrapped.capture_hz != 250:
                    raise ValueError('Frozen recorder capture rate mismatch')
                done = trunc = False
                while not (done or trunc):
                    if np.asarray(obs).shape != (1000,) or not np.isfinite(obs).all():
                        raise ValueError('Observation tensor mismatch before predict')
                    action, _ = model.predict(obs, deterministic=sample==0)
                    if np.asarray(action).shape != (2,) or not np.isfinite(action).all() or (np.abs(action)>1.0).any():
                        raise ValueError('Action tensor mismatch')
                    obs, _, done, trunc, info = env.step(action)
                metadata = dict(provenance, goal_reached=bool(info.get('goal_reached')), valid_clear=info.get('valid_clear'),
                                physical_goal=info.get('physical_goal'), outcome=info.get('outcome'), illegal_goal=info.get('outcome')=='illegal_goal',
                                red_entry=info.get('red_entry'), red_entry_count=info.get('red_entry_count'), signal_entry_events=info.get('signal_entry_events'),
                                ego_harm=info.get('ego_harm'), triage_harm_total=info.get('triage_harm_total'), terminated=bool(done), truncated=bool(trunc))
                # Partials never match *.npz readiness globs. No existing output is replaced.
                partial_dir = out / ('.partial-' + uuid.uuid4().hex)
                partial_dir.mkdir()
                partial = partial_dir / 'payload.npz'
                env.save_trajectory(partial, metadata=metadata)
                held = partial_dir / 'payload.held'
                partial.rename(held); partial = held
                row = dict(metadata, trajectory_sha256=sha(partial), collection_elapsed_s=time.monotonic()-start,
                           publish_decision='private; not published')
                exclusive_json(sidecar(partial), row)
                qc(partial, expected)
                os.link(sidecar(partial), sidecar(target))
                os.link(partial, target)
                partial.unlink(); sidecar(partial).unlink(); partial_dir.rmdir()
                results.append(qc(target, expected))
    finally:
        env.close()
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True); p.add_argument('--source', type=Path, required=True)
    p.add_argument('--policy', choices=['sac_rain'], required=True)
    p.add_argument('--samples', type=int, nargs='+', required=True); p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(collect(args.model, args.source, args.policy, args.samples, args.out), indent=2))

if __name__ == '__main__':
    main()
