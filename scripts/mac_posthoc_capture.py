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
    if row['trajectory_sha256'] != sha(path):
        raise ValueError('Trajectory SHA mismatch')
    with np.load(path, allow_pickle=False) as archive:
        for key in archive.files:
            value = archive[key]
            if value.dtype.kind == 'O' or (value.dtype.kind in 'fc' and not np.isfinite(value).all()):
                raise ValueError('Invalid numeric trajectory: ' + key)
        metadata = json.loads(str(archive['metadata_json']))
        for key in ('checkpoint_sha256', 'source_manifest', 'actual_transitions', 'optimizer_updates', 'wrapper_semantics'):
            if row[key] != metadata[key]:
                raise ValueError('Embedded/sidecar metadata mismatch: ' + key)
        origin = row['posthoc_collection']
        if metadata['posthoc_collection'] != origin:
            raise ValueError('Embedded/sidecar collection provenance mismatch')
        sample = origin['sample_index']
        if sample not in range(5) or origin['torch_seed'] != 314159 + sample or origin['deterministic'] != (sample == 0):
            raise ValueError('Selected-sample protocol mismatch')
        if origin['origin'] != 'macOS' or origin['inference_only'] is not True:
            raise ValueError('Missing Mac inference-only origin')
        if int(archive['seed']) != 6001 or float(archive['difficulty']) != .15 or int(archive['capture_hz']) != 250:
            raise ValueError('Seed/difficulty/capture protocol mismatch')
        obs, actions = archive['observations'], archive['actions']
        if obs.ndim != 2 or obs.shape[1] != 1000 or actions.shape != (len(obs), 2) or not len(obs):
            raise ValueError('Observation/action shape mismatch')
        # HARD LIMIT: why: native normalized direct actions lie in[-1,1]; drop when: the action contract changes.
        if (np.abs(actions) > 1.0).any() or row['wrapper_semantics']['config']['use_safe_targets'] is not False:
            raise ValueError('Direct normalized action contract mismatch')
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
    from legal_policy_release import inspect_model, read, public
    model_path, source, out = public(model_path), public(source), public(out)
    if policy not in ('sac', 'ppo'):
        raise ValueError('This protocol implements only dry unified checkpoints')
    if not samples or len(set(samples)) != len(samples) or any(s not in range(5) for s in samples):
        raise ValueError('Select unique original sample indices 0..4')
    evidence = read(Path(str(model_path) + '.semantics.json'))
    digest = sha(model_path)
    manifest = read(source / 'source-manifest.json')
    if evidence['checkpoint_sha256'] != digest or evidence['source_manifest'] != manifest:
        raise ValueError('Checkpoint sidecar SHA/source mismatch')
    model, env, facts = inspect_model(model_path, policy, source, digest, record=True)
    import numpy as np
    import torch
    from streetcraft.v2p1_unified import assert_reward_bound
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    try:
        assert_reward_bound(env)
        if tuple(env.observation_space.shape) != (1000,) or tuple(env.action_space.shape) != (2,) or env.use_safe_targets:
            raise ValueError('Expected direct normalized 1000/2 safe_targets=false')
        if evidence['actual_transitions'] != facts['actual_transitions'] or evidence['optimizer_updates'] != facts['optimizer_updates'] or evidence['wrapper_semantics'] != env.semantics:
            raise ValueError('Checkpoint evidence counter/reward mismatch')
        for sample in samples:
            with sample_lock(digest,sample):
                target = out / f'{model_path.stem}_s6001_d0.15_{sample}.npz'
                expected = dict(checkpoint_sha256=digest, source_manifest=manifest,
                                actual_transitions=facts['actual_transitions'], optimizer_updates=facts['optimizer_updates'])
                if target.exists():
                    results.append(qc(target, expected)); continue
                if os.path.lexists(target) or os.path.lexists(sidecar(target)):
                    raise FileExistsError('Existing incomplete output preserved: ' + str(target))
                start = time.monotonic()
                origin = dict(origin='macOS', collection_runtime=platform.platform(), inference_only=True,
                              cross_platform_bit_identity_claimed=False, sample_index=sample,
                              torch_seed=314159+sample, deterministic=sample==0,
                              seed=6001, difficulty=.15, capture_hz=250,
                              recording_helper_sha256=sha(__file__), guarded_loader_sha256=sha(Path(__file__).with_name('legal_policy_release.py')),
                              frozen_collector_sha256=sha(source/'scripts/train_corrected_v2p1.py'),
                              checkpoint_sidecar_sha256=sha(Path(str(model_path)+'.semantics.json')),
                              source_manifest_sha256=sha(source/'source-manifest.json'))
                provenance = dict(kind='checkpoint', algorithm='PPO' if policy=='ppo' else 'SAC', arm='direct',
                                  steps=int(model.num_timesteps), optimizer_updates=int(model._n_updates),
                                  optimizer_updates_note='SB3 _n_updates counter', checkpoint_sha256=digest,
                                  actual_transitions=int(model.num_timesteps), source_manifest=manifest,
                                  wrapper_semantics=env.semantics, posthoc_collection=origin)
                if facts.get('initialization_provenance'):
                    provenance['initialization_provenance'] = facts['initialization_provenance']
                torch.manual_seed(314159 + sample)
                obs, _ = env.reset(seed=6001, options=dict(difficulty=.15, record_trajectory=True, capture_hz=250, controller_provenance=provenance))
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
    p.add_argument('--policy', choices=['ppo','sac'], required=True)
    p.add_argument('--samples', type=int, nargs='+', required=True); p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(collect(args.model, args.source, args.policy, args.samples, args.out), indent=2))

if __name__ == '__main__':
    main()
