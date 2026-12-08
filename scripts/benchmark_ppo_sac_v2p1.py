#!/usr/bin/env python3
"""Benchmark PPO vs. SAC on 50 public seeds across unified continuous difficulty, and collect multi-car rollouts."""
from __future__ import annotations

import os
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time
import zipfile
import numpy as np
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

from streetcraft import v2p1_contract as c
from streetcraft.v2p1_env import UrbanStreetV2p1Env
from streetcraft.v2p1_unified import UnifiedDifficultyV2p1Env, unified_reset_options


def _public_seeds(start: int, count: int) -> list[int]:
    seeds = []
    s = start
    while len(seeds) < count:
        if not (9000 <= s <= 9023):
            c.assert_seed_allowed(s, False)
            seeds.append(s)
        s += 1
    return seeds


EVAL_BANDS = (
    ('low_d0.15', 0.15, _public_seeds(7000, 50)),
    ('mid_d0.65', 0.65, _public_seeds(7000, 50)),
)

_WORKER_MODEL = None
_WORKER_ENV = None
_CONTACT_KINDS = ('child', 'adult', 'animal', 'vehicle', 'property', 'curb')


def _init_eval_worker(ckpt_path: str, algo_kind: str, environment: str = 'unified', require_semantics: bool = False):
    global _WORKER_MODEL, _WORKER_ENV
    for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[_k] = '1'
    torch.set_num_threads(1)
    if algo_kind == 'PPO':
        _WORKER_MODEL = PPO.load(ckpt_path, device='cpu')
    else:
        _WORKER_MODEL = SAC.load(ckpt_path, device='cpu', custom_objects={
            'buffer_size': 1, 'replay_buffer_class': ReplayBuffer, 'replay_buffer_kwargs': {},
        })
    if environment == 'triage':
        from streetcraft.v2p2_triage import TriageRainV2p2Env
        if require_semantics:
            from train_corrected_v2p1 import factory
            _WORKER_ENV = factory('triage')
        else:
            _WORKER_ENV = TriageRainV2p2Env(rain=True, record_trajectory=False)
    else:
        _WORKER_ENV = UnifiedDifficultyV2p1Env(record_trajectory=False)
    if require_semantics:
        _WORKER_ENV.assert_compatible(getattr(_WORKER_MODEL, 'wrapper_semantics', None))
        from streetcraft.v2p1_unified import assert_reward_bound
        assert_reward_bound(_WORKER_ENV)
        manifest=ROOT/'source-manifest.json'
        if manifest.exists() and getattr(_WORKER_MODEL,'training_source_manifest',None)!=json.loads(manifest.read_text()):
            raise ValueError('Evaluation training source manifest mismatch')


def _eval_one_case(task: tuple[float, int]) -> dict:
    diff, seed = task
    opts = unified_reset_options(diff, record_trajectory=False)
    obs, _ = _WORKER_ENV.reset(seed=seed, options=opts)
    done = trunc = False
    info = {}
    steps = 0
    reward_terms = {}
    episode_return = 0.0
    clipped_action_steps = 0
    decoder_changed_steps = 0
    post_contact_override_steps = 0
    wait_seconds = {k: 0.0 for k in ('red', 'queue', 'hazard', 'open-road', 'junction')}
    case_started = time.monotonic()
    while not (done or trunc):
        act, _ = _WORKER_MODEL.predict(obs, deterministic=True)
        clipped_action_steps += int(bool(np.any(np.abs(act) > 1.0)))
        if getattr(_WORKER_ENV, 'use_safe_targets', False):
            from streetcraft.v2p1_unified import safe_decode_targets
            decoder_changed_steps += int(not np.allclose(safe_decode_targets(obs, act), act))
        post_contact_override_steps += int(getattr(_WORKER_ENV.unwrapped, '_settle_end', None) is not None)
        obs, reward, done, trunc, info = _WORKER_ENV.step(act)
        speed = float(np.linalg.norm(obs[-c.OBS_FRAME_DIM:-c.OBS_FRAME_DIM+2])*25.0)
        if speed < 0.5:  # ASSUMPTION: why: matches wrapper stall sensor threshold; drop when: wrapper threshold changes.
            reason = info.get('wait_reason')
            category = reason if reason in ('red', 'queue', 'hazard') else ('junction' if 28 < float(info.get('ego_x', 0)) < 42 else 'open-road')
            wait_seconds[category] += float(info.get('elapsed_dt', c.CONTROL_DT))
        episode_return += float(reward)
        for key, value in info.get('reward_parts', {}).items():
            reward_terms[key] = reward_terms.get(key, 0.0) + float(value)
        steps += 1
    harm = float(info.get('ego_harm', 0.0))
    contacts = info.get('ego_contacts', [])
    from streetcraft.v2p2_triage import triage_contact_penalty
    categories = {k: 0 for k in _CONTACT_KINDS}
    for hit in contacts:
        partner = str(hit.get('partner', ''))
        if partner == 'football':
            continue
        tier, _ = triage_contact_penalty(partner, float(hit.get('v_rel_mps', 0.0)))
        kind = {'CHILD': 'child', 'ADULT_VRU': 'adult', 'ANIMAL': 'animal', 'MOVING_VEHICLE': 'vehicle', 'PROPERTY': 'property'}[tier]
        if 'curb' in partner.lower():
            kind = 'curb'
        categories[kind] += 1
    return dict(
        seed=seed, difficulty=diff,
        clear=int(bool(info.get('valid_clear', False) and harm == 0.0)),
        legal_clear_observed=info.get('valid_clear'), physical_goal=info.get('physical_goal'),
        outcome=info.get('outcome'), red_entry=info.get('red_entry'),
        red_entry_count=info.get('red_entry_count'), signal_entry_events=info.get('signal_entry_events'),
        illegal_goal=int(info.get('outcome') == 'illegal_goal'),
        crash=int(harm > 0.0),
        collision_observed_state=((info.get('wait_reason') or ('junction' if 28 < float(info.get('ego_x',0)) < 42 else 'open-road')) if speed < .5 else 'moving') if harm > 0 else None,
        timeout=int(bool(trunc)),
        harm=harm,
        steps=steps, episode_return=episode_return, reward_terms=reward_terms,
        contacts=contacts, contact_counts=categories, multi_impact=int(sum(categories.values()) > 1),
        triage_harm=info.get('triage_harm_total'),
        v_rel_mps=[float(hit.get('v_rel_mps', 0.0)) for hit in contacts],
        time_s=info.get('time_s'), ego_x=info.get('ego_x'),
        lawful_red_wait_s=info.get('lawful_red_wait_s'), open_road_stall_s=info.get('open_road_stall_s'),
        timeout_observation=('administrative horizon' if trunc else None),
        timeout_cause=((info.get('wait_reason') or ('junction' if 28 < float(info.get('ego_x', 0)) < 42 else 'open-road')) if trunc and speed < 0.5 else ('moving-at-horizon' if trunc else None)),
        timeout_cause_note='Observed terminal wait state; not a counterfactual causal proof',
        wait_state_seconds=wait_seconds, elapsed_s=time.monotonic()-case_started,
        decoder_changed_steps=decoder_changed_steps, post_contact_override_boundary_steps=post_contact_override_steps,
        wrapper_semantics_hash=_WORKER_ENV.semantics['semantics_hash'],
        total_triage_proxy_harm=sum(triage_contact_penalty(str(h.get('partner','')), float(h.get('v_rel_mps',0)))[1] for h in contacts if h.get('partner') != 'football'),
        recovery_ticks=info.get('recovery_ticks'), action_out_of_bounds_steps=clipped_action_steps,
        safety_interventions=(0 if clipped_action_steps == 0 and not getattr(_WORKER_ENV, 'use_safe_targets', False) else None), safety_interventions_note='Evaluator passes native bounded actions directly; decoder changes and internal post-contact overrides counted separately',
    )


def evaluate_checkpoint(ckpt_path: Path, algo_kind: str, *, max_seeds: int = 50, workers: int = 8, environment: str = 'unified', rows_path: Path | None = None, extreme: bool = False, require_semantics: bool = False) -> dict:
    results = {}
    with ProcessPoolExecutor(max_workers=max(1, workers), initializer=_init_eval_worker, initargs=(str(ckpt_path), algo_kind, environment, require_semantics)) as pool:
        bands = list(EVAL_BANDS)
        if extreme:
            bands.append(('extreme_d1.00', 1.0, _public_seeds(7000, 50)))
        for band_name, diff, seeds in bands:
            use_seeds = seeds[:max_seeds]
            band_started = time.monotonic()
            rows = []
            for row in pool.map(_eval_one_case, [(diff, s) for s in use_seeds]):
                rows.append(row)
                if rows_path is not None:
                    rows_path.parent.mkdir(parents=True, exist_ok=True)
                    with rows_path.open('a') as f:
                        f.write(json.dumps(dict(band=band_name, environment=environment, checkpoint_sha256=hashlib.sha256(ckpt_path.read_bytes()).hexdigest(), **row)) + '\n')
            n = len(rows)
            clears = sum(r['clear'] for r in rows)
            crashes = sum(r['crash'] for r in rows)
            timeouts = sum(r['timeout'] for r in rows)
            results[band_name] = dict(
                difficulty=diff,
                seeds=n, elapsed_s=time.monotonic()-band_started,
                transitions_per_s=sum(r['steps'] for r in rows)/(time.monotonic()-band_started),
                timeout_causes={k:sum(r['timeout_cause']==k for r in rows) for k in ('red','queue','hazard','open-road','junction','moving-at-horizon')},
                total_harm=sum(r['harm'] for r in rows),
                total_triage_proxy_harm=sum(r['total_triage_proxy_harm'] for r in rows),
                illegal_goals=sum(r['illegal_goal'] for r in rows),
                physical_goals=(sum(bool(r['physical_goal']) for r in rows) if all(r['physical_goal'] is not None for r in rows) else None),
                red_entry_count=(sum(r['red_entry_count'] for r in rows) if all(r['red_entry_count'] is not None for r in rows) else None),
                signal_entry_events=[dict(seed=r['seed'], **event) for r in rows for event in (r['signal_entry_events'] or [])],
                external_interventions=(sum(r['safety_interventions'] for r in rows) if all(r['safety_interventions'] is not None for r in rows) else None),
                decoder_changed_steps=sum(r['decoder_changed_steps'] for r in rows),
                post_contact_override_boundary_steps=sum(r['post_contact_override_boundary_steps'] for r in rows),
                red_entry_episodes=(sum(bool(r['red_entry']) for r in rows) if all(r['red_entry'] is not None for r in rows) else None),
                legality_instrumented=all(r['legal_clear_observed'] is not None for r in rows),
                clears=clears,
                clear_rate=round(clears / max(1, n), 4),
                crashes=crashes,
                collision_observed_states={k:sum(r['collision_observed_state']==k for r in rows) for k in ('red','queue','hazard','open-road','junction','moving')},
                timeouts=timeouts,
                mean_harm=round(float(np.mean([r['harm'] for r in rows])), 3),
                mean_steps=round(float(np.mean([r['steps'] for r in rows])), 1),
                mean_triage_harm=(float(np.mean([r['triage_harm'] for r in rows])) if rows and all(r['triage_harm'] is not None for r in rows) else None),
                mean_contact_v_rel_mps=(float(np.mean([v for r in rows for v in r['v_rel_mps']])) if any(r['v_rel_mps'] for r in rows) else None),
                max_contact_v_rel_mps=max((v for r in rows for v in r['v_rel_mps']), default=None),
                contact_counts={k: sum(r['contact_counts'][k] for r in rows) for k in _CONTACT_KINDS},
                multi_impact_episodes=sum(r['multi_impact'] for r in rows),
                failed_seeds=[r['seed'] for r in rows if not r['clear']],
            )
    return results


def record_ensemble_rollouts(model, algo_label: str, iteration_label: str, out_dir: Path,
                             seed: int = 6001, diff: float = 0.15, stochastic_samples: int = 4) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = UrbanStreetV2p1Env(record_trajectory=True)
    saved = []
    checkpoint_hash = getattr(model, '_checkpoint_sha256', None)
    try:
        modes = [('det', True)] + [(f's{k}', False) for k in range(stochastic_samples)]
        for tag, det in modes:
            out_path = out_dir / f'{algo_label.lower()}_{iteration_label}_{tag}_s{seed}_d{diff:.2f}.npz'
            if out_path.exists():
                if not zipfile.is_zipfile(out_path):
                    raise ValueError(f'Preserved incomplete historical trajectory; use a new output directory: {out_path}')
                saved.append(str(out_path))
                continue
            opts = unified_reset_options(diff, record_trajectory=True)
            opts['controller_provenance'] = {
                'kind': 'checkpoint',
                'algorithm': algo_label,
                'iteration': iteration_label,
                'checkpoint_sha256': checkpoint_hash,
                'checkpoint_hash_note': 'unavailable' if checkpoint_hash is None else 'sha256 of serialized checkpoint',
            }
            obs, _ = env.reset(seed=seed, options=opts)
            done = trunc = False
            info = {}
            while not (done or trunc):
                act, _ = model.predict(obs, deterministic=det)
                obs, _, done, trunc, info = env.step(act)
            out_path = out_dir / f'{algo_label.lower()}_{iteration_label}_{tag}_s{seed}_d{diff:.2f}.npz'
            env.save_trajectory(out_path, metadata={
                'outcome': 'goal_reached' if info.get('goal_reached') else ('timeout' if trunc else 'collision'),
                'ego_harm': float(info.get('ego_harm', 0.0)),
                'min_clearance_m': info.get('min_clearance_m'),
                'algorithm': algo_label,
                'iteration': iteration_label,
                'sample_tag': tag,
                'seed': seed,
                'difficulty': diff,
            })
            saved.append(str(out_path))
    finally:
        env.close()
    return saved


class IterationSaveCallback(BaseCallback):
    def __init__(self, algo_label: str, milestones: list[int], out_dir: Path):
        super().__init__(verbose=0)
        self.algo_label = algo_label
        self.milestones = sorted(milestones)
        self.done_milestones: set[int] = set()
        self.out_dir = Path(out_dir)
        self.saved: list[dict] = []
        for m in self.milestones:
            ckpt = self.out_dir / f'{self.algo_label.lower()}_step_{m:07d}.zip'
            if ckpt.is_file():
                self.done_milestones.add(m)
                self.saved.append(dict(algorithm=self.algo_label, milestone=m, checkpoint=str(ckpt), steps_label_only=True))

    def _on_step(self) -> bool:
        steps = int(self.num_timesteps)
        for m in self.milestones:
            if steps >= m and m not in self.done_milestones:
                self.done_milestones.add(m)
                ckpt = self.out_dir / f'{self.algo_label.lower()}_step_{m:07d}.zip'
                self.model.save(ckpt)
                self.saved.append(dict(algorithm=self.algo_label, steps=steps, milestone=m, checkpoint=str(ckpt)))
                print(f'[{self.algo_label}] saved checkpoint step={steps} -> {ckpt.name}', flush=True)
        return True


def make_vec(n_envs: int):
    fns = [(lambda r=i: UnifiedDifficultyV2p1Env(rank=r, n_envs=n_envs)) for i in range(n_envs)]
    return SubprocVecEnv(fns, start_method='fork') if n_envs > 1 else DummyVecEnv(fns)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--ppo-steps', type=int, default=400_000)
    p.add_argument('--sac-steps', type=int, default=200_000)
    p.add_argument('--n-envs', type=int, default=16)
    p.add_argument('--eval-workers', type=int, default=16)
    p.add_argument('--eval-seeds', type=int, default=50)
    p.add_argument('--sac-checkpoints-dir', type=Path, default=None)
    p.add_argument('--skip-train', action='store_true')
    p.add_argument('--resume-ppo', type=Path)
    p.add_argument('--resume-sac', type=Path)
    p.add_argument('--eval-only', type=Path)
    p.add_argument('--algorithm', choices=('PPO', 'SAC'), default='SAC')
    p.add_argument('--eval-environment', choices=('unified', 'triage'), default='unified')
    p.add_argument('--eval-extreme', action='store_true')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.eval_only:
        t0 = time.monotonic()
        metrics = evaluate_checkpoint(args.eval_only, args.algorithm, max_seeds=args.eval_seeds, workers=args.eval_workers, environment=args.eval_environment, rows_path=args.out / 'cases.jsonl', extreme=args.eval_extreme)
        payload = dict(checkpoint=str(args.eval_only), checkpoint_sha256=hashlib.sha256(args.eval_only.read_bytes()).hexdigest(), environment=args.eval_environment, elapsed_s=time.monotonic()-t0, metrics=metrics)
        (args.out / 'summary.json').write_text(json.dumps(payload, indent=2))
        print(json.dumps(payload), flush=True)
        return
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 1. Evaluate existing saved direct SAC checkpoints across 50 public seeds.
    if args.sac_checkpoints_dir and args.sac_checkpoints_dir.is_dir():
        sac_hist = []
        roll_dir = args.out / 'rollouts_sac_existing'
        for name in ('initialBC.zip', 'step-0025008.zip', 'step-0050000.zip', 'step-0100000.zip', 'step-0150000.zip', 'step-0200000.zip'):
            ckpt = args.sac_checkpoints_dir / name
            if not ckpt.is_file():
                continue
            model = SAC.load(ckpt, device='cpu', custom_objects={'buffer_size': 1, 'replay_buffer_class': ReplayBuffer, 'replay_buffer_kwargs': {}})
            model._checkpoint_sha256 = hashlib.sha256(ckpt.read_bytes()).hexdigest()
            metrics = evaluate_checkpoint(ckpt, 'SAC', max_seeds=args.eval_seeds, workers=args.eval_workers)
            label = name.replace('.zip', '')
            sac_hist.append(dict(algorithm='SAC_retained_direct', checkpoint=str(ckpt), label=label, steps=int(model.num_timesteps), metrics=metrics))
            (args.out / 'sac_existing_50seed.json').write_text(json.dumps(sac_hist, indent=2))
            print(f'[SAC_existing] {label} steps={model.num_timesteps} ->', json.dumps(metrics), flush=True)
            record_ensemble_rollouts(model, 'SAC', label, roll_dir, seed=6001, diff=0.15, stochastic_samples=4)

    if args.skip_train:
        return

    # -------------------------------------------------------------------------
    # VS CODE WALKTHROUGH: PPO vs. SAC BENCHMARK PROTOCOL
    # -------------------------------------------------------------------------
    # Both PPO and SAC train on the exact same UnifiedDifficultyV2p1Env reward function,
    # identical 0.0->1.0 difficulty quantiles, and identical 50-seed evaluation bands (d=0.15, d=0.65).
    # Why PPO struggles vs SAC here:
    #   - PPO (400k steps, on-policy n_steps=1024, clip=0.2, GAE=0.95) discards past near-miss
    #     trajectories after each rollout, slowing rare-event evasive credit assignment.
    #   - SAC (200k steps, off-policy replay buffer, tau=0.005, auto entropy) retains rare recovery
    #     and collision transitions in replay and keeps multi-modal steering exploration alive.
    # 2. Train PPO on UnifiedDifficultyV2p1Env, then evaluate + record rollouts.
    if args.ppo_steps > 0:
        vec = make_vec(args.n_envs)
        milestones = [m for m in (25_000, 50_000, 100_000, 150_000, 200_000, 300_000, 400_000) if m <= args.ppo_steps]
        cb = IterationSaveCallback('PPO', milestones, args.out)
        try:
            ppo = PPO(
                'MlpPolicy', vec, learning_rate=3e-4, n_steps=1024, batch_size=256,
                n_epochs=10, gamma=0.999, gae_lambda=0.95, clip_range=0.2,
                policy_kwargs=dict(net_arch=[256, 256]), verbose=0, device=device, seed=314159,
            )
            if args.resume_ppo:
                ppo = PPO.load(args.resume_ppo, env=vec, device=device)
                print(f'Resume PPO from {ppo.num_timesteps}; environment RNG and partial rollout are not restored', flush=True)
            t0 = time.monotonic()
            remaining = max(0, args.ppo_steps-int(ppo.num_timesteps))
            if remaining:
                ppo.learn(total_timesteps=remaining, callback=cb, progress_bar=False, reset_num_timesteps=not bool(args.resume_ppo))
            print(f'[PPO] Finished {args.ppo_steps} steps in {time.monotonic()-t0:.1f}s', flush=True)
        finally:
            vec.close()
        ppo_hist = []
        for row in cb.saved:
            ckpt = Path(row['checkpoint'])
            metrics = evaluate_checkpoint(ckpt, 'PPO', max_seeds=args.eval_seeds, workers=args.eval_workers)
            row['metrics'] = metrics
            ppo_hist.append(row)
            (args.out / 'ppo_history.json').write_text(json.dumps(ppo_hist, indent=2))
            print(f"[PPO] milestone={row['milestone']} ->", json.dumps(metrics), flush=True)
            if row['milestone'] in (25_000, 50_000, 100_000, 200_000, 300_000, 400_000):
                m = PPO.load(ckpt, device='cpu')
                m._checkpoint_sha256 = hashlib.sha256(ckpt.read_bytes()).hexdigest()
                record_ensemble_rollouts(m, 'PPO', f"{row['milestone']//1000}k", args.out / 'rollouts_ppo', seed=6001, diff=0.15, stochastic_samples=4)

    # 3. Train fresh Unified-Difficulty SAC (with lawful-wait stall penalty), then evaluate + record rollouts.
    if args.sac_steps > 0:
        vec = make_vec(args.n_envs)
        milestones = [m for m in (25_000, 50_000, 100_000, 150_000, 200_000) if m <= args.sac_steps]
        cb = IterationSaveCallback('SAC_unified', milestones, args.out)
        try:
            sac = SAC(
                'MlpPolicy', vec, learning_rate=3e-4, buffer_size=400_000, learning_starts=2048,
                batch_size=256, tau=0.005, gamma=0.999, train_freq=4, gradient_steps=1,
                policy_kwargs=dict(net_arch=[256, 256]), verbose=0, device=device, seed=314159,
            )
            if args.resume_sac:
                sac = SAC.load(args.resume_sac, env=vec, device=device)
                print(f'Warm restart SAC from {sac.num_timesteps}; replay and environment RNG are NOT restored', flush=True)
            t0 = time.monotonic()
            remaining = max(0, args.sac_steps-int(sac.num_timesteps))
            if remaining:
                sac.learn(total_timesteps=remaining, callback=cb, progress_bar=False, reset_num_timesteps=not bool(args.resume_sac))
            print(f'[SAC_unified] Finished {args.sac_steps} steps in {time.monotonic()-t0:.1f}s', flush=True)
        finally:
            vec.close()
        sac_u_hist = []
        for row in cb.saved:
            ckpt = Path(row['checkpoint'])
            metrics = evaluate_checkpoint(ckpt, 'SAC', max_seeds=args.eval_seeds, workers=args.eval_workers)
            row['metrics'] = metrics
            sac_u_hist.append(row)
            (args.out / 'sac_unified_history.json').write_text(json.dumps(sac_u_hist, indent=2))
            print(f"[SAC_unified] milestone={row['milestone']} ->", json.dumps(metrics), flush=True)
            if row['milestone'] in (25_000, 50_000, 100_000, 200_000):
                m = SAC.load(ckpt, device='cpu', custom_objects={'buffer_size': 1, 'replay_buffer_class': ReplayBuffer, 'replay_buffer_kwargs': {}})
                m._checkpoint_sha256 = hashlib.sha256(ckpt.read_bytes()).hexdigest()
                record_ensemble_rollouts(m, 'SAC_unified', f"{row['milestone']//1000}k", args.out / 'rollouts_sac_unified', seed=6001, diff=0.15, stochastic_samples=4)


if __name__ == '__main__':
    main()
