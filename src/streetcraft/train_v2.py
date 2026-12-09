"""Native fixed-scale RLPD / SAC training and checkpoint evaluation for Sim v2."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

try:
    import torch
    from stable_baselines3 import SAC
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError("RL training requires [rl] extras: pip install 'RedLight[rl]'") from exc

from streetcraft.env import UrbanStreetEnv
from streetcraft.exp_graph import DEFAULT_STORE, MILESTONES, edit, file_hash, node, read_graph, physics_hash
from streetcraft.sac_rlpd import (
    CachedEntropyFloorMixin, LayerNormSACPolicy, MixedReplayBuffer, StratifiedDemoBank, score_action_fan,
)
from streetcraft.sweep import BASE, branch, changed, inference
from streetcraft.v2_contract import OBS_SCHEMA_HASH, RewardConfig
from streetcraft.vector_env import make_v2_vec


def linear_value(start, end, remaining):
    """Linearly interpolate a scalar schedule across SB3 training progress."""
    return end + (start - end) * remaining


class TimedSAC(SAC):
    """Measure gradient work and checkpoint only complete SAC updates."""

    def __init__(self, *args, ent_coef_min=0.0, ent_coef_min_end=None, **kwargs):  # HARD LIMIT: zero preserves SB3 behavior.
        self.ent_coef_min = ent_coef_min
        self.ent_coef_min_end = ent_coef_min_end
        self.online_clear_count = 0
        self.random_warmup_clear_count = 0
        super().__init__(*args, **kwargs)

    def _setup_model(self):
        super()._setup_model()
        if self.ent_coef_optimizer is not None and (self.ent_coef_min or self.ent_coef_min_end):
            self._clamp_entropy_floor()
            self.ent_coef_optimizer.register_step_post_hook(self._clamp_entropy_floor)

    def _clamp_entropy_floor(self, *_):
        minimum = self.ent_coef_min
        if self.ent_coef_min_end is not None:
            minimum = linear_value(minimum, self.ent_coef_min_end, self._current_progress_remaining)
        if minimum > 0:  # HARD LIMIT: a zero floor imposes no constraint on positive auto-tuned alpha.
            floor = self.log_ent_coef.new_tensor(math.log(minimum))
            if floor.exp().item() < minimum:
                floor = torch.nextafter(floor, torch.full_like(floor, torch.inf))
            with torch.no_grad():
                self.log_ent_coef.clamp_(min=floor)

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["runtime_callback"]

    def train(self, gradient_steps, batch_size):
        started = time.perf_counter()
        super().train(gradient_steps, batch_size)
        self.gradient_seconds = getattr(self, "gradient_seconds", 0.0) + time.perf_counter() - started
        if hasattr(self, "runtime_callback"):
            self.runtime_callback.maybe_evaluate()


class CachedTimedSAC(CachedEntropyFloorMixin, TimedSAC):
    """Native v2 learner with cached entropy floor and post-update timing."""

# ASSUMPTION: why: compare recovery and extreme harm on matched bands; drop when: a wider fixed suite supersedes it.
BANDS = (.2, .7, 1.)
PROBE_ACTIONS = np.array([[0, -1], [-.5, -.5], [.5, -.5], [0, 0], [0, 1]], dtype=np.float32)


def evaluate(model, config, split):
    base = {'val': 6000, 'dev': 7000}[split]
    report = {}
    for band in BANDS:
        cases = [(base+i, band) for i in range(config['eval_seeds_per_band'])]
        # HARD LIMIT: why: compare every training-reward variant on frozen nominal benchmark costs; drop when: the user changes the evaluation contract.
        env = make_v2_vec(asdict(RewardConfig()), cases=cases)
        try:
            obs = env.reset()
            live = set(range(len(cases)))
            costs = [Counter() for _ in cases]
            rows = []
            while live:
                actions, _ = model.predict(obs, deterministic=True)
                obs, _, done, infos = env.step(actions)
                for i in list(live):
                    info = infos[i]
                    costs[i].update(info['reward_parts'])
                    if done[i]:
                        rows.append({k: info[k] for k in ('seed', 'goal_reached', 'timeout', 'total_harm',
                            'episode_return', 'contacts', 'min_bumper_gap', 'close_follow_seconds',
                            'v_rel_mps', 'impact_ke', 'dead_vrus')} | {'reward_parts': dict(costs[i])})
                        live.remove(i)
            report[str(band)] = dict(episodes=len(rows), clears=sum(r['goal_reached'] for r in rows),
                collisions=sum(bool(r['contacts']) for r in rows), timeouts=sum(r['timeout'] for r in rows),
                failed_seeds=sorted(r['seed'] for r in rows if not r['goal_reached']),
                mean_harm=float(np.mean([r['total_harm'] for r in rows])),
                mean_return=float(np.mean([r['episode_return'] for r in rows])),
                per_seed=sorted(rows, key=lambda row: row['seed']))
        finally:
            env.close()
    return report


def probe(model, config):
    env = UrbanStreetEnv(reward_config=config['reward_config'])
    values = []
    digest = hashlib.sha256(PROBE_ACTIONS.tobytes())
    try:
        for i, band in enumerate(BANDS):
            obs, _ = env.reset(seed=6100+i, options={'difficulty': band})
            for _ in range(2):
                digest.update(obs.tobytes())
                values.extend(score_action_fan(model, obs, PROBE_ACTIONS))
                for _ in range(10):
                    obs, _, terminated, truncated, _ = env.step([0, 0])
                    if terminated or truncated:
                        break
                if terminated or truncated:
                    break
    finally:
        env.close()
    return dict(mean=float(np.mean(values)), min=float(min(values)), max=float(max(values)),
                count=len(values), states_actions_sha256=digest.hexdigest())


def checkpoint(model, out, step, meta):
    target = out / step
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        pending = Path(tmp) / step
        pending.mkdir()
        model.save(pending / 'model.zip')
        meta = meta | {'model_sha256': file_hash(pending / 'model.zip')}
        (pending / 'metadata.json').write_text(json.dumps(meta, indent=2, allow_nan=False))
        pending.rename(target)
    return target


def pointer(out, name, target):
    tmp = out / ('.' + name)
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(target.name, target_is_directory=True)
    os.replace(tmp, out / name)


class MilestoneEvaluation:
    """Called after optimizer updates by TimedSAC, with one continuous learning schedule."""
    def __init__(self, model, store, run, out):
        self.model, self.store, self.run, self.out = model, store, run, out
        self.best = None
        self.started = time.monotonic()

    def maybe_evaluate(self):
        model, run = self.model, self.run
        config = run['config']
        n = model.num_timesteps
        if n not in MILESTONES and n != config['timesteps']:
            return
        step = MILESTONES.get(n, str(n))
        elapsed = time.monotonic() - self.started
        metrics = {split: evaluate(model, config, split) for split in ('val', 'dev')}
        stats = probe(model, config)
        # Select on recoverable validation clears, then total validation harm. Dev never selects the winner.
        score = (sum(v['clears'] for k, v in metrics['val'].items() if float(k) < 1),
                 -sum(v['mean_harm'] for v in metrics['val'].values()))
        best = self.best is None or score > self.best
        meta = {k: run[k] for k in ('node_id', 'git_sha', 'obs_schema_hash', 'bank_hash', 'inference_hash', 'config')}
        meta['obs_schema_hash']=OBS_SCHEMA_HASH
        meta['evaluation_reward_config']=asdict(RewardConfig())
        meta['evaluation_physics_hash']=physics_hash()
        meta.update(timesteps=n, updates=model._n_updates, eval_metrics=metrics, q_probe=stats,
                    elapsed_seconds=elapsed, transitions_per_second=n/elapsed, gradient_seconds=model.gradient_seconds,
                    eval_seconds=time.monotonic()-self.started-elapsed, host=socket.gethostname(), slurm_job_id=run['slurm_job_id'])
        path = checkpoint(model, self.out, step, meta)
        pointer(self.out, 'latest', path)
        if best:
            self.best = score
            pointer(self.out, 'best_val', path)
        key = run['node_id']
        if self.store is not None:
            cp_key = f'{key}.{step}'
            with edit(self.store) as nodes:
                row = nodes[key]
                row['obs_schema_hash']=OBS_SCHEMA_HASH
                row['checkpoints'].update({step: str(path), 'latest': str(path)})
                if best:
                    row['checkpoints']['best_val'] = str(path)
                row['eval_metrics'][step] = metrics
                row['q_probe'][step] = stats
                row.setdefault('timing', {})[step] = {k: meta[k] for k in
                    ('elapsed_seconds', 'transitions_per_second', 'gradient_seconds', 'eval_seconds', 'updates')}
                cp = node(nodes, cp_key, key, 'checkpoint', row['axis'], f'Frozen policy at {n} transitions.',
                          status='complete', slurm_job_id=row['slurm_job_id'], checkpoints={step: str(path)},
                          delta_from_parent={'optimizer_updates': model._n_updates, 'online_transitions': n})
                cp['model_sha256'] = file_hash(path / 'model.zip')
                node(nodes, cp_key+'.eval', cp_key, 'eval_receipt', row['axis'], 'Fixed public val/dev and Q probe.',
                     status='complete', slurm_job_id=row['slurm_job_id'], eval_metrics={step: metrics},
                     q_probe={step: stats}, receipt=str(path/'metadata.json'),
                     delta_from_parent={'evaluation': str(path/'metadata.json'), 'probe': stats['states_actions_sha256']})
        print(f'{key} steps={n} updates={model._n_updates} val_score={score} Q={stats}', flush=True)


def _validate_schedule(config):
    n = config['n_envs']
    marks = [s for s in MILESTONES if s <= config['timesteps']] + [config['timesteps']]
    if (n < 1 or any(s % n or s <= config['learning_starts'] for s in marks)
            or not 1 <= config['eval_seeds_per_band'] <= 1000 or config['learning_starts'] < 0
            or config['gradient_steps'] < 1 or config['seed'] < 0 or config['buffer_size'] < n
            or config['batch_size'] < max(1, config['demo_batch_size'])):
        raise ValueError('Invalid split, replay or update schedule. Each checkpoint must follow warmup on a vector boundary.')
    for value in (config['ent_coef_min'], config['ent_coef_min_end']):
        if value is not None and (not np.isfinite(value) or value < 0):
            raise ValueError('Entropy floor must be finite and nonnegative')


def _run_sac_training(store, run, out, device, *, bank_path=None):
    config = run['config']
    env = None
    try:
        env = make_v2_vec(config['reward_config'], config['seed'], config['n_envs'])
        policy = LayerNormSACPolicy if config['policy'] == 'layernorm' else 'MlpPolicy'
        model = CachedTimedSAC(
            policy, env, seed=config['seed'], device=device, train_freq=1,
            ent_coef='auto', ent_coef_min=config['ent_coef_min'], ent_coef_min_end=config['ent_coef_min_end'],
            replay_buffer_class=MixedReplayBuffer, replay_buffer_kwargs={'demo_batch_size': config['demo_batch_size']},
            learning_rate=config['lr'], **{k: config[k] for k in ('buffer_size', 'batch_size',
                'learning_starts', 'gradient_steps', 'gamma')},
        )
        if config['demo_batch_size']:
            model.replay_buffer.attach_demo_bank(StratifiedDemoBank.load(bank_path, config['reward_config']))
        model.runtime_callback = MilestoneEvaluation(model, store, run, out)
        model.learn(config['timesteps'])
        if not (out / 'latest' / 'metadata.json').is_file():
            raise RuntimeError('Final checkpoint missing')
    finally:
        if env is not None:
            env.close()


def train(store, key, device):
    run = read_graph(store)[key]
    config = run['config']
    _validate_schedule(config)
    frozen = os.getenv('STAGE3_REVISION')
    if frozen is not None:
        if frozen != run['git_sha']:
            raise ValueError('Allocation source revision differs from the graph')
    elif run.get('git_sha') and Path('.git').exists():
        subprocess.run(['git', 'diff', '--quiet', run['git_sha'], '--', 'src/streetcraft'], check=True)
    if run.get('obs_schema_hash') not in (None, OBS_SCHEMA_HASH):
        raise ValueError('Graph observation schema differs from current source')
    bank_path = store / 'demo_bank.npz'
    if config['demo_batch_size'] and run['bank_hash'] != file_hash(bank_path):
        raise ValueError('Frozen bank fingerprint mismatch')
    if run['inference_hash'] != inference(config):
        raise ValueError('Frozen inference fingerprint mismatch')
    out = store / 'checkpoints' / key
    with edit(store) as nodes:
        if nodes[key]['status'] not in ('ready', 'ready_for_ilab', 'queued', 'submitting'):
            raise ValueError(f'Run already claimed: {key}')
        out.mkdir(parents=True, exist_ok=False)
        nodes[key].update(status='running', host=socket.gethostname(), slurm_job_id=os.getenv('SLURM_JOB_ID'))
        run = nodes[key]
    try:
        _run_sac_training(store, run, out, device, bank_path=bank_path)
        with edit(store) as nodes:
            nodes[key]['status'] = 'complete'
    except BaseException as exc:
        with edit(store) as nodes:
            nodes[key].update(status='failed', error=repr(exc))
        raise


def train_standalone(out, changes=None, device='cpu', demo_bank=None):
    """Train Sim v2 SAC directly into ``out`` without initializing an experiment graph."""
    out = Path(out)
    if (out / 'latest').exists():
        raise FileExistsError(f'Checkpoint pointer already exists in {out}; choose a new --out-dir')
    changes = dict(changes or {})
    bank_path = Path(demo_bank) if demo_bank is not None else None
    if 'demo_batch_size' not in changes and bank_path is None:
        changes['demo_batch_size'] = 0
        print('[RedLight] No --demo-bank supplied; running online SAC (demo_batch_size=0).', flush=True)
    config = changed(BASE, changes)
    _validate_schedule(config)
    if config['demo_batch_size']:
        if bank_path is None:
            bank_path = DEFAULT_STORE / 'demo_bank.npz'
        if not bank_path.is_file():
            raise FileNotFoundError(
                f'Demo bank not found: {bank_path}. Pass --demo-batch-size 0 for online SAC '
                'or generate one via scripts/build_v2_bank.py'
            )
        bank_hash = file_hash(bank_path)
    else:
        bank_hash = None
    out.mkdir(parents=True, exist_ok=True)
    run = dict(
        node_id=out.name or 'standalone',
        git_sha=None,
        obs_schema_hash=OBS_SCHEMA_HASH,
        bank_hash=bank_hash,
        inference_hash=inference(config),
        config=config,
        slurm_job_id=None,
    )
    _run_sac_training(None, run, out, device, bank_path=bank_path)
    return out


def load_inference_checkpoint(checkpoint_path, device="cpu"):
    """Load verified v2 inference weights without allocating the training buffer."""
    path = Path(checkpoint_path).resolve()
    if path.name == "model.zip":
        path = path.parent
    meta = json.loads((path / 'metadata.json').read_text())
    weights = path / 'model.zip'
    if (meta['obs_schema_hash'] != OBS_SCHEMA_HASH or meta['inference_hash'] != inference(meta['config'])
            or file_hash(weights) != meta['model_sha256']):
        raise ValueError('Checkpoint checksum or inference fingerprint mismatch')
    # SB3 allocates an empty replay ring on inference load. One slot suffices for prediction.
    model = CachedTimedSAC.load(weights, device=device, custom_objects={'buffer_size': 1})
    return model, meta


def record_rollout(model, meta, env, seed, d, trajectory):
    """Collect and atomically freeze one episode before any replay processing."""
    obs, _ = env.reset(seed=seed, options=dict(difficulty=d, record_trajectory=True))
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, _ = env.step(action)
        if term or trunc:
            break
    with tempfile.TemporaryDirectory(dir=trajectory.parent) as tmp:
        archive = env.save_trajectory(Path(tmp)/'episode.npz', dict(policy='rlpd', **{
            k: meta[k] for k in ('node_id','inference_hash','model_sha256','timesteps')}))
        os.replace(archive, trajectory)
    return trajectory


def dump_rollouts(checkpoint_path, store, output, seeds, bands, device, render=False):
    if not seeds or any(not 7000 <= s < 8000 for s in seeds):
        raise ValueError('Rollout seeds must be in 7000..7999')
    if not bands or any(not np.isfinite(d) or not 0 <= d <= 1 for d in bands):
        raise ValueError('Rollout difficulties must be finite and in [0,1]')
    model, meta = load_inference_checkpoint(checkpoint_path, device)
    env = UrbanStreetEnv(reward_config=meta['config']['reward_config'])
    output.mkdir(parents=True, exist_ok=True)
    try:
        for seed in seeds:
            for d in bands:
                stem = f'{meta["node_id"]}_{meta["timesteps"]}_{seed}_d{d}'
                trajectory = output / (stem+'.npz')
                record_rollout(model, meta, env, seed, d, trajectory)
                videos = []
                if render:
                    from streetcraft.video import render_archive
                    videos = render_archive(trajectory, output/stem, checkpoint=(model, meta))['mp4s']
                key = meta['node_id']
                step = MILESTONES.get(meta['timesteps'], str(meta['timesteps']))
                if key in read_graph(store):
                    with edit(store) as nodes:
                        cp = nodes[f'{key}.{step}']
                        if cp['model_sha256'] != meta['model_sha256']:
                            raise ValueError('Rollout and lineage checkpoint hashes differ')
                        for row in (nodes[key], cp, nodes[f'{key}.{step}.eval']):
                            row['trajectory_paths'] = sorted(set(row['trajectory_paths']+[str(trajectory)]))
                            row['mp4_paths'] = sorted(set(row['mp4_paths']+videos))
                print(trajectory, flush=True)
    finally:
        env.close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--store', type=Path, default=DEFAULT_STORE)
    p.add_argument('--node', help='Initialized experiment graph node ID (omit for standalone training)')
    p.add_argument('--out-dir', type=Path, help='Output directory for standalone training (default: runs/train)')
    p.add_argument('--demo-bank', type=Path, help='Optional demo_bank.npz path for mixed replay in standalone runs')
    p.add_argument('--child', help='Prepare a fresh graph child node for the supplied overrides')
    p.add_argument('--axis', choices=('architecture','legality','harm','exploration'), default='architecture')
    p.add_argument('--hypothesis', default='Evaluate explicit v2 configuration changes.')
    p.add_argument('--device', choices=('cpu','cuda','auto'), default='cpu')
    p.add_argument('--reward-config', type=json.loads, help='JSON RewardConfig overrides')
    for key, value in BASE.items():
        if key != 'reward_config':
            p.add_argument('--'+key.replace('_','-'), type=float if value is None else type(value))
    p.add_argument('--eval-checkpoint', type=Path)
    p.add_argument('--dump-rollouts', type=Path, metavar='DIR')
    p.add_argument('--dev-seeds', nargs='+', type=int, default=[7000])
    p.add_argument('--difficulties', nargs='+', type=float, default=BANDS)
    p.add_argument('--render-mp4s', action='store_true')
    args = p.parse_args(argv)
    torch.set_num_threads(1)
    if args.eval_checkpoint or args.dump_rollouts:
        if not args.eval_checkpoint or not args.dump_rollouts:
            p.error('--eval-checkpoint and --dump-rollouts DIR are required together')
        return dump_rollouts(args.eval_checkpoint, args.store, args.dump_rollouts, args.dev_seeds,
                             args.difficulties, args.device, args.render_mp4s)
    changes = {k: getattr(args,k) for k in BASE if getattr(args,k) is not None}
    if args.node or args.child:
        if args.out_dir or args.demo_bank:
            p.error('--out-dir and --demo-bank apply to standalone runs without --node or --child')
        key = args.node or 'A_ref_s0'
        if args.child:
            with edit(args.store) as nodes:
                branch(nodes, args.child, key, args.axis, args.hypothesis, changes,
                       kind='smoke_run' if changes.get('timesteps', BASE['timesteps']) < 400_000 else None)
            key = args.child
        elif changes:
            p.error('Use --child ID to preserve the parent configuration')
        return train(args.store, key, args.device)
    return train_standalone(args.out_dir or Path('runs/train'), changes, args.device, demo_bank=args.demo_bank)


if __name__ == '__main__':
    main()
