"""Native fixed-scale RLPD training and checkpoint evaluation for Sim v2."""
import argparse
from dataclasses import asdict
from contextlib import contextmanager
import fcntl
from collections import Counter
import hashlib
import json
import os
import random
from pathlib import Path
import socket
import subprocess
import tempfile
import time

import numpy as np
import torch
from streetcraft.env import UrbanStreetEnv
from streetcraft.exp_graph import DEFAULT_STORE, MILESTONES, edit, file_hash, node, read_graph, physics_hash
from stable_baselines3.common.callbacks import BaseCallback
MILESTONES = {100_000: '100k', **MILESTONES}
from streetcraft.sac_rlpd import LayerNormSACPolicy, MixedReplayBuffer, StratifiedDemoBank, score_action_fan
from streetcraft.sweep import BASE, branch, inference
from streetcraft.train_ppo import CachedTimedSAC
from streetcraft.v2_contract import OBS_SCHEMA_HASH, RewardConfig
from streetcraft.vector_env import make_v2_vec

# ASSUMPTION: why: compare recovery and extreme harm on matched bands; drop when: a wider fixed suite supersedes it.
BANDS = (.2, .7, 1.)
PROBE_ACTIONS = np.array([[0, -1], [-.5, -.5], [.5, -.5], [0, 0], [0, 1]], dtype=np.float32)


def evaluate(model, config, split):
    base = {'val': 6000, 'dev': 7000}[split]
    report = {}
    eval_started=time.monotonic()
    for band in BANDS:
        cases = [(base+i, band) for i in range(config['eval_seeds_per_band'])]
        parallel=config.get('parallel_evaluation',False)
        # ASSUMPTION: why: four case workers retain RAM headroom beside packed replay rings; drop when: measured allocation supports more.
        width=min(len(cases),config.get('eval_workers',4)) if parallel else len(cases)
        if width<1:raise ValueError('eval_workers must be positive')
        rows=[]
        for start in range(0,len(cases),width):
            group=cases[start:start+width]
            # HARD LIMIT: why: compare every training-reward variant on frozen nominal benchmark costs; drop when: the user changes the evaluation contract.
            env=make_v2_vec(asdict(RewardConfig()),cases=group,parallel_cases=parallel)
            try:
                obs=env.reset();live=set(range(len(group)));costs=[Counter() for _ in group]
                # Keep the original prediction batch shape and row indices. Actor MLP/LayerNorm has no cross-row state.
                batch=np.zeros((len(cases),obs.shape[-1]),dtype=obs.dtype)
                while live:
                    batch[start:start+len(group)]=obs
                    actions,_=model.predict(batch,deterministic=True)
                    obs,_,done,infos=env.step(actions[start:start+len(group)])
                    for i in list(live):
                        info=infos[i];costs[i].update(info['reward_parts'])
                        if done[i]:
                            rows.append({k:info[k] for k in ('seed','goal_reached','timeout','total_harm',
                                'episode_return','contacts','min_bumper_gap','close_follow_seconds',
                                'v_rel_mps','impact_ke','dead_vrus')}|{'reward_parts':dict(costs[i])})
                            live.remove(i)
            finally:env.close()
        rows.sort(key=lambda row:row['seed'])  # Aggregate in seed order, independent of worker completion order.
        report[str(band)]=dict(episodes=len(rows),clears=sum(r['goal_reached'] for r in rows),
            collisions=sum(bool(r['contacts']) for r in rows),timeouts=sum(r['timeout'] for r in rows),
            failed_seeds=sorted(r['seed'] for r in rows if not r['goal_reached']),
            mean_harm=float(np.mean([r['total_harm'] for r in rows])),
            mean_return=float(np.mean([r['episode_return'] for r in rows])),
            per_seed=sorted(rows,key=lambda row:row['seed']))
        print(f"EVAL_PROGRESS split={split} band={band} clears={report[str(band)]['clears']}/{len(rows)} harm={report[str(band)]['mean_harm']:.5f} elapsed_s={time.monotonic()-eval_started:.1f}",flush=True)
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


def checkpoint(model, out, step, meta, weights_path=None):
    target = out / step
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        pending = Path(tmp) / step
        pending.mkdir()
        if weights_path is None:model.save(pending / 'model.zip')
        else:os.link(weights_path,pending / 'model.zip')
        meta = meta | {'model_sha256': file_hash(pending / 'model.zip')}
        (pending / 'metadata.json').write_text(json.dumps(meta, indent=2, allow_nan=False))
        pending.rename(target)
    return target


def pointer(out, name, target):
    tmp = out / ('.' + name)
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(target.name, target_is_directory=True)
    os.replace(tmp, out / name)


@contextmanager
def evaluation_lease(store,slots=1):
    if not isinstance(slots,int) or slots<1:raise ValueError('Evaluation slots must be a positive integer')
    # ASSUMPTION: why: cap concurrent eval pools to the allocation memory measured for this campaign; drop when: a live memory reservation service replaces fixed pool counts.
    while True:
        for i in range(slots):
            path=Path(store)/('.evaluation.lock' if i==0 else f'.evaluation.{i}.lock')
            handle=path.open('a')
            try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:handle.close();continue
            try:yield i
            finally:handle.close()
            return
        # ASSUMPTION: why: one-second polling avoids busy spinning during minute-scale evals; drop when: an event-based lease manager is available.
        time.sleep(1.)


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
        raw_meta={k:run[k] for k in ('node_id','git_sha','obs_schema_hash','bank_hash','inference_hash','config')}
        raw_meta['obs_schema_hash']=OBS_SCHEMA_HASH
        raw_meta.update(timesteps=n,updates=model._n_updates,evaluation_status='pending',host=socket.gethostname(),slurm_job_id=run['slurm_job_id'])
        raw=checkpoint(model,self.out,step+'_weights',raw_meta)
        with edit(self.store) as nodes:
            nodes[run['node_id']]['checkpoints'][step+'_weights']=str(raw)
        print(f"WEIGHTS_READY {run['node_id']} steps={n} path={raw}",flush=True)
        # ASSUMPTION: why: serialize parallel eval groups to retain RAM headroom in packed allocations; drop when: measured memory permits overlap.
        wait_started=time.monotonic()
        with evaluation_lease(self.store,config.get('eval_slots',1)) as eval_slot:
            queue_seconds=time.monotonic()-wait_started
            print(f'EVAL_LEASE slot={eval_slot} waited_s={queue_seconds:.1f}',flush=True)
            metrics = {split: evaluate(model, config, split) for split in ('val', 'dev')}
        stats = probe(model, config)
        # Select on recoverable validation clears, then total validation harm. Dev never selects the winner.
        score = (sum(v['clears'] for k, v in metrics['val'].items() if float(k) < 1),
                 -sum(v['mean_harm'] for v in metrics['val'].values()))
        best = self.best is None or score > self.best
        meta = {k: run[k] for k in ('node_id', 'git_sha', 'obs_schema_hash', 'bank_hash', 'inference_hash', 'config')}
        meta['obs_schema_hash'] = OBS_SCHEMA_HASH
        meta['evaluation_physics_hash']=physics_hash()
        meta['entropy_coefficient']=float(model.log_ent_coef.detach().exp().cpu()) if model.log_ent_coef is not None else float(model.ent_coef_tensor.cpu())
        meta['bc_retention'] = dict(getattr(model,'bc_retention_stats',{}))
        meta['training_rollouts'] = dict(getattr(model,'rollout_diagnostics',{}))
        meta['initialization'] = dict(getattr(model,'initialization_provenance',{}))
        meta['evaluation_queue_seconds'] = queue_seconds
        meta['evaluation_reward_config'] = asdict(RewardConfig())
        meta['evaluation_domain'] = 'Frozen nominal simulator; training-only ego randomization disabled'
        meta.update(timesteps=n, updates=model._n_updates, eval_metrics=metrics, q_probe=stats,
                    elapsed_seconds=elapsed, transitions_per_second=n/elapsed, gradient_seconds=model.gradient_seconds,
                    eval_seconds=time.monotonic()-self.started-elapsed, host=socket.gethostname(), slurm_job_id=run['slurm_job_id'])
        path = checkpoint(model, self.out, step, meta, weights_path=raw/'model.zip')
        pointer(self.out, 'latest', path)
        if best:
            self.best = score
            pointer(self.out, 'best_val', path)
        key = run['node_id']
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


def initialize_from_prior(model,config,device):
    prior_path=Path(config['prior_checkpoint'])
    if file_hash(prior_path/'model.zip')!=config['prior_model_sha256']:
        raise ValueError('Frozen initialization weight checksum mismatch')
    numpy_rng=np.random.get_state();python_rng=random.getstate();torch_rng=torch.random.get_rng_state()
    cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:prior,prior_meta=load_inference_checkpoint(prior_path,device=device)
    finally:
        np.random.set_state(numpy_rng);random.setstate(python_rng);torch.random.set_rng_state(torch_rng)
        if cuda_rng is not None:torch.cuda.set_rng_state_all(cuda_rng)
    actor_only=config.get('prior_actor_only',False)
    # HARD LIMIT: why: a new dynamics domain may import a verified nominal actor, but must start fresh critics/replay; drop when: transfer protocol changes explicitly.
    expected=config|{'ego_randomization':False,'prefix_curriculum':False,'success_curriculum':False,'lateral_pressure':False} if actor_only else config
    if prior_meta['inference_hash']!=inference(expected):
        raise ValueError('Prior and initialization MDP/policy interface mismatch')
    if actor_only:model.actor.load_state_dict(prior.actor.state_dict())
    else:model.policy.load_state_dict(prior.policy.state_dict())
    result=dict(model_sha256=config['prior_model_sha256'],mode='actor_only_fresh_critics' if actor_only else 'full_policy_prior',prior_metadata=str(prior_path/'metadata.json'))
    print('VERIFIED_PRIOR_INITIALIZATION',result,flush=True)
    return result


def train(store, key, device):
    run = read_graph(store)[key]
    config = run['config']
    n = config['n_envs']
    marks = [s for s in MILESTONES if s <= config['timesteps']] + [config['timesteps']]
    if (n < 1 or any(s % n or s <= config['learning_starts'] for s in marks)
            or not 1 <= config['eval_seeds_per_band'] <= 1000 or config['learning_starts'] < 0
            or config['gradient_steps'] < 1 or config['seed'] < 0 or config['buffer_size'] < n
            or config['batch_size'] < max(1, config['demo_batch_size'])):
        raise ValueError('Invalid split, replay or update schedule. Each checkpoint must follow warmup on a vector boundary.')
    if config.get('fixed_entropy') is not None and (not np.isfinite(config['fixed_entropy']) or config['fixed_entropy']<0):
        raise ValueError('Fixed entropy coefficient must be finite and nonnegative')
    for value in (config['ent_coef_min'], config['ent_coef_min_end']):
        if value is not None and (not np.isfinite(value) or value < 0):
            raise ValueError('Entropy floor must be finite and nonnegative')
    frozen = os.getenv('STAGE3_REVISION')
    if frozen is not None:
        if frozen != run['git_sha']:
            raise ValueError('Allocation source revision differs from the graph')
    else:
        subprocess.run(['git', 'diff', '--quiet', run['git_sha'], '--', 'src/streetcraft'], check=True)
    if run.get('obs_schema_hash') not in (None,OBS_SCHEMA_HASH):
        raise ValueError('Graph observation schema differs from current source')
    bank_path = store / 'demo_bank.npz'
    if run['bank_hash'] != file_hash(bank_path) or run['inference_hash'] != inference(config):
        raise ValueError('Frozen bank or inference fingerprint mismatch')
    out = store / 'checkpoints' / key
    with edit(store) as nodes:
        if nodes[key]['status'] not in ('ready_for_ilab', 'queued', 'submitting'):
            raise ValueError(f'Run already claimed: {key}')
        out.mkdir(parents=True, exist_ok=False)
        nodes[key].update(status='running', host=socket.gethostname(), slurm_job_id=os.getenv('SLURM_JOB_ID'))
        run = nodes[key]
    env = None
    try:
        env = make_v2_vec(config['reward_config'], config['seed'], n, steer_rate_cost=config.get('steer_rate_cost',0.), hard_band_probability=config.get('hard_band_probability',0.), ego_randomization=config.get('ego_randomization',False), prefix_curriculum=config.get('prefix_curriculum',False), success_curriculum=config.get('success_curriculum',False), lateral_pressure=config.get('lateral_pressure',False))
        policy = LayerNormSACPolicy if config['policy'] == 'layernorm' else 'MlpPolicy'
        model = CachedTimedSAC(policy, env, policy_kwargs={'n_critics':config.get('critic_count',2)}, seed=config['seed'], device=device, train_freq=1,
                ent_coef=(float(config['fixed_entropy']) if config.get('fixed_entropy') is not None else f"auto_{config.get('initial_entropy',1.)}"), ent_coef_min=config['ent_coef_min'], ent_coef_min_end=config['ent_coef_min_end'],
                replay_buffer_class=MixedReplayBuffer, replay_buffer_kwargs={'demo_batch_size': config['demo_batch_size']},
                learning_rate=config['lr'], **{k: config[k] for k in ('buffer_size', 'batch_size',
                    'learning_starts', 'gradient_steps', 'gamma')})
        retention=None
        if config.get('prior_checkpoint'):
            model.initialization_provenance=initialize_from_prior(model,config,device)
        if config['demo_batch_size'] or config.get('bc_weight',0.):
            bank_paths=[bank_path]
            for shard in config.get('extra_demo_banks',[]):
                path=Path(shard['path'])
                if file_hash(path)!=shard['sha256']:
                    raise ValueError('Additional demonstration shard checksum mismatch')
                bank_paths.append(path)
            from streetcraft.multi_bank import load_many
            bank=load_many(bank_paths,config['reward_config'],config.get('steer_rate_cost',0.))
            print('VERIFIED_DEMONSTRATION_CORPUS',dict(shards=[dict(path=str(p),sha256=file_hash(p)) for p in bank_paths],transitions=len(bank.actions),content_hash=bank.bank_hash),flush=True)
            if config['demo_batch_size']:model.replay_buffer.attach_demo_bank(bank)
            if config.get('bc_weight',0.):
                from streetcraft.bc_retention import BCRetention,clean_groups_many
                retention=BCRetention(model,bank,clean_groups_many(bank_paths),config['bc_weight'],config['seed'])
        model.runtime_callback = MilestoneEvaluation(model, store, run, out)
        class Progress(BaseCallback):
            def _on_step(self):
                telemetry=getattr(model,'rollout_diagnostics',{})
                for done,info in zip(self.locals.get('dones',[]),self.locals.get('infos',[])):
                    if done:
                        d=info.get('training_difficulty')
                        band='unknown' if d is None else str(min(2,int(d*3)))
                        row=telemetry.setdefault(band,dict(episodes=0,clears=0,collisions=0,timeouts=0,harm=0.,scripted_prefix_steps=0))
                        row['scripted_prefix_steps']+=int(info.get('prefix_attempt_steps',info.get('prefix_steps',0)));row['episodes']+=1;row['clears']+=int(info.get('goal_reached',False));row['collisions']+=int(bool(info.get('contacts')));row['timeouts']+=int(info.get('timeout',False));row['harm']+=float(info.get('total_harm',0.))
                model.rollout_diagnostics=telemetry
                # ASSUMPTION: why: minute-scale telemetry detects stalled packed workers; drop when: resource monitor provides equivalent evidence.
                if self.num_timesteps % 10000 == 0 or (self.num_timesteps<=50000 and self.num_timesteps%1000==0):
                    elapsed=time.monotonic()-model.runtime_callback.started
                    alpha=float(model.log_ent_coef.detach().exp().cpu()) if model.log_ent_coef is not None else float(model.ent_coef_tensor.cpu())
                    print('TRAINING_ROLLOUT_TOTALS',telemetry,'(exploratory training episodes, not validation)',flush=True)
                    if retention is not None:print(f'BC_RETENTION updates={retention.updates} mse={retention.last_mse}',flush=True)
                    print(f"PROGRESS {key} steps={self.num_timesteps} transitions/s={self.num_timesteps/max(elapsed,1e-9):.2f} alpha={alpha:.5f}",flush=True)
                return True
        model.learn(config['timesteps'],callback=Progress())
        if not (out / 'latest' / 'metadata.json').is_file():
            raise RuntimeError('Final checkpoint missing')
        with edit(store) as nodes:
            nodes[key]['status'] = 'complete'
    except BaseException as exc:
        with edit(store) as nodes:
            nodes[key].update(status='failed', error=repr(exc))
        raise
    finally:
        if env is not None:
            env.close()
        if 'retention' in locals() and retention is not None:retention.close()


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
    p.add_argument('--node', default='A_ref_s0')
    p.add_argument('--child', help='Prepare a fresh training child for the supplied overrides')
    p.add_argument('--axis', choices=('architecture','legality','harm','exploration'), default='architecture')
    p.add_argument('--hypothesis', default='Evaluate explicit v2 configuration changes.')
    p.add_argument('--device', choices=('cpu','cuda','auto'), default='cpu')
    p.add_argument('--reward-config', type=json.loads, help='JSON RewardConfig overrides for a fresh child')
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
    key = args.node
    if args.child:
        with edit(args.store) as nodes:
            branch(nodes, args.child, key, args.axis, args.hypothesis, changes,
                   kind='smoke_run' if changes.get('timesteps', BASE['timesteps']) < 400_000 else None)
        key = args.child
    elif changes:
        p.error('Use --child ID to preserve the parent configuration')
    train(args.store, key, args.device)


if __name__ == '__main__':
    main()
