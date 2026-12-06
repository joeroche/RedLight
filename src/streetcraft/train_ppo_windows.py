"""Windows SB3 training with resumable checkpoints and bounded file-lock retries.

Uses the legacy simulator with opt-in versioned rewards and the original
Windows pickle checkpoint format. Native Sim v2 uses a separate learner. File
flushes use writable handles; directory fsync is omitted on Windows. Temporary
Windows access/sharing violations during publication are retried for 10 seconds.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path
import pickle
import random
import time

import numpy as np
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
from streetcraft import rewards
from streetcraft.config import ScenarioConfig
from streetcraft.legacy.env import UrbanStreetEnv
from streetcraft.legacy.video import record_scenario

CASES = tuple((p, c, d, b) for p in ("ns", "sn") for c, d in ((True, 1), (True, -1), (False, 0)) for b in ((False, True) if p == "sn" else (False,)))  # HARD LIMIT: explicit mode matrix, no obsolete runner labels.


class TimedSAC(SAC):
    """Measure gradient work and checkpoint only complete SAC updates."""
    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["runtime_callback"]

    def train(self, gradient_steps, batch_size):
        started = time.perf_counter()
        super().train(gradient_steps, batch_size)
        self.gradient_seconds = getattr(self, "gradient_seconds", 0.0) + time.perf_counter() - started
        if hasattr(self, "runtime_callback"):
            self.runtime_callback.maybe_evaluate()


def case_options(index):
    p, c, d, b = CASES[index % len(CASES)]
    return dict(ped_mode=p, cross_cyc_active=c, runner_swerve_dir=d, sn_pinch_bay=b)


def make_env_fn(seed=0, randomize=True):
    def build():
        env = UrbanStreetEnv(config=ScenarioConfig(randomize=randomize),
                             reward_version=rewards.ACTIVE_REWARD_VERSION)
        env.reset(seed=seed)
        return env
    return build


def make_vec_env(n_envs=1, seed=0):
    factories = [make_env_fn(seed + index) for index in range(n_envs)]
    return DummyVecEnv(factories) if n_envs == 1 else SubprocVecEnv(factories, start_method="spawn")


def make_rl_policy_fn(model, vec_norm):
    def policy(obs, info):
        action, _ = model.predict(vec_norm.normalize_obs(obs[None]), deterministic=True)
        return np.asarray(action[0], dtype=np.float32)
    return policy


def evaluate_policy(model, vec_norm, seeds, randomize=True, stratified=True, ood_stress=False):
    env = UrbanStreetEnv(randomize=randomize, reward_version=rewards.ACTIVE_REWARD_VERSION)
    policy = make_rl_policy_fn(model, vec_norm)
    rows = []
    try:
        for index, seed in enumerate(seeds):
            options = case_options(index) if stratified and randomize else {}
            if ood_stress:
                options["ood_stress"] = True
            obs, info = env.reset(seed=seed, options=options)
            total = 0.0
            commands, steering = [], []
            max_x = info["ego_x"]
            stalled_steps = 0
            stall_run = max_stall_run = 0
            max_phase = info["phase"]
            reverse_m = 0.0
            prev_x = info["ego_x"]
            while True:
                action = policy(obs, info)
                commands.append(float(action[1]))
                obs, reward, term, trunc, info = env.step(action)
                steering.append(info["steer_angle"])
                total += reward
                max_x = max(max_x, info["ego_x"])
                low_speed = info["ego_speed"] < 1.0  # ASSUMPTION: sub-walking speed is a stall candidate; report duration, do not hide it.
                stalled_steps += int(low_speed)
                stall_run = stall_run + 1 if low_speed else 0
                max_stall_run = max(max_stall_run, stall_run)
                max_phase = max(max_phase, info["phase"])
                reverse_m += max(0.0, prev_x-info["ego_x"])  # HARD LIMIT: accumulate actual reverse motion for reward-hack audit.
                prev_x = info["ego_x"]
                if term or trunc:
                    break
            second_diff = np.diff(steering, n=2) / env.dt**2  # HARD LIMIT: measured steering angular acceleration in rad/s², not chassis jerk.
            third_diff = np.diff(steering, n=3) / env.dt**3  # HARD LIMIT: physical steering angular jerk in rad/s^3 from actual joint angles.
            rows.append(dict(seed=seed, options=options, reason=info["terminal_reason"],
                clear=info["goal_reached"], npc_crash=info["any_npc_crash"],
                npc_crash_pairs=info["npc_crash_pairs"], collision_time_s=info["collision_time_s"],
                return_=total, max_x=max_x, final_x=info["ego_x"], phase=max_phase, time_s=info["time_s"],
                reverse_m=reverse_m, max_stalled_s=max_stall_run*env.dt, biker_pass_margin=info["biker_pass_margin"],
                steer_jerk_rms=float(np.sqrt(np.mean(third_diff**2))) if len(third_diff) else 0.0,
                steer_accel_rms=float(np.sqrt(np.mean(second_diff**2))) if len(second_diff) else 0.0,
                action_delta=float(np.mean(np.abs(np.diff(commands)))) if len(commands)>1 else 0.0,  # HARD LIMIT: difference requires two commands.
                stalled_s=stalled_steps*env.dt))
    finally:
        env.close()
    breakdown = {}
    for row in rows:
        breakdown[row['reason']] = breakdown.get(row['reason'], 0) + 1
    return dict(n_episodes=len(rows), clear_count=sum(r['clear'] for r in rows),
        clear_rate=float(np.mean([r['clear'] for r in rows])),
        mean_reward=float(np.mean([r['return_'] for r in rows])),
        mean_x=float(np.mean([r['max_x'] for r in rows])),
        mean_phase=float(np.mean([r['phase'] for r in rows])),
        mean_steer_accel=float(np.mean([r['steer_accel_rms'] for r in rows])),
        mean_action_delta=float(np.mean([r['action_delta'] for r in rows])),
        mean_steer_jerk=float(np.mean([r['steer_jerk_rms'] for r in rows])),
        max_stalled_s=max(r['max_stalled_s'] for r in rows),
        reverse_m=sum(r['reverse_m'] for r in rows),
        npc_crashes=sum(r['npc_crash'] for r in rows), crash_breakdown=breakdown, per_seed=rows)


def source_digest():
    digest = hashlib.sha256()
    source_root = Path(__file__).parent
    for path in sorted(source_root.rglob('*.py')):
        digest.update(path.relative_to(source_root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _retry_windows_io(operation, *args, timeout=10.0, **kwargs):
    """Retry Windows access/sharing/lock violations without hiding other errors."""
    deadline = time.monotonic() + timeout
    delay = 0.05
    while True:
        try:
            return operation(*args, **kwargs)
        except OSError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33):
                raise
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                error.add_note(
                    f"Windows I/O retry limit ({timeout:g}s) reached for "
                    f"{operation.__name__}: {args!r}. Check for an open file "
                    "or directory handle."
                )
                raise
            time.sleep(min(delay, remaining))
            delay = min(delay * 2, 0.5)


def atomic_checkpoint(model, norm, root, config):
    """Publish complete checkpoints, then retire replay buffers from older snapshots."""
    root = Path(root)
    name = f'step_{model.num_timesteps}'
    root.mkdir(parents=True, exist_ok=True)
    target = root / name
    if target.exists():
        raise FileExistsError(target)
    pending = root / (name + '.pending')
    pending.mkdir()
    model.save(pending/'model.zip')
    norm.save(pending/'vecnormalize.pkl')
    if isinstance(model, SAC):
        model.save_replay_buffer(pending/'replay.pkl')
    rng = dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state())
    if torch.cuda.is_available():
        rng['cuda'] = torch.cuda.get_rng_state_all()
    with (pending/'continuation.pkl').open('wb') as stream:
        pickle.dump(dict(rng=rng, environment_states=norm.venv.env_method("__getstate__"), last_obs=model._last_obs,
            last_original_obs=getattr(model, '_last_original_obs', None),
            returns=norm.returns, action_rng=model.action_space.np_random.bit_generator.state,
            episode_starts=model._last_episode_starts), stream)
    meta = dict(config=config, reward_version=rewards.ACTIVE_REWARD_VERSION, source_digest=source_digest(),
        timesteps=model.num_timesteps, updates=model._n_updates, n_envs=norm.num_envs)
    (pending/'metadata.json').write_text(json.dumps(meta, indent=2))
    manifest = {}
    for file in pending.iterdir():
        manifest[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
        with file.open('r+b') as stream:
            os.fsync(stream.fileno())
    (pending/'manifest.json').write_text(json.dumps(manifest, indent=2))
    with (pending/'manifest.json').open('r+b') as stream:
        os.fsync(stream.fileno())
    _retry_windows_io(os.rename, pending, target)
    pointer = root/'latest.pending'
    pointer.write_text(name)
    with pointer.open('r+b') as stream:
        os.fsync(stream.fileno())
    _retry_windows_io(os.replace, pointer, root/'latest')
    # Windows cannot open directories for the POSIX fsync sequence.
    for older in root.glob("step_*"):
        if older == target or not (older / "manifest.json").exists():
            continue
        old_manifest = json.loads((older / "manifest.json").read_text())
        if "replay.pkl" in old_manifest:
            del old_manifest["replay.pkl"]
            manifest_pending = older / "manifest.pending"
            manifest_pending.write_text(json.dumps(old_manifest, indent=2))
            _retry_windows_io(os.replace, manifest_pending, older / "manifest.json")
            _retry_windows_io((older / "replay.pkl").unlink, missing_ok=True)
    return target


def load_checkpoint(path, device='cpu', resume=False):
    path = Path(path)
    manifest = json.loads((path/'manifest.json').read_text())
    for name, checksum in manifest.items():
        if hashlib.sha256((path/name).read_bytes()).hexdigest() != checksum:
            raise ValueError(f'Checkpoint checksum mismatch: {name}')
    meta = json.loads((path/'metadata.json').read_text())
    if meta['reward_version'] != rewards.ACTIVE_REWARD_VERSION or meta['source_digest'] != source_digest():
        raise ValueError('Checkpoint source/reward version mismatch; use a fresh run')
    if resume and not (path / "replay.pkl").exists() and meta["config"]["algo"] == "sac":
        raise ValueError("Replay retired; resume from the latest checkpoint")
    dummy = make_vec_env(meta.get("n_envs", 1) if resume else 1)
    norm = VecNormalize.load(path/'vecnormalize.pkl', dummy)
    cls = TimedSAC if meta['config']['algo'] == 'sac' else PPO
    model = cls.load(path/'model.zip', env=norm, device=device, force_reset=not resume)
    norm.training = resume
    norm.norm_reward = False
    if resume:
        if isinstance(model, SAC):
            model.load_replay_buffer(path/'replay.pkl')
        with (path/'continuation.pkl').open('rb') as stream:
            state = pickle.load(stream)
        for index, env_state in enumerate(state['environment_states']):
            dummy.env_method("__setstate__", env_state, indices=index)
        norm.returns = state['returns']
        model._last_obs = state['last_obs']
        model._last_original_obs = state['last_original_obs']
        model._last_episode_starts = state['episode_starts']
        model.action_space.np_random.bit_generator.state = state['action_rng']
        rng = state['rng']
        random.setstate(rng['python'])
        np.random.set_state(rng['numpy'])
        torch.set_rng_state(rng['torch'])
        if 'cuda' in rng and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng['cuda'])
    return model, norm


class GauntletEvalCallback(BaseCallback):
    def __init__(self, norm, out, config):
        super().__init__()
        self.norm, self.out, self.config = norm, out, config
        self.history = json.loads((out/'eval_history.json').read_text()) if (out/'eval_history.json').exists() else []
        self.last = self.history[-1]['timesteps'] if self.history else 0
        self.started = time.perf_counter()

    def evaluate(self):
        checkpoint = atomic_checkpoint(self.model, self.norm, self.out, self.config)
        summary = evaluate_policy(self.model, self.norm, list(range(1000,1040)))  # ASSUMPTION: forty fixed validation seeds; final holdout is separate.
        summary.update(timesteps=self.num_timesteps, updates=self.model._n_updates,
            elapsed_s=time.perf_counter()-self.started, checkpoint=str(checkpoint))
        self.history.append(summary)
        pending = self.out/'eval_history.pending'
        pending.write_text(json.dumps(self.history, indent=2))
        _retry_windows_io(os.replace, pending, self.out/'eval_history.json')
        print(json.dumps({k:v for k,v in summary.items() if k!='per_seed'}), flush=True)
        self.last = self.num_timesteps

    def _on_step(self):
        if self.num_timesteps % 1000 == 0:  # ASSUMPTION: heartbeat every thousand transitions keeps unattended progress inspectable.
            live = dict(timesteps=self.num_timesteps, updates=self.model._n_updates, elapsed_s=time.perf_counter()-self.started)
            pending = self.out/'live.pending'
            pending.write_text(json.dumps(live))
            _retry_windows_io(os.replace, pending, self.out/'live.json')
        return True

    def maybe_evaluate(self):
        if self.num_timesteps-self.last >= self.config['eval_freq']:
            self.evaluate()

    def _on_rollout_end(self):
        if not isinstance(self.model, SAC):
            self.maybe_evaluate()

    def _on_training_end(self):
        if self.num_timesteps != self.last:
            self.evaluate()


def train(args):
    torch.set_num_threads(args.threads)
    out = args.out_dir.resolve()
    if not args.resume and out.exists() and any(out.iterdir()):
        raise ValueError(f"Fresh runs require an empty output directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config = {k:str(v) if isinstance(v,Path) else v for k,v in config.items()}
    (out/'config.json').write_text(json.dumps(config, indent=2))
    if args.resume:
        model, norm = load_checkpoint(args.resume, args.device, resume=True)
        saved = json.loads((args.resume/'metadata.json').read_text())['config']
        for key in ('algo', 'n_envs', 'gradient_steps', 'batch_size', 'buffer_size', 'learning_starts', 'lr', 'seed'):
            if key in saved and config[key] != saved[key]:
                norm.close()
                raise ValueError(f"Resume setting differs from checkpoint: {key}")
        remaining = args.timesteps-model.num_timesteps
        if remaining < 0 or remaining % norm.num_envs:
            norm.close()
            raise ValueError("Target must be at or above the checkpoint and divisible by the worker count")
    else:
        norm = VecNormalize(make_vec_env(args.n_envs, args.seed), norm_obs=True, norm_reward=False, gamma=0.995)  # HARD LIMIT: approved stationary SAC observation normalization, no reward normalization.
        common = dict(policy='MlpPolicy',env=norm,learning_rate=args.lr,batch_size=args.batch_size,
            gamma=0.995,policy_kwargs=dict(net_arch=[256,256]),device=args.device,seed=args.seed,verbose=0)  # HARD LIMIT: approved smoke architecture and discount.
        if args.algo=='sac':
            model=TimedSAC(**common,buffer_size=args.buffer_size,learning_starts=args.learning_starts,
                train_freq=1,gradient_steps=args.gradient_steps,ent_coef='auto')  # ASSUMPTION: two updates per vector step amortize gradients across workers; record the actual transition ratio.
        else:
            model=PPO(**common)
        remaining=args.timesteps
    callback=GauntletEvalCallback(norm,out,config)
    if not callback.history:
        baseline=evaluate_policy(model,norm,list(range(1000,1040)))  # ASSUMPTION: same validation seeds as training checkpoints.
        baseline.update(timesteps=model.num_timesteps,updates=model._n_updates,elapsed_s=0.0)
        model.save(out/'untrained_model.zip')
        norm.save(out/'untrained_vecnormalize.pkl')
        holdout = evaluate_policy(model,norm,list(range(4000,4040)))  # ASSUMPTION: identical untouched holdout seeds and modes for the trained/control comparison.
        (out/'untrained_holdout.json').write_text(json.dumps(holdout,indent=2))
        callback.history.append(baseline)
        (out/'eval_history.json').write_text(json.dumps(callback.history,indent=2))
    start=time.perf_counter()
    updates_before=model._n_updates
    gradient_before=getattr(model, 'gradient_seconds', 0.0)
    model.runtime_callback=callback
    steps_before=model.num_timesteps
    try:
        model.learn(total_timesteps=remaining,callback=callback,reset_num_timesteps=False)
        elapsed=time.perf_counter()-start
        receipt=dict(status='complete',timesteps=model.num_timesteps,updates=model._n_updates,
            elapsed_s=elapsed,transition_sps=(model.num_timesteps-steps_before)/elapsed,
            gradient_updates_per_s=(model._n_updates-updates_before)/elapsed,
            gradient_seconds=getattr(model, 'gradient_seconds', 0.0)-gradient_before,
            pure_gradient_updates_per_s=(model._n_updates-updates_before)/max(1e-9,getattr(model, 'gradient_seconds', 0.0)-gradient_before),  # HARD LIMIT: nonzero denominator for timing receipt.
            actual_device=str(model.device), updates_per_transition=(model._n_updates-updates_before)/max(1, model.num_timesteps-steps_before),  # HARD LIMIT: aggregate worker transitions define the update ratio.
            replay_initial_size=0 if not args.resume else None,
            config=config,source_digest=source_digest(),reward_version=rewards.ACTIVE_REWARD_VERSION)
        (out/'status.json').write_text(json.dumps(receipt,indent=2))
    except BaseException as error:
        (out/'status.json').write_text(json.dumps(dict(status='failed',error=repr(error),timesteps=model.num_timesteps),indent=2))
        raise
    finally:
        norm.close()
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algo',choices=('sac','ppo'),default='sac')
    parser.add_argument('--timesteps',type=int,default=300_000)  # HARD LIMIT: user requests a fresh 300k smoke; longer runs use CLI override.
    parser.add_argument('--seed',type=int,default=0)  # ASSUMPTION: reproducible first smoke seed.
    parser.add_argument('--device',choices=('auto','cpu','cuda'),default='cpu')
    parser.add_argument('--n-envs',type=int,default=8)  # ASSUMPTION: eight workers amortize SAC updates on the eight-core local host; tune on iLab.
    parser.add_argument('--gradient-steps',type=int,default=2)  # ASSUMPTION: two gradients per parallel collection step keep the smoke fast.
    parser.add_argument('--threads',type=int,default=1)  # ASSUMPTION: small MLP avoids BLAS thread overhead; benchmark before changing.
    parser.add_argument('--batch-size',type=int,default=256)  # ASSUMPTION: conventional SAC batch for this small observation.
    parser.add_argument('--buffer-size',type=int,default=300_000)  # ASSUMPTION: bounded RAM replay; configurable for long runs.
    parser.add_argument('--learning-starts',type=int,default=10_000)  # ASSUMPTION: random transitions before gradient updates.
    parser.add_argument('--lr',type=float,default=3e-4)  # ASSUMPTION: initial SAC learning rate.
    parser.add_argument('--eval-freq',type=int,default=25_000)  # HARD LIMIT: approved evaluation cadence.
    parser.add_argument('--out-dir',type=Path,default=Path('checkpoints/sac_stationary_windows'))
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--eval-checkpoint',type=Path)
    parser.add_argument('--render-mp4s',action='store_true')
    parser.add_argument('--video-dir',type=Path,default=Path('runs/sac_stationary_windows'))
    args=parser.parse_args()
    if args.n_envs < 1 or args.gradient_steps < 1:
        parser.error('n-envs and gradient-steps must be positive')
    if args.timesteps % args.n_envs:
        parser.error("timesteps must be divisible by n-envs for an exact aggregate transition count")
    if args.device=='cuda' and not torch.cuda.is_available():
        parser.error('CUDA requested but unavailable')
    if args.eval_checkpoint:
        model,norm=load_checkpoint(args.eval_checkpoint,args.device)
        try:
            report=evaluate_policy(model,norm,list(range(4000,4040)))  # ASSUMPTION: untouched final holdout seeds.
            args.video_dir.mkdir(parents=True,exist_ok=True)
            (args.video_dir/'holdout.json').write_text(json.dumps(report,indent=2))
            if args.render_mp4s:
                policy=make_rl_policy_fn(model,norm)
                selected=report['per_seed'][:3]  # ASSUMPTION: fixed examples expose failures without cherry-picking.
                clears=[r for r in report['per_seed'] if r['clear']]
                if clears:
                    selected.append(clears[0])
                for row in selected:
                    name=f"sac_seed_{row['seed']}_{row['reason']}.mp4"
                    record_scenario(policy,args.video_dir/name,seed=row['seed'],options=row['options'],
                                    reward_version=rewards.ACTIVE_REWARD_VERSION)
            print(json.dumps(report,indent=2))
        finally:
            norm.close()
    else:
        train(args)


if __name__=='__main__':
    multiprocessing.freeze_support()
    main()
