"""Stationary SB3 training, fixed-case evaluation and atomic resumable checkpoints."""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import argparse
import hashlib
import json
import math
from pathlib import Path
import pickle
import random
import shutil
import time

import numpy as np
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import get_linear_fn
from collections import Counter
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
from streetcraft.actors import projected_geom_extent
from streetcraft.config import ScenarioConfig
from streetcraft.env import UrbanStreetEnv
from streetcraft.video import make_yield_policy, policy_reactive_gauntlet, record_scenario

CASES = tuple((p, c, d, b) for p in ("ns", "sn") for c, d in ((True, 1), (True, -1), (False, 0)) for b in ((False, True) if p == "sn" else (False,)))  # HARD LIMIT: explicit mode matrix, no obsolete runner labels.
REWARD_VERSION = "interval-v11-60s-trunc-low-speed-off-road"
DEMO_SEEDS = {
    "A": range(2000, 2130),  # HARD LIMIT: disjoint demo pools within the training split.
    "B": range(2130, 2260),  # HARD LIMIT: disjoint demo pools within the training split.
    "C": range(2260, 2380),  # HARD LIMIT: reserve the remaining training seeds for random warmup.
}
ONLINE_SEEDS = range(2380, 2390)  # HARD LIMIT: online random warmup starts from training-only RNG streams.
STATS_SEEDS = range(2390, 2400)  # HARD LIMIT: offline warmup uses disjoint training seeds.
STATS_WARMUP_STEPS = 5_000  # HARD LIMIT: requested number of random transitions for initial statistics.
CLEAR_REWARD = 15.0  # HARD LIMIT: requested minimum reward for a seeded clear transition.
VALIDATION_SEEDS = range(1000, 1040)  # HARD LIMIT: requested fixed validation split.
DEFAULT_OFF_LANE_COST = ScenarioConfig.off_lane_cost_per_meter_second


def linear_value(start, end, remaining):
    return end + (start - end) * remaining


class ReplayVecNormalize(VecNormalize):
    """Clip policy inputs but preserve the terminal state SAC converts back to raw units."""

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        self.old_obs, self.old_reward = obs, rewards
        if self.training and self.norm_obs:
            if isinstance(obs, dict):
                for key, rms in self.obs_rms.items():
                    rms.update(obs[key])
            else:
                self.obs_rms.update(obs)
        obs = self.normalize_obs(obs)
        if self.training:
            self._update_reward(rewards)
        rewards = self.normalize_reward(rewards)
        if self.norm_obs:
            for done, info in zip(dones, infos):
                terminal = info.get("terminal_observation")
                if not done or terminal is None:
                    continue
                if isinstance(terminal, dict):
                    info["terminal_observation"] = {
                        **terminal,
                        **{key: (terminal[key] - rms.mean) / np.sqrt(rms.var + self.epsilon)
                           for key, rms in self.obs_rms.items()},
                    }
                else:
                    rms = self.obs_rms
                    info["terminal_observation"] = (terminal - rms.mean) / np.sqrt(rms.var + self.epsilon)
        self.returns[dones] = 0  # HARD LIMIT: auto-reset starts each new episode with no accumulated return.
        return obs, rewards, dones, infos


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


def case_options(index):
    p, c, d, b = CASES[index % len(CASES)]
    return dict(ped_mode=p, cross_cyc_active=c, runner_swerve_dir=d, sn_pinch_bay=b)


class RegimeReset(UrbanStreetEnv):
    """Apply the training regime on initial, automatic and resumed resets."""
    def __init__(self, config, regime):
        self.training_regime = regime
        super().__init__(config=config)

    def reset(self, *, seed=None, options=None):
        options = dict(options or {})
        if self.training_regime != "all":
            options["regime"] = self.training_regime
        return super().reset(seed=seed, options=options)


def make_env_fn(seed=0, randomize=True, regime="all", off_lane_cost=DEFAULT_OFF_LANE_COST):
    def build():
        cfg = ScenarioConfig(randomize=randomize, off_lane_cost_per_meter_second=off_lane_cost)
        env = RegimeReset(cfg, regime)
        env.reset(seed=seed)
        return env
    return build


def make_vec_env(n_envs=1, seed=0, regime="all", off_lane_cost=DEFAULT_OFF_LANE_COST):
    factories = [make_env_fn(seed + index, regime=regime, off_lane_cost=off_lane_cost) for index in range(n_envs)]
    return DummyVecEnv(factories) if n_envs == 1 else SubprocVecEnv(factories, start_method="spawn")


def collect_seeded_replay(count, seed, off_lane_cost=DEFAULT_OFF_LANE_COST):
    """Collect raw demo and random transitions before changing the training environment."""
    env = UrbanStreetEnv(config=ScenarioConfig(off_lane_cost_per_meter_second=off_lane_cost))
    demos, warmup = [], []
    cleared = {regime: [] for regime in DEMO_SEEDS}
    rejected = {regime: {} for regime in DEMO_SEEDS}
    rng = np.random.default_rng(seed)
    try:
        for regime, seeds in DEMO_SEEDS.items():
            for demo_seed in seeds:
                policy = policy_reactive_gauntlet if regime == "C" else make_yield_policy(regime == "B")
                obs, info = env.reset(seed=demo_seed, options={"regime": regime})
                episode = []
                while True:
                    action = policy(obs, info)
                    next_obs, reward, term, trunc, info = env.step(action)
                    episode.append((obs, next_obs, action, reward, term or trunc, trunc))
                    obs = next_obs
                    if term or trunc:
                        break
                if info["goal_reached"] and info["terminal_reason"] == "clear":
                    demos.extend(episode)
                    cleared[regime].append(demo_seed)
                    if len(cleared[regime]) == count:
                        break
                else:
                    rejected[regime][demo_seed] = info["terminal_reason"]
            if len(cleared[regime]) != count:
                raise ValueError(f"Regime {regime}: collected {len(cleared[regime])}/{count} clears; failures: {rejected[regime]}")

        while len(warmup) < STATS_WARMUP_STEPS:
            warmup_seed = STATS_SEEDS[rng.integers(len(STATS_SEEDS))]
            obs, _ = env.reset(seed=warmup_seed)
            while len(warmup) < STATS_WARMUP_STEPS:
                action = rng.uniform(env.action_space.low, env.action_space.high).astype(np.float32)
                next_obs, reward, term, trunc, _ = env.step(action)
                warmup.append((obs, next_obs, action, reward, term or trunc, trunc))
                obs = next_obs
                if term or trunc:
                    break
    finally:
        env.close()
    return demos, warmup, cleared, rejected


def seed_replay(model, norm, demos, warmup, expected_clears):
    """Use the same raw-storage, normalize-on-sample contract as SB3 online replay."""
    replay = model.replay_buffer
    padding = -len(demos) % replay.n_envs
    transitions = demos + warmup[:padding]
    if len(transitions) % replay.n_envs or len(transitions) > replay.buffer_size * replay.n_envs:
        raise ValueError("Seed transitions must fit as complete replay rows")
    obs, next_obs, actions, rewards, dones, timeouts = map(np.asarray, zip(*transitions))
    if not all(np.isfinite(values).all() for values in (obs, next_obs, actions, rewards)):
        raise ValueError("Nonfinite seed replay transition")
    # Count each observed state once, including terminal and final warmup states.
    stats = np.stack([row[0] for row in demos + warmup]
                     + [row[1] for row in demos + warmup if row[4]]
                     + ([] if warmup[-1][4] else [warmup[-1][1]]))
    if not np.isfinite(stats).all():
        raise ValueError("Nonfinite normalization input")
    norm.obs_rms.update(stats)
    all_states = np.concatenate((stats, next_obs))
    max_abs_z = float(np.max(np.abs((all_states - norm.obs_rms.mean) / np.sqrt(norm.obs_rms.var + norm.epsilon))))
    # ASSUMPTION: preserve the default clip bound unless an observed seed state needs more headroom.
    norm.clip_obs = max(norm.clip_obs, math.ceil(max_abs_z))
    normalized_obs = norm.normalize_obs(obs)
    if max_abs_z > norm.clip_obs or not np.isfinite(normalized_obs).all():
        raise ValueError("Clipped or nonfinite seed observation")

    for start in range(0, len(transitions), replay.n_envs):
        batch = slice(start, start + replay.n_envs)
        replay.add(obs[batch], next_obs[batch], actions[batch], rewards[batch], dones[batch],
                   [{"TimeLimit.truncated": bool(value)} for value in timeouts[batch]])
    kept = replay.rewards[:replay.size()].reshape(-1)[:len(demos)]
    terminal = replay.dones[:replay.size()].reshape(-1)[:len(demos)].astype(bool)
    clear_count = int(np.count_nonzero((kept >= CLEAR_REWARD) & terminal))
    if clear_count < expected_clears:
        raise ValueError(f"Seed replay contains {clear_count}/{expected_clears} high-reward clears")
    receipt = dict(demo_transitions=len(demos), warmup_transitions=len(warmup), replay_padding=padding,
                   replay_transitions=len(transitions), clear_transitions=clear_count, clipped_observations=0,
                   obs_rms_count=float(norm.obs_rms.count), max_abs_z=max_abs_z, clip_obs=norm.clip_obs)
    return normalized_obs[:len(demos)], actions[:len(demos)], receipt


def warmstart_actor(model, obs, actions, steps, seed):
    actor = model.actor
    rng = np.random.default_rng(seed)
    opt = type(actor.optimizer)(actor.parameters(), lr=model.lr_schedule(1.0))  # HARD LIMIT: use the initial SAC rate with separate optimizer state.
    targets = np.clip(actions, -0.98, 0.98)  # HARD LIMIT: requested BC target bound.
    with torch.no_grad():
        actor.log_std.weight.zero_()
        actor.log_std.bias.fill_(-1.0)  # HARD LIMIT: requested initial exploration log standard deviation.
    for _ in range(steps):
        idx = rng.integers(len(obs), size=model.batch_size)
        features = actor.extract_features(torch.as_tensor(obs[idx], device=model.device), actor.features_extractor)
        predicted = torch.tanh(actor.mu(actor.latent_pi(features)))
        loss = torch.nn.functional.mse_loss(predicted, torch.as_tensor(targets[idx], device=model.device))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return float(loss.detach().cpu())


def maneuver_tag(clear, max_offset, min_speed, follower_passed):
    if not clear:
        return None
    if follower_passed:
        return "yield_behind_follower"
    if max_offset > 1.8:  # HARD LIMIT: requested lane half-width in metres.
        return "evasive_swerve"
    return "brake_in_lane" if min_speed < 3.0 else "cruise_in_lane"  # HARD LIMIT: requested braking threshold in m/s.


def critic_metrics(model, norm):
    keys = ("train/critic_loss", "train/actor_loss", "train/ent_coef", "train/ent_coef_loss", "train/n_updates")
    result = {key: float(model.logger.name_to_value[key]) if key in model.logger.name_to_value else None for key in keys}
    result.update(q_mean=None, q_max=None, q_sample_size=0)
    if not isinstance(model, SAC) or model.num_timesteps < model.learning_starts or not model.replay_buffer.size():
        return result
    replay = model.replay_buffer
    count = 256  # HARD LIMIT: requested deterministic 256-transition critic probe.
    # Fixed local RNG leaves replay sampling and training RNG states unchanged.
    rng = np.random.default_rng(0)  # ASSUMPTION: common probe seed makes cadence comparisons reproducible.
    times = rng.integers(replay.size(), size=count)
    workers = rng.integers(replay.n_envs, size=count)
    obs = norm.normalize_obs(replay.observations[times, workers])
    actions = replay.actions[times, workers]
    with torch.no_grad():
        values = torch.cat(model.critic(torch.as_tensor(obs, device=model.device),
                                        torch.as_tensor(actions, device=model.device)), dim=1)
    result.update(q_mean=float(values.mean().cpu()), q_max=float(values.max().cpu()), q_sample_size=count)
    return result


def make_rl_policy_fn(model, vec_norm):
    def policy(obs, info):
        action, _ = model.predict(vec_norm.normalize_obs(obs[None]), deterministic=True)
        return np.asarray(action[0], dtype=np.float32)
    return policy


def evaluate_policy(model, vec_norm, seeds, randomize=True, stratified=True, ood_stress=False, regime="all", forced_regimes=None):
    off_lane_cost = vec_norm.get_attr("cfg")[0].off_lane_cost_per_meter_second
    cfg = ScenarioConfig(randomize=randomize, off_lane_cost_per_meter_second=off_lane_cost)
    env = UrbanStreetEnv(config=cfg)
    policy = make_rl_policy_fn(model, vec_norm)
    ego_hull, follower_hull = (env.model.geom(name).id for name in ("ego_hull", "tailgater_hull"))
    axis_x = np.array([1.0, 0.0, 0.0])  # HARD LIMIT: road progression is along world +x.
    axis_y = np.array([0.0, 1.0, 0.0])  # HARD LIMIT: lane width is measured along world y.
    rows = []
    try:
        for index, seed in enumerate(seeds):
            options = case_options(index) if stratified and randomize else {}
            forced = forced_regimes[seed] if forced_regimes is not None else regime
            if forced != "all":
                options["regime"] = forced
            if ood_stress:
                options["ood_stress"] = True
            obs, info = env.reset(seed=seed, options=options)
            max_offset = abs(info["ego_y"] + 1.8)  # HARD LIMIT: requested lane centre is -1.8 m.
            min_speed = info["ego_speed"]
            follower_passed = info["tailgater_x"] > info["ego_x"] + 2.0  # HARD LIMIT: requested overtake tag threshold.
            full_bumper_pass = merged_behind = left_lane = False
            impacts = []
            reward_parts = Counter()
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
                max_offset = max(max_offset, abs(info["ego_y"] + 1.8))  # HARD LIMIT: lane centre is -1.8 m.
                min_speed = min(min_speed, info["ego_speed"])
                follower_passed |= info["tailgater_x"] > info["ego_x"] + 2.0  # HARD LIMIT: requested overtake threshold.
                if not merged_behind:
                    ego_x = env.data.geom_xpos[ego_hull, 0]
                    follower_x = env.data.geom_xpos[follower_hull, 0]
                    ego_front = ego_x + projected_geom_extent(env.model, env.data, ego_hull, axis_x)
                    follower_rear = follower_x - projected_geom_extent(env.model, env.data, follower_hull, axis_x)
                    follower_ahead = follower_rear > ego_front
                    full_bumper_pass |= follower_ahead
                    lane_offset = abs(env.data.geom_xpos[ego_hull, 1] + env.road.lane_width / 2)  # HARD LIMIT: measure hull centre from the midpoint of its through lane.
                    left_lane |= lane_offset > env.road.lane_width / 2  # ASSUMPTION: require the ego centre to leave the travel lane before counting re-entry.
                    if left_lane:
                        ego_half_width = projected_geom_extent(env.model, env.data, ego_hull, axis_y)
                        if lane_offset + ego_half_width <= env.road.lane_width / 2:  # ASSUMPTION: re-entry is complete when the ego hull fits inside its travel lane.
                            merged_behind = follower_ahead
                            left_lane = False
                for impact in info["npc_pedestrian_impacts"]:
                    if impact not in impacts:
                        impacts.append(impact)
                steering.append(info["steer_angle"])
                reward_parts.update(info["reward_parts"])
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
            rows.append(dict(seed=seed, options=options, reason=info["terminal_reason"], regime=info["regime"],
                clear=info["goal_reached"], collision_partner=info["collision_partner"],
                npc_pedestrian_impacts=impacts, maneuver_tag=maneuver_tag(info["goal_reached"], max_offset, min_speed, follower_passed),
                follower_full_bumper_pass=bool(full_bumper_pass), merged_behind_follower=bool(merged_behind),
                reward_parts=dict(reward_parts), max_lane_offset_m=max_offset, min_speed_mps=min_speed, follower_passed=bool(follower_passed), npc_crash=info["any_npc_crash"],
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


def evaluate_dev_suite(model, norm):
    assignments = {seed: regime for regime, start in (("A", 5000), ("B", 5010), ("C", 5020))
                   for seed in range(start, start + 10)}  # HARD LIMIT: frozen requested 30-case dev suite; ten cases per regime.
    report = evaluate_policy(model, norm, list(assignments), stratified=False, forced_regimes=assignments)
    report["per_regime"] = {}
    for regime in ("A", "B", "C"):
        rows = [row for row in report["per_seed"] if row["regime"] == regime]
        clears = [row for row in rows if row["clear"]]
        report["per_regime"][regime] = dict(n=len(rows), clear_rate=len(clears)/len(rows),
            ego_collision_breakdown=dict(Counter(row["collision_partner"] for row in rows if row["collision_partner"])),
            npc_pedestrian_impacts=sum(len(row["npc_pedestrian_impacts"]) for row in rows),
            timeout_rate=sum(row["reason"] == "timeout" for row in rows)/len(rows),
            mean_return=float(np.mean([row["return_"] for row in rows])),
            mean_clear_time_s=float(np.mean([row["time_s"] for row in clears])) if clears else None,
            maneuver_tags=dict(Counter(row["maneuver_tag"] for row in clears)))
    return report


def source_digest():
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob('*.py')):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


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
    lightweight = isinstance(model, SAC) and config.get('no_save_replay', False)
    if isinstance(model, SAC) and not lightweight:
        model.save_replay_buffer(pending/'replay.pkl')
    if not lightweight:
        rng = dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state())
        if torch.cuda.is_available():
            rng['cuda'] = torch.cuda.get_rng_state_all()
        with (pending/'continuation.pkl').open('wb') as stream:
            pickle.dump(dict(rng=rng, environment_states=norm.venv.env_method("__getstate__"), last_obs=model._last_obs,
                last_original_obs=getattr(model, '_last_original_obs', None),
                returns=norm.returns, action_rng=model.action_space.np_random.bit_generator.state,
                episode_starts=model._last_episode_starts), stream)
    meta = dict(config=config, reward_version=REWARD_VERSION, source_digest=source_digest(),
        timesteps=model.num_timesteps, updates=model._n_updates, n_envs=norm.num_envs)
    (pending/'metadata.json').write_text(json.dumps(meta, indent=2))
    manifest = {}
    for file in pending.iterdir():
        manifest[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
        with file.open('rb') as stream:
            os.fsync(stream.fileno())
    (pending/'manifest.json').write_text(json.dumps(manifest, indent=2))
    with (pending/'manifest.json').open('rb') as stream:
        os.fsync(stream.fileno())
    os.rename(pending, target)
    pointer = root/'latest.pending'
    pointer.write_text(name)
    with pointer.open('rb') as stream:
        os.fsync(stream.fileno())
    os.replace(pointer, root/'latest')
    descriptor = os.open(root, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    for older in root.glob("step_*"):
        if older == target or not (older / "manifest.json").exists():
            continue
        old_manifest = json.loads((older / "manifest.json").read_text())
        if "replay.pkl" in old_manifest:
            del old_manifest["replay.pkl"]
            manifest_pending = older / "manifest.pending"
            manifest_pending.write_text(json.dumps(old_manifest, indent=2))
            os.replace(manifest_pending, older / "manifest.json")
            (older / "replay.pkl").unlink(missing_ok=True)
    return target


def publish_best_val(checkpoint):
    root = checkpoint.parent
    best = root / 'best_val'
    previous = best.resolve() if best.is_symlink() else None
    manifest = json.loads((checkpoint/'manifest.json').read_text())
    files = ('model.zip', 'vecnormalize.pkl', 'metadata.json')
    snapshot = root / f'best_val_{checkpoint.name}'
    snapshot.mkdir()
    for name in files:
        os.link(checkpoint/name, snapshot/name)
    (snapshot/'manifest.json').write_text(json.dumps({name: manifest[name] for name in files}, indent=2))
    pending = root / 'best_val.pending'
    pending.symlink_to(snapshot.name)
    os.replace(pending, best)
    if previous is not None:
        shutil.rmtree(previous)


def load_checkpoint(path, device='cpu', resume=False):
    path = Path(path)
    manifest = json.loads((path/'manifest.json').read_text())
    for name, checksum in manifest.items():
        if hashlib.sha256((path/name).read_bytes()).hexdigest() != checksum:
            raise ValueError(f'Checkpoint checksum mismatch: {name}')
    meta = json.loads((path/'metadata.json').read_text())
    if meta['reward_version'] != REWARD_VERSION or meta['source_digest'] != source_digest():
        raise ValueError('Checkpoint source/reward version mismatch; use a fresh run')
    if resume:
        if meta["config"]["algo"] == "sac" and not (path / "replay.pkl").exists():
            if meta["config"].get("no_save_replay") or path.name.startswith("best_val"):
                raise ValueError("Lightweight SAC checkpoint has no replay and cannot resume")
            raise ValueError("Replay retired; resume from the latest checkpoint")
        if "continuation.pkl" not in manifest:
            raise ValueError("Lightweight checkpoint has no continuation state and cannot resume")
    dummy = make_vec_env(meta.get("n_envs", 1) if resume else 1, regime=meta["config"].get("regime", "all"),
                         off_lane_cost=meta['config'].get('off_lane_cost', DEFAULT_OFF_LANE_COST))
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
        self.best_val_score = max(((row['clear_rate'], row['mean_reward']) for row in self.history
                                   if 'checkpoint' in row), default=None) if config.get('best_val') else None

    def evaluate(self):
        checkpoint = atomic_checkpoint(self.model, self.norm, self.out, self.config)
        summary = evaluate_policy(self.model, self.norm, VALIDATION_SEEDS, regime=self.config.get("regime", "all"))
        if self.config.get('best_val'):
            score = (summary['clear_rate'], summary['mean_reward'])
            if self.best_val_score is None or score > self.best_val_score:
                publish_best_val(checkpoint)
                self.best_val_score = score
        summary.update(timesteps=self.num_timesteps, updates=self.model._n_updates,
            elapsed_s=time.perf_counter()-self.started, checkpoint=str(checkpoint),
            online_clear_count=getattr(self.model, "online_clear_count", 0),
            random_warmup_clear_count=getattr(self.model, "random_warmup_clear_count", 0))
        summary["critic_metrics"] = critic_metrics(self.model, self.norm)
        self.history.append(summary)
        pending = self.out/'eval_history.pending'
        pending.write_text(json.dumps(self.history, indent=2))
        os.replace(pending, self.out/'eval_history.json')
        (self.out/'eval-history.json').write_text(json.dumps(self.history, indent=2))
        (self.out/'training-status.json').write_text(json.dumps(dict(status='running',
            timesteps=self.num_timesteps, critic_metrics=summary['critic_metrics'], checkpoint=str(checkpoint)), indent=2))
        print(json.dumps({k:v for k,v in summary.items() if k!='per_seed'}), flush=True)
        self.last = self.num_timesteps

    def _on_step(self):
        clears = sum(
            bool(done and info.get("goal_reached"))
            for done, info in zip(self.locals["dones"], self.locals["infos"]))
        self.model.online_clear_count = getattr(self.model, "online_clear_count", 0) + clears
        if isinstance(self.model, SAC) and self.num_timesteps - self.norm.num_envs < self.model.learning_starts:
            self.model.random_warmup_clear_count += clears
        if self.num_timesteps % 1000 == 0:  # ASSUMPTION: heartbeat every thousand transitions keeps unattended progress inspectable.
            live = dict(timesteps=self.num_timesteps, updates=self.model._n_updates,
                        elapsed_s=time.perf_counter()-self.started, online_clear_count=self.model.online_clear_count)
            pending = self.out/'live.pending'
            pending.write_text(json.dumps(live))
            os.replace(pending, self.out/'live.json')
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
    seeded = None
    if args.resume:
        model, norm = load_checkpoint(args.resume, args.device, resume=True)
        saved = json.loads((args.resume/'metadata.json').read_text())['config']
        for key in ('algo', 'n_envs', 'gradient_steps', 'batch_size', 'buffer_size', 'learning_starts', 'lr', 'seed', 'gamma', 'regime',
                    'lr_end', 'ent_coef_min', 'ent_coef_min_end', 'off_lane_cost', 'demo_seed_per_regime', 'bc_warmstart_steps'):
            if key in saved and config[key] != saved[key]:
                norm.close()
                raise ValueError(f"Resume setting differs from checkpoint: {key}")
        remaining = args.timesteps-model.num_timesteps
        if remaining < 0 or remaining % norm.num_envs:
            norm.close()
            raise ValueError("Target must be at or above the checkpoint and divisible by the worker count")
    else:
        env_seed = args.seed
        if args.ent_coef_min or args.ent_coef_min_end or args.demo_seed_per_regime:
            starts = len(ONLINE_SEEDS) - args.n_envs + 1  # HARD LIMIT: SB3 adds each worker index to the initial seed.
            if starts < 1:
                raise ValueError("Online worker seeds must fit the reserved training seed range")
            env_seed = ONLINE_SEEDS[args.seed % starts]
        norm_cls = ReplayVecNormalize if args.algo == 'sac' else VecNormalize
        norm = norm_cls(make_vec_env(args.n_envs, env_seed, args.regime, args.off_lane_cost),
                        norm_obs=True, norm_reward=False, gamma=args.gamma)
        learning_rate = args.lr if args.lr_end is None else get_linear_fn(args.lr, args.lr_end, end_fraction=1.0)  # HARD LIMIT: reach the endpoint at the end of training.
        common = dict(policy='MlpPolicy',env=norm,learning_rate=learning_rate,batch_size=args.batch_size,
            gamma=args.gamma,policy_kwargs=dict(net_arch=[256,256]),device=args.device,seed=args.seed,verbose=0)  # ASSUMPTION: fixed smoke architecture with an explicit auditable discount.
        if args.algo=='sac':
            model=TimedSAC(**common,buffer_size=args.buffer_size,learning_starts=args.learning_starts,
                train_freq=1,gradient_steps=args.gradient_steps,ent_coef='auto',ent_coef_min=args.ent_coef_min,
                ent_coef_min_end=args.ent_coef_min_end)  # ASSUMPTION: two updates per vector step amortize gradients across workers by default.
            # Override SB3's pending environment seed while retaining its model and action RNG seeds.
            norm.seed(env_seed)
        else:
            model=PPO(**common)
        remaining=args.timesteps
    callback=GauntletEvalCallback(norm,out,config)
    if not callback.history:
        baseline=evaluate_policy(model,norm,VALIDATION_SEEDS, regime=args.regime)
        baseline.update(timesteps=model.num_timesteps,updates=model._n_updates,elapsed_s=0.0)
        model.save(out/'untrained_model.zip')
        norm.save(out/'untrained_vecnormalize.pkl')
        callback.history.append(baseline)
        (out/'eval_history.json').write_text(json.dumps(callback.history,indent=2))
    start=time.perf_counter()
    updates_before=model._n_updates
    gradient_before=getattr(model, 'gradient_seconds', 0.0)
    model.runtime_callback=callback
    steps_before=model.num_timesteps
    try:
        if not args.resume and args.demo_seed_per_regime:
            demos, warmup, cleared, rejected = collect_seeded_replay(args.demo_seed_per_regime, args.seed, args.off_lane_cost)
            obs, actions, seeded = seed_replay(model, norm, demos, warmup, sum(map(len, cleared.values())))
            seeded.update(cleared_seeds=cleared, rejected_seeds=rejected)
            if args.bc_warmstart_steps:
                seeded["bc_last_mse"] = warmstart_actor(model, obs, actions, args.bc_warmstart_steps, args.seed)
            (out/'seeded-replay.json').write_text(json.dumps(seeded, indent=2))
            print(json.dumps(seeded), flush=True)
            del demos, warmup, obs, actions
        model.learn(total_timesteps=remaining,callback=callback,reset_num_timesteps=False)
        elapsed=time.perf_counter()-start
        receipt=dict(status='complete',timesteps=model.num_timesteps,updates=model._n_updates,
            elapsed_s=elapsed,transition_sps=(model.num_timesteps-steps_before)/elapsed,
            gradient_updates_per_s=(model._n_updates-updates_before)/elapsed,
            gradient_seconds=getattr(model, 'gradient_seconds', 0.0)-gradient_before,
            pure_gradient_updates_per_s=(model._n_updates-updates_before)/max(1e-9,getattr(model, 'gradient_seconds', 0.0)-gradient_before),  # HARD LIMIT: nonzero denominator for timing receipt.
            actual_device=str(model.device), updates_per_transition=(model._n_updates-updates_before)/max(1, model.num_timesteps-steps_before),  # HARD LIMIT: aggregate worker transitions define the update ratio.
            replay_initial_size=(seeded["replay_transitions"] if seeded else 0) if not args.resume else None,
            online_clear_count=getattr(model, "online_clear_count", 0),
            random_warmup_clear_count=getattr(model, "random_warmup_clear_count", 0),
            config=config,source_digest=source_digest(),reward_version=REWARD_VERSION)
        receipt['critic_metrics'] = callback.history[-1].get('critic_metrics')
        (out/'status.json').write_text(json.dumps(receipt,indent=2))
        (out/'training-status.json').write_text(json.dumps(receipt,indent=2))
    except BaseException as error:
        (out/'status.json').write_text(json.dumps(dict(status='failed',error=repr(error),timesteps=model.num_timesteps),indent=2))
        raise
    finally:
        norm.close()
    return out


def build_parser():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algo',choices=('sac','ppo'),default='sac')
    parser.add_argument('--timesteps','--total-timesteps',type=int,default=300_000)  # HARD LIMIT: user requests a fresh 300k smoke; longer runs use CLI override.
    parser.add_argument('--seed',type=int,default=0)  # ASSUMPTION: reproducible first smoke seed.
    parser.add_argument('--device',choices=('auto','cpu','cuda'),default='cpu')
    parser.add_argument('--n-envs',type=int,default=8)  # ASSUMPTION: eight workers amortize SAC updates on the eight-core local host; tune on iLab.
    parser.add_argument('--gradient-steps',type=int,default=2)  # ASSUMPTION: two gradients per parallel collection step keep the smoke fast.
    parser.add_argument('--threads',type=int,default=1)  # ASSUMPTION: small MLP avoids BLAS thread overhead; benchmark before changing.
    parser.add_argument('--batch-size',type=int,default=256)  # ASSUMPTION: conventional SAC batch for this small observation.
    parser.add_argument('--buffer-size',type=int,default=300_000)  # ASSUMPTION: bounded RAM replay; configurable for long runs.
    parser.add_argument('--learning-starts',type=int,default=10_000)  # ASSUMPTION: random transitions before gradient updates.
    parser.add_argument('--gamma',type=float,default=0.995,help='Discount per 50 Hz control step; select 0.999 for the Pass 4 batch.')  # ASSUMPTION: retain the historical default for explicit comparisons.
    parser.add_argument('--lr',type=float,default=3e-4)  # ASSUMPTION: initial SAC learning rate.
    parser.add_argument('--lr-end',type=float,help='Final learning rate for a linear schedule')
    parser.add_argument('--ent-coef-min',type=float,default=0.0)  # HARD LIMIT: opt-in floor for auto-tuned SAC entropy.
    parser.add_argument('--ent-coef-min-end',type=float,help='Final entropy floor for a linear schedule')
    parser.add_argument('--off-lane-cost',type=float,default=DEFAULT_OFF_LANE_COST,
                        help='Reward cost per metre and second outside the travel lane')
    parser.add_argument('--no-save-replay',action='store_true',help='Write SAC evaluation checkpoints without replay or continuation state')
    parser.add_argument('--best-val',action='store_true',help='Publish a lightweight snapshot of the best trained validation checkpoint')
    parser.add_argument('--demo-seed-per-regime',type=int,default=0)  # HARD LIMIT: default disables seeded replay.
    parser.add_argument('--bc-warmstart-steps',type=int,default=0)  # HARD LIMIT: default disables actor warmstart.
    parser.add_argument('--eval-freq',type=int,default=25_000)  # HARD LIMIT: approved evaluation cadence.
    parser.add_argument('--out-dir',type=Path,default=Path('checkpoints/sac_stationary'))
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--eval-checkpoint',type=Path)
    parser.add_argument('--render-mp4s',action='store_true')
    parser.add_argument('--video-dir',type=Path,default=Path('runs/sac_stationary'))
    parser.add_argument('--regime', choices=('all','A','B','C'), default='all')
    parser.add_argument('--eval-dev-suite', action='store_true', help='Use frozen forced-regime seeds 5000-5029')
    return parser


def main():
    parser = build_parser()
    args=parser.parse_args()
    if args.eval_dev_suite and not args.eval_checkpoint:
        parser.error('--eval-dev-suite requires --eval-checkpoint')
    nonnegative = (args.lr, args.lr_end, args.ent_coef_min, args.ent_coef_min_end, args.off_lane_cost,
                   args.demo_seed_per_regime, args.bc_warmstart_steps)
    if any(value is not None and (not math.isfinite(value) or value < 0) for value in nonnegative):  # HARD LIMIT: rates, floor, cost and counts cannot be negative or nonfinite.
        parser.error('Learning rates, entropy floors, off-lane cost and demo counts must be finite and nonnegative')
    if args.algo != 'sac' and (args.ent_coef_min or args.ent_coef_min_end is not None or
                              args.demo_seed_per_regime or args.bc_warmstart_steps):
        parser.error('Entropy floors and seeded demos require --algo sac')
    if args.bc_warmstart_steps and not args.demo_seed_per_regime:
        parser.error('--bc-warmstart-steps requires seeded demos')
    if not 0.0 < args.gamma < 1.0:  # HARD LIMIT: this episodic discounted-return harness requires a finite discount strictly between zero and one.
        parser.error('gamma must be strictly between zero and one')
    if args.n_envs < 1 or args.gradient_steps < 1:
        parser.error('n-envs and gradient-steps must be positive')
    if args.timesteps % args.n_envs:
        parser.error("timesteps must be divisible by n-envs for an exact aggregate transition count")
    if args.device=='cuda' and not torch.cuda.is_available():
        parser.error('CUDA requested but unavailable')
    if args.eval_checkpoint:
        model,norm=load_checkpoint(args.eval_checkpoint,args.device)
        try:
            report = evaluate_dev_suite(model, norm) if args.eval_dev_suite else evaluate_policy(model,norm,list(range(4000,4040)), regime=args.regime)  # HARD LIMIT: legacy development diagnostics only; original confirmatory holdout remains sealed.
            args.video_dir.mkdir(parents=True,exist_ok=True)
            (args.video_dir/('development.json' if args.eval_dev_suite else 'legacy-development.json')).write_text(json.dumps(report,indent=2))
            if args.render_mp4s:
                policy=make_rl_policy_fn(model,norm)
                selected=report['per_seed'][:3]  # ASSUMPTION: fixed examples expose failures without cherry-picking.
                clears=[r for r in report['per_seed'] if r['clear']]
                if clears:
                    selected.append(clears[0])
                for row in selected:
                    name=f"sac_seed_{row['seed']}_{row['reason']}.mp4"
                    record_scenario(policy,args.video_dir/name,seed=row['seed'],options=row['options'],
                                    config=norm.get_attr("cfg")[0])
            print(json.dumps(report,indent=2))
        finally:
            norm.close()
    else:
        train(args)


if __name__=='__main__':
    main()
