#!/usr/bin/env python3
"""Record controller-agnostic v2.1 trajectories with honest provenance.

The reference is a privileged geometric diagnostic, not a learned policy.
Checkpoint paths load their declared Stable Baselines3 algorithm with the v2.1 schema hash.
"""
from dataclasses import asdict
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from streetcraft.v2p1_env import UrbanStreetV2p1Env
from streetcraft import v2p1_contract as c
from streetcraft.actors import body_yaw, body_world_vel


def reference_action(env, mode='clean'):
    """Privileged lane-tracking diagnostic using live ego state and encounter cues."""
    x, y, _ = env.data.xpos[env.ego_id]
    vx, vy, omega = body_world_vel(env.model, env.data, env.ego_id)
    yaw = body_yaw(env.data, env.ego_id)
    target = -1.8
    if env.scenario in ('dad_kid_dartout', 'parked_car_occlusion') and mode in ('clean', 'near_miss'):
        # ASSUMPTION: a delayed sharp left swerve starting after ball curb-cross tests genuine late-reaction clearance;
        # why: avoid unrealistic pre-trigger creeping while keeping 0.35-0.75 m near-miss geometry;
        # drop when: matched public diagnostics establish a better reference path.
        entry = np.clip((x-40.8)/8.6, 0., 1.)
        exit = np.clip((x-63.)/11., 0., 1.)
        smooth = lambda t: t*t*(3.-2.*t)
        target += 2.45*(smooth(entry)-smooth(exit))
    speed = 11.4
    accel = np.clip((speed-vx)*1.4, -8., 3.)
    if mode == 'late_brake' and 51. < x < 63.:
        accel = -8.
    if mode == 'early_chaos':
        target += 2.*math.sin(env.data.time*2.)
    steer = np.clip(.32*(target-y)-1.45*yaw-.11*vy-.09*omega, -.45, .45)
    return np.array([steer/.45, accel/(8. if accel < 0. else 3.)], np.float32)


def load_controller(checkpoint_path):
    """Load a guarded SB3 checkpoint file or checkpoint directory on CPU."""
    path = Path(checkpoint_path).expanduser().resolve(strict=True)
    model_path = path/'model.zip' if path.is_dir() else path
    metadata_path = path/'metadata.json' if path.is_dir() else path.with_suffix('.json')
    meta = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    checksum = hashlib.sha256(model_path.read_bytes()).hexdigest()
    manifest_path = path/'manifest.json' if path.is_dir() else None
    if manifest_path is not None and manifest_path.exists():
        expected = json.loads(manifest_path.read_text()).get('model.zip')
        if expected is not None and expected != checksum:
            raise ValueError('Checkpoint checksum mismatch: model.zip')
    provenance = dict(kind='checkpoint', name=str(path), checkpoint_sha256=checksum)
    from stable_baselines3 import SAC, PPO, TD3, A2C, DDPG
    from stable_baselines3.common.save_util import load_from_zip_file
    data, _, _ = load_from_zip_file(model_path, device='cpu')
    schema = data.get('obs_schema_hash', meta.get('obs_schema_hash'))
    if schema != c.OBS_SCHEMA_HASH:
        raise ValueError('Checkpoint lacks matching V2P1_OBS_SCHEMA_HASH; retrain for v2.1 semantics')
    if data.get('v2p1_source_digest', meta.get('source_digest')) != c.source_digest():
        raise ValueError('Checkpoint source version mismatch; use a fresh v2.1 run')
    rewards = data.get('reward_config', meta.get('reward_config'))
    if rewards != asdict(c.RewardConfig.from_overrides()):
        raise ValueError('Checkpoint reward configuration mismatch; use a fresh v2.1 run')
    algo = meta.get('config', {}).get('algo')
    if algo is None:
        policy_module = data['policy_class'].__module__
        algo = next((name for name in ('sac', 'ppo', 'td3', 'a2c', 'ddpg') if name in policy_module.split('.')), None)
    classes = dict(sac=SAC, ppo=PPO, td3=TD3, a2c=A2C, ddpg=DDPG)
    if algo not in classes:
        raise ValueError(f'Checkpoint algorithm is not supported: {algo!r}')
    controller = classes[algo].load(model_path, device='cpu')
    if controller.observation_space.shape != (c.OBS_DIM,) or controller.action_space.shape != (2,):
        raise ValueError('Checkpoint observation/action dimensions do not match v2.1')
    return controller, provenance


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controller', required=True, help='reference or guarded SB3 checkpoint file/directory')
    parser.add_argument('--scenario', choices=c.SCENARIOS, default='living_street')
    parser.add_argument('--seed', type=int, default=6000)
    parser.add_argument('--difficulty', type=float, default=.55)
    parser.add_argument('--capture-hz', type=int, choices=(250, 500), default=500)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--mode', choices=('clean', 'late_brake', 'early_chaos', 'near_miss', 'straight'), default='clean')
    args = parser.parse_args(argv)
    c.assert_seed_allowed(args.seed)
    controller = None
    if args.controller == 'reference':
        provenance = dict(kind='scripted_reference', name='privileged geometric reference:'+args.mode, checkpoint_sha256=None)
    else:
        if args.mode != 'clean':
            parser.error('--mode diagnostics apply only to --controller reference')
        controller, provenance = load_controller(args.controller)
    env = UrbanStreetV2p1Env()
    try:
        obs, info = env.reset(seed=args.seed, options=dict(scenario=args.scenario, difficulty=args.difficulty,
                              capture_hz=args.capture_hz, record_trajectory=True, controller_provenance=provenance))
        terminated = truncated = False
        while not (terminated or truncated):
            action = reference_action(env, args.mode) if controller is None else controller.predict(obs, deterministic=True)[0]
            obs, reward, terminated, truncated, info = env.step(action)
        path = env.save_trajectory(args.out)
        print(json.dumps(dict(path=str(path), controller_provenance=provenance,
                              **{k: info[k] for k in ('goal_reached', 'ego_harm', 'npc_collision_count', 'recovery_ticks', 'min_clearance_m', 'time_s')}), sort_keys=True))
    finally:
        env.close()


if __name__ == '__main__':
    main()
