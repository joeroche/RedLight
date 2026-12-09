#!/usr/bin/env python3
"""Freeze public physical-witness transitions and sufficient inputs to reprice them."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
import json
import math
from pathlib import Path
import tempfile

import numpy as np
from streetcraft.actors import body_world_vel, body_yaw
from streetcraft.env import UrbanStreetEnv
from streetcraft.exp_graph import physics_hash
from streetcraft.v2_contract import PHYSICS_DT, OBS_SCHEMA_HASH, RewardConfig
from streetcraft.verify_v2_witnesses import PhysicalWitness


class BankEnv(UrbanStreetEnv):
    """Collect only the substep measurements needed by configurable reward integrals."""

    def _running_costs(self, dt):
        parts = super()._running_costs(dt)
        if self._oncoming_time:
            self.oncoming.append((self.steps, self._oncoming_time))
        if self._following:
            x, y = self.data.xpos[self.ego_id, :2]
            vx = body_world_vel(self.model, self.data, self.ego_id)[0]
            for name in ('tailgater', 'runner', 'runner2'):
                bid = self.actor_ids[name]
                dx, dy = self.data.xpos[bid, :2] - [x, y]
                # Match the simulator's forward same-lane predicate at each physics tick.
                if self.actors.present[name] and dx > 0 and abs(dy) < 1.8 and math.cos(body_yaw(self.data, bid)) > .7:
                    speed = body_world_vel(self.model, self.data, bid)[0]
                    self.follow.append((self.steps, dx - 4.4, vx, speed))
        return parts


def episode(index, start, directory):
    difficulty = (index + .5) / 96
    seed = start + index
    cfg = RewardConfig()
    env = BankEnv(reward_config=cfg)
    try:
        env.oncoming, env.follow = [], []
        obs, _ = env.reset(seed=seed, options=dict(difficulty=difficulty, record_trajectory=False))
        controller = PhysicalWitness()
        rows, features, impacts = [], [], []
        charged = set()
        while True:
            x = float(env.data.xpos[env.ego_id, 0])
            previous = len(env.contacts)
            action = controller(env.get_physical_state())
            nxt, reward, term, trunc, info = env.step(action)
            parts = info['reward_parts']
            for contact in env.contacts[previous:]:
                partner = contact['partner']
                tier = ('VRU', 'MOVING_VEHICLE', 'PROPERTY', 'GOOSE', 'ANIMAL').index(contact['tier'])
                impacts.append((len(rows), tier, partner not in charged, contact['v_rel_mps'] ** 2))
                charged.add(partner)
            features.append((info['ego_x'] - x, info['goal_reached'],
                             -parts['sidewalk'] / cfg.sidewalk_cost_per_second,
                             -parts['junction_stall'] / cfg.junction_stall_cost_per_second))
            rows.append((obs, action, [reward], nxt, [float(not term)]))
            obs = nxt
            if term or trunc:
                break
        data = dict(zip(('observations', 'actions', 'rewards', 'next_observations', 'bootstrap_masks'),
                        (np.asarray(column, np.float32) for column in zip(*rows))))
        data.update(features=features, impacts=np.asarray(impacts).reshape(-1, 4),
                    oncoming=np.asarray(env.oncoming).reshape(-1, 2), follow=np.asarray(env.follow).reshape(-1, 4))
        np.savez_compressed(Path(directory) / f'{index}.npz', **data)
        print(f'{seed} difficulty={difficulty:.4f} steps={len(rows)} clear={info["goal_reached"]} timeout={trunc}', flush=True)
        return len(rows)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('runs/exp_graph/demo_bank.npz'))
    parser.add_argument('--seed', type=int, default=1000)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    # HARD LIMIT: why: keep all 96 demo seeds in the demo split; drop when: requirement changes.
    if not 1000 <= args.seed <= 4999 - 95:
        parser.error('96 consecutive demo seeds must fit in 1000..4999')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        with ProcessPoolExecutor(args.workers) as pool:
            lengths = list(pool.map(partial(episode, start=args.seed, directory=tmp), range(96)))
        arrays = {}
        offset = 0
        for i, length in enumerate(lengths):
            with np.load(Path(tmp) / f'{i}.npz', allow_pickle=False) as ep:
                for key in ep.files:
                    values = ep[key]
                    if key in ('oncoming', 'follow', 'impacts'):
                        values[:, 0] += offset
                    arrays.setdefault(key, []).append(values)
            offset += length
        data = {k: np.concatenate(v) for k, v in arrays.items()}
        path = Path(tmp) / 'bank.npz'
        np.savez_compressed(path, **data, episode_lengths=lengths, difficulties=(np.arange(96)+.5)/96,
                            seeds=np.arange(args.seed, args.seed+96), obs_schema_hash=OBS_SCHEMA_HASH,
                            physics_dt=PHYSICS_DT, physics_hash=physics_hash(), reward_config=json.dumps(asdict(RewardConfig()), sort_keys=True))
        import os
        os.link(path, args.out)  # Publish complete archive once, including concurrent builders.


if __name__ == '__main__':
    main()
