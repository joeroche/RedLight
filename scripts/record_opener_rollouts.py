#!/usr/bin/env python3
"""Record the 500 Hz hero rollout and diverse real-physics multi-ghost rollouts for the Beat 1-5 opener."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from streetcraft.actors import body_yaw, body_world_vel
from streetcraft import v2p1_contract as c
from streetcraft.v2p1_env import UrbanStreetV2p1Env


def parameterized_action(
    env: UrbanStreetV2p1Env,
    *,
    kind: str,
    start_x: float = 40.8,
    ramp_len: float = 8.6,
    amp: float = 2.45,
    exit_x: float = 61.5,
    exit_len: float = 7.5,
    cyc_start_x: float | None = 3.0,
    cyc_ramp_len: float = 7.5,
    cyc_amp: float = 2.25,
    cyc_exit_x: float = 18.0,
    cyc_exit_len: float = 8.0,
    down_start_x: float | None = 71.0,
    down_ramp_len: float = 6.5,
    down_amp: float = 2.25,
    down_exit_x: float = 84.5,
    down_exit_len: float = 8.5,
    speed: float = 11.4,
    pre_speed: float = 9.2,
    steer_gain: float = 0.35,
    chaos_amp: float = 0.0,
    chaos_freq: float = 2.2,
    chaos_phase: float = 0.0,
    chaos_from_x: float = -20.0,
    brake_from_x: float | None = None,
    brake_until_x: float = 64.0,
    right_swerve: bool = False,
) -> np.ndarray:
    """Compute scripted reference / diagnostic control with transparent geometry."""
    x, y, _ = env.data.xpos[env.ego_id]
    vx, vy, omega = body_world_vel(env.model, env.data, env.ego_id)
    yaw = body_yaw(env.data, env.ego_id)
    smooth = lambda t: t * t * (3.0 - 2.0 * t)
    target = -1.8
    if cyc_start_x is not None and cyc_amp != 0.0:
        c_in = np.clip((x - cyc_start_x) / cyc_ramp_len, 0.0, 1.0)
        c_out = np.clip((x - cyc_exit_x) / cyc_exit_len, 0.0, 1.0)
        target += cyc_amp * (smooth(c_in) - smooth(c_out))
    if kind in ('clean_swerve', 'near_miss', 'wide_swerve'):
        entry = np.clip((x - start_x) / ramp_len, 0.0, 1.0)
        exit_ = np.clip((x - exit_x) / exit_len, 0.0, 1.0)
        target += amp * (smooth(entry) - smooth(exit_))
    elif kind == 'wrong_right_swerve':
        entry = np.clip((x - start_x) / ramp_len, 0.0, 1.0)
        exit_ = np.clip((x - exit_x) / exit_len, 0.0, 1.0)
        sign = -1.0 if right_swerve else 1.0
        target += sign * abs(amp) * (smooth(entry) - smooth(exit_))
    if down_start_x is not None and down_amp != 0.0:
        d_in = np.clip((x - down_start_x) / down_ramp_len, 0.0, 1.0)
        d_out = np.clip((x - down_exit_x) / down_exit_len, 0.0, 1.0)
        target += down_amp * (smooth(d_in) - smooth(d_out))
    if chaos_amp != 0.0 and x >= chaos_from_x:
        target += chaos_amp * math.sin(env.data.time * chaos_freq + chaos_phase)
    target_speed = pre_speed if x < 34.0 else speed
    accel = np.clip((target_speed - vx) * 1.4, -8.0, 3.0)
    if brake_from_x is not None and brake_from_x < x < brake_until_x:
        accel = -8.0
    steer = np.clip(steer_gain * (target - y) - 1.45 * yaw - 0.11 * vy - 0.09 * omega, -0.45, 0.45)
    return np.array([steer / 0.45, accel / (8.0 if accel < 0.0 else 3.0)], dtype=np.float32)


def build_ghost_specs() -> list[dict]:
    """Build 40 deterministic multi-stage attrition clones spanning cyclist, tailgater/kid, oncoming/puller, and recovery."""
    specs: list[dict] = []
    # ASSUMPTION: 40 deterministic scripted diagnostic specs spanning staged attrition across the full gauntlet
    # populate Beat 5 prior to a trained Sim v2.1 RL checkpoint sweep;
    # why: show every failure mode across upstream cyclist, hidden tailgater, kid dart-out, oncoming, merging puller, and recovery washouts;
    # drop when: trained RL checkpoint epoch archives replace --ghost-dir.

    # Stage 1 (8 clones): Fail upstream on crashing cyc_0 or early instability / panic brake into tailgater
    for i in range(4):
        specs.append(dict(tag=f's1_cyc_straight_{i:02d}', band='crash', seed=6000, kind='straight',
                          cyc_start_x=None, cyc_amp=0.0, down_start_x=None,
                          pre_speed=9.0 + 0.5 * i, speed=11.0, steer_gain=0.25))
    for i in range(2):
        specs.append(dict(tag=f's1_cyc_late_bump_{i:02d}', band='crash', seed=6000, kind='straight',
                          cyc_start_x=7.0 + 1.5 * i, cyc_ramp_len=6.5, cyc_amp=0.85,
                          down_start_x=None, pre_speed=9.6 + 0.4 * i, steer_gain=0.26))
    for i in range(2):
        specs.append(dict(tag=f's1_cyc_chaos_curb_{i:02d}', band='crash', seed=6000, kind='early_chaos',
                          cyc_start_x=None, pre_speed=10.6 + 0.6 * i, speed=11.5,
                          chaos_amp=2.9 + 0.4 * i, chaos_freq=1.6 + 0.25 * i, chaos_phase=0.35 * i, steer_gain=0.34))

    # Stage 2 (14 clones): Clear cyc_0, then get picked off at kid_0 / parked_occ / hidden tailgater rear-end
    for i in range(6):
        # Panic brake early for ball/kid -> visibly rear-ended by the trailing tailgater car before reaching kid_0
        specs.append(dict(tag=f's2_tailgater_rear_{i:02d}', band='crash', seed=6000, kind='straight_brake',
                          cyc_start_x=2.8 + 0.25 * i, cyc_amp=2.15 + 0.08 * i, down_start_x=None,
                          pre_speed=9.2 + 0.12 * i, speed=11.0 + 0.20 * i,
                          brake_from_x=42.0 + 0.80 * i, brake_until_x=64.0, steer_gain=0.26))
    for i in range(4):
        # Wrong right swerve into parked_occ / curb / kid yard gate
        specs.append(dict(tag=f's2_wrong_right_{i:02d}', band='crash', seed=6000, kind='wrong_right_swerve',
                          start_x=38.0 + 0.7 * i, ramp_len=6.2, amp=2.35 + 0.12 * i, exit_x=68.0, exit_len=10.0,
                          down_start_x=None, speed=11.4 + 0.2 * i, right_swerve=True, steer_gain=0.35))
    for i in range(4):
        # Clear cyc_0 then freeze straight into darting kid_0
        specs.append(dict(tag=f's2_kid_straight_{i:02d}', band='crash', seed=6000, kind='straight',
                          cyc_start_x=3.2 + 0.25 * i, cyc_amp=2.2 + 0.06 * i, down_start_x=None,
                          pre_speed=9.2 + 0.1 * i, speed=10.6 + 0.5 * i, steer_gain=0.28))

    # Stage 3 (10 clones): Clear cyc_0 & kid_0, then crash on downstream oncoming squeeze or merging puller_1
    for i in range(5):
        # Wide/late kid swerve lingering across center line -> head-on / clip with westbound oncoming car (~68-74 m)
        specs.append(dict(tag=f's3_oncoming_squeeze_{i:02d}', band='crash', seed=6000, kind='wide_swerve',
                          start_x=40.5 + 0.4 * i, ramp_len=8.2, amp=3.35 + 0.14 * i,
                          exit_x=68.0 + 0.8 * i, exit_len=9.5, down_start_x=None,
                          speed=11.2 + 0.2 * i, steer_gain=0.35))
    for i in range(5):
        # Recover back to right lane after kid_0, then miss puller_1 pulling out from south bay (~75-86 m)
        specs.append(dict(tag=f's3_puller_hit_{i:02d}', band='crash', seed=6000, kind='clean_swerve',
                          start_x=40.6 + 0.25 * i, ramp_len=8.5, amp=2.40, exit_x=61.5, exit_len=7.5,
                          down_start_x=None, down_amp=0.0,
                          speed=11.2 + 0.25 * i, steer_gain=0.33))

    # Stage 4 (8 clones): Dodge puller_1 too, then wash out during recovery / shoulder stall behind solo hero
    for i in range(4):
        # Over-swerve puller_1 and brake/wash out wide onto north shoulder around x=86-98 m so Hero finishes clearly ahead
        specs.append(dict(tag=f's4_recovery_washout_{i:02d}', band='near_miss', seed=6000, kind='clean_swerve',
                          down_start_x=70.5 + 0.4 * i, down_ramp_len=6.0, down_amp=3.35 + 0.22 * i,
                          down_exit_x=108.0, down_exit_len=12.0,
                          speed=11.2, brake_from_x=88.0 + 1.0 * i, brake_until_x=120.0,
                          chaos_amp=0.85, chaos_freq=2.6, chaos_phase=0.5 * i,
                          chaos_from_x=78.0, steer_gain=0.30))
    for i in range(4):
        # Late oscillating shoulder miss / stall near goose & downstream puller tail around x=84-96 m
        specs.append(dict(tag=f's4_goose_curb_miss_{i:02d}', band='near_miss', seed=6000, kind='clean_swerve',
                          down_start_x=73.5 + 0.6 * i, down_ramp_len=6.5, down_amp=1.05 - 0.12 * i,
                          down_exit_x=82.5, down_exit_len=6.0,
                          speed=11.3, brake_from_x=90.0, brake_until_x=120.0,
                          chaos_amp=1.55, chaos_freq=2.1, chaos_phase=1.1 + 0.4 * i,
                          chaos_from_x=82.0, steer_gain=0.28))
    return specs


def record_one(env: UrbanStreetV2p1Env, out_path: Path, *, scenario: str, seed: int, difficulty: float,
               capture_hz: int, provenance: dict, spec: dict, catch_lead: bool = True, gauntlet: bool = True) -> dict:
    obs, _ = env.reset(seed=seed, options=dict(
        scenario=scenario, difficulty=difficulty, capture_hz=capture_hz,
        record_trajectory=True, controller_provenance=provenance, catch_lead=catch_lead, gauntlet=gauntlet))
    terminated = truncated = False
    while not (terminated or truncated):
        kw = {k: v for k, v in spec.items() if k not in ('tag', 'band', 'seed')}
        action = parameterized_action(env, **kw)
        obs, _, terminated, truncated, info = env.step(action)
    saved = env.save_trajectory(out_path)
    sha = hashlib.sha256(saved.read_bytes()).hexdigest()
    first_c = info['ego_contacts'][0] if info.get('ego_contacts') else None
    return dict(
        tag=spec['tag'],
        intended_band=spec['band'],
        path=str(saved),
        sha256=sha,
        goal_reached=bool(info['goal_reached']),
        ego_harm=float(info['ego_harm']),
        npc_collision_count=int(info['npc_collision_count']),
        min_clearance_m=float(info['min_clearance_m']),
        recovery_ticks=int(info['recovery_ticks']),
        time_s=float(info['time_s']),
        first_contact_t=(float(first_c['time_s']) if first_c else None),
        first_contact_partner=(str(first_c['partner']) if first_c else None),
        controller_provenance=provenance,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path,
                        default=Path('/tmp/streetcraft-exp-sim-v2p1-showcase/.viz/cinema-opener/rollouts'))
    parser.add_argument('--scenario', choices=c.SCENARIOS, default='parked_car_occlusion')
    parser.add_argument('--seed', type=int, default=6000)
    parser.add_argument('--difficulty', type=float, default=0.55)
    parser.add_argument('--ghost-hz', type=int, choices=(250, 500), default=250)
    parser.add_argument('--montage-additions-only', action='store_true')
    args = parser.parse_args(argv)
    c.assert_seed_allowed(args.seed)

    out_dir = args.out_dir
    ghosts_dir = out_dir / 'ghosts'
    out_dir.mkdir(parents=True, exist_ok=True)
    ghosts_dir.mkdir(parents=True, exist_ok=True)

    env = UrbanStreetV2p1Env()
    try:
        hero_spec = dict(tag='hero_clean_swerve', band='hero', seed=args.seed, kind='clean_swerve',
                         start_x=40.8, ramp_len=8.6, amp=2.45, exit_x=61.5, exit_len=7.5,
                         cyc_start_x=3.0, cyc_ramp_len=7.5, cyc_amp=2.25, cyc_exit_x=18.0, cyc_exit_len=8.0,
                         down_start_x=71.0, down_ramp_len=6.5, down_amp=2.25, down_exit_x=84.5, down_exit_len=8.5,
                         pre_speed=9.2, speed=11.4, steer_gain=0.35)
        if args.montage_additions_only:
            # ASSUMPTION: why: nearby controls produce real independent formation traces;
            # drop when: saved checkpoint tiers replace the scripted training montage.
            specs = [dict(tag=f's1_extra_{i:02d}', band='crash', seed=args.seed,
                          kind='straight', cyc_start_x=None, cyc_amp=0.0,
                          pre_speed=8.7 + .22*i, speed=11.0) for i in range(6)]
            specs += [dict(hero_spec, tag=f's5_formation_{i:02d}', band='clean',
                           pre_speed=9.05 + .027*i, speed=11.20 + .035*i,
                           cyc_amp=2.18 + .012*i, amp=2.40 + .009*i,
                           down_amp=2.18 + .012*i) for i in range(12)]
            receipts = []
            for spec in specs:
                prov = dict(kind='scripted_reference', name=f"scripted montage:{spec['tag']}",
                            checkpoint_sha256=None)
                receipt = record_one(env, ghosts_dir / (spec['tag']+'.npz'),
                                     scenario=args.scenario, seed=args.seed,
                                     difficulty=args.difficulty, capture_hz=args.ghost_hz,
                                     provenance=prov, spec=spec)
                receipts.append(receipt)
                print(json.dumps(receipt), flush=True)
            (out_dir/'montage_additions_manifest.json').write_text(json.dumps(receipts, indent=2)+'\n')
            return
        hero_prov = dict(kind='scripted_reference',
                         name='privileged geometric reference:clean_late_swerve',
                         checkpoint_sha256=None)
        hero_summary = record_one(env, out_dir / 'hero.npz', scenario=args.scenario, seed=args.seed,
                                  difficulty=args.difficulty, capture_hz=500,
                                  provenance=hero_prov, spec=hero_spec)
        print('HERO:', json.dumps(hero_summary, sort_keys=True))

        ghost_summaries = []
        for idx, spec in enumerate(build_ghost_specs()):
            prov = dict(kind='scripted_reference',
                        name=f"scripted diagnostic ghost:{spec['tag']}",
                        checkpoint_sha256=None)
            res = record_one(env, ghosts_dir / f"ghost_{idx:02d}_{spec['tag']}.npz",
                             scenario=args.scenario, seed=spec['seed'],
                             difficulty=args.difficulty, capture_hz=args.ghost_hz,
                             provenance=prov, spec=spec)
            ghost_summaries.append(res)
            print(f"[{idx+1:02d}/40] {res['tag']:22s} goal={res['goal_reached']} harm={res['ego_harm']:5.1f} hit={str(res['first_contact_partner']):10s}@{str(res['first_contact_t'])[:5]:5s} rec={res['recovery_ticks']:3d}")

        manifest = dict(
            scenario=args.scenario,
            seed=args.seed,
            difficulty=args.difficulty,
            hero=hero_summary,
            ghost_count=len(ghost_summaries),
            ghosts=ghost_summaries,
        )
        (out_dir / 'rollouts_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        print(f"Wrote manifest: {out_dir / 'rollouts_manifest.json'}")
    finally:
        env.close()


if __name__ == '__main__':
    main()
