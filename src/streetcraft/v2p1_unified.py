"""Unified continuous-difficulty wrapper and safe target decoder for Sim v2.1.

Keeps the frozen base source intact. Wrapper semantics bind signal legality and
effective base rewards, so changed wrapper semantics require fresh training.
Policy observations and target decoding remain unchanged.
"""
from __future__ import annotations

import math
import hashlib
import json
from pathlib import Path
from copy import deepcopy
from dataclasses import asdict
import gymnasium as gym
import numpy as np

from streetcraft import v2p1_contract as c
from streetcraft.v2p1_legality import SignalAccountedNativeEnv, apply_legality

# Historical replication only. The default mapping must never branch on this limit.
# ASSUMPTION: legacy split at 0.30; why: reproduce archived showcase resets;
# drop when: historical replication is no longer required.
LEGACY_LOW_DIFFICULTY_CEILING = 0.30
UNIFIED_QUANTILES = (0.10, 0.25, 0.45, 0.65, 0.85, 1.00)

# ASSUMPTION: -0.50 reward/s for avoidable open-road stalls (speed < 0.5 m/s without red light/blocker);
# why: eliminate 57 s mid-street timeouts while keeping lawful red-light waiting strictly cheaper than crashing;
# drop when: native v2.2 reward shaping replaces this wrapper.
OPEN_ROAD_STALL_COST_PER_S = 0.50
STALL_SPEED_MPS = 0.50


def wrapper_manifest(kind: str, *, effective_base_reward, **config) -> dict:
    """Additive guard: the frozen base digest does not cover these wrappers."""
    sources = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
               for name in ('v2p1_unified.py', 'v2p2_triage.py', 'v2p1_legality.py')}
    facts = dict(kind=kind, base_source_digest=c.source_digest(),
                 obs_schema_hash=c.OBS_SCHEMA_HASH, sources=sources, config=config,
                 effective_base_reward=asdict(effective_base_reward))
    facts['semantics_hash'] = hashlib.sha256(json.dumps(facts, sort_keys=True).encode()).hexdigest()
    return facts


def assert_reward_bound(wrapper):
    if asdict(wrapper.env.reward_config) != wrapper.semantics.get('effective_base_reward'):
        raise ValueError('Wrapper semantics mismatch: effective base reward changed; fresh training required')


def lawful_wait_reason(obs: np.ndarray, *, ego_x: float, signal_entries=None) -> str | None:
    frame = obs[-c.OBS_FRAME_DIM:]
    if signal_entries is not None and signal_entries.red_wait():
        return 'red'
    slots = frame[24:].reshape(c.ACTOR_SLOT_COUNT, 14)
    for spec, slot in zip(c.ACTOR_SLOTS, slots):
        if slot[0] < 0.5 or slot[1] < 0.5:
            continue
        dx, dy = float(slot[2])*70.0, float(slot[3])*70.0
        half_width = abs(float(slot[6]))*float(slot[9])*3.0 + abs(float(slot[7]))*float(slot[8])*5.0
        # ASSUMPTION: 16.5 m queue lookahead, 0.9 m ego half-width, 2 s crossing preview;
        # why: waive occupied/crossing paths, not nearby off-path or receding traffic;
        # drop when: matched public headway and hazard witnesses calibrate a better envelope.
        if not 0.5 < dx < 16.5:
            continue
        occupied = abs(dy) < 0.9 + half_width
        if slot[11] > 0.5:
            future_dy = dy + 2.0*float(slot[5])*25.0
            if occupied or (dy*future_dy <= 0 and abs(float(slot[4])*25.0)*2.0 < 16.5):
                return 'hazard'
        if occupied and (slot[13] > 0.5 or (slot[12] > 0.5 and slot[4]*25.0 < STALL_SPEED_MPS)):
            return 'queue'
        # Animals have no type bit in the observation; retain an occupied-path exemption.
        if occupied and spec.actor_type == c.ActorType.ANIMAL:
            return 'hazard'
    return None


def finalize_transition(wrapper, reward, term, trunc, info, parts):
    """Keep Gym, reward diagnostics, and the opt-in numeric recorder consistent."""
    wrapper._episode_return += float(reward)
    info = dict(info, reward_parts=parts, base_episode_return=info['episode_return'],
                episode_return=wrapper._episode_return,
                wrapper_semantics_hash=wrapper.semantics['semantics_hash'])
    if wrapper.env.recorder is not None:
        wrapper.env.recorder.policy[-1].update(rewards=float(reward), terminated=bool(term), truncated=bool(trunc))
    return info


def unified_reset_options(difficulty: float, *, record_trajectory: bool = False) -> dict:
    """Use the native full street at every difficulty, preserving keyed draws.

    Native numeric parameter ranges interpolate with difficulty. Native seeded
    actor-presence/intent decisions remain discrete; this is not a claim that
    every trajectory or measured success rate is smooth or monotonic.
    """
    if not math.isfinite(difficulty):
        raise ValueError('difficulty must be finite')
    # HARD LIMIT: public slider domain [0, 1]; why: native parameter contract;
    # drop when: requirement changes.
    d = float(np.clip(difficulty, 0.0, 1.0))
    # HARD LIMIT: one native scenario and spawn regime across the entire slider;
    # why: a mode switch confounds difficulty with different scenes and starts;
    # drop when: requirement changes.
    return dict(difficulty=d, scenario='living_street', catch_lead=False,
                gauntlet=False, record_trajectory=bool(record_trajectory))


def legacy_split_reset_options(difficulty: float, *, record_trajectory: bool = False) -> dict:
    """Explicit historical split mapping; never used by default unified resets."""
    if not math.isfinite(difficulty):
        raise ValueError('difficulty must be finite')
    d = float(np.clip(difficulty, 0.0, 1.0))
    if d <= LEGACY_LOW_DIFFICULTY_CEILING:
        return dict(
            difficulty=d,
            scenario='parked_car_occlusion',
            catch_lead=True,
            gauntlet=True,
            record_trajectory=bool(record_trajectory),
        )
    return dict(
        difficulty=d,
        scenario='living_street',
        catch_lead=False,
        gauntlet=False,
        record_trajectory=bool(record_trajectory),
    )


def safe_decode_targets(observation: np.ndarray, action: np.ndarray) -> np.ndarray:
    """Bounded causal target decoder keeping lateral target inside drivable lanes.

    Maps action[0] in [-1, 1] to [-1.55, +3.60] m relative to right-lane center (y=-1.8),
    preventing blind targets inside right-shoulder parked cars (y=-4.5 m).
    """
    action = np.asarray(action, dtype=np.float32)
    if action.shape != (2,) or not np.isfinite(action).all():
        raise ValueError('action must be finite with shape (2,)')
    current = np.asarray(observation, dtype=np.float32)[-c.OBS_FRAME_DIM:]
    u, v = float(current[0]) * 25.0, float(current[1]) * 25.0
    cs, sn = float(current[5]), float(current[6])
    vx, vy = cs * u - sn * v, sn * u + cs * v
    yawrate = float(current[2]) * 5.0
    heading = math.atan2(sn, cs)
    # ASSUMPTION: asymmetric [-1.55, +3.60] m keeps target inside (-3.35, +1.80) m road bounds;
    # why: raw +/-4.5 m drove target SAC straight into parked_r_1 at y=-4.5 m;
    # drop when: trained target policies include explicit static clearance constraints.
    a0 = float(np.clip(action[0], -1.0, 1.0))
    lane_offset = 1.55 * a0 if a0 < 0.0 else 3.60 * a0
    lane_error = float(current[7]) * 70.0 + lane_offset
    heading_target = math.atan2(1.2 * lane_error, max(abs(vx), 3.0))
    steering = np.clip(1.15 * (heading_target - heading) - 0.16 * yawrate - 0.025 * vy, -0.45, 0.45) / 0.45
    acceleration = 1.3 * (8.0 * (float(np.clip(action[1], -1.0, 1.0)) + 1.0) - vx)
    longitudinal = np.clip(acceleration / (8.0 if acceleration < 0.0 else 3.0), -1.0, 1.0)
    return np.array([steering, longitudinal], dtype=np.float32)


class UnifiedDifficultyV2p1Env(gym.Wrapper):
    """Unified continuous-difficulty wrapper with lawful-wait-exempt stall shaping."""

    def __init__(self, *, rank: int = 0, n_envs: int = 1, record_trajectory: bool = False,
                 use_safe_targets: bool = False, stall_cost_per_s: float = OPEN_ROAD_STALL_COST_PER_S,
                 reward_config=None):
        super().__init__(SignalAccountedNativeEnv(record_trajectory=record_trajectory, reward_config=reward_config))
        self.rank = int(rank)
        self.n_envs = max(1, int(n_envs))
        self.use_safe_targets = bool(use_safe_targets)
        self.stall_cost_per_s = float(stall_cost_per_s)
        if not math.isfinite(self.stall_cost_per_s) or self.stall_cost_per_s < 0:
            raise ValueError('stall_cost_per_s must be finite and nonnegative')
        self.episode_index = 0
        self.last_obs = None
        self.lawful_red_wait_s = 0.0
        self.open_road_stall_s = 0.0
        self.lawful_wait_s = 0.0
        self._episode_return = 0.0
        self.semantics = wrapper_manifest(type(self).__name__, effective_base_reward=self.env.reward_config, use_safe_targets=self.use_safe_targets,
                                          stall_cost_per_s=self.stall_cost_per_s)

    def assert_compatible(self, manifest):
        assert_reward_bound(self)
        if manifest != self.semantics:
            raise ValueError('Wrapper semantics mismatch; fresh training/replay required')

    def reset(self, *, seed=None, options=None):
        assert_reward_bound(self)
        if options is None:
            if seed is None:
                gidx = self.rank + self.n_envs * self.episode_index
                self.episode_index += 1
                seed = 10000 + gidx
            else:
                # Explicit Gym seeds must reproduce difficulty as well as actor draws.
                gidx = int(seed)
            d = UNIFIED_QUANTILES[gidx % len(UNIFIED_QUANTILES)]
            options = unified_reset_options(d, record_trajectory=self.env.record_trajectory)
        elif 'scenario' not in options and 'difficulty' in options:
            options = dict(unified_reset_options(float(options['difficulty']),
                           record_trajectory=self.env.record_trajectory), **options)
        obs, info = self.env.reset(seed=seed, options=options)
        self.last_obs = obs
        self.lawful_red_wait_s = 0.0
        self.open_road_stall_s = 0.0
        self.lawful_wait_s = 0.0
        self._episode_return = 0.0
        return obs, dict(info, wrapper_semantics=deepcopy(self.semantics))

    def _is_lawfully_waiting(self, obs: np.ndarray) -> bool:
        return lawful_wait_reason(obs, ego_x=float(self.env.data.xpos[self.env.ego_id, 0]), signal_entries=self.env.signal_entries) is not None

    # -------------------------------------------------------------------------
    # VS CODE WALKTHROUGH: UNIFIED WRAPPER REWARD SHAPING (PPO & SAC BENCHMARK)
    # -------------------------------------------------------------------------
    # Applied identically on top of UrbanStreetV2p1Env for both PPO and SAC:
    #   1) Lawful wait exemption: if stopped for a red signal, queue, or crossing hazard,
    #      refund base junction_stall so waiting lawfully is strictly cheaper than crashing.
    #   2) Avoidable open-road stall penalty: if speed < 0.5 m/s OUTSIDE lawful waits
    #      (and outside the already-charged junction box), subtract -0.50/s to cure 57 s stalls.
    #   3) Signal legality guard (apply_legality): running a red light revokes the +20.0 clear reward.
    def step(self, action):
        assert_reward_bound(self)
        cmd = safe_decode_targets(self.last_obs, action) if self.use_safe_targets else np.asarray(action, np.float32)
        obs, reward, term, trunc, info = self.env.step(cmd)
        dt = float(info.get('elapsed_dt', 0.05))
        parts = dict(info['reward_parts'], open_road_stall=0.0)
        reason = lawful_wait_reason(obs, ego_x=float(info['ego_x']), signal_entries=self.env.signal_entries)
        # A lateral skid is motion, not a stopped-car stall. Both components
        # are current causal ego sensors; their clipping cannot affect this low-speed test.
        speed = math.hypot(float(obs[-c.OBS_FRAME_DIM])*25.0, float(obs[-c.OBS_FRAME_DIM+1])*25.0)
        if speed < STALL_SPEED_MPS and not info.get('settling', False):
            if reason:
                self.lawful_wait_s += dt
                self.lawful_red_wait_s += dt if reason == 'red' else 0.0
                # Base junction exemptions omit some queue actors; a visible lawful
                # wait must not be charged merely because it lies inside the box.
                reward -= parts['junction_stall']
                parts['junction_stall'] = 0.0
            else:
                self.open_road_stall_s += dt
                ego_x = float(info.get('ego_x', 0.0))
                # Avoid double-counting inside junction box (28 < x < 42 already charged by v2p1_env).
                if not (28.0 < ego_x < 42.0):
                    reward -= self.stall_cost_per_s * dt
                    parts['open_road_stall'] = -self.stall_cost_per_s * dt
        self.last_obs = obs
        reward = apply_legality(self, reward, info, parts, term=term, trunc=trunc,
                                wait_reason=reason if speed < STALL_SPEED_MPS else None)
        info = finalize_transition(self, reward, term, trunc, info, parts)
        if self.env.recorder is not None and self.use_safe_targets:
            self.env.recorder.policy[-1]['actions'] = np.asarray(action, np.float32).copy()
        info['wait_reason'] = reason if speed < STALL_SPEED_MPS else None
        info['lawful_wait_s'] = self.lawful_wait_s
        info['lawful_red_wait_s'] = self.lawful_red_wait_s
        info['open_road_stall_s'] = self.open_road_stall_s
        return obs, float(reward), bool(term), bool(trunc), info

    def save_trajectory(self, path, metadata=None):
        assert_reward_bound(self)
        return self.env.save_trajectory(path, metadata=dict(metadata or {}, wrapper_semantics=self.semantics,
                                                            wrapper_episode_return=self._episode_return))
