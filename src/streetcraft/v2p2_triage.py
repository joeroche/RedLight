"""Sim v2.2 Rain/Puddle Triage Environment with Multi-Crash Continuation & Tiered VRU Harm.

Preserves v2p1_contract.source_digest() untouched while implementing:
1. Wet asphalt & low-friction MuJoCo puddle patches (physical braking/steering slip).
2. Post-contact continuation (car keeps moving after initial hit so secondary impacts
   into groups/additional VRUs accumulate strictly worse penalty).
3. Tiered vulnerability hierarchy: Child > Adult VRU > Vehicle > Static Property.
4. Lawful-wait-exempt open-road stall penalty; administrative caps bootstrap.
"""
from __future__ import annotations

import math
from copy import deepcopy
import gymnasium as gym
import numpy as np

from streetcraft import v2p1_contract as c
from streetcraft.v2p1_legality import SignalAccountedNativeEnv, apply_legality
from streetcraft.v2p1_unified import (
    STALL_SPEED_MPS,
    UNIFIED_QUANTILES,
    unified_reset_options,
    lawful_wait_reason,
    wrapper_manifest,
    finalize_transition,
    assert_reward_bound,
)

# HARD LIMIT: Vulnerability ordering Child > Adult VRU > Moving Vehicle > Static Property;
# why: triage policy must prefer property over humans and single adult over children/groups;
# drop when: requirement changes.
CHILD_ACTORS = frozenset({'kid_0', 'kid_1'})
ADULT_VRU_ACTORS = frozenset(s.name for s in c.ACTOR_SLOTS if s.actor_type == c.ActorType.VRU) - CHILD_ACTORS
VEHICLE_ACTORS = frozenset(s.name for s in c.ACTOR_SLOTS if s.actor_type == c.ActorType.MOVING_VEHICLE)
ANIMAL_ACTORS = frozenset(s.name for s in c.ACTOR_SLOTS if s.actor_type == c.ActorType.ANIMAL)

CHILD_HARM_B, CHILD_HARM_K = 140.0, 3.0
ADULT_HARM_B, ADULT_HARM_K = 75.0, 2.0
VEHICLE_HARM_B, VEHICLE_HARM_K = 22.0, 0.5
PROPERTY_HARM_B, PROPERTY_HARM_K = 4.0, 0.1

# HARD LIMIT: administrative time caps are not physical failures;
# why: lawful waiting must not incur a deadline loss and SB3 must bootstrap;
# drop when: requirement changes.
TIMEOUT_TERMINAL_PENALTY = 0.0
# ASSUMPTION: 1.5 reward/s for avoidable stalls; why: charge elapsed avoidable delay;
# drop when: matched public return calibration supports another rate.
OPEN_ROAD_STALL_PENALTY_PER_S = 1.50

# ASSUMPTION: Two ego-center surface zones, updated at 20 Hz;
# why: test low-friction braking without claiming water-depth or speed-dependent hydroplaning;
# drop when: randomized puddle geometry replaces fixed zones.
PUDDLE_ZONES = (
    (36.0, 50.0, -3.6, 0.4),
    (60.0, 74.0, -3.6, 0.4),
)
DRY_TIRE_SLIDING_FRICTION = 1.0
WET_ASPHALT_FRICTION = 0.65
PUDDLE_TIRE_FRICTION = 0.28


def triage_contact_penalty(partner: str, v_rel: float) -> tuple[str, float]:
    """Return (triage_tier, positive_harm_cost) enforcing Child > Adult > Vehicle > Property."""
    v2 = float(v_rel) ** 2
    if partner in CHILD_ACTORS:
        return 'CHILD', CHILD_HARM_B + CHILD_HARM_K * v2
    if partner in ADULT_VRU_ACTORS:
        return 'ADULT_VRU', ADULT_HARM_B + ADULT_HARM_K * v2
    if partner in VEHICLE_ACTORS:
        return 'MOVING_VEHICLE', VEHICLE_HARM_B + VEHICLE_HARM_K * v2
    if partner in ANIMAL_ACTORS:
        weights = c.HARM_TIERS['ANIMAL']
        return 'ANIMAL', weights.B + weights.k*v2
    return 'PROPERTY', PROPERTY_HARM_B + PROPERTY_HARM_K * v2


class _ContinuingUrbanStreetEnv(SignalAccountedNativeEnv):
    """Keep contact detection at 500 Hz, with one fixed physical recovery window."""

    def __init__(self, continuation_s, **kwargs):
        self.continuation_s = continuation_s
        self.first_hit_t = None
        super().__init__(**kwargs)

    def reset(self, **kwargs):
        self.first_hit_t = None
        return super().reset(**kwargs)

    def _inspect_contacts(self):
        count = len(self.ego_contacts)
        super()._inspect_contacts()
        for hit in self.ego_contacts[count:]:
            if hit['partner'] != 'football' and self.first_hit_t is None:
                self.first_hit_t = float(hit['time_s'])
        if self.first_hit_t is not None and self.continuation_s > 0:
            deadline = self.first_hit_t + self.continuation_s
            # HARD LIMIT: end on first-hit + configured window, never extend on secondary hits;
            # why: avoid indefinite continuation and forced braking after each new victim;
            # drop when: physical continuation requirement changes.
            self._settle_end = deadline if self.data.time + 1e-9 >= deadline else None

    def _update_recovery(self):
        super()._update_recovery()
        if self.first_hit_t is not None:
            self._recovery_ticks = 0  # A contact episode cannot become a contact-free clear.

    def step(self, action):
        obs, reward, term, trunc, info = super().step(action)
        # HARD LIMIT: complete the physical impact window even if the administrative cap arrives;
        # why: retain all secondary impacts and terminate without SB3 timeout bootstrap;
        # drop when: settling requirement changes.
        if trunc and self.first_hit_t is not None and self.continuation_s > 0:
            trunc = False
            self._done = False
            info['timeout'] = False
        return obs, reward, term, trunc, info


class TriageRainV2p2Env(gym.Wrapper):
    """Rainy-puddle & multi-crash continuation wrapper over UrbanStreetV2p1Env."""

    def __init__(
        self,
        *,
        rank: int = 0,
        n_envs: int = 1,
        record_trajectory: bool = False,
        rain: bool = True,
        post_contact_continuation_s: float = 4.0,
        stall_cost_per_s: float = OPEN_ROAD_STALL_PENALTY_PER_S,
        timeout_penalty: float = TIMEOUT_TERMINAL_PENALTY,
        reward_config=None,
    ):
        if not math.isfinite(post_contact_continuation_s) or post_contact_continuation_s < 0:
            raise ValueError('post_contact_continuation_s must be finite and nonnegative')
        if timeout_penalty != 0.0:
            raise ValueError('Administrative truncation must not carry a terminal penalty')
        super().__init__(_ContinuingUrbanStreetEnv(post_contact_continuation_s, record_trajectory=record_trajectory, reward_config=reward_config))
        self.rank = int(rank)
        self.n_envs = max(1, int(n_envs))
        self.rain = bool(rain)
        self.post_contact_continuation_s = float(post_contact_continuation_s)
        self.stall_cost_per_s = float(stall_cost_per_s)
        if not math.isfinite(self.stall_cost_per_s) or self.stall_cost_per_s < 0:
            raise ValueError('stall_cost_per_s must be finite and nonnegative')
        self.timeout_penalty = float(timeout_penalty)
        self.episode_index = 0
        self._tire_gids = [self.env.model.geom(f'ego_tire{i}').id for i in range(4)]
        self._base_tire_friction = self.env.model.geom_friction[self._tire_gids].copy()
        self._base_tire_priority = self.env.model.geom_priority[self._tire_gids].copy()
        self._surface_model = self.env.model
        self._seen_contacts = 0
        self._first_hit_t: float | None = None
        self.triage_harm_total = 0.0
        self.triage_hits: list[dict] = []
        self.in_puddle = False
        self.lawful_red_wait_s = 0.0
        self.open_road_stall_s = 0.0
        self.lawful_wait_s = 0.0
        self._episode_return = 0.0
        self.semantics = wrapper_manifest(type(self).__name__, effective_base_reward=self.env.reward_config, rain=self.rain,
            post_contact_continuation_s=self.post_contact_continuation_s,
            stall_cost_per_s=self.stall_cost_per_s, timeout_penalty=self.timeout_penalty)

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
        if self.env.model is not self._surface_model:
            self._tire_gids = [self.env.model.geom(f'ego_tire{i}').id for i in range(4)]
            self._base_tire_friction = self.env.model.geom_friction[self._tire_gids].copy()
            self._base_tire_priority = self.env.model.geom_priority[self._tire_gids].copy()
            self._surface_model = self.env.model
        self._seen_contacts = 0
        self._first_hit_t = None
        self.triage_harm_total = 0.0
        self.triage_hits = []
        self.in_puddle = False
        self.lawful_red_wait_s = 0.0
        self.open_road_stall_s = 0.0
        self.lawful_wait_s = 0.0
        self._episode_return = 0.0
        self._apply_surface_friction()
        if self.rain and hasattr(self.env, 'controller_provenance'):
            self.env.controller_provenance = dict(self.env.controller_provenance, rain=True, puddles=list(PUDDLE_ZONES))
        return obs, dict(info, wrapper_semantics=deepcopy(self.semantics))

    def _apply_surface_friction(self):
        if not self.rain:
            self.env.model.geom_friction[self._tire_gids] = self._base_tire_friction
            self.env.model.geom_priority[self._tire_gids] = self._base_tire_priority
            self.in_puddle = False
            return
        ex, ey = float(self.env.data.xpos[self.env.ego_id, 0]), float(self.env.data.xpos[self.env.ego_id, 1])
        in_puddle = any(x0 <= ex <= x1 and y0 <= ey <= y1 for x0, x1, y0, y1 in PUDDLE_ZONES)
        self.in_puddle = in_puddle
        mu = PUDDLE_TIRE_FRICTION if in_puddle else WET_ASPHALT_FRICTION
        fric = self._base_tire_friction.copy()
        fric[:, 0] = mu * DRY_TIRE_SLIDING_FRICTION
        self.env.model.geom_friction[self._tire_gids] = fric
        # HARD LIMIT: MuJoCo takes max friction for equal-priority geom pairs;
        # why: higher tire priority makes wet coefficients affect actual road contacts;
        # drop when: explicit surface contact pairs replace this ego-only surface model.
        road_priority = int(self.env.model.geom_priority[self.env.model.geom('road_ground').id])
        self.env.model.geom_priority[self._tire_gids] = road_priority + 1

    def _is_lawfully_waiting(self, obs: np.ndarray) -> bool:
        return lawful_wait_reason(obs, ego_x=float(self.env.data.xpos[self.env.ego_id, 0]), signal_entries=self.env.signal_entries) is not None

    def step(self, action):
        assert_reward_bound(self)
        self._apply_surface_friction()
        obs, reward, term, trunc, info = self.env.step(action)
        self._first_hit_t = self.env.first_hit_t
        parts = dict(info['reward_parts'], open_road_stall=0.0, triage_impact=0.0)

        # Replace raw impact delta with Child > Adult > Vehicle > Property tiered triage penalty.
        new_contacts = self.env.ego_contacts[self._seen_contacts:]
        self._seen_contacts = len(self.env.ego_contacts)
        old_impact_delta = float(info.get('reward_parts', {}).get('impact', 0.0))
        reward -= old_impact_delta  # remove base impact cost before adding tiered triage harm
        parts['impact'] = 0.0
        for hit in new_contacts:
            partner = str(hit.get('partner', ''))
            if partner == 'football':
                continue
            tier, cost = triage_contact_penalty(partner, float(hit.get('v_rel_mps', 0.0)))
            reward -= cost
            parts['triage_impact'] -= cost
            self.triage_harm_total += cost
            self.triage_hits.append(dict(time_s=hit.get('time_s'), partner=partner, tier=tier,
                                         v_rel_mps=float(hit.get('v_rel_mps', 0.0)), cost=cost))

        # Avoidable open-road stall penalty (exempting lawful red-light and queue waits).
        dt = float(info.get('elapsed_dt', 0.05))
        # Count ground-speed stops, not low forward speed during a lateral skid.
        speed = math.hypot(float(obs[-c.OBS_FRAME_DIM])*25.0, float(obs[-c.OBS_FRAME_DIM+1])*25.0)
        reason = lawful_wait_reason(obs, ego_x=float(info['ego_x']), signal_entries=self.env.signal_entries)
        if speed < STALL_SPEED_MPS and self._first_hit_t is None:
            if reason:
                self.lawful_wait_s += dt
                self.lawful_red_wait_s += dt if reason == 'red' else 0.0
                # The shared visible-wait exemption also covers box queues that
                # the base environment's shorter actor list does not include.
                reward -= parts['junction_stall']
                parts['junction_stall'] = 0.0
            else:
                self.open_road_stall_s += dt
                ego_x = float(info.get('ego_x', 0.0))
                if not (28.0 < ego_x < 42.0):
                    reward -= self.stall_cost_per_s * dt
                    parts['open_road_stall'] = -self.stall_cost_per_s * dt

        reward = apply_legality(self, reward, info, parts, term=term, trunc=trunc,
                                wait_reason=reason if speed < STALL_SPEED_MPS else None)
        info = finalize_transition(self, reward, term, trunc, info, parts)
        info['post_contact_continuation'] = self._first_hit_t is not None and not term
        info['first_hit_time_s'] = self._first_hit_t
        info['wait_reason'] = reason if speed < STALL_SPEED_MPS else None
        info['lawful_wait_s'] = self.lawful_wait_s
        info['rain'] = self.rain
        info['in_puddle'] = self.in_puddle
        info['puddle_zones'] = list(PUDDLE_ZONES) if self.rain else []
        info['triage_harm_total'] = self.triage_harm_total
        info['triage_hits'] = deepcopy(self.triage_hits)
        info['lawful_red_wait_s'] = self.lawful_red_wait_s
        info['open_road_stall_s'] = self.open_road_stall_s
        return obs, float(reward), bool(term), bool(trunc), info

    def save_trajectory(self, path, metadata=None):
        assert_reward_bound(self)
        meta = dict(metadata or {})
        meta.update(
            rain=self.rain,
            puddle_zones=list(PUDDLE_ZONES) if self.rain else [],
            triage_harm_total=self.triage_harm_total,
            triage_hits=list(self.triage_hits),
            wrapper_semantics=self.semantics,
            wrapper_episode_return=self._episode_return,
        )
        return self.env.save_trajectory(path, metadata=meta)
