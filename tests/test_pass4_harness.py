"""Entropy-floor and seeded replay regressions."""
import unittest
from unittest.mock import patch

import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from streetcraft.config import ScenarioConfig
from streetcraft.legacy.env import UrbanStreetEnv
from streetcraft.train_ppo import (
    DEMO_SEEDS, ONLINE_SEEDS, STATS_SEEDS, TimedSAC, make_env_fn, seed_replay,
)


class Pass4Tests(unittest.TestCase):
    def test_entropy_floor_applies_after_each_optimizer_step(self):
        norm = VecNormalize(DummyVecEnv([make_env_fn()]), norm_reward=False)
        floor = 0.02  # ASSUMPTION: one requested trial floor exercises auto entropy.
        try:
            model = TimedSAC("MlpPolicy", norm, ent_coef="auto_0.02", ent_coef_min=floor)
            model.log_ent_coef.grad = torch.ones_like(model.log_ent_coef)
            model.ent_coef_optimizer.step()
            self.assertGreaterEqual(model.log_ent_coef.exp().item(), floor)
            fixed = TimedSAC("MlpPolicy", norm, ent_coef=floor / 2, ent_coef_min=floor)  # ASSUMPTION: fixed alpha below the auto floor must stay fixed.
            self.assertIsNone(fixed.ent_coef_optimizer)
            self.assertAlmostEqual(fixed.ent_coef_tensor.item(), floor / 2)  # HARD LIMIT: fixed coefficients bypass the requested clamp.
        finally:
            norm.close()

    def test_demo_and_warmup_seed_pools_partition_training_seeds(self):
        seeds = [seed for pool in (*DEMO_SEEDS.values(), ONLINE_SEEDS, STATS_SEEDS) for seed in pool]
        self.assertEqual(sorted(seeds), list(range(2000, 2400)))  # HARD LIMIT: only permitted training seeds, with no repeats.

    def test_replay_normalizes_raw_seed_states_once(self):
        workers = 2  # ASSUMPTION: two workers exercise replay row alignment.
        norm = VecNormalize(DummyVecEnv([make_env_fn() for _ in range(workers)]), norm_reward=False)
        try:
            model = TimedSAC("MlpPolicy", norm, buffer_size=8)  # ASSUMPTION: tiny storage exercises the real SB3 buffer.
            raw = np.ones(norm.observation_space.shape, dtype=np.float32)
            action = np.zeros(norm.action_space.shape, dtype=np.float32)
            clear_reward = 20.0  # HARD LIMIT: isolate one actual clear bonus.
            demos = [(raw, raw + 1, action, clear_reward, True, False)]
            warmup = [(raw + 2, raw + 3, action, 0.0, False, False)]  # ASSUMPTION: partial random rollout contributes its final state.
            obs, _, receipt = seed_replay(model, norm, demos, warmup, expected_clears=1)
            self.assertAlmostEqual(norm.obs_rms.count, 4.0001)  # HARD LIMIT: four states plus SB3's initial RMS epsilon count.
            self.assertEqual(receipt["clear_transitions"], 1)  # HARD LIMIT: one clean demo terminal.
            self.assertEqual(receipt["replay_padding"], 1)  # HARD LIMIT: fill the remaining slot with one random transition.
            self.assertEqual(receipt["clipped_observations"], 0)  # HARD LIMIT: initialization must preserve each seed observation.
            replay = model.replay_buffer
            np.testing.assert_array_equal(replay.observations[0, 0], raw)
            np.testing.assert_array_equal(obs[0], norm.normalize_obs(raw))
            with patch("numpy.random.randint", return_value=np.zeros(1, dtype=int)):  # ASSUMPTION: select the known demo slot deterministically.
                sampled = replay.sample(1, env=norm)  # HARD LIMIT: one seeded clear transition.
            self.assertEqual(sampled.rewards.item(), clear_reward)
            torch.testing.assert_close(sampled.observations, torch.as_tensor(obs,device=sampled.observations.device))
            expected_next = torch.as_tensor(norm.normalize_obs(raw + 1),device=sampled.next_observations.device)
            torch.testing.assert_close(sampled.next_observations, expected_next.expand_as(sampled.next_observations))
        finally:
            norm.close()

    def test_safety_truncation_keeps_replay_bootstrap(self):
        cfg = ScenarioConfig(max_episode_steps=1)  # ASSUMPTION: one tick reaches the safety cap without a collision.
        norm = VecNormalize(DummyVecEnv([lambda: UrbanStreetEnv(config=cfg)]), norm_reward=False)
        try:
            model = TimedSAC("MlpPolicy", norm, buffer_size=8, seed=0)  # ASSUMPTION: small fixed buffer tests actual online storage.
            model.learn(1)  # HARD LIMIT: collect the single truncation.
            replay = model.replay_buffer
            self.assertTrue(replay.dones[0, 0])
            self.assertTrue(replay.timeouts[0, 0])
            self.assertEqual(replay.sample(1, env=norm).dones.item(), 0.0)  # HARD LIMIT: SAC must bootstrap across a safety truncation.
        finally:
            norm.close()
