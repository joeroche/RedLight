"""Bounded Pass 3 worker, probe and maneuver regressions."""
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from stable_baselines3.common.vec_env import VecNormalize
from streetcraft.train_ppo import (build_parser, make_vec_env, TimedSAC, critic_metrics,
    maneuver_tag, GauntletEvalCallback, atomic_checkpoint, load_checkpoint, evaluate_dev_suite)


class Pass3Tests(unittest.TestCase):
    def test_regime_survives_automatic_reset_and_resume(self):
        args = build_parser().parse_args(['--regime', 'C'])
        norm = VecNormalize(make_vec_env(2, seed=7, regime=args.regime), norm_reward=False)  # ASSUMPTION: two workers exercise spawn and auto-reset.
        resumed = None
        try:
            norm.reset()
            self.assertEqual([p.regime for p in norm.get_attr('episode_params')], ['C', 'C'])
            cap = norm.get_attr('cfg')[0].max_episode_steps
            norm.env_method('__setattr__', '_step_count', cap - 1)  # HARD LIMIT: next step reaches the configured safety cap.
            _, _, dones, infos = norm.step(np.zeros((2, 2)))  # ASSUMPTION: force automatic reset without policy work.
            self.assertTrue(dones.all())
            self.assertTrue(all(info['TimeLimit.truncated'] for info in infos))
            self.assertEqual([p.regime for p in norm.get_attr('episode_params')], ['C', 'C'])
            model = TimedSAC('MlpPolicy', norm, learning_starts=100, buffer_size=128, seed=7)  # ASSUMPTION: warm-up-only checkpoint bounds test cost.
            model.learn(8)  # ASSUMPTION: populate worker state before resume.
            with tempfile.TemporaryDirectory() as folder:
                checkpoint = atomic_checkpoint(model, norm, Path(folder), {'algo':'sac', 'regime':'C'})
                loaded, resumed = load_checkpoint(checkpoint, resume=True)
                resumed.reset()
                self.assertEqual([p.regime for p in resumed.get_attr('episode_params')], ['C', 'C'])
        finally:
            norm.close()
            if resumed is not None:
                resumed.close()

    def test_critic_probe_is_repeatable_preserves_rng_and_persists(self):
        torch.set_num_threads(1)  # ASSUMPTION: tiny SAC regression avoids thread-pool overhead.
        norm = VecNormalize(make_vec_env(regime='A'), norm_reward=False)
        try:
            model = TimedSAC('MlpPolicy', norm, learning_starts=8, buffer_size=128, batch_size=16,
                policy_kwargs={'net_arch':[32,32]}, seed=7)  # ASSUMPTION: small learned critic exercises real replay normalization.
            self.assertIsNone(critic_metrics(model, norm)['q_mean'] if hasattr(model, '_logger') else None)
            model.learn(24)  # ASSUMPTION: enough transitions for actual critic losses.
            before = np.random.get_state()
            first = critic_metrics(model, norm)
            self.assertEqual(first, critic_metrics(model, norm))
            np.testing.assert_array_equal(before[1], np.random.get_state()[1])
            self.assertEqual(first['q_sample_size'], 256)  # HARD LIMIT: requested probe size.
            self.assertTrue(np.isfinite(first['train/critic_loss']))
            self.assertTrue(np.isfinite(first['q_mean']))
            with tempfile.TemporaryDirectory() as folder:
                out = Path(folder)
                callback = GauntletEvalCallback(norm, out, {'regime':'A'})
                callback.init_callback(model)
                callback.num_timesteps = model.num_timesteps
                with patch('streetcraft.train_ppo.evaluate_policy', return_value={'per_seed':[]}):
                    callback.evaluate()
                self.assertTrue((out/'eval-history.json').exists())
                self.assertEqual(callback.history[-1]['critic_metrics'], first)
        finally:
            norm.close()

    def test_maneuver_priority_and_boundaries(self):
        self.assertIsNone(maneuver_tag(False, 5, 0, True))
        self.assertEqual(maneuver_tag(True, 5, 0, True), 'yield_behind_follower')
        self.assertEqual(maneuver_tag(True, 1.81, 0, False), 'evasive_swerve')  # HARD LIMIT: beyond requested 1.8 m lane half-width.
        self.assertEqual(maneuver_tag(True, 1.8, 2.99, False), 'brake_in_lane')  # HARD LIMIT: lane edge remains in lane; speed below 3 m/s.
        self.assertEqual(maneuver_tag(True, 1.8, 3, False), 'cruise_in_lane')  # HARD LIMIT: exactly 3 m/s does not trigger brake tag.

    def test_frozen_suite_assignments_and_regime_aggregation(self):
        def fake(model, norm, seeds, stratified, forced_regimes):
            self.assertFalse(stratified)
            self.assertEqual(seeds, list(range(5000, 5030)))  # HARD LIMIT: requested frozen dev seeds only.
            return {'per_seed':[dict(seed=seed, regime=forced_regimes[seed], clear=True,
                collision_partner=None, npc_pedestrian_impacts=[], reason='clear',
                return_=20.0, time_s=10.0, maneuver_tag='brake_in_lane') for seed in seeds]}  # ASSUMPTION: uniform outcomes isolate assignment and aggregation.
        with patch('streetcraft.train_ppo.evaluate_policy', side_effect=fake):
            report = evaluate_dev_suite(None, None)
        for regime in ('A','B','C'):
            self.assertEqual(report['per_regime'][regime]['n'], 10)  # HARD LIMIT: ten episodes per requested regime.
            self.assertEqual(report['per_regime'][regime]['maneuver_tags'], {'brake_in_lane':10})
