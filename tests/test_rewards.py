"""Reward values and selection without coupling reward changes to scene physics."""

from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from streetcraft import UrbanStreetEnv, rewards
from streetcraft.config import ScenarioConfig
from streetcraft.v2_contract import RewardConfig


class RewardTests(unittest.TestCase):
    def setUp(self):
        # HARD LIMIT: why: retain the upstream reward fixture independently of later legacy defaults; drop when: this archived reward contract changes.
        self.config = ScenarioConfig(steer_delta_coef=0.025,
            off_lane_cost_per_meter_second=0.05,low_speed_cost_per_second=0.10,
            low_speed_threshold=4.0)
        self.context = rewards.RewardContext(
            dx=0.2, steer_error_sq=0.16, throttle_delta=0.5,
            outside_lane_distance=1.5, dt=0.02,
            average_forward_speed=2.0, speed_window_coverage=1.0,
            first_collision=False, goal_reached=False, timeout=False,
        )

    def test_v1_original_components_and_terminal_values(self):
        for event, bonus in ((None, 0.0), ("first_collision", -8.0),
                             ("goal_reached", 20.0), ("timeout", -8.0)):
            with self.subTest(event=event):
                context = replace(self.context, **{event: True}) if event else self.context
                reward, parts = rewards.reward_v1(context, self.config)
                expected = dict(progress=0.02, steer=-0.004, throttle=-0.0005,
                                lane=-0.0015, low_speed=-0.001, terminal=bonus)
                for key, value in expected.items():
                    self.assertAlmostEqual(parts[key], value)
                self.assertAlmostEqual(reward, 0.013 + bonus)

    def test_v1_speed_window_and_deficit_bounds(self):
        for speed, coverage, cost in ((0.0, 0.99, 0.0), (0.0, 1.0, -0.002),
                                      (-5.0, 1.0, -0.002), (8.0, 1.0, 0.0)):
            with self.subTest(speed=speed, coverage=coverage):
                _, parts = rewards.reward_v1(replace(self.context,
                    average_forward_speed=speed, speed_window_coverage=coverage), self.config)
                self.assertAlmostEqual(parts["low_speed"], cost)

    def test_new_versions_have_distinct_weights_and_terminal_values(self):
        cases = (
            (2, dict(progress=0.02, steer=-0.008, throttle=-0.001,
                     lane=-0.003, low_speed=-0.0005), 16.0, 30.0),
            (3, dict(progress=0.03, steer=-0.002, throttle=-0.00025,
                     lane=-0.00075, low_speed=-0.002), 12.0, 25.0),
            (4, dict(progress=0.03, steer=-0.002, throttle=-0.00025,
                     lane=-0.003, low_speed=-0.02, lane_progress=0.0), 12.0, 25.0),
        )
        for version, expected, penalty, bonus in cases:
            for event, terminal in ((None, 0.0), ("first_collision", -penalty),
                                    ("goal_reached", bonus), ("timeout", -penalty)):
                with self.subTest(version=version, event=event):
                    context = replace(self.context, **{event: True}) if event else self.context
                    reward, parts = rewards.get_reward_function(version)(context, self.config)
                    for key, value in dict(expected, terminal=terminal).items():
                        self.assertAlmostEqual(parts[key], value)
                    self.assertAlmostEqual(reward, sum(expected.values()) + terminal)

    def test_new_versions_preserve_speed_window_and_config_scaling(self):
        config = replace(self.config, steer_delta_coef=0.05,
                         off_lane_cost_per_meter_second=0.10,
                         low_speed_cost_per_second=0.20)
        for version in (2, 3, 4):
            function = rewards.get_reward_function(version)
            _, base = function(self.context, self.config)
            _, scaled = function(self.context, config)
            with self.subTest(version=version):
                for key in ("steer", "lane", "low_speed"):
                    self.assertAlmostEqual(scaled[key], 2 * base[key])
                for speed, coverage, multiplier in ((0.0, 0.99, 0.0),
                                                    (-5.0, 1.0, 2.0), (8.0, 1.0, 0.0)):
                    _, parts = function(replace(self.context,
                        average_forward_speed=speed, speed_window_coverage=coverage), self.config)
                    self.assertAlmostEqual(parts["low_speed"], multiplier * base["low_speed"])

    def test_legacy_selector_does_not_change_native_v2(self):
        outcomes = []
        for version in (1, 2, 3, 4, 999):
            with self.subTest(version=version), patch.object(rewards, "ACTIVE_REWARD_VERSION", version):
                env = UrbanStreetEnv(reward_config=RewardConfig())
                try:
                    obs, _ = env.reset(seed=6000,options={"difficulty": 0.2})
                    self.assertEqual(env.reward_config,RewardConfig())
                    following,reward,terminated,truncated,info = env.step(np.zeros(2))
                    outcomes.append((obs,following,reward,terminated,truncated,info["total_harm"]))
                finally:
                    env.close()
        for outcome in outcomes[1:]:
            np.testing.assert_array_equal(outcome[0],outcomes[0][0])
            np.testing.assert_array_equal(outcome[1],outcomes[0][1])
            self.assertEqual(outcome[2:],outcomes[0][2:])

    def test_constant_can_select_registered_standalone_reward(self):
        def alternate_reward(context, config):
            self.assertTrue(context.timeout)
            return 123.0, {"custom": 123.0}
        with patch.object(rewards,"ACTIVE_REWARD_VERSION",2), \
                patch.dict(rewards.REWARD_FUNCTIONS,{2:alternate_reward}):
            function = rewards.get_reward_function(rewards.ACTIVE_REWARD_VERSION)
            self.assertEqual(function(replace(self.context,timeout=True),self.config),
                             (123.0,{"custom":123.0}))

    def test_unknown_legacy_helper_version_rejected(self):
        with self.assertRaisesRegex(ValueError,"Unknown reward version 999"):
            rewards.get_reward_function(999)

    def test_windows_legacy_environment_opts_into_versioned_rewards(self):
        from streetcraft.legacy.env import UrbanStreetEnv as LegacyEnv

        for version in (2, 3, 4):
            with self.subTest(version=version):
                env = LegacyEnv(config=replace(self.config, randomize=False,
                                              max_episode_steps=1), reward_version=version)
                try:
                    _, info = env.reset(seed=0)
                    self.assertEqual(info['reward_version'], version)
                    _, reward, terminated, truncated, info = env.step(np.zeros(2))
                    penalty = -16.0 if version == 2 else -12.0
                    self.assertEqual(info['reward_parts']['terminal'], penalty)
                    self.assertAlmostEqual(reward, sum(info['reward_parts'].values()))
                    self.assertFalse(terminated)
                    self.assertTrue(truncated)
                finally:
                    env.close()


    def test_v4_stall_penalty_is_tenfold_v3_and_time_based(self):
        for speed in (-2.0, 0.0, 1.0, 2.0, 4.0, 8.0):
            with self.subTest(speed=speed):
                context = replace(self.context, dx=0.0, outside_lane_distance=0.0,
                                  average_forward_speed=speed)
                _, old = rewards.reward_v3(context, self.config)
                _, new = rewards.reward_v4(context, self.config)
                self.assertAlmostEqual(new['low_speed'], 10 * old['low_speed'])
                self.assertEqual(new['lane_progress'], 0.0)
        context = replace(self.context, dx=0.0, outside_lane_distance=0.0,
                          steer_error_sq=0.0, throttle_delta=0.0,
                          average_forward_speed=0.0)
        for dt in (0.01, 0.02, 0.1):
            reward, _ = rewards.reward_v4(replace(context, dt=dt), self.config)
            self.assertAlmostEqual(reward / dt, -2.0)


    def test_v4_rewards_lane_progress_without_paying_for_parking_or_reversing(self):
        for dx in (-0.2, 0.0, 0.2):
            with self.subTest(dx=dx):
                context = replace(self.context, dx=dx, outside_lane_distance=0.0)
                _, inside = rewards.reward_v4(context, self.config)
                _, outside = rewards.reward_v4(replace(context, outside_lane_distance=1.0), self.config)
                self.assertAlmostEqual(inside['lane_progress'], 0.10 * dx)
                self.assertEqual(outside['lane_progress'], 0.0)
                _, v3 = rewards.reward_v3(context, self.config)
                self.assertAlmostEqual(sum(inside.values()) - sum(v3.values()),
                                       0.10 * dx + inside['low_speed'] - v3['low_speed'])
        self.assertIs(rewards.get_reward_function(4), rewards.reward_v4)



if __name__ == "__main__":
    unittest.main()
