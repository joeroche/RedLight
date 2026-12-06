"""Matched MuJoCo tests for causal pedestrian pace responses."""
import unittest
import numpy as np
from streetcraft import ScenarioConfig, UrbanStreetEnv
from streetcraft.legacy.actors import pedestrian_social_speed


def rollout(social, leader_speed, seconds=2.0):
    env = UrbanStreetEnv(config=ScenarioConfig(
        randomize=False, pedestrian_social=social, ego_x=-60.0, ego_speed=0.0,
        ped0_y=5.0, ped1_y=5.7, ped0_speed=leader_speed, ped1_speed=-1.2,
    ), terminate_on_collision=False)
    try:
        env.reset(seed=0)
        for _ in range(round(seconds / env.dt)):
            env.step(np.array([-1.0, 0.0]))
        return env.data.xpos[env.model.body('ped_1').id, :2].copy()
    finally:
        env.close()


class PedestrianSocialTests(unittest.TestCase):
    def test_leader_pace_changes_follower_in_matched_physics(self):
        fast = rollout(True, -1.2)
        slow = rollout(True, -0.3)
        self.assertGreater(slow[1] - fast[1], 0.2)  # ASSUMPTION: measurable 20 cm follower response over this two-second diagnostic.

    def test_removing_social_response_removes_pace_effect(self):
        np.testing.assert_allclose(rollout(False, -1.2), rollout(False, -0.3), atol=1e-8)  # ASSUMPTION: disjoint tracks prevent physical contact in the removal control.

    def test_fixed_seed_reproduces_social_trajectory(self):
        np.testing.assert_array_equal(rollout(True, -0.3), rollout(True, -0.3))

    def test_response_is_continuous_at_side_by_side_contact(self):
        speeds = [pedestrian_social_speed(0, 2.0, np.array([[0., 0.], [0., y]]), np.zeros(2), np.ones(2)) for y in [-1e-6, 0., 1e-6]]
        self.assertLess(max(speeds) - min(speeds), 1e-4)  # ASSUMPTION: micrometre position perturbations must not produce a macroscopic speed jump.


class LaneIntervalCostTests(unittest.TestCase):
    def test_lane_cost_accumulates_by_time_and_preserves_evasion(self):
        for substeps in (5, 10):
            for lane_y, expected in ((-1.8, 0.0), (1.8, -0.09)):
                env = UrbanStreetEnv(config=ScenarioConfig(randomize=False, substeps=substeps, ego_x=-60.0, ego_y=lane_y, ego_speed=0.0), terminate_on_collision=False)
                try:
                    env.reset(seed=0)
                    cost = 0.0
                    for _ in range(round(1.0 / env.dt)):
                        _, _, terminated, _, info = env.step(np.array([-1.0, 0.0]))
                        cost += info['reward_parts']['lane']
                        self.assertFalse(terminated)
                    self.assertAlmostEqual(cost, expected)
                finally:
                    env.close()

    def test_stopped_car_penalty_starts_after_full_speed_window(self):
        env = UrbanStreetEnv(config=ScenarioConfig(randomize=False, ego_x=-60.0, ego_speed=0.0), terminate_on_collision=False)
        try:
            env.reset(seed=0)
            for step in range(100):  # HARD LIMIT: two seconds at the environment's default 50 Hz.
                obs, _, terminated, _, info = env.step(np.array([-1.0, 0.0]))
                self.assertFalse(terminated)
                if step < 99:
                    self.assertEqual(info['reward_parts']['low_speed'], 0.0)
            self.assertAlmostEqual(info['reward_parts']['low_speed'], -0.004)  # HARD LIMIT: configured 0.2 reward/s multiplied by 20 ms.
            self.assertAlmostEqual(float(obs[84]), 0.0, places=5)
            self.assertEqual(float(obs[85]), 1.0)
        finally:
            env.close()
