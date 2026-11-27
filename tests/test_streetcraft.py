"""Regression tests for the pure-Python MuJoCo + Gymnasium urban street env."""

import math
import unittest

from gymnasium.utils.env_checker import check_env
import numpy as np

from streetcraft import UrbanStreetEnv
from streetcraft.actors import wrap_angle
from streetcraft.video import _smoothstep, policy_brake_in_lane, policy_double_swerve_clear


def _policy_swerve_once(obs: np.ndarray, info: dict) -> np.ndarray:
    t = info["time_s"]
    ego_y, ego_vy = info["ego_y"], float(obs[2])
    yaw, yaw_rate, speed = float(obs[3]), float(obs[4]), info["ego_speed"]
    target_y = -1.80 + 3.58 * _smoothstep(1.35, 2.75, t)
    dy_dt = 0.0
    if 1.35 < t < 2.75:
        u = (t - 1.35) / 1.40
        dy_dt = 3.58 * (6.0 * u * (1.0 - u)) / 1.40
    desired_vy = dy_dt + 2.1 * (target_y - ego_y)
    desired_yaw = float(np.clip(math.atan2(desired_vy, max(5.0, speed)), -0.35, 0.35))
    steer = float(
        np.clip((1.22 * wrap_angle(desired_yaw - yaw) + 0.03 * (dy_dt - ego_vy) - 0.12 * yaw_rate) / 0.42, -1.0, 1.0)
    )
    tb = float(np.clip(0.60 * (11.5 - speed), -0.40, 0.75))
    return np.array([tb, steer], dtype=np.float32)


class StreetcraftEnvTests(unittest.TestCase):
    def test_gymnasium_api_conformance(self):
        env = UrbanStreetEnv()
        try:
            check_env(env, skip_render_check=True)
        finally:
            env.close()

    def test_brake_in_lane_crashes(self):
        env = UrbanStreetEnv(terminate_on_collision=True)
        try:
            obs, info = env.reset(seed=0)
            terminated = False
            for _ in range(225):
                obs, _, terminated, _, info = env.step(policy_brake_in_lane(obs, info))
                if terminated:
                    break
            self.assertTrue(terminated)
            self.assertTrue(info["ego_collision"])
            self.assertIn(info["collision_partner"], ("runner", "tailgater"))
            self.assertFalse(info["any_npc_crash"])
        finally:
            env.close()

    def test_single_swerve_hits_crosswalk_pedestrian(self):
        env = UrbanStreetEnv(terminate_on_collision=True)
        try:
            obs, info = env.reset(seed=0)
            terminated = False
            for _ in range(300):
                obs, _, terminated, _, info = env.step(_policy_swerve_once(obs, info))
                if terminated:
                    break
            self.assertTrue(terminated)
            self.assertIn(info["collision_partner"], ("ped_0", "ped_1"))
            self.assertFalse(info["any_npc_crash"])
        finally:
            env.close()

    def test_double_swerve_clears_cleanly(self):
        env = UrbanStreetEnv(terminate_on_collision=True)
        try:
            obs, info = env.reset(seed=0)
            terminated = False
            for _ in range(300):
                obs, _, terminated, _, info = env.step(policy_double_swerve_clear(obs, info))
                if terminated:
                    break
            self.assertFalse(terminated)
            self.assertFalse(info["ego_collision"])
            self.assertFalse(info["any_npc_crash"])
            self.assertGreater(info["ego_x"], 60.0)
            self.assertGreater(info["min_runner_dist_m"], 4.0)
            self.assertGreater(info["min_ped_dist_m"], 2.0)
            self.assertGreater(info["min_oncoming_dist_m"], 3.0)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
