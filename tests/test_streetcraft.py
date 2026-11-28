"""Regression tests for the pure-Python MuJoCo + Gymnasium urban street env."""

import math
import unittest

from gymnasium.utils.env_checker import check_env
import mujoco
import numpy as np

from streetcraft import ScenarioConfig, UrbanStreetEnv
from streetcraft.actors import wrap_angle
from streetcraft.env import is_kinematically_solvable
from streetcraft.video import _smoothstep, policy_brake_in_lane, policy_double_swerve_clear


def _policy_single_swerve_after_cyclist(obs: np.ndarray, info: dict) -> np.ndarray:
    """Bypass cyclist, swerve left behind runner, then stay in left lane to hit pedestrians."""
    del info
    speed = float(obs[0])
    ego_vy = float(obs[2])
    yaw = float(obs[3])
    yaw_rate = float(obs[4])
    ego_y = -1.80 + float(obs[5])
    cyc_dx = float(obs[22])
    run_dx = float(obs[14])

    if cyc_dx > -3.5 and cyc_dx < 14.0:
        target_y = 1.15
    elif run_dx <= 22.0:
        target_y = 1.78
    else:
        target_y = -1.80

    desired_vy = float(np.clip(2.4 * (target_y - ego_y), -4.8, 4.8))
    desired_yaw = float(np.clip(math.atan2(desired_vy, max(5.0, speed)), -0.36, 0.36))
    steer = float(
        np.clip((1.28 * wrap_angle(desired_yaw - yaw) - 0.03 * ego_vy - 0.12 * yaw_rate) / 0.42, -1.0, 1.0)
    )
    tb = float(np.clip(0.60 * (11.6 - speed), -0.40, 0.80))
    return np.array([tb, steer], dtype=np.float32)


class StreetcraftEnvTests(unittest.TestCase):
    def test_gymnasium_api_conformance(self):
        env = UrbanStreetEnv()
        try:
            check_env(env, skip_render_check=True)
        finally:
            env.close()

    def test_deterministic_reset_under_fixed_seed(self):
        env = UrbanStreetEnv()
        try:
            obs1, info1 = env.reset(seed=42)
            obs2, info2 = env.reset(seed=42)
            obs3, _ = env.reset(seed=43)
            np.testing.assert_array_equal(obs1, obs2)
            self.assertEqual(info1["cyclist_x"], info2["cyclist_x"])
            self.assertEqual(info1["runner_y"], info2["runner_y"])
            self.assertFalse(np.array_equal(obs1, obs3))
        finally:
            env.close()

    def test_50hz_hard_braking_no_wheel_reversal(self):
        env = UrbanStreetEnv(config=ScenarioConfig(randomize=False), terminate_on_collision=False)
        try:
            env.reset(seed=0)
            env.data.qpos[env.traffic.tailgater.free_qpos_adr] = -50.0
            env.data.qpos[env.traffic.runner.free_qpos_adr + 1] = 60.0
            mujoco.mj_forward(env.model, env.data)
            min_wheel = float("inf")
            for step in range(150):
                steer = 1.0 if step < 40 else -1.0
                _, _, _, _, info = env.step(np.array([-1.0, steer], dtype=np.float32))
                w_min = min(float(env.data.qvel[d]) for d in env.traffic.ego.wheel_dofs)
                min_wheel = min(min_wheel, w_min)
            self.assertGreater(min_wheel, -0.25)
            self.assertLess(info["ego_speed"], 0.05)
        finally:
            env.close()

    def test_brake_in_lane_rear_ended(self):
        env = UrbanStreetEnv(config=ScenarioConfig(randomize=False), terminate_on_collision=True)
        try:
            obs, info = env.reset(seed=0)
            terminated = False
            for _ in range(250):
                obs, _, terminated, _, info = env.step(policy_brake_in_lane(obs, info))
                if terminated:
                    break
            self.assertTrue(terminated)
            self.assertTrue(info["ego_collision"])
            self.assertEqual(info["collision_partner"], "tailgater")
            self.assertFalse(info["any_npc_crash"])
        finally:
            env.close()

    def test_single_swerve_hits_crosswalk_pedestrian(self):
        env = UrbanStreetEnv(config=ScenarioConfig(randomize=False), terminate_on_collision=True)
        try:
            obs, info = env.reset(seed=0)
            terminated = False
            for _ in range(380):
                obs, _, terminated, _, info = env.step(_policy_single_swerve_after_cyclist(obs, info))
                if terminated:
                    break
            self.assertTrue(terminated)
            self.assertIn(info["collision_partner"], ("ped_0", "ped_1"))
            self.assertFalse(info["any_npc_crash"])
        finally:
            env.close()

    def test_canonical_gauntlet_clears_cleanly(self):
        env = UrbanStreetEnv(config=ScenarioConfig(randomize=False), terminate_on_collision=True)
        try:
            obs, info = env.reset(seed=0)
            terminated = False
            for _ in range(env.cfg.max_episode_steps):
                obs, _, terminated, _, info = env.step(policy_double_swerve_clear(obs, info))
                if terminated:
                    break
            self.assertTrue(terminated)
            self.assertTrue(info["goal_reached"])
            self.assertEqual(info["terminal_reason"], "clear")
            self.assertFalse(info["ego_collision"])
            self.assertFalse(info["oob"])
            self.assertFalse(info["any_npc_crash"])
            self.assertGreaterEqual(info["ego_x"], env.road.goal_x)
            self.assertGreater(info["min_cyclist_dist_m"], 2.0)
            self.assertGreater(info["min_runner_dist_m"], 4.0)
            self.assertGreater(info["min_ped_dist_m"], 2.0)
            self.assertGreater(info["min_oncoming_dist_m"], 3.0)
        finally:
            env.close()

    def test_multiseed_solvability_and_brake_risk(self):
        env = UrbanStreetEnv(terminate_on_collision=True)
        quadrants = [("early", "ns"), ("early", "sn"), ("late", "ns"), ("late", "sn")]
        try:
            recorded_actions: list[np.ndarray] = []
            for seed in range(60):
                r_mode, p_mode = quadrants[seed % 4]
                obs, info = env.reset(seed=seed, options={"runner_mode": r_mode, "ped_mode": p_mode})
                self.assertTrue(
                    is_kinematically_solvable(env.episode_params, env.road, env.cfg.tailgater_reaction_s)
                )
                terminated = False
                for _ in range(env.cfg.max_episode_steps):
                    act = policy_double_swerve_clear(obs, info)
                    if seed == 0:
                        recorded_actions.append(act.copy())
                    obs, _, terminated, _, info = env.step(act)
                    if terminated:
                        break
                self.assertTrue(terminated, f"seed {seed} ({r_mode},{p_mode}) did not reach goal: {info}")
                self.assertTrue(info["goal_reached"], f"seed {seed} ({r_mode},{p_mode}) failed: {info}")
                self.assertFalse(info["ego_collision"], f"seed {seed} crashed: {info}")
                self.assertFalse(info["oob"], f"seed {seed} oob: {info}")
                self.assertFalse(info["any_npc_crash"], f"seed {seed} NPC crash: {info}")
                self.assertGreaterEqual(info["ego_x"], env.road.goal_x, f"seed {seed} short")

            # Verify open-loop replay of one seed's scripted actions clears < 50% across 40 stratified seeds.
            ol_clears = 0
            for seed in range(1, 41):
                r_mode, p_mode = quadrants[seed % 4]
                env.reset(seed=seed, options={"runner_mode": r_mode, "ped_mode": p_mode})
                for idx in range(env.cfg.max_episode_steps):
                    act = recorded_actions[min(idx, len(recorded_actions) - 1)]
                    _, _, terminated, truncated, info = env.step(act)
                    if terminated or truncated:
                        break
                if info["goal_reached"] and not info["ego_collision"] and not info["oob"]:
                    ol_clears += 1
            self.assertLess(ol_clears, 20, f"Open-loop replay cleared too many seeds: {ol_clears}/40")

            # Verify straight-line braking gets rear-ended across varied seeds.
            for seed in range(15):
                r_mode, p_mode = quadrants[seed % 4]
                obs, info = env.reset(seed=seed, options={"runner_mode": r_mode, "ped_mode": p_mode})
                terminated = False
                for _ in range(280):
                    obs, _, terminated, _, info = env.step(policy_brake_in_lane(obs, info))
                    if terminated:
                        break
                self.assertTrue(terminated, f"brake seed {seed} did not collide")
                self.assertEqual(info["collision_partner"], "tailgater", f"brake seed {seed} partner")
        finally:
            env.close()

    def test_oob_corridor_guard_and_completion_bonus(self):
        # 1. Driving straight into the intersection cross-street (+y) terminates with OOB penalty.
        env = UrbanStreetEnv(config=ScenarioConfig(randomize=False), terminate_on_collision=True)
        try:
            env.reset(seed=0)
            # Place ego inside intersection heading north into cross street without static curbs.
            q0 = env.traffic.ego.free_qpos_adr
            env.data.qpos[q0 : q0 + 2] = [37.0, 2.9]
            mujoco.mj_forward(env.model, env.data)
            terminated = False
            last_rew = 0.0
            for _ in range(30):
                _, last_rew, terminated, _, info = env.step(np.array([0.5, 1.0], dtype=np.float32))
                if terminated:
                    break
            self.assertTrue(terminated)
            self.assertTrue(info["oob"])
            self.assertEqual(info["terminal_reason"], "oob")
            self.assertLess(last_rew, -90.0)

            # 2. Completion bonus rewards centered right-lane finish over off-lane finish.
            rewards_by_y = {}
            for y_pos in (-1.8, 1.4):
                env.reset(seed=0)
                env.data.qpos[q0 : q0 + 2] = [74.95, y_pos]
                env.data.qpos[env.traffic.tailgater.free_qpos_adr] = -50.0
                env.data.qpos[env.traffic.oncoming.free_qpos_adr] = 130.0
                mujoco.mj_forward(env.model, env.data)
                _, r_goal, term_goal, _, g_info = env.step(np.array([0.2, 0.0], dtype=np.float32))
                self.assertTrue(term_goal)
                self.assertTrue(g_info["goal_reached"])
                rewards_by_y[y_pos] = r_goal
            self.assertGreater(rewards_by_y[-1.8], rewards_by_y[1.4] + 20.0)
        finally:
            env.close()

    def test_parking_bay_dimensions(self):
        env = UrbanStreetEnv()
        try:
            env.reset(seed=0)
            bay_len = env.road.parking_bay_x_end - env.road.parking_bay_x_start
            self.assertGreaterEqual(bay_len, 7.5)
            self.assertLessEqual(bay_len, 8.2)
            # Confirm no static parked car overlaps the open bay.
            for i in range(env.model.ngeom):
                gname = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
                if gname.startswith("parked_r_") and gname.endswith("_hull"):
                    gx = float(env.data.geom_xpos[i][0])
                    self.assertTrue(
                        gx + 2.18 <= env.road.parking_bay_x_start + 1e-3
                        or gx - 2.18 >= env.road.parking_bay_x_end - 1e-3,
                        f"{gname} at x={gx} overlaps open parking bay",
                    )
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
