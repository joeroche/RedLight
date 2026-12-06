"""Development-only traffic response, observation and yielding-reward regressions."""
from dataclasses import replace
import math
import unittest
from unittest.mock import patch
import mujoco
import numpy as np
from streetcraft.legacy.actors import body_world_vel, projected_geom_extent
from streetcraft.config import EpisodeParams, ScenarioConfig
from streetcraft.legacy.env import UrbanStreetEnv, is_kinematically_solvable


class TrafficRegimeTests(unittest.TestCase):
    def test_persistent_conflict_waiver_expires_and_recovers_with_progress(self):
        env = UrbanStreetEnv()
        try:
            env.reset(seed=2000, options={"regime": "A"})  # ASSUMPTION: training scene isolates the waiver logic from a protected case.
            with patch.object(env, "_has_traffic_conflict", return_value=True), patch.object(
                env, "_average_forward_speed", return_value=(0.0, 1.0)  # ASSUMPTION: full window at a stop with a persistent predicted conflict.
            ) as speed:
                env._low_speed_yield_steps = env._low_speed_yield_limit - 1
                action = np.zeros(env.action_space.shape, dtype=np.float32)
                _, _, _, _, info = env.step(action)
                self.assertEqual(info["reward_parts"]["low_speed"], 0.0)  # HARD LIMIT: the final eligible interval is waived.
                self.assertFalse(info["yielding_to_conflict"])
                _, _, _, _, info = env.step(action)
                self.assertAlmostEqual(info["reward_parts"]["low_speed"], -env.cfg.low_speed_cost_per_second * env.dt)
                speed.return_value = (env.cfg.low_speed_threshold, 1.0)  # HARD LIMIT: a full window of normal progress restores the waiver.
                _, _, _, _, info = env.step(action)
                self.assertTrue(info["yielding_to_conflict"])
        finally:
            env.close()

    def test_seeded_regimes_and_driver_parameters_repeat(self):
        env = UrbanStreetEnv()
        try:
            scenes = []
            for seed in range(4000, 4030):  # ASSUMPTION: thirty public development samples cover the three-family sampler.
                obs, _ = env.reset(seed=seed)
                ep = env.episode_params
                repeated, _ = env.reset(seed=seed)
                self.assertEqual(ep, env.episode_params)
                np.testing.assert_array_equal(obs, repeated)
                scenes.append(ep)
            self.assertEqual({ep.regime for ep in scenes}, {"A", "B", "C"})
            for field in ("tailgater_gap", "tailgater_speed", "tailgater_reaction_s", "tailgater_braking", "tailgater_aggressiveness"):
                self.assertGreater(len({getattr(ep, field) for ep in scenes}), 20)  # ASSUMPTION: continuous driver draws must vary beyond a three-label lookup.
            base = EpisodeParams.from_config(env.cfg)
            safe = replace(base, tailgater_gap=25.0, tailgater_x=base.ego_x - 29.4, tailgater_speed=base.ego_speed - 2.0)  # ASSUMPTION: comfortable, slower follower was rejected by the old conflict filter.
            self.assertTrue(is_kinematically_solvable(safe, env.road, 0.15))  # ASSUMPTION: prompt response should not invalidate otherwise feasible geometry.
            with self.assertRaisesRegex(ValueError, "regime"):
                env.reset(seed=4000, options={"regime": "unknown"})
        finally:
            env.close()

    def test_follower_uses_rotated_hull_and_yields_to_stopped_ego(self):
        env = UrbanStreetEnv()
        try:
            env.reset(seed=4000)
            traffic = env.traffic
            # ASSUMPTION: isolate the follower from distant intersection traffic with the same measured longitudinal gap.
            traffic.tailgater.reset_state(env.model, env.data, -40.0, -1.8, 0.0, 8.0)
            readings = []
            for y, heading in ((-1.8, 0.0), (1.0, 0.0), (1.0, math.pi / 2.0)):
                traffic.ego.reset_state(env.model, env.data, -31.0, y, heading, 0.0)
                mujoco.mj_forward(env.model, env.data)
                reading = traffic._tail_lead(env.data)
                traffic._tail_obs_buffer.clear()
                traffic._tail_obs_buffer.extend([reading] * traffic._delay_steps)
                traffic._step_tailgater(env.data)
                readings.append((reading[2], traffic._tail_accel_cmd))
            self.assertTrue(readings[0][0])
            self.assertLess(readings[0][1], 0.0)
            self.assertFalse(readings[1][0])
            self.assertGreater(readings[1][1], 0.0)
            self.assertTrue(readings[2][0])  # HARD LIMIT: a perpendicular sedan projects its long hull across the follower path.
            self.assertLess(readings[2][1], 0.0)
            self.assertFalse(hasattr(traffic, "_tail_charging"))
        finally:
            env.close()

    def test_actor_pose_velocity_and_heading_slots(self):
        env = UrbanStreetEnv()
        try:
            obs, _ = env.reset(seed=4003)
            ego = env.data.xpos[env.traffic.ego.body_id]
            evx, evy, _ = body_world_vel(env.model, env.data, env.traffic.ego.body_id)
            bodies = [env.traffic.tailgater.body_id, env.traffic.runner.body_id, env.traffic.oncoming.body_id, env.traffic.cyc_cross.body_id, env.traffic.cyc_sidewalk.body_id, *(p['body'] for p in env.traffic.peds), env.traffic.blocker.body_id, env.traffic.sidewalk_ped_id]
            for slot in (0, 2, 5, 6, 7, 8, 9):  # HARD LIMIT: verify follower, oncoming and all five pedestrian identities.
                bid = bodies[slot]
                avx, avy, _ = body_world_vel(env.model, env.data, bid)
                np.testing.assert_allclose(obs[10 + slot * 5:14 + slot * 5], [*(env.data.xpos[bid, :2] - ego[:2]), avx - evx, avy - evy], atol=1e-5)  # ASSUMPTION: float32 observation rounding tolerance.
                self.assertAlmostEqual(float(np.linalg.norm(obs[86 + slot * 2:88 + slot * 2])), 1.0, places=5)
            before = obs.copy()
            q = env.traffic.tailgater.free_qpos_adr
            env.data.qpos[q + 3:q + 7] = [math.cos(0.3), 0.0, 0.0, math.sin(0.3)]  # ASSUMPTION: a 0.6 rad turn must change heading cues with unchanged position and velocity.
            mujoco.mj_forward(env.model, env.data)
            after = env._get_obs()
            np.testing.assert_allclose(before[10:15], after[10:15])
            self.assertFalse(np.array_equal(before[86:88], after[86:88]))
            self.assertEqual(float(after[110]), float(env._yielding_to_conflict()))  # HARD LIMIT: observed gate equals the reward gate.
            absent, _ = env.reset(seed=4003, options={"cross_cyc_active": False, "runner_swerve_dir": 0})
            np.testing.assert_array_equal(absent[92:94], np.zeros(2))  # HARD LIMIT: inactive cyclist heading slots are zero.
        finally:
            env.close()

    def test_pedestrian_projection_uses_cylinder_radius(self):
        env = UrbanStreetEnv()
        try:
            env.reset(seed=4000)
            gid = env.model.geom("ped_0_hull").id
            for axis in (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])):
                self.assertAlmostEqual(projected_geom_extent(env.model, env.data, gid, axis), 0.25)  # HARD LIMIT: the upright pedestrian cylinder has a 0.25 m radial extent in both road axes.
        finally:
            env.close()

    def test_low_speed_cost_is_gated_for_a_real_obstacle(self):
        env = UrbanStreetEnv(config=ScenarioConfig(randomize=False, ego_x=-60.0, ego_speed=0.0))
        try:
            env.reset(seed=4000)
            env.traffic.tailgater.reset_state(env.model, env.data, -70.0, -1.8, 0.0, 0.0)  # ASSUMPTION: stationary rear car cannot create a closing-traffic gate.
            env.traffic.runner.reset_state(env.model, env.data, -48.0, -1.8, 0.0, 0.0)  # ASSUMPTION: twelve-metre stationary obstacle demands a valid wait.
            mujoco.mj_forward(env.model, env.data)
            env._forward_steps.extend([0.0] * env._forward_steps.maxlen)
            obs, _, _, _, info = env.step(np.array([-1.0, 0.0]))
            self.assertTrue(info["yielding_to_conflict"])
            self.assertEqual(info["reward_parts"]["low_speed"], 0.0)
            self.assertEqual(obs[110], 1.0)  # HARD LIMIT: SAC can observe why the low-speed cost is gated.
            env.traffic.runner.reset_state(env.model, env.data, 32.5, -30.0, 0.0, 0.0)  # ASSUMPTION: distant traffic leaves an open stationary-ego path.
            mujoco.mj_forward(env.model, env.data)
            _, _, _, _, info = env.step(np.array([-1.0, 0.0]))
            self.assertFalse(info["yielding_to_conflict"])
            self.assertAlmostEqual(info["reward_parts"]["low_speed"], -0.004)  # HARD LIMIT: a full open-road deficit costs 0.2 reward/s at 50 Hz.
        finally:
            env.close()
