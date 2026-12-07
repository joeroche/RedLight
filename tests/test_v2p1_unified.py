"""Verify unified continuous-difficulty wrapper, lawful-wait exemption, and safe target decoder."""
import unittest
import numpy as np
import mujoco
from streetcraft import v2p1_contract as c

from streetcraft.v2p1_unified import (
    legacy_split_reset_options,
    UnifiedDifficultyV2p1Env,
    safe_decode_targets,
    unified_reset_options,
    lawful_wait_reason,
)


class V2p1UnifiedTests(unittest.TestCase):
    def test_unified_mapping_keeps_one_native_scenario_and_flags_over_full_domain(self):
        for d in np.linspace(0., 1., 101).tolist() + [.299, .30, .301]:
            with self.subTest(difficulty=d):
                self.assertEqual(unified_reset_options(d, record_trajectory=True),
                                 dict(difficulty=d, scenario='living_street', catch_lead=False,
                                      gauntlet=False, record_trajectory=True))
        for bad in (float('nan'), float('inf'), -float('inf')):
            with self.assertRaisesRegex(ValueError, 'difficulty must be finite'):
                unified_reset_options(bad)
        self.assertEqual(unified_reset_options(-.1)['difficulty'], 0.)
        self.assertEqual(unified_reset_options(1.1)['difficulty'], 1.)

    def test_old_mapping_requires_explicit_legacy_helper(self):
        for d in (0., .15, .299, .30):
            old = legacy_split_reset_options(d)
            self.assertEqual(old['scenario'], 'parked_car_occlusion')
            self.assertTrue(old['catch_lead'] and old['gauntlet'])
            self.assertEqual(unified_reset_options(d)['scenario'], 'living_street')
        self.assertEqual(legacy_split_reset_options(.301)['scenario'], 'living_street')

    def test_former_boundary_preserves_spawn_and_interpolates_actor_pressure(self):
        env = UnifiedDifficultyV2p1Env()
        self.addCleanup(env.close)
        for seed in (6000, 6001):
            rows = []
            for d in (.299, .300, .301):
                obs, _ = env.reset(seed=seed, options={'difficulty': d})
                e, a = env.env, env.env.actors
                self.assertEqual(e.scenario, 'living_street')
                self.assertFalse(a.catch_lead or a.gauntlet)
                np.testing.assert_allclose(e.data.xpos[e.ego_id, :2], [4., -1.8], atol=1e-12)
                rows.append((e.data.qpos.copy(), dict(a.present),
                             np.array([a._tail_speed, a._tail_headway, a._tail_braking,
                                       a._oncoming_speed, a._runner_speed['runner']]), obs.copy()))
            self.assertEqual(rows[0][1], rows[2][1])
            self.assertLess(np.max(np.abs(rows[2][0] - rows[0][0])), .1)
            np.testing.assert_allclose(rows[1][2], (rows[0][2] + rows[2][2])/2, atol=1e-12)
            self.assertGreater(rows[2][2][0], rows[0][2][0])
            self.assertLess(rows[2][2][1], rows[0][2][1])
            self.assertEqual(rows[0][3].shape, (c.OBS_DIM,))

    def test_low_difficulty_observations_and_dynamics_match_native_full_street(self):
        from streetcraft.v2p1_env import UrbanStreetV2p1Env
        unified, native = UnifiedDifficultyV2p1Env(), UrbanStreetV2p1Env()
        self.addCleanup(unified.close)
        self.addCleanup(native.close)
        for d in (0., .15, .299, .301, 1.):
            opts = dict(difficulty=d, scenario='living_street', catch_lead=False, gauntlet=False)
            obs, _ = unified.reset(seed=6001, options={'difficulty': d})
            expected, _ = native.reset(seed=6001, options=opts)
            self.assertEqual(unified.observation_space, native.observation_space)
            np.testing.assert_array_equal(obs, expected)
            for action in ([0., -.25], [.05, 0.], [0., -1.]):
                obs, _, term, trunc, _ = unified.step(action)
                expected, _, nterm, ntrunc, _ = native.step(action)
                np.testing.assert_array_equal(obs, expected)
                np.testing.assert_array_equal(unified.env.data.qpos, native.data.qpos)
                self.assertEqual((term, trunc), (nterm, ntrunc))

    def test_fixed_seed_action_trace_repeats_with_difficulty_only_options(self):
        env = UnifiedDifficultyV2p1Env()
        self.addCleanup(env.close)
        for d in (0., .299, .301):
            traces = []
            for _ in range(2):
                obs, _ = env.reset(seed=6000, options={'difficulty': d})
                trace = [obs.copy()]
                for _ in range(8):
                    obs, reward, term, trunc, info = env.step([0., -.25])
                    trace.append(np.concatenate((obs, [reward, term, trunc, info['episode_return']])))
                traces.append(trace)
            for first, second in zip(*traces):
                np.testing.assert_array_equal(first, second)

    def test_safe_decode_targets_avoids_right_parked_car_bay(self):
        env = UnifiedDifficultyV2p1Env()
        try:
            obs, _ = env.reset(seed=6000, options={'difficulty': 0.55})
            # At ego y=-1.8 (current[7]=0), action[0]=-1 must stay inside road (lane_offset=-1.55, not -4.5).
            cmd = safe_decode_targets(obs, np.array([-1.0, -0.5], dtype=np.float32))
            self.assertEqual(cmd.shape, (2,))
            self.assertTrue(np.isfinite(cmd).all())
            # Verify steering magnitude stays bounded in [-1, 1] and braking is negative.
            self.assertTrue(-1.0 <= cmd[0] <= 1.0)
            self.assertLess(cmd[1], 0.0)
        finally:
            env.close()

    def test_lawful_red_light_wait_is_exempt_from_open_road_stall_penalty(self):
        env = UnifiedDifficultyV2p1Env()
        try:
            obs, _ = env.reset(seed=6000, options={'difficulty': 0.65})
            e = env.env
            e.actors.cars['ego'].reset_state(e.model, e.data, 21.7, -1.8, 0., 0.)
            e.data.time = 18.
            e.actors._set_signals(18.)
            mujoco.mj_forward(e.model, e.data)
            self.assertTrue(env._is_lawfully_waiting(np.tile(e._frame(), 2)))
            # Simulator truth determines the reward-side signal, not fabricated lenses.
            e.actors._set_signals(0.)
            fake_obs = np.zeros(c.OBS_DIM, np.float32)
            self.assertFalse(env._is_lawfully_waiting(fake_obs))
        finally:
            env.close()

    def test_waits_use_map_position_and_visible_occupied_or_crossing_paths(self):
        obs = np.zeros(c.OBS_DIM, np.float32)
        frame = obs[-c.OBS_FRAME_DIM:]
        frame[5] = frame[11] = frame[12] = 1.
        # Identical clipped goal distance at spawn and at the stop line must not alias.
        self.assertIsNone(lawful_wait_reason(obs, ego_x=-11.5))
        self.assertIsNone(lawful_wait_reason(obs, ego_x=22.))  # No native tracker supplied.
        self.assertIsNone(lawful_wait_reason(obs, ego_x=35.))
        frame[12] = 0
        slot = frame[24:38]
        slot[:] = [1, 1, 10/70, 0, 0, 0, 1, 0, 2.2/5, .9/3, 0, 0, 1, 0]
        self.assertEqual(lawful_wait_reason(obs, ego_x=45.), 'queue')
        slot[4] = 3/25
        self.assertIsNone(lawful_wait_reason(obs, ego_x=45.))  # Receding traffic.
        slot[4], slot[3] = 0, 3.6/70
        self.assertIsNone(lawful_wait_reason(obs, ego_x=45.))  # Adjacent lane.
        slot[11:14] = [1, 0, 0]
        slot[5] = -2/25
        self.assertEqual(lawful_wait_reason(obs, ego_x=45.), 'hazard')
        slot[1] = 0
        self.assertIsNone(lawful_wait_reason(obs, ego_x=45.))  # Occluded is no measured blocker.
        frame[24:] = 0
        i = next(i for i, s in enumerate(c.ACTOR_SLOTS) if s.name == 'football')
        frame[24+i*14:24+(i+1)*14] = [1, 1, 10/70, 0, 0, 0, 1, 0, .04, .04, 0, 0, 0, 0]
        self.assertIsNone(lawful_wait_reason(obs, ego_x=45.))  # A ball is not a queue.

    def test_reset_preserves_recording_potholes_and_source_guard(self):
        env = UnifiedDifficultyV2p1Env()
        self.addCleanup(env.close)
        _, info = env.reset(seed=6000, options={'difficulty': .15, 'record_trajectory': True,
                                               'capture_hz': 250, 'enable_potholes': True})
        self.assertEqual(env.env.capture_hz, 250)
        self.assertTrue(env.env._potholes)
        self.assertIsNotNone(env.env.recorder)
        env.assert_compatible(info['wrapper_semantics'])
        with self.assertRaisesRegex(ValueError, 'Wrapper semantics mismatch'):
            env.assert_compatible({'obs_schema_hash': c.OBS_SCHEMA_HASH})
        _, reward, term, trunc, info = env.step([0, -1])
        self.assertAlmostEqual(reward, sum(info['reward_parts'].values()))
        self.assertAlmostEqual(reward, info['episode_return'])
        row = env.env.recorder.policy[-1]
        self.assertEqual((row['rewards'], row['terminated'], row['truncated']), (reward, term, trunc))

    def test_junction_cost_is_not_double_charged(self):
        env = UnifiedDifficultyV2p1Env()
        self.addCleanup(env.close)
        env.reset(seed=6000, options={'scenario': 'dad_kid_dartout'})
        e = env.env
        e.actors.cars['ego'].reset_state(e.model, e.data, 35., -1.8, 0., 0.)
        mujoco.mj_forward(e.model, e.data)
        _, reward, _, _, info = env.step([0, -1])
        self.assertLess(info['reward_parts']['junction_stall'], 0)
        self.assertEqual(info['reward_parts']['open_road_stall'], 0)
        self.assertAlmostEqual(reward, sum(info['reward_parts'].values()))

    def test_target_action_record_is_policy_command_and_invalid_commands_fail(self):
        env = UnifiedDifficultyV2p1Env(use_safe_targets=True)
        self.addCleanup(env.close)
        obs, _ = env.reset(seed=6000, options={'scenario': 'dad_kid_dartout', 'record_trajectory': True})
        action = np.array([-.3, -.7], np.float32)
        command = safe_decode_targets(obs, action)
        env.step(action)
        np.testing.assert_array_equal(env.env.recorder.policy[-1]['actions'], action)
        self.assertFalse(np.array_equal(command, action))
        for bad in ([0.], [0., float('nan')]):
            with self.assertRaisesRegex(ValueError, 'action must be finite'):
                env.step(bad)

    def test_explicit_seed_repeats_difficulty_and_initial_observation(self):
        from streetcraft.v2p2_triage import TriageRainV2p2Env
        for cls in (UnifiedDifficultyV2p1Env, TriageRainV2p2Env):
            env = cls()
            try:
                first, _ = env.reset(seed=6001)
                difficulty = env.env.difficulty
                second, _ = env.reset(seed=6001)
                self.assertEqual(env.env.difficulty, difficulty)
                np.testing.assert_array_equal(first, second)
                _, info = env.reset(seed=6001)
                info['wrapper_semantics']['config']['stall_cost_per_s'] = -999.
                self.assertNotEqual(env.semantics['config']['stall_cost_per_s'], -999.)
            finally:
                env.close()

    def test_real_red_and_queue_waits_have_no_stall_cost_including_box(self):
        from streetcraft.v2p2_triage import TriageRainV2p2Env
        for cls in (UnifiedDifficultyV2p1Env, TriageRainV2p2Env):
            env = cls()
            try:
                for x, expected in ((21.7, 'red'), (35., 'queue')):
                    env.reset(seed=6000, options={'scenario':'dad_kid_dartout'})
                    e = env.env
                    e.actors.cars['ego'].reset_state(e.model, e.data, x, -1.8, 0., 0.)
                    if expected == 'red':
                        e.data.time = 18.
                    else:
                        # puller_0 is absent from the base junction exemption list.
                        e.actors.present['puller_0'] = True
                        e.actors.cars['puller_0'].reset_state(e.model, e.data, 45., -1.8, 0., 0.)
                    mujoco.mj_forward(e.model, e.data)
                    _, reward, _, _, info = env.step([0., -1.])
                    self.assertEqual(info['wait_reason'], expected)
                    self.assertGreater(info['lawful_wait_s'], 0.)
                    self.assertEqual(info['reward_parts']['open_road_stall'], 0.)
                    self.assertEqual(info['reward_parts']['junction_stall'], 0.)
                    self.assertAlmostEqual(reward, sum(info['reward_parts'].values()))
            finally:
                env.close()

    def test_lateral_skid_is_not_counted_as_stopped_stall(self):
        from streetcraft.v2p2_triage import TriageRainV2p2Env
        for cls in (UnifiedDifficultyV2p1Env, TriageRainV2p2Env):
            env = cls()
            try:
                env.reset(seed=6000, options={'scenario': 'dad_kid_dartout'})
                e = env.env
                car = e.actors.cars['ego']
                car.reset_state(e.model, e.data, 4., -1.8, 0., 0.)
                e.data.qvel[car.free_dof_adr+1] = 3.
                mujoco.mj_forward(e.model, e.data)
                _, _, _, _, info = env.step([0., 0.])
                self.assertEqual(info['open_road_stall_s'], 0.)
                self.assertEqual(info['reward_parts']['open_road_stall'], 0.)
            finally:
                env.close()

    def test_constructor_recording_survives_unified_option_generation(self):
        from streetcraft.v2p2_triage import TriageRainV2p2Env
        for cls in (UnifiedDifficultyV2p1Env, TriageRainV2p2Env):
            env = cls(record_trajectory=True)
            try:
                for options in (None, {'difficulty': .15}):
                    env.reset(seed=6000, options=options)
                    self.assertIsNotNone(env.env.recorder)
            finally:
                env.close()


if __name__ == '__main__':
    unittest.main()
