"""Tests for Sim v2.2 rain/puddle physics, multi-crash triage continuation, and timeout penalties."""
import unittest
import numpy as np
import mujoco
from streetcraft import v2p1_contract as c

from streetcraft.v2p2_triage import (
    PUDDLE_TIRE_FRICTION,
    PUDDLE_ZONES,
    TIMEOUT_TERMINAL_PENALTY,
    TriageRainV2p2Env,
    WET_ASPHALT_FRICTION,
    triage_contact_penalty,
)


class V2p2TriageTests(unittest.TestCase):
    def test_vulnerability_hierarchy_strictly_orders_child_adult_vehicle_property(self):
        for v in (0.5, 4.0, 10.0):
            _, c_child = triage_contact_penalty('kid_0', v)
            _, c_adult = triage_contact_penalty('ped_0', v)
            _, c_cyc = triage_contact_penalty('cyc_0', v)
            _, c_veh = triage_contact_penalty('oncoming', v)
            _, c_prop = triage_contact_penalty('curb_north_0', v)
            self.assertGreater(c_child, c_adult)
            self.assertGreater(c_child, c_cyc)
            self.assertGreater(c_adult, c_veh)
            self.assertGreater(c_veh, c_prop)

    def test_puddle_drops_tire_friction_inside_zone_and_restores_outside(self):
        env = TriageRainV2p2Env(rain=True)
        try:
            env.reset(seed=6001, options={'difficulty': 0.15})
            # Spawn at x=-11.5 is outside puddles -> wet asphalt friction
            self.assertFalse(env.in_puddle)
            self.assertAlmostEqual(float(env.env.model.geom_friction[env._tire_gids[0], 0]), WET_ASPHALT_FRICTION, places=4)
            # Move ego into first puddle zone
            x0, x1, y0, y1 = PUDDLE_ZONES[0]
            import mujoco
            env.env.actors.cars['ego'].reset_state(env.env.model, env.env.data, 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.0, 0.0)
            mujoco.mj_forward(env.env.model, env.env.data)
            env._apply_surface_friction()
            self.assertTrue(env.in_puddle)
            self.assertAlmostEqual(float(env.env.model.geom_friction[env._tire_gids[0], 0]), PUDDLE_TIRE_FRICTION, places=4)
            # Read the solver's contact coefficient, not only a geom parameter.
            for _ in range(10):
                env.step([0., 0.])
            coeffs = [float(ct.friction[0]) for ct in env.env.data.contact
                      if env.env.model.geom('road_ground').id in (ct.geom1, ct.geom2)
                      and any(gid in (ct.geom1, ct.geom2) for gid in env._tire_gids)]
            self.assertTrue(coeffs)
            np.testing.assert_allclose(coeffs, PUDDLE_TIRE_FRICTION)
            env.rain = False
            env._apply_surface_friction()
            mujoco.mj_forward(env.env.model, env.env.data)
            coeffs = [float(ct.friction[0]) for ct in env.env.data.contact
                      if env.env.model.geom('road_ground').id in (ct.geom1, ct.geom2)
                      and any(gid in (ct.geom1, ct.geom2) for gid in env._tire_gids)]
            np.testing.assert_allclose(coeffs, .95)
        finally:
            env.close()

    def test_multi_crash_continuation_ends_at_fixed_first_contact_deadline(self):
        env = TriageRainV2p2Env(rain=True, post_contact_continuation_s=3.0)
        try:
            env.reset(seed=6001, options={'difficulty': 0.15})
            # Force full throttle straight into cyc_0 and verify episode continues past first hit instead of 1s terminate
            hit_seen_at_step = None
            still_alive_after_hit = False
            for step in range(200):
                _, rew, term, trunc, info = env.step(np.array([0.0, 1.0], dtype=np.float32))
                if info['triage_hits'] and hit_seen_at_step is None:
                    hit_seen_at_step = step
                elif hit_seen_at_step is not None and step > hit_seen_at_step + 22 and not term:
                    still_alive_after_hit = True
                if term or trunc:
                    break
            self.assertIsNotNone(hit_seen_at_step)
            self.assertTrue(still_alive_after_hit, 'Post-contact continuation should not terminate 1 s after initial impact')
            self.assertTrue(term)
            self.assertFalse(trunc)
            self.assertFalse(info['goal_reached'])
            self.assertGreaterEqual(info['time_s'] + 1e-9, info['first_hit_time_s'] + 3.0)
            self.assertLess(info['time_s'], info['first_hit_time_s'] + 3.0 + c.CONTROL_DT + 1e-8)
            self.assertEqual(TIMEOUT_TERMINAL_PENALTY, 0.0)
            self.assertAlmostEqual(info['triage_harm_total'], sum(h['cost'] for h in info['triage_hits']), places=2)
            with self.assertRaisesRegex(RuntimeError, 'Episode ended'):
                env.step([0, 0])
        finally:
            env.close()

    def test_all_semantic_actor_types_use_correct_harm_tier(self):
        for spec in c.ACTOR_SLOTS:
            if spec.name == 'football':
                continue
            tier, _ = triage_contact_penalty(spec.name, 2.)
            expected = ('CHILD' if spec.name.startswith('kid_') else 'ADULT_VRU') if spec.actor_type == c.ActorType.VRU else spec.actor_type.name
            if spec.actor_type == c.ActorType.STATIC_PROPERTY:
                expected = 'PROPERTY'
            self.assertEqual(tier, expected, spec.name)

    def test_two_real_vru_contacts_charge_separately_and_recorder_matches(self):
        env = TriageRainV2p2Env(rain=False, post_contact_continuation_s=.5)
        self.addCleanup(env.close)
        env.reset(seed=6000, options={'scenario': 'dad_kid_dartout', 'record_trajectory': True,
                                    'capture_hz': 250})
        e = env.env
        # Contact witnesses use actual MuJoCo hulls at public-seed reset states.
        for victim, x in (('kid_0', 10.), ('dad', 20.)):
            e.actors.cars['ego'].reset_state(e.model, e.data, x-2.35, -1.8, 0., 1.2)
            e.actors._place_free(victim, x, -1.8, .0, .0)
            mujoco.mj_forward(e.model, e.data)
            e._capture_velocities()
            e._inspect_contacts()
            _, reward, term, trunc, info = env.step([0., -1.])
            self.assertAlmostEqual(reward, sum(info['reward_parts'].values()))
            self.assertEqual(e.recorder.policy[-1]['rewards'], reward)
        victims = {hit['partner'] for hit in info['triage_hits']}
        self.assertTrue({'kid_0', 'dad'}.issubset(victims), victims)
        self.assertEqual(e.first_hit_t, 0.0)
        self.assertGreater(info['triage_harm_total'], 140. + 75.)
        # Second hit did not reset or extend the recovery deadline.
        while not (term or trunc):
            _, reward, term, trunc, info = env.step([0., -1.])
        self.assertTrue(term)
        self.assertFalse(trunc)
        self.assertAlmostEqual(info['time_s'], .5, places=8)
        self.assertEqual(e.recorder.policy[-1]['terminated'], term)

    def test_sb3_timeout_bootstraps_and_physical_end_does_not(self):
        import importlib.util
        if importlib.util.find_spec("stable_baselines3") is None or importlib.util.find_spec("torch") is None:
            self.skipTest("Requires [rl] extras: pip install 'RedLight[rl]'")
        from stable_baselines3.common.vec_env import DummyVecEnv
        from stable_baselines3.common.buffers import ReplayBuffer
        vec = DummyVecEnv([lambda: TriageRainV2p2Env(rain=False, post_contact_continuation_s=.1)])
        self.addCleanup(vec.close)
        obs = vec.reset()
        wrapper = vec.envs[0]
        e = wrapper.env
        e.actors.cars['ego'].reset_state(e.model, e.data, 4., -1.8, 0., 0.)
        mujoco.mj_forward(e.model, e.data)
        e.steps = c.MAX_EPISODE_STEPS-1
        nxt, reward, done, infos = vec.step(np.array([[0., -1.]], np.float32))
        self.assertTrue(done[0])
        self.assertTrue(infos[0]['TimeLimit.truncated'])
        self.assertIn('terminal_observation', infos[0])
        self.assertAlmostEqual(float(reward[0]), sum(infos[0]['reward_parts'].values()), places=6)
        buffer = ReplayBuffer(4, vec.observation_space, vec.action_space, device='cpu', handle_timeout_termination=True)
        buffer.add(obs, np.array([infos[0]['terminal_observation']]), np.array([[0., -1.]]), reward, done, infos)
        self.assertEqual(buffer._get_samples(np.array([0])).dones.item(), 0.)
        # Force real contact just before the cap; finish its physical window first.
        e = wrapper.env
        e.actors.cars['ego'].reset_state(e.model, e.data, 7.65, -1.8, 0., 1.2)
        e.actors._place_free('kid_0', 10., -1.8, 0., 0.)
        mujoco.mj_forward(e.model, e.data)
        e._capture_velocities(); e._inspect_contacts()
        e.steps = c.MAX_EPISODE_STEPS-1
        nxt, reward, done, infos = vec.step(np.array([[0., -1.]], np.float32))
        self.assertFalse(done[0])
        nxt, reward, done, infos = vec.step(np.array([[0., -1.]], np.float32))
        self.assertTrue(done[0])
        self.assertFalse(infos[0]['TimeLimit.truncated'])
        buffer.add(obs, np.array([infos[0]['terminal_observation']]), np.array([[0., -1.]]), reward, done, infos)
        self.assertEqual(buffer._get_samples(np.array([1])).dones.item(), 1.)

    def test_pothole_recompile_and_manifest_guard(self):
        env = TriageRainV2p2Env()
        self.addCleanup(env.close)
        for potholes in (True, False):
            _, info = env.reset(seed=6001, options={'difficulty': .15, 'enable_potholes': potholes,
                                                   'capture_hz': 250, 'record_trajectory': True})
            self.assertEqual(env.env._potholes, potholes)
            self.assertEqual(env.env.capture_hz, 250)
            self.assertEqual(env.env.model.geom_friction[env._tire_gids[0], 0], WET_ASPHALT_FRICTION)
            env.assert_compatible(info['wrapper_semantics'])
        with self.assertRaisesRegex(ValueError, 'Wrapper semantics mismatch'):
            env.assert_compatible({})
        with self.assertRaisesRegex(ValueError, 'Administrative truncation'):
            TriageRainV2p2Env(timeout_penalty=30.)

    def test_low_friction_increases_actual_braking_distance(self):
        distances = []
        for rain, x in ((False, 6.), (True, 6.), (True, 61.)):
            env = TriageRainV2p2Env(rain=rain)
            try:
                env.reset(seed=6000, options={'scenario': 'dad_kid_dartout', 'difficulty': .15})
                e = env.env
                e.actors.cars['ego'].reset_state(e.model, e.data, x, -1.8, 0., 8.)
                mujoco.mj_forward(e.model, e.data)
                for _ in range(100):
                    _, _, term, trunc, info = env.step([0., -1.])
                    if abs(e._ego_longitudinal_velocity()) < .1 or term or trunc:
                        break
                self.assertLess(abs(e._ego_longitudinal_velocity()), .1)
                self.assertFalse(info['triage_hits'])
                distances.append(info['ego_x']-x)
            finally:
                env.close()
        self.assertLess(distances[0], distances[1])
        self.assertLess(distances[1], distances[2])


if __name__ == '__main__':
    unittest.main()
