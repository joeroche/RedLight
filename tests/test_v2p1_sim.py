"""Physical v2.1 regression gates, using public development seeds only."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import mujoco
import numpy as np
from streetcraft import v2p1_contract as c
from streetcraft.v2p1_env import UrbanStreetV2p1Env
from streetcraft.v2p1_scene import CYCLISTS, VRU_BODY_NAMES
from streetcraft.scene_builder import BIT_TIRE, BIT_ROAD, BIT_STATIC
from streetcraft.actors import body_yaw


class SimV2p1Tests(unittest.TestCase):
    def setUp(self):
        self.e = UrbanStreetV2p1Env()
        self.addCleanup(self.e.close)

    def reset(self, **options):
        return self.e.reset(seed=6000, options=dict(scenario='dad_kid_dartout', **options))

    def test_box_stacking_and_recording_parity(self):
        traces = []
        for recording in (False, True):
            obs, _ = self.reset(record_trajectory=recording)
            self.assertEqual(obs.shape, (1000,)); self.assertEqual(obs.dtype, np.float32)
            np.testing.assert_array_equal(obs[:500], obs[500:])
            trace = []
            for _ in range(4):
                obs, r, term, trunc, _ = self.e.step([.02, .1])
                self.assertTrue(self.e.observation_space.contains(obs))
                trace.append(np.r_[obs, r, self.e.data.qpos, self.e.data.qvel])
            traces.append(trace)
            self.assertEqual(self.e.recorder is None, not recording)
        np.testing.assert_array_equal(*traces)

    def test_archive_rates_arrays_and_action_units(self):
        for hz in (250, 500):
            initial, _ = self.reset(record_trajectory=True, capture_hz=hz)
            for _ in range(2): self.e.step([.1, .2])
            with tempfile.TemporaryDirectory() as tmp:
                path = self.e.save_trajectory(Path(tmp)/'trace.npz')
                with np.load(path, allow_pickle=False) as z:
                    self.assertTrue(set(c.TRAJ_REQUIRED_KEYS).issubset(z.files))
                    for k in z.files: self.assertNotEqual(z[k].dtype.kind, 'O', k)
                    np.testing.assert_allclose(np.diff(z['time_hi']), 1./hz, atol=1e-12)
                    self.assertEqual(z['time_hi'].shape, (int(.1*hz)+1,))
                    self.assertEqual(z['actor_present'].shape[1], 34)
                    self.assertEqual(z['vru_limb_poses'].shape[1:], (len(VRU_BODY_NAMES), 7))
                    np.testing.assert_array_equal(z['observations'][0], initial)
                    np.testing.assert_allclose(z['actions'][0], [.1, .2])
                    np.testing.assert_allclose(z['physical_actions'][0], [.045, .6])
                    self.assertEqual(len(z['ego_contact_offsets']), len(z['time_hi'])+1)
                    self.assertEqual(len(z['npc_contact_offsets']), len(z['time_hi'])+1)
                    self.assertEqual(str(z['schema_version']), 'v2.1-hi')
                    self.assertIn('controller_provenance', json.loads(str(z['metadata_json'])))

    def test_integer_recovery_gate_resets_outside_corridor(self):
        self.reset()
        car = self.e.actors.cars['ego']
        car.reset_state(self.e.model, self.e.data, 100., -1.8, 0., 0.)
        mujoco.mj_forward(self.e.model, self.e.data)
        for _ in range(499): self.e._update_recovery()
        self.assertEqual(self.e._recovery_ticks, 499)
        self.e._update_recovery(); self.assertEqual(self.e._recovery_ticks, 500)
        car.reset_state(self.e.model, self.e.data, 131., -1.8, 0., 0.)
        mujoco.mj_forward(self.e.model, self.e.data); self.e._update_recovery()
        self.assertEqual(self.e._recovery_ticks, 0)

    def test_acceleration_is_ego_longitudinal(self):
        self.reset()
        car = self.e.actors.cars['ego']
        car.reset_state(self.e.model, self.e.data, 4., -1.8, np.pi/2, 2.)
        mujoco.mj_forward(self.e.model, self.e.data)
        self.assertAlmostEqual(self.e._ego_longitudinal_velocity(), 2.)
        self.e._last_vx = 2.
        _, _, _, _, info = self.e.step([0., .5])
        measured = (self.e._ego_longitudinal_velocity()-2.)/info['elapsed_dt']
        self.assertAlmostEqual(self.e._acceleration, measured)

    def test_static_car_visibility_excludes_self(self):
        self.reset()
        frame = self.e._frame()[24:].reshape(34, 14)
        row = frame[self.e.slot_names.index('parked_r_1')]
        np.testing.assert_array_equal(row[:2], [1, 1])
        self.assertEqual(row[-1], 1.)
        self.assertFalse(self.e.actors.present['parked_occ'])

    def test_severity_stagger_incapacitation_death(self):
        self.reset()
        actors = self.e.actors
        actors.apply_impact('kid_0', .2)
        self.assertNotIn('kid_0', actors.dead | actors.incapacitated)
        self.assertGreater(actors.stagger_until['kid_0'], self.e.data.time)
        actors.apply_impact('kid_0', 1.)
        self.assertIn('kid_0', actors.incapacitated); self.assertNotIn('kid_0', actors.dead)
        actors.apply_impact('kid_0', 3.)
        self.assertIn('kid_0', actors.dead)
        self.reset(); self.assertFalse(actors.incapacitated | actors.dead)

    def test_bike_real_tires_and_passive_tip_over(self):
        self.e.reset(seed=6000)
        e = self.e; a = e.actors._free['cyc_0']
        e.actors._place_free('cyc_0', 105., -1.8, 0., 0.)
        for i in range(2):
            g = e.model.geom(f'cyc_0_tire{i}').id
            self.assertEqual(e.model.geom_contype[g], BIT_TIRE)
            self.assertEqual(e.model.geom_conaffinity[g], BIT_ROAD | BIT_STATIC)
        # An angular impulse from an impact provides the passive instability.
        e.data.qvel[a.dof+3] = 1.5
        e.actors.apply_impact('cyc_0', 1.)
        mujoco.mj_forward(e.model, e.data)
        support = False
        for _ in range(1000):
            e.actors._passive_vrus(); mujoco.mj_step(e.model, e.data)
            support |= any(e.model.geom(int(ct.geom1)).name == 'road_ground' and 'cyc_0' in (e.model.geom(int(ct.geom2)).name or '') for ct in e.data.contact)
        self.assertNotIn('cyc_0', e.actors.dead)
        self.assertLess(e.data.xmat[a.body_id].reshape(3, 3)[2, 2], .7)
        np.testing.assert_array_equal(e.data.xfrc_applied[a.body_id], 0.)
        self.assertEqual(e.model.body_gravcomp[a.body_id], 0.)
        self.assertTrue(support)

    def test_physical_ego_contact_selects_vru_severity(self):
        for speed, severity in ((.2, 'vru_minor'), (1.2, 'vru_moderate'), (3.5, 'vru_severe')):
            self.reset()
            e = self.e
            e.actors.cars['ego'].reset_state(e.model, e.data, 7.65, -1.8, 0., speed)
            e.actors._place_free('kid_0', 10., -1.8, 0., 0.)
            mujoco.mj_forward(e.model, e.data)
            e._capture_velocities(); e._inspect_contacts()
            self.assertTrue(e.ego_contacts, speed)
            self.assertEqual(e.ego_contacts[0]['severity'], severity)
            self.assertEqual('kid_0' in e.actors.dead, severity == 'vru_severe')
            self.assertEqual('kid_0' in e.actors.incapacitated, severity != 'vru_minor')

    def test_alive_bicycle_balances_on_real_road(self):
        self.e.reset(seed=6000)
        e = self.e; a = e.actors._free['cyc_0']
        e.actors._place_free('cyc_0', 105., -1.8, 0., 0.)
        mujoco.mj_forward(e.model, e.data)
        heights = []; support = False
        for tick in range(1000):
            if tick % 5 == 0: e.actors._ride('cyc_0', e.data.time, 3., 0.)
            mujoco.mj_step(e.model, e.data)
            heights.append(float(e.data.qpos[a.qpos+2]))
            support |= any(e.model.geom(int(ct.geom1)).name == 'road_ground' and 'cyc_0_tire' in (e.model.geom(int(ct.geom2)).name or '') for ct in e.data.contact)
        self.assertGreater(e.data.xmat[a.body_id].reshape(3, 3)[2, 2], .95)
        self.assertLess(np.ptp(heights), .05)
        self.assertTrue(support)
        self.assertEqual(e.data.xfrc_applied[a.body_id, 2], 0.)

    def test_npc_contacts_do_not_charge_ego_or_settle(self):
        self.e.reset(seed=6000)
        e = self.e
        e.actors.cars['tailgater'].reset_state(e.model, e.data, 10., 4.5, 0., 4.)
        mujoco.mj_forward(e.model, e.data); e._capture_velocities()
        mujoco.mj_step(e.model, e.data); e._inspect_contacts()
        self.assertTrue(e.npc_contacts)
        self.assertFalse(e.ego_contacts)
        self.assertEqual(e._harm, 0.)
        self.assertIsNone(e._settle_end)

    def test_showcase_zero_contact_clearance_and_recovery_witness(self):
        spec = importlib.util.spec_from_file_location('record_v2p1', Path(__file__).resolve().parents[1]/'scripts/record_v2p1.py')
        reference = importlib.util.module_from_spec(spec); spec.loader.exec_module(reference)
        self.reset()
        trigger_time = sprint_time = None
        grabbed = False
        for _ in range(c.MAX_EPISODE_STEPS):
            _, _, terminated, truncated, info = self.e.step(reference.reference_action(self.e))
            flags = self.e.actors.event_flags
            if flags['ball_crossed_curb'] and trigger_time is None: trigger_time = self.e.data.time
            if flags['dad_state'] == 'sprint' and sprint_time is None: sprint_time = self.e.data.time
            grabbed |= bool(flags['dad_grab'])
            if terminated or truncated: break
        self.assertTrue(info['goal_reached'], info)
        self.assertGreaterEqual(info['min_clearance_m'], .35)
        self.assertLessEqual(info['min_clearance_m'], .75)
        self.assertEqual(info['ego_harm'], 0.)
        self.assertEqual(info['npc_collision_count'], 0)
        self.assertFalse(info['ego_contacts'])
        self.assertGreaterEqual(info['recovery_ticks'], 500)
        self.assertTrue(grabbed)
        self.assertGreaterEqual(sprint_time-trigger_time, .30)
        self.assertLessEqual(sprint_time-trigger_time, .45)
        self.assertFalse(self.e.actors.dead | self.e.actors.incapacitated)

    def test_real_checkpoint_loader_schema_source_reward_guards(self):
        if importlib.util.find_spec("stable_baselines3") is None or importlib.util.find_spec("torch") is None:
            self.skipTest("Requires [rl] extras: pip install 'RedLight[rl]'")
        from dataclasses import asdict
        from stable_baselines3 import SAC
        spec = importlib.util.spec_from_file_location('record_v2p1', Path(__file__).resolve().parents[1]/'scripts/record_v2p1.py')
        cli = importlib.util.module_from_spec(spec); spec.loader.exec_module(cli)
        obs, _ = self.reset()
        model = SAC('MlpPolicy', self.e, buffer_size=16, policy_kwargs={'net_arch': [16, 16]}, device='cpu')
        model.obs_schema_hash = c.OBS_SCHEMA_HASH
        model.v2p1_source_digest = c.source_digest()
        model.reward_config = asdict(self.e.reward_config)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'untrained_loader_fixture.zip'
            model.save(path)
            loaded, provenance = cli.load_controller(path)
            action, _ = loaded.predict(obs, deterministic=True)
            self.assertEqual(action.shape, (2,))
            self.assertEqual(provenance['kind'], 'checkpoint')
            self.assertEqual(len(provenance['checkpoint_sha256']), 64)
            model.obs_schema_hash = 'old-v2'
            model.save(path)
            with self.assertRaisesRegex(ValueError, 'matching V2P1_OBS_SCHEMA_HASH'): cli.load_controller(path)
            model.obs_schema_hash = c.OBS_SCHEMA_HASH
            model.v2p1_source_digest = 'stale-source'
            model.save(path)
            with self.assertRaisesRegex(ValueError, 'source version mismatch'): cli.load_controller(path)
            model.v2p1_source_digest = c.source_digest()
            model.reward_config = {}
            model.save(path)
            with self.assertRaisesRegex(ValueError, 'reward configuration mismatch'): cli.load_controller(path)

    def test_scenarios_validate_and_reset(self):
        for scenario in c.SCENARIOS:
            obs, info = self.e.reset(seed=6000, options={'scenario': scenario})
            self.assertEqual(info['scenario'], scenario)
            self.assertTrue(self.e.observation_space.contains(obs))
            self.e.step([0, -1])
            np.testing.assert_array_equal(self.e.model.geom_rgba[self.e.actors._hidden_geoms, 3], 0.)
        for options in ({'scenario': 'unknown'}, {'capture_hz': 100}):
            with self.assertRaises(ValueError): self.e.reset(seed=6000, options=options)


if __name__ == '__main__':
    unittest.main()
