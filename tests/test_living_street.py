"""Public development regressions for the living-street pivot."""
import unittest
from unittest.mock import patch
from streetcraft.env import UrbanStreetEnv


class LivingStreetTests(unittest.TestCase):
    def test_runner_violation_really_surges(self):
        env = UrbanStreetEnv()
        self.addCleanup(env.close)
        env.reset(seed=6002, options={'difficulty': .85})
        actors = env.actors
        import mujoco
        actors.cars['runner'].reset_state(env.model, env.data, 32.5, 8., -1.57079632679, 10.)
        mujoco.mj_forward(env.model, env.data)
        actors._runner_violating.add('runner')
        with patch.object(actors, '_drive') as drive:
            actors._step_runners()
        args, kwargs = next((a, k) for a, k in drive.call_args_list if a[0] == 'runner')
        self.assertGreater(args[1], actors._runner_speed['runner'])
        self.assertGreaterEqual(kwargs['accel_limit'], 3.)

    def test_base_harm_survives_contact_separation(self):
        env = UrbanStreetEnv()
        self.addCleanup(env.close)
        env.reset(seed=6000)
        car = env.actors.cars['ego']
        import mujoco
        def touch(t):
            car.reset_state(env.model, env.data, 49.1, -3.9, 0, 0)
            env.data.time = t
            mujoco.mj_forward(env.model, env.data)
            env._velocity.fill(0)
            env._pre_pos[:] = env.data.xpos
            env._inspect_contacts()
        touch(.1)
        first = env._harm
        env._active_contacts.clear()
        touch(.5)
        self.assertAlmostEqual(env._harm, first)

    def test_reward_overrides_are_frozen_and_hash_tracked(self):
        import json
        from dataclasses import FrozenInstanceError, asdict
        from streetcraft import v2_contract as c
        from streetcraft.sac_rlpd import compute_v2_inference_hash
        with patch.dict('os.environ', {'STREETCRAFT_REWARD_CONFIG': json.dumps({'clear_reward': 30.})}):
            env = UrbanStreetEnv(reward_config={'oncoming_cost_per_second': .3})
            self.addCleanup(env.close)
            env.reset(seed=6000)
            self.assertEqual(env.reward_config.clear_reward, 30.)
            self.assertEqual(env.reward_config.oncoming_cost_per_second, .3)
        base = c.RewardConfig()
        for name in asdict(base):
            values = asdict(base)
            values[name] *= 1.01
            if values[name] == 0:
                values[name] = .01
            changed = c.RewardConfig(**values)
            self.assertNotEqual(compute_v2_inference_hash(reward_config=base),
                                compute_v2_inference_hash(reward_config=changed), name)
        with self.assertRaises(FrozenInstanceError):
            base.clear_reward = 0
        for values in ({'vru_B': 1}, {'property_k': 3}, {'clear_reward': float('nan')},
                       {'oncoming_grace_seconds': -1}, {'following_closing_denominator': 0}):
            with self.assertRaises(ValueError):
                c.RewardConfig(**values)

    def test_demo_builder_collects_96_balanced_episodes(self):
        import numpy as np
        from streetcraft.sac_rlpd import StratifiedDemoBank, DEMO_QUOTAS
        class OneStepEnv:
            def __init__(self):
                self.difficulties = []
            def reset(self, seed, options):
                self.difficulties.append(options['difficulty'])
                return np.zeros(496, np.float32), {}
            def get_physical_state(self):
                return {}
            def step(self, action):
                return np.ones(496, np.float32), 1., True, False, {}
        env = OneStepEnv()
        bank = StratifiedDemoBank.build(env, lambda: lambda state: [0., 0.])
        self.assertEqual(len(bank.observations), 96)
        self.assertEqual([len(t) for t in bank._episodes], [32, 32, 32])
        self.assertLessEqual(max(DEMO_QUOTAS)-min(DEMO_QUOTAS), 1)
        self.assertEqual(len(set(env.difficulties)), 96)

    def test_live_public_witnesses_reveal_ahead_and_cut_in(self):
        import importlib.util
        import tempfile
        from pathlib import Path
        from streetcraft.video import hazard_peaks
        spec = importlib.util.spec_from_file_location('witnesses', Path('scripts/verify_v2_witnesses.py'))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            for seed, difficulty in ((6001, .55), (6002, .85)):
                path = Path(tmp)/f'{seed}.npz'
                row = module.rollout(seed, difficulty, 'recover', path)
                self.assertTrue(row['clear'], row)
                self.assertEqual(row['harm'], 0, row)
                peaks = hazard_peaks(path)
                reveals = peaks['van_blind_spot']['reveals']
                self.assertEqual(set(reveals), {'kid_0', 'dad'})
                for reveal in reveals.values():
                    self.assertGreater(reveal['ahead_of_bumper_m'], 0)
                    self.assertGreater(reveal['ego_x'], 40)
                    self.assertLess(reveal['ego_x'], 55)
                self.assertTrue(peaks['cyclist_cut_in']['hazard_present'])

    def test_replacement_actors_are_moving_and_contract_has_no_retired_options(self):
        import numpy as np
        from streetcraft import v2_contract as c
        from streetcraft.actors import body_world_vel
        from streetcraft.scene_builder import build_v2_scene_xml
        env = UrbanStreetEnv()
        self.addCleanup(env.close)
        variations = []
        for seed in range(6000, 6020):
            env.reset(seed=seed, options={'difficulty': .85})
            self.assertLess(body_world_vel(env.model, env.data, env.actor_ids['oncoming2'])[0], -5)
            variations.append((env.actors._bolt_lead, env.actors._runner_speed['runner'],
                               env.data.xpos[env.actor_ids['oncoming2'], 0]))
        self.assertTrue(np.all(np.std(variations, axis=0) > .01))
        env.reset(seed=6001)
        before = {n: env.data.xpos[env.actor_ids[n], 1] for n in ('ped_0', 'ped_1')}
        for _ in range(40):
            env.step([0., -1.])
        for name in before:
            self.assertGreater(abs(env.data.xpos[env.actor_ids[name], 1]-before[name]), .1)
        self.assertEqual((c.OBS_FRAME_DIM, c.OBS_DIM), (248, 496))
        self.assertEqual([s.name for s in c.ACTOR_SLOTS][12:15], ['ped_1', 'van', 'oncoming2'])
        self.assertNotIn('triage', build_v2_scene_xml())
        with self.assertRaisesRegex(ValueError, 'Unknown Sim v2 options'):
            env.reset(seed=6000, options={'triage_property_side': 'left'})

    def test_crosswalk_people_remain_upright_through_curb(self):
        env = UrbanStreetEnv()
        self.addCleanup(env.close)
        env.reset(seed=6001)
        for _ in range(70):
            env.step([0., -1.])
            for name in ('ped_0', 'ped_1'):
                self.assertGreater(env.data.xmat[env.actor_ids[name]].reshape(3, 3)[2, 2], .9, name)

    def test_calm_cyclists_do_not_spawn_into_the_curb(self):
        env = UrbanStreetEnv()
        self.addCleanup(env.close)
        env.reset(seed=6000, options={'difficulty': .2})
        for _ in range(100):
            env.step([0., -1.])
            for name in ('cyc_0', 'cyc_1'):
                self.assertGreater(env.data.xmat[env.actor_ids[name]].reshape(3, 3)[2, 2], .85, name)
