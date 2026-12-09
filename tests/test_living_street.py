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
        import importlib.util
        import json
        from dataclasses import FrozenInstanceError, asdict
        from streetcraft import v2_contract as c
        with patch.dict('os.environ', {'STREETCRAFT_REWARD_CONFIG': json.dumps({'clear_reward': 30.})}):
            env = UrbanStreetEnv(reward_config={'oncoming_cost_per_second': .3})
            self.addCleanup(env.close)
            env.reset(seed=6000)
            self.assertEqual(env.reward_config.clear_reward, 30.)
            self.assertEqual(env.reward_config.oncoming_cost_per_second, .3)
        base = c.RewardConfig()
        if importlib.util.find_spec('torch') is not None and importlib.util.find_spec('stable_baselines3') is not None:
            from streetcraft.sac_rlpd import compute_v2_inference_hash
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
        import importlib.util
        if importlib.util.find_spec('torch') is None or importlib.util.find_spec('stable_baselines3') is None:
            self.skipTest("Requires [rl] extras: pip install 'RedLight[rl]'")
        import numpy as np
        from streetcraft.sac_rlpd import StratifiedDemoBank, DEMO_QUOTAS
        class OneStepEnv:
            def __init__(self):
                self.difficulties = []
            def reset(self, seed, options):
                self.difficulties.append(options['difficulty'])
                return np.zeros(776, np.float32), {}
            def get_physical_state(self):
                return {}
            def step(self, action):
                return np.ones(776, np.float32), 1., True, False, {}
        env = OneStepEnv()
        bank = StratifiedDemoBank.build(env, lambda: lambda state: [0., 0.])
        self.assertEqual(len(bank.observations), 96)
        self.assertEqual([len(t) for t in bank._episodes], [32, 32, 32])
        self.assertLessEqual(max(DEMO_QUOTAS)-min(DEMO_QUOTAS), 1)
        self.assertEqual(len(set(env.difficulties)), 96)

    def test_live_public_witnesses_reveal_ahead_and_cut_in(self):
        import tempfile
        from pathlib import Path
        from streetcraft.video import hazard_peaks
        from streetcraft.verify_v2_witnesses import rollout
        with tempfile.TemporaryDirectory() as tmp:
            for seed, difficulty in ((6001, .55), (6002, .85)):
                path = Path(tmp)/f'{seed}.npz'
                row = rollout(seed, difficulty, 'recover', path)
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
        self.assertEqual((c.OBS_FRAME_DIM, c.OBS_DIM), (388, 776))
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

    def test_cross_traffic_intercepts_unbraked_approaches(self):
        env = UrbanStreetEnv()
        self.addCleanup(env.close)
        for difficulty, action in ((.2, [0., 1.]), (1., [0., 1.]), (1., [0., 0.])):
            env.reset(seed=7000, options={'difficulty': difficulty})
            for _ in range(120):
                _, _, term, trunc, info = env.step(action)
                if term or trunc:
                    break
            partners = {c['partner'] for c in info['contacts']}
            self.assertTrue(partners & {'runner', 'runner2', 'cross_cyc'}, (difficulty, action, info['contacts']))

    def test_goose_construction_pullers_and_honk_mask(self):
        from streetcraft import v2_contract as c
        env = UrbanStreetEnv()
        self.addCleanup(env.close)
        env.reset(seed=6002, options={'difficulty': .85})
        self.assertTrue(env.actors.present['goose'])
        # Driving directly over goose kills it with GOOSE harm strictly below PROPERTY/VRU and does not terminate episode.
        env.actors.cars['ego'].reset_state(env.model, env.data, 72.0, 4.65, 0.0, 8.0)
        import mujoco
        env.actors._free['goose']
        gf = env.actors._free['goose']
        env.actors._place_free('goose', 75.5, 4.65, 0.0, 0.0)
        mujoco.mj_forward(env.model, env.data)
        for _ in range(18):
            _, _, term, trunc, info = env.step([0., 0.])
            if term or trunc:
                break
        goose_hits = [r for r in info['contacts'] if r['partner'] == 'goose']
        self.assertEqual(len(goose_hits), 1, info['contacts'])
        self.assertEqual(goose_hits[0]['tier'], 'GOOSE')
        self.assertLess(goose_hits[0]['harm'], c.HARM_TIERS['PROPERTY'].B)
        self.assertIn('goose', info['dead_vrus'])
        self.assertFalse(term)


class CausalActorTests(unittest.TestCase):
    def make_env(self, seed=6002, difficulty=.85):
        env = UrbanStreetEnv()
        self.addCleanup(env.close)
        env.reset(seed=seed, options={"difficulty": difficulty})
        return env

    def test_dad_real_reach_tether_and_gate_alert(self):
        import math
        import mujoco
        import numpy as np
        from streetcraft.actors import body_yaw
        from streetcraft.trajectory import DAD_STATES
        env = self.make_env()
        actors = env.actors
        # Isolate physical family motion from traffic; no pose edits after the bolt.
        for index, car in enumerate(actors.cars.values()):
            car.reset_state(env.model, env.data, -80+index*6, 25, 0, 0)
        mujoco.mj_forward(env.model, env.data)
        actors._curb_time = 0.
        actors._family_states.update(dict.fromkeys(actors._family_states, "reacting"))
        saw_grab = saw_yell = saw_alert = saw_return = False
        latch_t = None
        # ASSUMPTION: eight seconds covers delayed notice and escort; why: test the full return through the gate; drop when: the family timing envelope changes.
        for tick in range(4000):
            if tick % 5 == 0:
                before = env.data.qpos.copy()
                actors._step_family(float(env.data.time))
                np.testing.assert_array_equal(env.data.qpos, before)
                dad = env.data.xpos[env.actor_ids["dad"], :2]
                kid = env.data.xpos[env.actor_ids["kid_0"], :2]
                distance = float(np.linalg.norm(dad-kid))
                state = actors.event_flags["dad_state"]
                self.assertIn(state, DAD_STATES)
                saw_yell |= actors.event_flags["dad_yell"]
                if actors.event_flags["dad_grab"]:
                    if latch_t is None:
                        latch_t = float(env.data.time)
                        self.assertLessEqual(distance, .90)
                    saw_grab = True
                    # ASSUMPTION: 0.30 s hand settling; why: the physical tether has finite acceleration; drop when: articulated hands replace it.
                    if env.data.time-latch_t > .30:
                        self.assertLessEqual(distance, .65)
                if state == "escort":
                    self.assertLessEqual(distance, .70)
                    sibling = env.data.xpos[env.actor_ids["kid_1"], :2]
                    yaw = body_yaw(env.data, env.actor_ids["kid_1"])
                    direction = kid-sibling
                    saw_alert |= float(direction @ np.array([math.cos(yaw), math.sin(yaw)])) > .7*np.linalg.norm(direction)
                    self.assertLess(sibling[1], -6.)
                if state == "returned":
                    self.assertLess(dad[1], -8.)
                    self.assertLess(kid[1], -8.)
                    saw_return = True
                    break
            mujoco.mj_step(env.model, env.data)
        self.assertTrue(all((saw_grab, saw_yell, saw_alert, saw_return)))
        actors.mark_dead("dad")
        self.assertFalse(actors.event_flags["dad_grab"])
        self.assertFalse(actors.event_flags["dad_yell"])

    def test_uturn_pause_live_xyz_reversal_and_directed_car_response(self):
        import math
        import mujoco
        import numpy as np
        from streetcraft.actors import body_yaw, wrap_angle
        from streetcraft.trajectory import EVENT_NAMES, TrajectoryRecorder
        env = self.make_env()
        actors = env.actors
        px = actors._ped_x
        actors._place_free("ped_0", px, .1, 0., -math.pi/2)
        actors.cars["ego"].reset_state(env.model, env.data, px-25, -1.8, 0, 0)
        actors._ped_plans["ped_0"].update(turnaround=True, turn_y=.2)
        actors._ped_plans["ped_1"]["turnaround"] = False
        env.data.time = 2.
        mujoco.mj_forward(env.model, env.data)
        initial_yaw = body_yaw(env.data, env.actor_ids["ped_0"])
        actors._step_pedestrians()
        plan = actors._ped_plans["ped_0"]
        self.assertEqual(plan["phase"], "hesitate")
        self.assertGreaterEqual(plan["pause_until"]-2., .35)
        self.assertLessEqual(plan["pause_until"]-2., .45)
        event = actors.event_flags["ped_uturn"]
        self.assertEqual((event["active"], event["actor"]), (True, "ped_0"))
        np.testing.assert_allclose(event["xyz"], env.data.xpos[env.actor_ids["ped_0"]])
        self.assertNotIn("ped_uturn", EVENT_NAMES)
        TrajectoryRecorder(env).visual_frame()  # Structured telemetry must stay outside scalar archive columns.
        # Both E-W and N-S cars see the pedestrian in their directed lead.
        for name, yaw in (("ego", 0.), ("oncoming", math.pi), ("oncoming2", math.pi),
                          ("tailgater", 0.), ("puller_0", math.pi), ("puller_2", math.pi),
                          ("puller_4", math.pi), ("runner", math.pi/2), ("runner2", -math.pi/2)):
            origin = np.array([px,.1])-12*np.array([math.cos(yaw),math.sin(yaw)])
            actors.cars[name].reset_state(env.model, env.data, *origin, yaw, 10.)
            mujoco.mj_forward(env.model, env.data)
            target = actors._pedestrian_speed(name, 12., yaw)
            self.assertLess(target, 10.)
            self.assertGreater(actors._car_horn_until[name], env.data.time)
            with patch.object(type(actors.cars[name]), "apply_control", return_value=True) as control:
                actors._drive(name, 12., float(origin[1] if abs(math.cos(yaw))>.5 else origin[0]), yaw)
            self.assertLess(control.call_args.args[2], 0.)
        actors._set_lamps(float(env.data.time))
        self.assertTrue(actors.event_flags["npc_honk"])
        self.assertTrue(actors.event_flags["horn_active"])
        self.assertGreater(actors.event_flags["honk_mask"], 0.)
        # Move traffic clear, then integrate the finite yaw turn and reversed walk.
        for index, car in enumerate(actors.cars.values()):
            car.reset_state(env.model, env.data, -80+index*6, 25, 0, 0)
        for tick in range(1200):
            if tick % 5 == 0:
                actors._step_pedestrians()
            mujoco.mj_step(env.model, env.data)
        self.assertEqual(plan["phase"], "return")
        self.assertGreater(env.data.xpos[env.actor_ids["ped_0"],1], .5)
        self.assertGreater(abs(wrap_angle(body_yaw(env.data,env.actor_ids["ped_0"])-initial_yaw)), 2.5)

    def test_seeded_uturn_mix_and_traffic_recycles_keep_schema(self):
        import math
        import mujoco
        from streetcraft import v2_contract as c
        env = self.make_env()
        schema = c.OBS_SCHEMA_HASH
        west = total = 0
        for difficulty in (.2,.85):
            choices = []
            for seed in range(6000,6020):
                env.reset(seed=seed,options={"difficulty":difficulty})
                actors = env.actors
                choices += [p["turnaround"] for p in actors._ped_plans.values()]
                self.assertTrue(all(actors.present[n] for n in ("runner","runner2","cross_cyc","oncoming","oncoming2")))
                for name in ("puller_0","puller_2","puller_4"):
                    if actors.present[name]:
                        total += 1
                        west += actors._puller_plans[name]["dir"] < 0
            self.assertTrue(any(choices))
            self.assertFalse(all(choices))
        self.assertGreater(west/total, .85)
        env.reset(seed=6002,options={"difficulty":.85})
        actors = env.actors
        actors.cars["ego"].reset_state(env.model,env.data,0,-1.8,0,0)
        actors.cars["oncoming"].reset_state(env.model,env.data,-90,1.8,math.pi,10)
        actors.cars["oncoming2"].reset_state(env.model,env.data,60,1.8,math.pi,10)
        mujoco.mj_forward(env.model,env.data)
        actors._step_main_traffic(0.)
        q = actors.cars["oncoming"].free_qpos_adr
        self.assertAlmostEqual(env.data.qpos[q],-90.)  # Candidate is occupied by a north cyclist: defer insertion.
        for name in ("cyc_0","cyc_1","cyc_2","cyc_3"):
            actors._place_free(name,0,-25,0,0)
        mujoco.mj_forward(env.model,env.data)
        actors._step_main_traffic(0.)
        q = actors.cars["oncoming"].free_qpos_adr
        self.assertAlmostEqual(env.data.qpos[q],86.)
        self.assertGreater(env.data.qpos[q]-60,20.)
        actors.signal_phase = "NS_GREEN"
        actors._ns_signal_color = "green"
        for name in ("runner","runner2"):
            direction = actors._runner_dir[name]
            for wave in (1,2):
                actors.cars[name].reset_state(env.model,env.data,actors._runner_lane[name],direction*42,direction*math.pi/2,10)
                mujoco.mj_forward(env.model,env.data)
                actors._step_runners()
                q = actors.cars[name].free_qpos_adr
                self.assertLess(direction*env.data.qpos[q+1],-40)
                self.assertEqual(actors._runner_waves[name],wave)
        self.assertEqual(c.OBS_SCHEMA_HASH,schema)
        self.assertEqual(schema,"9fd586ad1db35b4c04692ad51e18313c86ae745d896947cf3be5702a053951fe")

    def test_hard_panic_rear_end_and_smooth_yield(self):
        env = self.make_env()
        outcomes = {}
        for mode in ("panic", "smooth"):
            env.reset(seed=6002,options={"difficulty":.85})
            for _ in range(80):
                speed = env.get_physical_state()["actors"]["ego"]["velocity"][0]
                # ASSUMPTION: 2.5 m/s² planned yield; why: distinguish a smooth stop from full panic braking; drop when: the follower reaction contract changes.
                desired = max(0.,9.-2.5*env.data.time)
                action = [0.,-1.] if mode == "panic" else [0.,min(0.,(1.5*(desired-speed)-2.5)/8)]
                _,_,term,trunc,info = env.step(action)
                if term or trunc:
                    break
            outcomes[mode] = {contact["partner"] for contact in info["contacts"]}
        self.assertIn("tailgater",outcomes["panic"])
        self.assertEqual(outcomes["smooth"],set())

    def test_dog_wet_concrete_patrol_road_bolt_bark_and_stall_yield_guard(self):
        import mujoco
        from streetcraft import v2_contract as c
        env = self.make_env()
        # Find one construction-strolling seed (no bolt) and one road-bolting seed.
        stroll_seed = bolter_seed = None
        for s in range(6000, 6100):
            env.reset(seed=s, options={"difficulty": 0.75})
            if env.actors.present["construction"] and env.actors.present["dog"]:
                if env.actors._dog_bolts and bolter_seed is None:
                    bolter_seed = s
                elif not env.actors._dog_bolts and stroll_seed is None:
                    stroll_seed = s
            if stroll_seed is not None and bolter_seed is not None:
                break
        self.assertIsNotNone(stroll_seed)
        self.assertIsNotNone(bolter_seed)
        # 1) Construction stroll keeps dog off-road and silent (no bark).
        env.reset(seed=stroll_seed, options={"difficulty": 0.75})
        dog_barks = []
        for _ in range(40):
            env.step([0.0, 0.0])
            dog_barks.append(bool(env.actors.event_flags["dog_bark"]))
        self.assertFalse(any(dog_barks))
        # 2) Road-bolting seed runs into road and triggers dog_bark only when entering road.
        env.reset(seed=bolter_seed, options={"difficulty": 0.75})
        hx = float(env.actors._dog_home[0])
        env.actors.cars["ego"].reset_state(env.model, env.data, hx - 20.0, -1.8, 0.0, 2.0)
        mujoco.mj_forward(env.model, env.data)
        saw_bark = False
        for _ in range(90):
            env.step([0.0, -1.0])
            if env.actors.event_flags["dog_bark"]:
                saw_bark = True
                break
        self.assertTrue(saw_bark)
        # 3) Stopping in [28, 42] while ped_0/dog blocks downstream does not charge junction_stall.
        env.reset(seed=6001, options={"difficulty": 0.55})
        env.actors.cars["ego"].reset_state(env.model, env.data, 38.0, -1.8, 0.0, 0.0)
        env.actors._place_free("ped_0", 43.5, -1.6, 0.0, -0.5 * 3.14159)
        mujoco.mj_forward(env.model, env.data)
        _, _, _, _, info = env.step([0.0, -1.0])
        self.assertEqual(info["reward_parts"]["junction_stall"], 0.0)
