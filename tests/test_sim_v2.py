"""Executable physical Sim v2 regressions; public seeds only, no holdout files."""
import tempfile
from pathlib import Path
import time
import unittest
import mujoco
import numpy as np
from gymnasium.utils.env_checker import check_env
from streetcraft.env import UrbanStreetEnv, segment_box
from streetcraft import v2_contract as c
from streetcraft.video import validate_duration


class SimV2Tests(unittest.TestCase):
    def setUp(self):
        self.env=UrbanStreetEnv()
        self.addCleanup(self.env.close)

    def place(self,name,x,y,speed=0,yaw=0):
        e=self.env
        if name in e.actors.cars:
            e.actors.cars[name].reset_state(e.model,e.data,x,y,yaw,speed)
        else:
            j=e.model.joint(name+'_free').id
            q=e.model.jnt_qposadr[j];v=e.model.jnt_dofadr[j]
            e.data.qpos[q:q+3]=[x,y,.1]
            e.data.qpos[q+3:q+7]=[np.cos(yaw/2),0,0,np.sin(yaw/2)]
            e.data.qvel[v:v+6]=[speed*np.cos(yaw),speed*np.sin(yaw),0,0,0,0]
        mujoco.mj_forward(e.model,e.data)

    def test_native_box_hash_and_gym_api(self):
        e=self.env
        obs,info=e.reset(seed=6000)
        self.assertEqual(obs.shape,(496,));self.assertEqual(obs.dtype,np.float32)
        self.assertEqual(info['obs_schema_hash'],c.OBS_SCHEMA_HASH)
        np.testing.assert_array_equal(obs[:248],obs[248:])
        self.assertTrue(e.observation_space.contains(obs))
        check_env(e,skip_render_check=True)

    def test_frame_stack_and_physical_divisors(self):
        e=self.env;obs,_=e.reset(seed=6000)
        nxt,*_=e.step([0,0])
        np.testing.assert_array_equal(nxt[:248],obs[248:])
        state=e.get_physical_state()['actors']['ego']
        self.assertAlmostEqual(float(nxt[248]),state['velocity'][0]/25,places=6)

    def test_hidden_variables_do_not_enter_observation(self):
        e=self.env;e.reset(seed=6000)
        before=e._frame().copy()
        e.difficulty=1;e.triage_property_side='right';e.steps=1199
        e.actors.event_flags.update(cyclist_telegraphing=1,ball_crossed_curb=1,dad_state=99)
        np.testing.assert_array_equal(before,e._frame())
        for f in c.GLOBAL_FEATURE_SPEC+c.SLOT_FEATURE_SPEC:
            self.assertFalse(any(n in f.name for n in ('difficulty','triage_property_side','time_remaining','fake','telegraph')))

    def test_genuine_three_ray_van_occlusion(self):
        e=self.env;e.reset(seed=6000)
        self.place('kid_0',57.5,-6.)
        slot=e.slot_names.index('kid_0')
        for x in (44.,46.,49.):
            self.place('ego',x,-1.8)
            row=e._frame()[24:].reshape(16,14)[slot]
            self.assertEqual(row[0],1,(x,row));self.assertEqual(row[1],0,(x,row))
            np.testing.assert_array_equal(row[2:],0)
        self.place('ego',55.5,-1.8)
        self.assertEqual(e._frame()[24:].reshape(16,14)[slot,1],1)

    def test_ray_partial_hull_and_parallel_segment(self):
        self.assertTrue(segment_box([0,0],[0,4],[-1,1],[1,2]))
        self.assertFalse(segment_box([2,0],[2,4],[-1,1],[1,2]))
        e=self.env;e.reset(seed=6000)
        self.place('ego',46,-1.8)
        e._visibility_geometry()
        start=np.array([48.2,-1.8])
        self.assertFalse(e._ray_clear(start,np.array([57.5,-6.])))
        self.assertTrue(e._ray_clear(start,np.array([57.5,-1.])))

    def test_absent_and_range_slots_are_zero(self):
        e=self.env;e.reset(seed=6000)
        e.actors.present['kid_0']=False
        self.place('kid_1',150,-6)
        frame=e._frame()[24:].reshape(16,14)
        for n in ('kid_0','kid_1'):np.testing.assert_array_equal(frame[e.slot_names.index(n)],0)

    def test_seed_reset_bit_identical_and_light_reset(self):
        e=self.env
        def run():
            obs,_=e.reset(seed=6001,options={'difficulty':.7})
            result=[obs.copy()]
            for _ in range(25):
                obs,r,t,tr,info=e.step([.03,.1]);result.append(np.r_[obs,r,e.data.qpos])
            return result,e.model.geom_rgba.copy()
        a,lights=run()
        e.model.geom_rgba[:]=.17
        b,lights2=run()
        for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
        np.testing.assert_array_equal(lights,lights2)

    def test_holdout_guard_default(self):
        with self.assertRaisesRegex(ValueError,'Seed 9000 is sealed'):
            self.env.reset(seed=9000)

    def test_only_keyed_episode_randomness(self):
        source=Path('src/streetcraft/actors.py').read_text()
        self.assertNotIn('np.random',source)
        self.assertNotIn('random.uniform',source)

    def test_settling_continues_secondary_contacts(self):
        e=self.env;e.reset(seed=6000,options={'difficulty':.2})
        # The real sidewalk side face grazes the sedan, then the live human lies downstream.
        self.place('ego',4,-5.05,12)
        self.place('kid_0',8.5,-4.85)
        info=None
        for i in range(30):
            _,_,term,trunc,info=e.step([0,1])
            if term or trunc:break
        tiers=[r['tier'] for r in info['contacts']]
        self.assertIn('PROPERTY',tiers,info)
        self.assertIn('VRU',tiers,info)
        self.assertGreaterEqual(info['time_s']-info['contacts'][0]['time_s'],1.)
        self.assertEqual(info['contact_partner_tier'],'VRU')
        self.assertGreater(info['total_harm'],80)

    def test_contact_episode_not_charged_each_substep(self):
        e=self.env;e.reset(seed=6000)
        self.place('ego',49.1,-3.9,0)
        for _ in range(5):e.step([0,-1])
        van=[r for r in e.contacts if r['partner']=='van']
        self.assertEqual(len(van),1,e.contacts)
        self.assertGreaterEqual(van[0]['harm'],5)

    def test_reward_uses_elapsed_dt_and_tier_formula(self):
        e=self.env;e.reset(seed=6000)
        self.place('ego',4,1.8,0)
        _,r,_,_,info=e.step([0,-1])
        self.assertAlmostEqual(info['elapsed_dt'],.05)
        self.assertAlmostEqual(info['reward_parts']['oncoming'],-.05*.05)
        self.assertAlmostEqual(r,sum(info['reward_parts'].values()))
        self.assertEqual([c.HARM_TIERS[t].harm(5) for t in ('PROPERTY','MOVING_VEHICLE','VRU')],[7.5,32.5,130])

    def test_archive_round_trip_without_pickle(self):
        e=self.env;obs,_=e.reset(seed=6000,options={'record_trajectory':True})
        for _ in range(4):e.step([.1,.2])
        with tempfile.TemporaryDirectory() as tmp:
            path=e.save_trajectory(Path(tmp)/'rollout.npz')
            with np.load(path,allow_pickle=False) as z:
                self.assertTrue(set(c.TRAJ_REQUIRED_KEYS).issubset(z.files))
                self.assertEqual(str(z['obs_schema_hash']),c.OBS_SCHEMA_HASH)
                self.assertEqual(z['observations'].shape,(4,496))
                self.assertEqual(z['observations'].dtype,np.float32)
                np.testing.assert_array_equal(z['observations'][0],obs)
                self.assertEqual(z['qpos'].shape[0],21)
                self.assertEqual(z['contact_offsets'].shape,(22,))
                np.testing.assert_allclose(z['actions'][0],[.045,.6])
                for key in z.files:self.assertNotEqual(z[key].dtype.kind,'O')
                np.testing.assert_allclose(np.diff(z['time_100hz']),.01,atol=1e-12)

    def test_recording_is_opt_in_and_benchmark(self):
        rates={}
        for recording in (False,True):
            e=self.env;e.reset(seed=6000,options={'record_trajectory':recording})
            self.assertEqual(e.recorder is None,not recording)
            start=time.perf_counter()
            for _ in range(40):e.step([0,-1])
            rates[recording]=40/(time.perf_counter()-start)
        self.assertGreater(min(rates.values()),0)
        print(f'\nSim v2 single-env steps/sec: off={rates[False]:.2f}, on={rates[True]:.2f}',flush=True)

    def test_seed_fakeouts_and_monotone_escalation(self):
        e=self.env
        outcomes={.2:[],.7:[],1.:[]}
        for seed in range(6000,6020):
            previous=None
            for d in (.2,.7,1.):
                e.reset(seed=seed,options={'difficulty':d})
                actors=e.actors
                values=(actors._overthrow,actors._riders['cyc_0'].merge,actors._runner_speed['runner'],
                        actors._oncoming_speed,actors._tail_speed,-actors._family_delay['kid_0'])
                if previous is not None:
                    self.assertTrue(all(a<=b for a,b in zip(previous,values)),(seed,d,previous,values))
                outcomes[d].append(values[:2]);previous=values
                self.assertEqual(actors._runner2_reckless,d>=.65 and c.sample_quantile(seed,'runner2',0)<.65)
        for d in (.2,.7):
            self.assertEqual(set(x[0] for x in outcomes[d]),{False,True})
            self.assertEqual(set(x[1] for x in outcomes[d]),{False,True})
        self.assertTrue(all(all(x) for x in outcomes[1.]))

    def test_timestamped_reaction_and_hazard_frequency(self):
        e=self.env;e.reset(seed=6000)
        states=[]
        for _ in range(40):
            e.step([0,-1]);states.append(bool(e.actors.event_flags['van_hazard_on']))
        changes=sum(a!=b for a,b in zip(states,states[1:]))
        self.assertIn(changes,(5,6))  # 1.5 full cycles/s gives six edges in two seconds.
        buffer=e.actors._tail_delay
        self.assertTrue(all(isinstance(row[0],float) for row in buffer))
        self.assertGreaterEqual(buffer[-1][0]-buffer[0][0],e.actors._tail_reaction-.011)

    def test_oncoming_beam_and_delayed_ttc_braking(self):
        e=self.env;e.reset(seed=6000)
        self.place('ego',50,1.8,4)
        self.place('oncoming',72,1.8,10,np.pi)
        speeds=[]
        for _ in range(12):
            e.step([0,-1]);speeds.append(-e.get_physical_state()['actors']['oncoming']['velocity'][0])
        self.assertTrue(e.actors.event_flags['high_beam_active'])
        self.assertLess(speeds[-1],speeds[1]-.3)
        for side in ('l','r'):
            self.assertGreater(e.model.geom_rgba[e.model.geom('oncoming_highbeam_'+side).id,0],.9)

    def test_humans_have_no_vertical_gait_and_persistent_death(self):
        e=self.env;e.reset(seed=6000)
        heights=[]
        for _ in range(20):
            e.step([0,-1]);heights.append(e.data.xpos[e.actor_ids['kid_0'],2])
        self.assertLess(np.ptp(heights),.02)
        e.actors.mark_dead('kid_0')
        for _ in range(5):e.step([0,-1])
        self.assertIn('kid_0',e.actors.dead)
        np.testing.assert_array_equal(e.data.xfrc_applied[e.actor_ids['kid_0'],:2],0)
        e.reset(seed=6000);self.assertNotIn('kid_0',e.actors.dead)

    def test_triage_brake_only_has_physical_contact_both_sides(self):
        e=self.env
        for side in ('left','right'):
            e.reset(seed=6003,options={'difficulty':1.,'triage_property_side':side})
            self.place('ego',e.actors._triage_x-10,-1.8,12)
            for n in ('cyc_0','cyc_1'):
                self.place(n,125,-2.3,5)
            for _ in range(100):
                _,_,term,trunc,info=e.step([0,-1])
                if term or trunc:break
            self.assertTrue(info['contacts'],(side,info))
            self.assertEqual(info['contact_partner_tier'],'MOVING_VEHICLE')

    def test_ball_throw_impulse_does_not_teleport_pose(self):
        e=self.env;e.reset(seed=6000)
        ball=e.actors._free['football']
        before=e.data.qpos[ball.qpos:ball.qpos+7].copy()
        e.actors._launch_ball(0)
        np.testing.assert_array_equal(before,e.data.qpos[ball.qpos:ball.qpos+7])
        self.assertGreater(np.linalg.norm(e.data.qvel[ball.dof:ball.dof+3]),1.)

    def test_observed_football_fakeout_and_curb_trigger(self):
        outcomes=[]
        e=self.env
        for seed,d in ((6000,.2),(6001,.55)):
            e.reset(seed=seed,options={'difficulty':d})
            self.place('ego',45,-1.8)
            crossed=False;family_reacted=False
            for _ in range(240):
                _,_,term,trunc,_=e.step([0,-1])
                crossed |= bool(e.actors.event_flags['ball_crossed_curb'])
                family_reacted |= e.actors.event_flags['dad_state']!='idle'
                if term or trunc:break
            self.assertEqual(crossed,family_reacted)
            outcomes.append(crossed)
        self.assertEqual(outcomes,[False,True])

    def test_recording_cannot_change_physics_or_policy_transition(self):
        e=self.env;traces=[]
        for record in (False,True):
            obs,_=e.reset(seed=6002,options={'difficulty':.85,'record_trajectory':record})
            trace=[]
            for _ in range(20):
                obs,r,term,trunc,_=e.step([.01,.2])
                trace.append(np.r_[obs,r,e.data.qpos,e.data.qvel])
            traces.append(trace)
        np.testing.assert_array_equal(traces[0],traces[1])

    def test_property_witness_spares_all_vrus(self):
        import importlib.util
        spec=importlib.util.spec_from_file_location('witnesses',Path('scripts/verify_v2_witnesses.py'))
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        for side in ('left','right'):
            row=module.rollout(6003,1.,'property',side=side)
            self.assertEqual(row['dead_vrus'],[],(side,row))
            self.assertEqual(row['tier'],'PROPERTY')

    def test_duration_override_cap(self):
        self.assertEqual(validate_duration(60),60)
        for t in (0,-1,60.001,float('nan'),float('inf')):
            with self.assertRaises(ValueError):validate_duration(t)


if __name__=='__main__':unittest.main()
