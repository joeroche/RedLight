"""Honest replay outcomes, measured timing and checkpoint staging boundaries."""
import copy
import json
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from stage_legal_cinema import make_plan, select, public_seed
from render_rl_ensemble import build_sim_times, _iter_bucket
from streetcraft.cinema_v2p1 import category, replay_facts, load_ghosts, Replay, Ghost
from render_showcase import outcome_label

class Outcomes(unittest.TestCase):
    def test_timeout_header_reports_terminal_state_without_near_miss_claim(self):
        self.assertEqual(outcome_label({'outcome':'lawfulwaittimeout','ego_harm':0}),'Time limit: waiting at end')
        self.assertEqual(outcome_label({'outcome':'avoidabletimeout','ego_harm':0}),'Time limit: stalled at end')
    def test_clear_header_preserves_separate_npc_incident(self):
        self.assertEqual(outcome_label({'outcome':'valid_clear','valid_clear':True,'ego_harm':0,'dead_vrus':['cyc_2']}),'Valid ego clear (NPC incident)')
    def test_valid_clear_and_illegal_goal_without_mutation(self):
        for meta,expected,outcome in [
            ({'outcome':'valid_clear'},'clean','valid_clear'),
            ({'outcome':'illegal_goal'},'illegal_goal','illegal_goal'),
            ({'outcome':'goal_reached','comparison':{'physical_goal':True,'valid_clear':False,'red_entry':True}},'illegal_goal','illegal_goal'),
            ({'outcome':'goal_reached','comparison':{'valid_clear':True,'clean_recovered':True}},'clean','valid_clear')]:
            original=copy.deepcopy(meta)
            self.assertEqual(category(meta),expected)
            self.assertEqual(replay_facts(meta)['outcome'],outcome)
            self.assertEqual(meta,original)
    def test_npc_incident_is_separate_from_ego_recovery(self):
        base={'outcome':'valid_clear','ego_harm':0,'valid_clear':True}
        for fields in ({'clean_recovered':False},{'dead_vrus':['cyc_0']},
                       {'npc_contacts':[{'harm':2,'v_rel_mps':1}]}):
            meta=dict(base,**fields)
            self.assertEqual(category(meta),'npc_incident')
            self.assertEqual(replay_facts(meta)['outcome'],'valid_clear')
        self.assertEqual(category(dict(base,npc_contacts=[{'harm':0,'v_rel_mps':0}],npc_collision_count=1)),'clean')
        self.assertEqual(category(dict(base,ego_harm=1)),'crash')
    def test_opaque_actor_removed_at_measured_contact_and_episode_end(self):
        fake=Mock();fake.r.scene=Mock()
        ghost=Ghost(np.array([0.,1.]),np.zeros((2,3)),np.tile([1,0,0,0],(2,1)),'crash','PPO',.4)
        # No renderer/GL is needed: removed actors must never touch mesh metadata.
        Replay.ensemble(fake,.4,[ghost])
        fake.r.scene.assert_not_called()
        del fake.ghost_parts
        Replay.ensemble(fake,1.1,[ghost])
    def test_npc_incident_does_not_create_ego_impact(self):
        with tempfile.TemporaryDirectory() as directory:
            np.savez(Path(directory)/'npc.npz',time_hi=[0.,1.],ego_pos=np.zeros((2,3)),
                     ego_quat=np.tile([1,0,0,0],(2,1)),ego_contact_offsets=[0,0,0],ego_contact_harm=[],
                     metadata_json=json.dumps(dict(outcome='valid_clear',valid_clear=True,clean_recovered=False,
                                              controller_provenance=dict(kind='scripted_reference'))))
            ghost=load_ghosts(directory)[0]
            self.assertEqual(ghost.outcome,'npc_incident');self.assertIsNone(ghost.impact_t)

class Timing(unittest.TestCase):
    def test_short_and_long_episodes_reach_actual_threefold_rate(self):
        for duration in (.3,.724,1.,4.,12.,60.):
            times,speeds=build_sim_times(duration)
            self.assertEqual(times[0],0);self.assertEqual(times[-1],duration)
            self.assertEqual(speeds[0],1);self.assertEqual(speeds[-1],3)
            self.assertTrue(np.all(np.diff(times)>0));self.assertTrue(np.all(np.diff(speeds)>=0))
            actual=np.diff(times)*60
            self.assertTrue(np.any(np.isclose(actual,3)))
            self.assertLess(len(times)/60,duration+.02)
    def test_colors_use_measured_steps_not_archive_name(self):
        self.assertEqual(_iter_bucket('arbitrary-name', {'controller_provenance':{'steps':25000}}),0)
        self.assertEqual(_iter_bucket('25k', {'controller_provenance':{'steps':400000}}),4)

    def test_invalid_clock_inputs_fail(self):
        for kwargs in ({'max_sim_t':0},{'max_sim_t':float('nan')},
                       {'max_sim_t':1,'realtime_s':float('nan')},{'max_sim_t':1,'ramp_s':0},{'max_sim_t':1,'fps':float('inf')}):
            with self.assertRaises(ValueError):build_sim_times(**kwargs)

class Staging(unittest.TestCase):
    def entry(self,steps,nominal=None,smoke=False):
        return dict(path='/tmp/public/ppo_final.zip' if nominal is None else f'/tmp/public/ppo_step_{nominal:07d}.zip',
                    policy='ppo',facts={'steps':steps},nominal_milestone=nominal,smoke=smoke)
    def test_missing_milestones_not_filled_from_later_or_smoke_weights(self):
        entries=[self.entry(64,smoke=True),self.entry(50000,50000),self.entry(400000)]
        self.assertIsNone(select(entries,'ppo',25000))
        self.assertEqual(select(entries,'ppo',50000)['facts']['steps'],50000)
        self.assertEqual(select(entries,'ppo',400000)['facts']['steps'],400000)
    def test_actual_counters_cannot_claim_filename_milestone(self):
        self.assertIsNone(select([self.entry(64,25000)],'ppo',25000))
        self.assertIsNone(select([self.entry(400000,25000)],'ppo',25000))
    def test_public_seed_boundaries(self):
        for seed in (-1,9000,9023):
            with self.assertRaises(ValueError):public_seed(seed)
        for seed in (5999,6000,6001,7000,7049,7050,7999,8000,9024,10000):self.assertEqual(public_seed(seed),seed)
    def test_missing_plan_is_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory);(source/'source-manifest.json').write_text('{}')
            plan=make_plan(source,source,[],[],6001)
            self.assertEqual(len(plan['missing']),13)
            self.assertTrue(all(p['status']=='pending' for p in plan['products']))
            self.assertEqual(plan['products'][3]['difficulties'],[.2,.6,1.])

if __name__=='__main__':unittest.main()
