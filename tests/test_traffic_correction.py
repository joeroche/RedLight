import json,tempfile,unittest
from pathlib import Path
import numpy as np
from streetcraft.traffic_correction import collect,traffic_count,build_mask,load_anchors
from streetcraft.target_control import contract_hash
from streetcraft.exp_graph import file_hash,physics_hash
from streetcraft.v2_contract import OBS_SCHEMA_HASH
class ConstantActor:
 def predict(self,obs,deterministic=True):return np.zeros(2,np.float32),None
class FailOnPrediction:
 def predict(self,*a,**k):raise AssertionError('A valid journal must not reroll')
class TrafficCorrectionTests(unittest.TestCase):
 def test_real_prefix_stops_after_impact_and_changed_scene_rejects_cache(self):
  with tempfile.TemporaryDirectory()as tmp:
   p=Path(tmp)/'episode.npz';parameters=dict(ego_x=14.,ego_speed=12.,tail_gap=1.5,cross_speed=1.5);x,y,phase,m=collect(ConstantActor(),2002,parameters,.85,0,p,'actor0');self.assertGreater(len(x),0);self.assertEqual(m['closed_reason'],'ego_contact');self.assertLessEqual(m['last_label_time'],min(z['time_s']for z in m['contacts']));xx,yy,pp,mm=collect(FailOnPrediction(),2002,parameters,.85,0,p,'actor0');np.testing.assert_array_equal(x,xx);self.assertEqual(m,mm)
   with self.assertRaises(AssertionError):collect(FailOnPrediction(),2002,parameters,.85,1,p,'actor0')
 def test_verified_mask_excludes_ambient_casualty_and_rejects_bank_tampering(self):
  with tempfile.TemporaryDirectory()as tmp:
   root=Path(tmp);bank=root/'bank.npz';collection=root/'collection.json';mask=root/'mask.json';sources={'fixture':'source0'};episodes=[dict(index=i,sources=sources,seed=1000+i,steps=1,bc_eligible=True,all_actor_clean=i!=0,dead_vrus=['cyc_2']if i==0 else[],npc_contacts=[],domain=int(i==2))for i in range(3)];collection.write_text(json.dumps(episodes));np.savez_compressed(bank,physics_hash=physics_hash(),obs_schema_hash=OBS_SCHEMA_HASH,decoder_contract=contract_hash('main'),episode_lengths=np.ones(3,np.int64),bc_eligible=np.ones(3,bool),source_hashes_json=json.dumps(sources),seeds=np.arange(1000,1003),domains=np.array([0,0,1]),difficulties=np.array([.2,.5,.85]),observations=np.zeros((3,776),np.float32),target_actions=np.zeros((3,2),np.float32));h=file_hash(bank);proof=build_mask(bank,collection,mask,h);self.assertEqual(proof['bc_eligible'],[False,True,True]);self.assertEqual(proof['excluded_transitions'],1);data,groups,_=load_anchors(bank,mask,h);self.assertEqual({k[0]for k in groups},{0,1})
   with self.assertRaises(AssertionError):load_anchors(bank,mask,'wrongsha')
   mask.write_text(json.dumps(proof|{'nominal_core_hash':'wrongphysics'}))
   with self.assertRaises(AssertionError):load_anchors(bank,mask,h)
 def test_crossed_training_schedule_has_balanced_marginals(self):
  counts=[traffic_count(i,'traffic')for i in range(24)];self.assertEqual([counts.count(k)for k in [0,1,2]],[8,8,8]);self.assertTrue(all(len({counts[i]for i in range(24)if i%3==d})==3 for d in range(3)))
