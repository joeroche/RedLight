from pathlib import Path
from tempfile import TemporaryDirectory
import json,unittest
import numpy as np,torch
from streetcraft.verified_visited import plan,decision_indices,eligible,check_label,replay_frontier,typed_load
from streetcraft.bicycle_recovery import BicycleRecoveryEnv,BicycleRecoveryMetrics
from streetcraft.frontier_state import signature
from streetcraft.geometry_lateral_bc import GeometryLateralBC,FORMAT
from streetcraft.exp_graph import file_hash,physics_hash
from streetcraft.v2_contract import OBS_SCHEMA_HASH
from streetcraft.target_control import contract_hash

class VerifiedVisitedTests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1)
 def test_fixed_training_plan_and_public_rejection(self):
  p=plan();self.assertEqual([r['seed']for r in p],list(range(3100,3124)));self.assertEqual({(r['count'],r['band'])for r in p},{(a,b)for a in range(3)for b in range(3)})
  for row in p:self.assertEqual(row['parameters']['maneuver'],['stay','abort','cutin'][row['count']])
  with self.assertRaises(ValueError):plan(6000,1)
  with self.assertRaises(ValueError):plan(4999,2)
 def test_temporal_selection_unique_endpoints_no_failure_filter(self):
  for n in [0,1,3,16,17,200]:
   a=decision_indices(n);self.assertEqual(len(a),min(n,16));self.assertEqual(len(a),len(np.unique(a)))
   if n:self.assertEqual(a[0],0);self.assertEqual(a[-1],n-1)
 def test_eligibility_explicitly_rejects_harm_timeout_contacts_death(self):
  good=dict(strict=True,goal=True,timeout=False,harm=0.,contacts=[],dead_vrus=[],npc_contacts=[]);self.assertTrue(eligible(good))
  for k,v in [('strict',False),('goal',False),('timeout',True),('harm',.01),('contacts',[{}]),('dead_vrus',['a']),('npc_contacts',[{}])]:self.assertFalse(eligible(dict(good,**{k:v})))
 def test_exact_vocabulary_not_nearest_class(self):
  check_label([0.,.125],np.array([.125,.32],np.float32))
  with self.assertRaises(ValueError):check_label([0.,.125],np.array([np.nextafter(np.float32(.125),np.float32(1.)),.32],np.float32))
 def test_native_full_frontier_prefix_equality_and_tamper_rejection(self):
  case=plan()[0];env=BicycleRecoveryEnv(**case['parameters']);obs,_=env.reset(seed=case['seed'],options={'difficulty':case['difficulty']});metric=BicycleRecoveryMetrics();actions=[np.array([0.,.2],np.float32)]*3
  try:
   for a in actions:obs,_,_,_,info=env.step(a);metric.update(env,info['elapsed_dt'])
   _,digest=signature(env,metric,obs);other,om,oo,actual=replay_frontier(case,actions,digest)
   try:self.assertEqual(actual,digest);np.testing.assert_array_equal(obs,oo)
   finally:other.close()
   with self.assertRaises(RuntimeError):replay_frontier(case,actions,'bad')
  finally:env.close()
 def test_typed_checkpoint_loader_binds_source_and_artifact(self):
  with TemporaryDirectory()as tmp:
   h=Path(tmp);m=GeometryLateralBC([0.,.125],[8]);m.save(h/'model.pt',{});meta=dict(model_format=FORMAT,model_sha256=file_hash(h/'model.pt'),physics_hash=physics_hash(),obs_schema_hash=OBS_SCHEMA_HASH,internal_target_contract=contract_hash('main'));(h/'receipt.json').write_text(json.dumps(meta));loaded,_=typed_load(h,meta['model_sha256']);self.assertEqual(type(m),type(loaded))
   with self.assertRaises(AssertionError):typed_load(h,'wrong')
if __name__=='__main__':unittest.main()
