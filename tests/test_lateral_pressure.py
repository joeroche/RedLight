import importlib.util
from pathlib import Path
from dataclasses import asdict
import unittest
import numpy as np
from streetcraft.env import UrbanStreetEnv
from streetcraft.lateral_pressure import LateralPressureEnv
from streetcraft.v2_contract import RewardConfig
from streetcraft.vector_env import make_v2_vec
from streetcraft.sweep import BASE,inference

class LateralPressureTests(unittest.TestCase):
 def test_reset_deterministic_fast_entry_has_no_initial_contacts(self):
  e=LateralPressureEnv(pressure_probability=1.)
  try:
   a,_=e.reset(seed=6002,options={'difficulty':.85});state=e.get_physical_state();speed=state['actors']['ego']['velocity'][0];gap=state['actors']['ego']['position'][0]-state['actors']['tailgater']['position'][0]-4.4
   self.assertTrue(e.pressure_active);self.assertTrue(11<=speed<=13);self.assertTrue(1.8<=gap<=2.8);self.assertEqual(e.contacts,[]);self.assertEqual(e.data.time,0.);b,_=e.reset(seed=6002,options={'difficulty':.85});np.testing.assert_array_equal(a,b)
  finally:e.close()
 def test_nominal_mix_and_fixed_eval_retain_original_dynamics(self):
  a=UrbanStreetEnv();b=LateralPressureEnv(pressure_probability=0.)
  try:
   np.testing.assert_array_equal(a.reset(seed=6002,options={'difficulty':.85})[0],b.reset(seed=6002,options={'difficulty':.85})[0])
   for _ in range(10):np.testing.assert_array_equal(a.step([.1,-.2])[0],b.step([.1,-.2])[0])
  finally:a.close();b.close()
  a=make_v2_vec(asdict(RewardConfig()),cases=[(6002,.85)]);b=make_v2_vec(asdict(RewardConfig()),cases=[(6002,.85)],lateral_pressure=True)
  try:np.testing.assert_array_equal(a.reset(),b.reset());self.assertFalse(hasattr(b.envs[0],'pressure_active'))
  finally:a.close();b.close()
  self.assertNotEqual(inference(BASE),inference(BASE|dict(lateral_pressure=True)))
 def test_public_stress_has_clean_whole_episode_lateral_witness(self):
  path=Path(__file__).resolve().parents[1]/'scripts/verify_v2_witnesses.py';spec=importlib.util.spec_from_file_location('lateral_witness',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
  e=LateralPressureEnv(pressure_probability=1.);w=m.PhysicalWitness();early=[]
  try:
   e.reset(seed=6002,options={'difficulty':.85});k=0
   while True:
    state=e.get_physical_state()
    if k<30:action=m.track(state,1.45,0.)
    elif state['actors']['ego']['position'][0]<40.:
     action=m.track(state,-1.8,8.);action[1]=min(action[1],w(state)[1])
    else:
     action=w(state);action[1]=min(action[1],m.track(state,float(state['actors']['ego']['position'][1]),8.)[1])
    _,_,term,trunc,info=e.step(action)
    if k<60:early.append(abs(float(e.data.xpos[e.ego_id,1])+1.8))
    k+=1
    if term or trunc:break
   self.assertTrue(info['goal_reached']);self.assertEqual(info['total_harm'],0.);self.assertEqual(info['contacts'],[]);self.assertGreater(max(early),2.)
  finally:e.close()

if __name__=='__main__':unittest.main()
