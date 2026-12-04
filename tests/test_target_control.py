import unittest,tempfile
from pathlib import Path
import numpy as np,torch
from stable_baselines3 import SAC
from streetcraft.env import UrbanStreetEnv
from streetcraft.recovery_arena import RecoveryArenaEnv
from streetcraft.target_control import encode_targets,decode_actions,decode_values,decode_torch
from streetcraft.target_actor import TargetSACPolicy,assert_zero_entropy
from streetcraft.arena_controller import observable_arena_targets
class TargetControlTests(unittest.TestCase):
 def test_normalized_half_length_boundary(self):
  f=np.zeros(388,np.float32);f[0]=8/25;f[5]=1;slots=f[24:].reshape(26,14)
  slots[0,[0,1,2,4,6,8,12]]=[1,1,-9.9/70,.5/25,1,2.2/5,1]
  slots[1,[0,1,2,7,8,12]]=[1,1,15/70,-1,2.2/5,1]
  lateral,speed=observable_arena_targets(np.r_[f,f]);self.assertAlmostEqual(lateral,1.45);self.assertEqual(speed,8.)
 def test_decoders_match_real_track_and_torch(self):
  import importlib.util,sys
  root=Path(__file__).resolve().parents[1];spec=importlib.util.spec_from_file_location('target_witness',root/'scripts/verify_v2_witnesses.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
  e=UrbanStreetEnv();obs,_=e.reset(seed=6002,options={'difficulty':.85})
  try:
   for _ in range(6):
    for y in [-4.2,-1.8,1.45]:
     for speed in [0.,4.,8.,16.]:
      expected=m.track(e.get_physical_state(),y,speed);decoded=decode_values(obs,y,speed,'main');np.testing.assert_allclose(decoded,expected,atol=2e-5,rtol=0)
      u=encode_targets(y,speed);t=decode_torch(torch.as_tensor(obs[None]),torch.as_tensor(u[None]),'main').numpy()[0];np.testing.assert_allclose(t,decoded,atol=2e-5,rtol=0)
    obs,*_=e.step(np.array([.2,-.1],np.float32))
  finally:e.close()
 def test_real_raw_replay_updates_composite_reload_and_entropy_guard(self):
  torch.set_num_threads(1);e=RecoveryArenaEnv()
  try:
   model=SAC(TargetSACPolicy,e,policy_kwargs=dict(canonical_groups=True,decoder_contract='main'),ent_coef=0.,learning_starts=0,buffer_size=64,batch_size=8,gradient_steps=1,seed=0,device='cpu');assert_zero_entropy(model);before={k:v.clone() for k,v in model.actor.state_dict().items()};model.learn(16);self.assertTrue(any(not torch.equal(v,model.actor.state_dict()[k]) for k,v in before.items()));self.assertGreater(model._n_updates,0)
   self.assertTrue(all(torch.isfinite(p).all() for p in model.policy.parameters()));obs,_=e.reset(seed=6002,options={'difficulty':.85});raw=model.predict(obs,deterministic=True)[0];u=model.actor.target_actions(torch.as_tensor(obs[None]),True).detach().numpy()[0];np.testing.assert_allclose(raw,decode_actions(obs,u,'main'),atol=2e-5,rtol=0)
   with tempfile.TemporaryDirectory() as tmp:
    model.save(Path(tmp)/'model');loaded=SAC.load(Path(tmp)/'model.zip',device='cpu');assert_zero_entropy(loaded);np.testing.assert_allclose(raw,loaded.predict(obs,deterministic=True)[0],atol=1e-6,rtol=0)
   model.ent_coef='auto'
   with self.assertRaises(ValueError):assert_zero_entropy(model)
  finally:e.close()
