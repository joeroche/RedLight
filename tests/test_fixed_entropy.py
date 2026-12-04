import unittest,tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np,torch
from streetcraft.train_ppo import CachedTimedSAC
from streetcraft.sac_rlpd import LayerNormSACPolicy
from streetcraft.bc_retention import BCRetention
from streetcraft.train_v2 import checkpoint,load_inference_checkpoint
from streetcraft.sweep import BASE,inference
from streetcraft.v2_contract import OBS_SCHEMA_HASH
from test_bc_retention import Toy
class FixedEntropyTests(unittest.TestCase):
 def test_zero_entropy_sac_with_retention_trains_and_guarded_loads(self):
  torch.set_num_threads(1)
  m=CachedTimedSAC(LayerNormSACPolicy,Toy(),buffer_size=32,batch_size=8,learning_starts=0,ent_coef=0.,ent_coef_min=0.,gamma=BASE['gamma'],seed=0,device='cpu')
  bank=SimpleNamespace(observations=np.zeros((8,776),np.float32),actions=np.full((8,2),.1,np.float32))
  h=BCRetention(m,bank,[np.array([[0,8]])],2.,0);m.learn(16);self.assertGreater(h.updates,0);self.assertIsNone(m.log_ent_coef);self.assertEqual(float(m.ent_coef_tensor),0.)
  cfg=BASE|dict(fixed_entropy=0.,ent_coef_min=0.)
  with tempfile.TemporaryDirectory() as d:
   p=checkpoint(m,Path(d),'fixed',dict(obs_schema_hash=OBS_SCHEMA_HASH,config=cfg,inference_hash=inference(cfg)));loaded,_=load_inference_checkpoint(p);self.assertIsNone(loaded.log_ent_coef);self.assertEqual(float(loaded.ent_coef_tensor),0.)
   np.testing.assert_array_equal(m.predict(bank.observations,deterministic=True)[0],loaded.predict(bank.observations,deterministic=True)[0])
  h.close()
if __name__=='__main__':unittest.main()
