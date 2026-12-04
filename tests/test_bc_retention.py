import unittest,tempfile
from pathlib import Path
from types import SimpleNamespace
import gymnasium as gym
import numpy as np
import torch
from streetcraft.train_ppo import CachedTimedSAC
from streetcraft.sac_rlpd import LayerNormSACPolicy
from streetcraft.bc_retention import BCRetention
class Toy(gym.Env):
 observation_space=gym.spaces.Box(-1,1,(776,),dtype=np.float32)
 action_space=gym.spaces.Box(-1,1,(2,),dtype=np.float32)
 def reset(self,*,seed=None,options=None):super().reset(seed=seed);return np.zeros(776,np.float32),{}
 def step(self,a):return np.zeros(776,np.float32),0.,False,False,{}
class RetentionTests(unittest.TestCase):
 def test_combined_gradient_one_adam_step_and_plain_inference_reload(self):
  torch.set_num_threads(1)
  m=CachedTimedSAC(LayerNormSACPolicy,Toy(),buffer_size=8,batch_size=8,seed=0,device='cpu')
  bank=SimpleNamespace(observations=np.full((10,776),.1,np.float32),actions=np.full((10,2),.25,np.float32))
  x=torch.as_tensor(bank.observations[:8]);target=torch.as_tensor(bank.actions[:8]);actor=m.actor
  def mean():return torch.tanh(actor.mu(actor.latent_pi(actor.extract_features(x,actor.features_extractor))))
  params=list(actor.parameters());prediction=mean();total=prediction.square().mean()+2*torch.nn.functional.mse_loss(prediction,target)
  expected=torch.autograd.grad(total,params,allow_unused=True)
  h=BCRetention(m,bank,[np.array([[0,10]])],2.,0)
  actor.optimizer.zero_grad();mean().square().mean().backward();actor.optimizer.step()
  self.assertEqual(h.updates,1)
  for p,g in zip(params,expected):
   if g is not None:
    torch.testing.assert_close(p.grad,g);self.assertEqual(actor.optimizer.state[p]['step'].item(),1)
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'policy.zip';m.save(p);loaded=CachedTimedSAC.load(p,device='cpu',custom_objects={'buffer_size':1})
   np.testing.assert_array_equal(m.predict(bank.observations,deterministic=True)[0],loaded.predict(bank.observations,deterministic=True)[0])
   self.assertFalse(loaded.actor.optimizer._optimizer_step_pre_hooks)
  h.close()
if __name__=='__main__':unittest.main()
