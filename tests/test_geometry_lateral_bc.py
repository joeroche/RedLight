from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import torch
from streetcraft.lateral_mode_bc import LateralModeBC
from streetcraft.geometry_lateral_bc import GeometryLateralBC,migrate,source_hashes

class GeometryLateralTests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1)
 def fixture(self):
  base=LateralModeBC([0.,.125,.4513889],[16,16]);x=torch.zeros(8,776);x[:,393]=1;x[:,388]=.32;x[:,395]=torch.linspace(-.04,.04,8)
  return base,x,torch.tensor([[0.,.32],[.125,.32],[.4513889,-.5],[0.,.32],[.125,.32],[.4513889,.12],[0.,.32],[.125,.32]])
 def update(self,m,o,x,y):
  logits,speed=m.branches(x);loss=.5*(.1178031914872498*torch.nn.functional.cross_entropy(logits,m.classes(y))+(speed-y[:,1]).square().mean());o.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);o.step()
 def test_initial_outputs_gradients_and_rng_exact(self):
  base,x,y=self.fixture();rng=torch.get_rng_state().clone();m,p=migrate(base,np.zeros(24),np.ones(24));self.assertTrue(torch.equal(rng,torch.get_rng_state()));self.assertTrue(p['base_tensors_bitexact'])
  for a,b in zip(base.branches(x),m.branches(x)):self.assertTrue(torch.equal(a,b))
  self.assertTrue(torch.equal(base.target_actions(x),m.target_actions(x)));np.testing.assert_array_equal(base.predict(x.numpy())[0],m.predict(x.numpy())[0])
  a=torch.nn.functional.cross_entropy(base.branches(x)[0],base.classes(y));b=torch.nn.functional.cross_entropy(m.branches(x)[0],m.classes(y));ag=torch.autograd.grad(a,tuple(base.trunk.parameters()));bg=torch.autograd.grad(b,tuple(m.trunk.parameters()),retain_graph=True)
  self.assertTrue(all(torch.equal(a,b)for a,b in zip(ag,bg)));b.backward();self.assertEqual(int(torch.count_nonzero(m.geometry_head[0].weight.grad)),0);self.assertGreater(int(torch.count_nonzero(m.geometry_head[2].weight.grad)),0)
 def test_actual_head_learning_and_optimizer_membership(self):
  base,x,y=self.fixture();m,_=migrate(base,np.zeros(24),np.ones(24));o=torch.optim.Adam(m.parameters(),lr=1e-4);self.assertEqual({id(p)for g in o.param_groups for p in g['params']},{id(p)for p in m.parameters()});before=m.geometry_head[2].weight.detach().clone()
  for _ in range(3):self.update(m,o,x,y)
  self.assertFalse(torch.equal(before,m.geometry_head[2].weight));self.assertEqual(int(o.state[m.geometry_head[0].weight]['step']),3)
 def test_checkpoint_actual_adam_and_resume_exact(self):
  base,x,y=self.fixture();m,_=migrate(base,np.zeros(24),np.ones(24));o=torch.optim.Adam(m.parameters(),lr=1e-4)
  for _ in range(3):self.update(m,o,x,y)
  with TemporaryDirectory()as tmp:
   p=Path(tmp)/'model.pt';m.save(p,dict(test_only=True));rng=torch.get_rng_state().clone();other=GeometryLateralBC.load(p);self.assertTrue(torch.equal(rng,torch.get_rng_state()));self.assertTrue(torch.equal(m(x),other(x)));oo=torch.optim.Adam(other.parameters(),lr=1e-4);oo.load_state_dict(deepcopy(o.state_dict()))
   for _ in range(3):self.update(m,o,x,y);self.update(other,oo,x,y)
   for key,value in m.state_dict().items():self.assertTrue(torch.equal(value,other.state_dict()[key]),key)
   for a,b in zip(o.state.values(),oo.state.values()):
    for key in a:self.assertTrue(torch.equal(a[key],b[key]))
   bad=torch.load(p,weights_only=True);bad['source_hashes']['causal_kinematics.py']='wrong';torch.save(bad,p)
   with self.assertRaises(ValueError):GeometryLateralBC.load(p)
 def test_statistics_and_format_guards(self):
  base,_,_=self.fixture();m,_=migrate(base,np.zeros(24),np.ones(24))
  for c,s in [(np.zeros(23),np.ones(24)),(np.zeros(24),np.zeros(24)),(np.full(24,np.nan),np.ones(24)),(np.ones(24),np.ones(24))]:
   with self.assertRaises(ValueError):m.set_statistics(c,s)
  with TemporaryDirectory()as tmp:
   p=Path(tmp)/'model.pt';m.save(p,{})
   with self.assertRaises(ValueError):LateralModeBC.load(p)
  self.assertEqual(set(source_hashes()),{'causal_kinematics.py','lateral_mode_bc.py','geometry_lateral_bc.py'})
if __name__=='__main__':unittest.main()
