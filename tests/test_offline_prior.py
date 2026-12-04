"""Check that offline initialization cannot train on truncated return tails."""
import importlib.util,unittest,tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
spec=importlib.util.spec_from_file_location('prior',Path(__file__).parents[1]/'scripts/build_bc_mc_prior.py');prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
class PriorTests(unittest.TestCase):
 def test_terminal_returns_and_clean_actor_selection(self):
  lengths=np.full(96,2);ends=np.cumsum(lengths)-1
  f=np.zeros((192,4));f[ends,1]=1
  masks=np.ones((192,1));masks[ends]=0;masks[ends[3]]=1
  bank=SimpleNamespace(actions=np.zeros((192,2)),bootstrap_masks=masks,rewards=np.ones((192,1)))
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'bank.npz';np.savez(p,episode_lengths=lengths,features=f,impacts=np.array([[ends[4],0.]]),seeds=np.arange(1000,1096))
   ag,cg,returns,r=prior.corpus(p,bank,.5)
  self.assertEqual(r['clean_actor_episodes'],95);self.assertEqual(r['terminal_mc_episodes'],95)
  self.assertEqual(r['excluded_mc_timeouts'],1)
  np.testing.assert_array_equal(returns[:2],[1.5,1.]);np.testing.assert_array_equal(returns[6:8],[0,0])
  idx=prior.sample(cg,np.random.RandomState(4),10000);self.assertFalse(np.isin(idx,[6,7]).any())
  idx=prior.sample(ag,np.random.RandomState(4),10000);self.assertFalse(np.isin(idx,[8,9]).any())
if __name__=='__main__':unittest.main()
