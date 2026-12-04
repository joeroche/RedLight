import unittest
from dataclasses import asdict
import numpy as np
from streetcraft.vector_env import make_v2_vec
from streetcraft.v2_contract import RewardConfig
class DomainTests(unittest.TestCase):
 def test_randomization_is_training_only_and_public_cases_stay_nominal(self):
  cfg=asdict(RewardConfig());training=make_v2_vec(cfg,n_envs=1,ego_randomization=True)
  nominal=make_v2_vec(cfg,cases=[(6000,.2)]);evaluation=make_v2_vec(cfg,cases=[(6000,.2)],ego_randomization=True)
  try:
   training.reset();self.assertTrue(all(.9<=v<=1.1 for v in training.envs[0].ego_dynamics.values()))
   np.testing.assert_array_equal(nominal.reset(),evaluation.reset());self.assertFalse(hasattr(evaluation.envs[0],'ego_dynamics'))
   for _ in range(4):
    a=np.array([[0.,-.2]],np.float32);x=nominal.step(a);y=evaluation.step(a)
    np.testing.assert_array_equal(x[0],y[0]);np.testing.assert_array_equal(x[1],y[1])
  finally:training.close();nominal.close();evaluation.close()
if __name__=='__main__':unittest.main()
