import unittest
from dataclasses import asdict
import numpy as np
from streetcraft.vector_env import make_v2_vec
from streetcraft.prefix_curriculum import PrefixCurriculumEnv
from streetcraft.v2_contract import RewardConfig
class PrefixTests(unittest.TestCase):
 def test_prefill_uses_real_steps_and_never_changes_nominal_eval(self):
  e=PrefixCurriculumEnv(curriculum_probability=1.,target_x=20.)
  try:
   obs,info=e.reset(seed=7005,options={'difficulty':.85});self.assertGreater(e.prefix_steps,0);self.assertGreaterEqual(e.data.xpos[e.ego_id,0],20);self.assertAlmostEqual(e.data.time,1.8);self.assertEqual(obs.shape,(776,))
  finally:e.close()
  a=make_v2_vec(asdict(RewardConfig()),cases=[(6000,.2)]);b=make_v2_vec(asdict(RewardConfig()),cases=[(6000,.2)],prefix_curriculum=True,ego_randomization=True)
  try:np.testing.assert_array_equal(a.reset(),b.reset());self.assertFalse(hasattr(b.envs[0],'prefix_steps'));self.assertFalse(hasattr(b.envs[0],'ego_dynamics'))
  finally:a.close();b.close()
if __name__=='__main__':unittest.main()
