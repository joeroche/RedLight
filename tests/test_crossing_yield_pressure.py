import copy,unittest
import numpy as np
from streetcraft.crossing_yield_pressure import CrossingYieldPressureEnv
from streetcraft.actors import V2Actors

class CrossingYieldPressureTests(unittest.TestCase):
    def test_target_never_accelerates_npc_and_non_tail_is_unchanged(self):
        e=CrossingYieldPressureEnv()
        try:
            obs,_=e.reset(seed=6002,options={'difficulty':.85});self.assertEqual(obs.shape,(776,))
            for name in ['tailgater','oncoming','runner']:
                before=V2Actors._vru_speed(e.actors,name,12.,0.);after=e.actors._vru_speed(name,12.,0.)
                self.assertLessEqual(after,before)
                if name!='tailgater':self.assertEqual(after,before)
            clone=copy.deepcopy(e)
            try:
                self.assertIs(clone.actors._vru_speed.__self__,clone.actors)
                for _ in range(3):
                    obs,*_=clone.step([0.,-1.]);self.assertTrue(np.isfinite(obs).all())
            finally:clone.close()
        finally:e.close()
