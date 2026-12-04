import unittest,mujoco
from streetcraft.recovery_arena import RecoveryArenaEnv
from streetcraft.recovery_metrics import RecoveryMetrics
class RecoveryFinishTests(unittest.TestCase):
 def test_later_departure_cannot_retain_recovery_success(self):
  e=RecoveryArenaEnv();e.reset(seed=6002,options={'difficulty':.85});metric=RecoveryMetrics()
  try:
   e.actors.cars['ego'].reset_state(e.model,e.data,60.,-1.8,0.,8.);mujoco.mj_forward(e.model,e.data)
   for _ in range(21):metric.update(e,.05)
   self.assertTrue(metric.recovered)
   e.actors.cars['ego'].reset_state(e.model,e.data,61.,1.45,0.,8.);mujoco.mj_forward(e.model,e.data);metric.update(e,.05);self.assertFalse(metric.recovered);self.assertTrue(metric.ever_recovered)
  finally:e.close()
