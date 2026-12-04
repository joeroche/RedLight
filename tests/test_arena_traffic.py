import unittest,numpy as np
from streetcraft.arena_traffic import TrafficRecoveryArenaEnv
from streetcraft.arena_controller import observable_arena_action
class TrafficArenaTests(unittest.TestCase):
 def test_reset_presence_contacts_and_buffers(self):
  for count in [1,2]:
   e=TrafficRecoveryArenaEnv(oncoming_count=count)
   try:
    o,_=e.reset(seed=6002,options={'difficulty':.85});self.assertEqual(sum(e.actors.present.values()),2+count)
    for n in ['oncoming','oncoming2'][:count]:self.assertNotEqual(e.model.geom_contype[e.actors._hulls[n]],0)
    self.assertEqual(e.actors._oncoming_delay[0][1],e.actors._oncoming_lead());o,r,t,tr,i=e.step(observable_arena_action(o));self.assertTrue(np.isfinite(o).all())
   finally:e.close()
