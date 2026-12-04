import unittest
from unittest.mock import patch
import mujoco,numpy as np
from streetcraft.recovery_arena import RecoveryArenaEnv
from streetcraft.arena_controller import observable_arena_action
class RecoveryArenaTests(unittest.TestCase):
 def test_real_absence_delayed_buffers_and_no_absent_controllers(self):
  e=RecoveryArenaEnv()
  try:
   o,_=e.reset(seed=6002,options={'difficulty':.85});self.assertEqual(o.shape,(776,));self.assertEqual(sum(e.actors.present.values()),2)
   slots=o[-388+24:].reshape(26,14);self.assertEqual(int(slots[:,0].sum()),2)
   self.assertEqual(e.actors._tail_delay[0][1],e.actors._follower_lead());self.assertEqual(e.actors._oncoming_delay[0][1],e.actors._oncoming_lead())
   with patch.object(e.actors,'_step_main_traffic',side_effect=AssertionError('absenttrafficloop')):
    nxt,*_=e.step(observable_arena_action(o));self.assertTrue(e.observation_space.contains(nxt))
  finally:e.close()
 def test_substep_npc_collision_cannot_hide_behind_zero_ego_harm(self):
  e=RecoveryArenaEnv()
  try:
   e.reset(seed=6002,options={'difficulty':.85});a=e.actors;x,y=e.data.xpos[a.cars['tailgater'].body_id,:2]
   a.cars['runner'].reset_state(e.model,e.data,float(x),float(y),-np.pi/2,0.);mujoco.mj_forward(e.model,e.data)
   _,_,_,_,i=e.step(np.array([0.,0.],np.float32));self.assertTrue(e.arena_npc_contacts);self.assertEqual(i['total_harm'],0.)
  finally:e.close()
