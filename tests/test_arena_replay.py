import unittest
import mujoco,numpy as np
from streetcraft.recovery_arena import RecoveryArenaEnv
from streetcraft.scene_builder import build_v2_scene_xml
from streetcraft.arena_replay import static_actor_state,apply_static_actor_state
class ArenaReplayTests(unittest.TestCase):
 def test_recorded_static_transform_reproduces_actual_episode_state(self):
  e=RecoveryArenaEnv();e.reset(seed=6002,options={'difficulty':.85})
  try:
   model=mujoco.MjModel.from_xml_string(build_v2_scene_xml());data=mujoco.MjData(model);metadata=dict(worktree_static_actor_model_state=static_actor_state(e));apply_static_actor_state(model,metadata);data.mocap_pos[:]=e.data.mocap_pos;data.mocap_quat[:]=e.data.mocap_quat;mujoco.mj_forward(model,data)
   for n in ['van','construction']:np.testing.assert_array_equal(data.xpos[model.body(n).id],e.data.xpos[e.model.body(n).id])
   with self.assertRaises(ValueError):apply_static_actor_state(model,{'worktree_static_actor_model_state':{'ego':metadata['worktree_static_actor_model_state']['van']}})
  finally:e.close()
