import unittest
from streetcraft.packed_runner import replay_mb
class ReplayReserveTests(unittest.TestCase):
 def test_full_replay_reserve_matches_actual_sb3_array_storage(self):
  import numpy as np
  from gymnasium.spaces import Box
  from streetcraft.sac_rlpd import MixedReplayBuffer
  n=32;b=MixedReplayBuffer(n,Box(-1,1,(776,),dtype=np.float32),Box(-1,1,(2,),dtype=np.float32),n_envs=4,demo_batch_size=0)
  actual=sum(getattr(b,k).nbytes for k in ('observations','next_observations','actions','rewards','dones','timeouts'))/1024**2
  self.assertEqual(replay_mb({'buffer_size':n}),actual);self.assertEqual(replay_mb({'buffer_size':n},n*2),actual)
if __name__=='__main__':unittest.main()
