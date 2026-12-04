import unittest
import numpy as np
from streetcraft.vector_env import make_v2_vec
from streetcraft.v2_contract import RewardConfig
class ParallelPublicEvalTests(unittest.TestCase):
 def test_parallel_fixed_cases_match_serial_through_autoreset(self):
  cases=[(6000,.2),(7000,.85)];a=make_v2_vec(RewardConfig(),cases=cases);b=make_v2_vec(RewardConfig(),cases=cases,parallel_cases=True)
  try:
   np.testing.assert_array_equal(a.reset(),b.reset())
   for steer in (0.,.1,-.1):
    command=np.array([[steer,-.25],[steer,-.25]],np.float32)
    left=a.step(command);right=b.step(command)
    for i in (0,2):np.testing.assert_array_equal(left[i],right[i])
    # HARD LIMIT: why: SB3 DummyVec stores float32 rewards while SubprocVec returns float64; drop when: upstream dtypes converge.
    np.testing.assert_array_equal(left[1],right[1].astype(np.float32))
   for env in (a,b):env.env_method('__setattr__','steps',1199)
   left=a.step(command);right=b.step(command)
   for i in (0,2):np.testing.assert_array_equal(left[i],right[i])
   np.testing.assert_array_equal(left[1],right[1].astype(np.float32))
   for x,y in zip(left[3],right[3]):
    np.testing.assert_array_equal(x['terminal_observation'],y['terminal_observation'])
    for key in ('seed','timeout','goal_reached','episode_return'):self.assertEqual(x[key],y[key])
  finally:a.close();b.close()
