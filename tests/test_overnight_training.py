import unittest
import numpy as np
from streetcraft.vector_env import make_v2_vec
from streetcraft.v2_contract import RewardConfig
class OvernightTrainingTests(unittest.TestCase):
    def test_smooth_penalty_preserves_physics_and_resets(self):
        base=make_v2_vec(RewardConfig(),cases=[(7000,.7)])
        variant=make_v2_vec(RewardConfig(),cases=[(7000,.7)],steer_rate_cost=.02)
        try:
            np.testing.assert_array_equal(base.reset(),variant.reset())
            for steer in (.5,-.5,.25):
                action=np.array([[steer,0]],np.float32)
                a,r,done,_=base.step(action);b,s,other,info=variant.step(action)
                np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(done,other)
                self.assertLessEqual(float(s[0]),float(r[0]))
                self.assertIn('steer_rate',info[0]['reward_parts'])
            variant.reset();base.reset()
            a,r,_,_=base.step(np.array([[0,0]],np.float32));b,s,_,_=variant.step(np.array([[0,0]],np.float32))
            np.testing.assert_array_equal(a,b);np.testing.assert_allclose(r,s)
        finally:base.close();variant.close()
    def test_animal_repricing_preserves_harm_order(self):
        from streetcraft.sac_rlpd import reprice
        z=dict(features=np.zeros((5,4)),oncoming=np.zeros((0,2)),follow=np.zeros((0,4)),physics_dt=.002,impacts=np.array([[i,i,1.,4.] for i in range(5)]))
        rewards=reprice(z,RewardConfig()).flatten()
        self.assertTrue(np.all(np.diff(rewards[:4])>0))
        self.assertEqual(rewards[3],rewards[4])
