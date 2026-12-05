import unittest
from streetcraft.bicycle_learning import parameters,public_tasks
class BicycleLearningTests(unittest.TestCase):
    def test_seeded_speed_ranges_and_public_coverage(self):
        for d in [0.,.2,.5,.85,1.]:
            for seed in range(2200,2220):
                p=parameters(seed,d);self.assertEqual(p,parameters(seed,d));self.assertGreaterEqual(p['ego_speed'],6+7.5*d);self.assertLessEqual(p['ego_speed'],8+6*d);self.assertGreaterEqual(p['tail_gap'],1.5)
        rows=public_tasks();self.assertEqual(len(rows),36);self.assertTrue(all(6000<=seed<8000 for _,seed,_,_ in rows));self.assertEqual({p['maneuver']for split,_,_,p in rows if split=='bicycle_varied'},{'stay','abort','cutin'})
    def test_reject_invalid_development_parameters(self):
        for seed,d in [(1,.5),(2200,-.1),(2200,1.1)]:
            with self.assertRaises(ValueError):parameters(seed,d)
    def test_recovery_accepts_unblocked_lane_but_rejects_unsafe_inlane_leader(self):
        from streetcraft.bicycle_recovery import BicycleRecoveryEnv,BicycleRecoveryMetrics
        for bicycle_y,expected in [(-3.15,True),(-1.8,False)]:
            env=BicycleRecoveryEnv(ego_x=14.,ego_speed=14.,tail_gap=1.5,bicycle_lead=10.,bicycle_y=bicycle_y,maneuver='stay')
            try:
                env.reset(seed=6100,options={'difficulty':.85});metric=BicycleRecoveryMetrics();state=metric.update(env,1.)
                self.assertFalse(state['bicycle_passed']);self.assertEqual(state['unblocked_lane'],expected);self.assertEqual(state['recovered'],expected)
            finally:env.close()
    def test_passing_bicycle_does_not_waive_former_tailgater_headway(self):
        import mujoco
        from streetcraft.bicycle_recovery import BicycleRecoveryEnv,BicycleRecoveryMetrics
        env=BicycleRecoveryEnv(ego_x=14.,ego_speed=14.,tail_gap=1.5,maneuver='stay')
        try:
            env.reset(seed=6100,options={'difficulty':.85});env.actors._place_free('cyc_0',5.,-1.8,0.,0.,4.5,0.)
            env.actors.cars['tailgater'].reset_state(env.model,env.data,20.,-1.8,0.,14.);mujoco.mj_forward(env.model,env.data)
            state=BicycleRecoveryMetrics().update(env,1.);self.assertTrue(state['bicycle_passed']);self.assertFalse(state['safe_following']);self.assertFalse(state['unblocked_lane']);self.assertFalse(state['recovered'])
        finally:env.close()
if __name__=='__main__':unittest.main()
