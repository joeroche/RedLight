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
if __name__=='__main__':unittest.main()
