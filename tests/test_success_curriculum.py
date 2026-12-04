import unittest
from streetcraft.success_curriculum import DifficultyCurriculum
from streetcraft.sweep import BASE,inference
from streetcraft.vector_env import make_v2_vec


class SuccessCurriculumTests(unittest.TestCase):
    def test_progress_requires_full_clean_window_and_saturates(self):
        c=DifficultyCurriculum()
        for _ in range(31):self.assertFalse(c.observe(True))
        self.assertAlmostEqual(c.cap,.35);self.assertTrue(c.observe(True));self.assertAlmostEqual(c.cap,.5)
        for _ in range(6*32):c.observe(True)
        self.assertEqual(c.cap,1.)
        for _ in range(64):self.assertFalse(c.observe(False))

    def test_failures_hold_stage_and_recent_recovery_can_advance(self):
        c=DifficultyCurriculum()
        for _ in range(64):self.assertFalse(c.observe(False))
        self.assertEqual(c.cap,.35)
        for _ in range(26):c.observe(True)
        self.assertAlmostEqual(c.cap,.5)

    def test_guarded_training_domain_and_fixed_cases_remain_nominal(self):
        self.assertNotEqual(inference(BASE),inference(BASE|{'success_curriculum':True}))
        env=make_v2_vec(BASE['reward_config'],cases=[(7000,.7)],success_curriculum=True)
        try:
            env.reset();raw=env.envs[0];self.assertEqual(raw.difficulty,.7)
            self.assertFalse(hasattr(raw,'difficulty_curriculum'))
        finally:env.close()


if __name__=='__main__':unittest.main()
