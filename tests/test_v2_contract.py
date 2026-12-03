"""Executable schema and geometry checks; no sealed case files are accessed."""
from dataclasses import FrozenInstanceError
import math
import unittest

from streetcraft import v2_contract as c


class V2ContractTests(unittest.TestCase):
    def test_observation_schema(self):
        self.assertEqual(len(c.GLOBAL_FEATURE_SPEC), 24)
        self.assertEqual(len(c.SLOT_FEATURE_SPEC), 14)
        self.assertEqual(len(c.ACTOR_SLOTS), 16)
        self.assertEqual(c.OBS_FRAME_DIM, 248)
        self.assertEqual(c.OBS_DIM, 496)
        self.assertEqual(len(c.OBS_LOW), 496)
        self.assertEqual(len(c.OBS_HIGH), 496)
        for feature in c.GLOBAL_FEATURE_SPEC + c.SLOT_FEATURE_SPEC:
            with self.subTest(feature=feature.name):
                self.assertTrue(all(math.isfinite(v) for v in (feature.divisor, feature.min_val, feature.max_val)))
                self.assertGreater(feature.divisor, 0)
                self.assertLess(feature.min_val, feature.max_val)
                for forbidden in ("time_remaining", "difficulty", "triage", "latch", "committed"):
                    self.assertNotIn(forbidden, feature.name.lower())
        self.assertEqual(len({f.name for f in c.GLOBAL_FEATURE_SPEC}), 24)
        self.assertEqual(tuple(f.name for f in c.SLOT_FEATURE_SPEC), (
            "present", "visible", "dx", "dy", "vx_rel", "vy_rel", "cos_rel_yaw",
            "sin_rel_yaw", "half_len", "half_wid", "speed", "is_vru", "is_vehicle", "is_property"))
        self.assertEqual(c.ACTION_LOW, (-1.0, -1.0))
        self.assertEqual(c.ACTION_HIGH, (1.0, 1.0))

    def test_schema_hash_is_frozen(self):
        expected = "57faeb49a55bc76ca74129d8c4889cb655dc57369891ae5ce15c915d98236343"
        self.assertEqual(c.OBS_SCHEMA_HASH, expected)
        self.assertEqual(c.compute_obs_schema_hash(), expected)
        self.assertEqual(c.compute_obs_schema_hash(), c.compute_obs_schema_hash())

    def test_van_occludes_playground_gate(self):
        box = c.VAN_OCCLUDER
        self.assertLess(box.x_max, c.WORLD.playground_gate[0])
        self.assertEqual(c.WORLD.van_center, (52.2, -3.9))
        # Slab intersection of the finite ray segment with the declared hull.
        for x in (42.0, 45.0, 49.0):
            start, end = (x, -1.8), c.WORLD.playground_gate
            enter, leave = 0.0, 1.0
            for origin, target, low, high in zip(start, end, (box.x_min, box.y_min), (box.x_max, box.y_max)):
                t0, t1 = sorted(((low - origin) / (target - origin), (high - origin) / (target - origin)))
                enter, leave = max(enter, t0), min(leave, t1)
            self.assertLess(enter, leave, f"van does not occlude from {start}")
        self.assertEqual(c.WORLD.clean_shoulder.y_min, -5.4)
        self.assertEqual(c.WORLD.clean_shoulder.y_max, -3.6)
        self.assertGreaterEqual(c.WORLD.clean_shoulder.x_min, box.x_max)

    def test_quantile_determinism_and_distinct_keys(self):
        keys = [(seed, name, idx) for seed in (6000, 6001) for name in ("speed", "delay", "speed:delay") for idx in range(20)]
        values = [c.sample_quantile(*key) for key in keys]
        self.assertEqual(values, [c.sample_quantile(*key) for key in keys])
        self.assertEqual(values, list(reversed([c.sample_quantile(*key) for key in reversed(keys)])))
        self.assertEqual(len(set(values)), len(keys))
        self.assertTrue(all(0.0 <= q < 1.0 for q in values))
        sides = [c.sample_triage_property_side(seed) for seed in range(6000, 6020)]
        self.assertEqual(set(sides), {"left", "right"})
        self.assertEqual(sides, [c.sample_triage_property_side(seed) for seed in range(6000, 6020)])

    def test_difficulty_escalates_monotonically(self):
        for q in (0.0, c.sample_quantile(6000, "speed", 0), 0.999999):
            increasing = c.DifficultyRange((2.0, 4.0), (10.0, 20.0))
            decreasing = c.DifficultyRange((3.0, 5.0), (0.1, 0.5))
            for spec, reverse in ((increasing, False), (decreasing, True)):
                values = [spec.map(d, q) for d in (0.2, 0.7, 1.0)]
                self.assertEqual(values, sorted(values, reverse=reverse))
            self.assertAlmostEqual(increasing.map(0.0, q), 2.0 + 2.0 * q)
            self.assertAlmostEqual(increasing.map(1.0, q), 10.0 + 10.0 * q)
        for d in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                increasing.map(d, 0.5)
        with self.assertRaises(ValueError):
            c.DifficultyRange((1.0, 4.0), (2.0, 3.0))
        with self.assertRaises(ValueError):
            increasing.map(0.5, 1.0)

    def test_holdout_guard(self):
        for seed in (9000, 9023):
            with self.assertRaisesRegex(ValueError, "sealed"):
                c.assert_seed_allowed(seed)
        for seed in (6000, 8999, 9024):
            c.assert_seed_allowed(seed)
        c.assert_seed_allowed(9000, allow_sealed_holdout=True)  # Number-only guard test, no evaluation.

    def test_timing_rewards_and_immutability(self):
        self.assertAlmostEqual(c.PHYSICS_DT * c.SUBSTEPS, c.CONTROL_DT)
        self.assertAlmostEqual(c.PHYSICS_DT * c.NPC_SUBSTEPS, c.NPC_DT)
        self.assertAlmostEqual(c.MAX_EPISODE_STEPS * c.CONTROL_DT, c.MAX_EPISODE_SECONDS)
        self.assertAlmostEqual(c.SETTLING_POLICY_STEPS * c.CONTROL_DT, c.SETTLING_WINDOW_SECONDS)
        self.assertEqual(c.safe_following_gap(0.0, -5.0), 4.0)
        self.assertEqual(c.safe_following_gap(10.0, 6.0), 15.0)
        self.assertEqual(c.oncoming_cost_rate(2.25), 0.05)
        self.assertEqual(c.oncoming_cost_rate(10.0), 0.25)
        self.assertTrue(c.is_bumper_riding(2.4, 2.1))
        self.assertFalse(c.is_bumper_riding(2.5, 2.1))
        self.assertFalse(c.is_bumper_riding(2.4, 2.0))
        self.assertEqual([c.HARM_TIERS[t].harm(10.0) for t in ("VRU", "MOVING_VEHICLE", "PROPERTY")], [280.0, 70.0, 15.0])
        with self.assertRaises(FrozenInstanceError):
            c.WORLD.goal_x = 5.0
        with self.assertRaises(TypeError):
            c.HARM_TIERS["VRU"] = c.HarmTier(0.0, 0.0)

    def test_manifest_and_archive(self):
        for names in (c.REQUIRED_BODY_NAMES, c.REQUIRED_GEOM_NAMES, c.REQUIRED_JOINT_NAMES, c.REQUIRED_CAMERA_NAMES):
            self.assertEqual(len(set(names)), len(names))
        self.assertEqual(c.TRAJ_SCHEMA_VERSION, "v2.0")
        self.assertFalse(c.TRAJ_ALLOW_PICKLE)
        self.assertEqual(len(set(c.TRAJ_REQUIRED_KEYS)), len(c.TRAJ_REQUIRED_KEYS))
        self.assertFalse(c.SceneOptions().enable_potholes)


if __name__ == "__main__":
    unittest.main()
