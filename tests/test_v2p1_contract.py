"""Executable additive v2.1 contract checks; no sealed files are accessed."""
import unittest
from streetcraft import v2_contract as frozen
from streetcraft import v2p1_contract as c


class ContractV2p1Tests(unittest.TestCase):
    def test_observation_dimensions_hash_and_units(self):
        self.assertEqual((c.ACTOR_SLOT_COUNT, c.OBS_FRAME_DIM, c.OBS_DIM), (34, 500, 1000))
        self.assertEqual(tuple(s.name for s in c.ACTOR_SLOTS[-8:]), c.PARKED_SLOT_NAMES)
        self.assertEqual(c.V2P1_OBS_SCHEMA_HASH, c.compute_obs_schema_hash())
        self.assertNotEqual(c.OBS_SCHEMA_HASH, frozen.OBS_SCHEMA_HASH)
        self.assertEqual(len(c.OBS_LOW), 1000)
        self.assertIn('ego longitudinal', next(f.unit for f in c.GLOBAL_FEATURE_SPEC if f.name == 'ego_acceleration'))
        self.assertEqual(c.RADIAL_CLIP_METERS, 70.)

    def test_world_and_exact_tick_dwell(self):
        self.assertEqual(c.WORLD.corridor_x, (-15., 130.))
        self.assertEqual(c.WORLD.goal_x, 96.)
        self.assertEqual(c.REQUIRED_RECOVERY_TICKS*c.PHYSICS_DT, 1.)
        self.assertEqual(c.REQUIRED_RECOVERY_TICKS, 500)
        self.assertEqual(frozen.WORLD.corridor_x, (-15., 115.))

    def test_severity_thresholds_and_strict_harm_order(self):
        for speed, severity in ((0., 'vru_minor'), (.79999, 'vru_minor'), (.8, 'vru_moderate'), (2.49999, 'vru_moderate'), (2.5, 'vru_severe')):
            self.assertEqual(c.vru_severity(speed), severity)
        # Compare coefficients: strict constant and quadratic ordering proves all nonnegative speeds.
        for band in c.VRU_SEVERITY_BANDS.values():
            vehicle, prop, animal = (c.HARM_TIERS[n] for n in ('MOVING_VEHICLE', 'PROPERTY', 'ANIMAL'))
            self.assertGreater(band.B, vehicle.B); self.assertGreater(band.k, vehicle.k)
            for speed in (0., .8, 2.5, 100., 1e6):
                self.assertGreater(band.harm(speed), vehicle.harm(speed))
                self.assertGreater(vehicle.harm(speed), prop.harm(speed))
                self.assertGreater(prop.harm(speed), animal.harm(speed))

    def test_identical_numeric_seed_guard_and_schema(self):
        self.assertIs(c.assert_seed_allowed, frozen.assert_seed_allowed)
        self.assertEqual(c.TRAJ_V2P1_SCHEMA_VERSION, 'v2.1-hi')
        self.assertIn('physical_actions', c.TRAJ_REQUIRED_KEYS)
        self.assertIn('npc_contact_offsets', c.TRAJ_REQUIRED_KEYS)


if __name__ == '__main__':
    unittest.main()
