"""Association guards for the explicitly declared transfer experiment."""
import copy
import importlib.util
import json
from pathlib import Path
import unittest
import sys

PATH = Path(__file__).resolve().parents[1] / 'scripts/collect_rain_transfer_baseline.py'
spec = importlib.util.spec_from_file_location('rain_transfer', PATH)
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


class TransferGuards(unittest.TestCase):
    def setUp(self):
        release = json.loads(worker.RELEASE.read_text())
        self.dry = release['policies']['sac']['facts']['wrapper_semantics']
        self.rain = release['policies']['sac_rain']['facts']['wrapper_semantics']
        self.manifest = {'files': {'src/physics.py': 'source-sha'}}

    def guard(self, dry=None, rain=None, manifest=None):
        return worker.guard_transfer(dry or self.dry, rain or self.rain, self.rain,
                                     self.manifest, manifest or self.manifest)

    def test_exact_actual_release_association_is_explicit_transfer(self):
        result = self.guard()
        self.assertFalse(result['native_training_compatibility_claim'])
        self.assertNotEqual(self.dry, self.rain)

    def test_foreign_training_manifest_rejected(self):
        with self.assertRaisesRegex(ValueError, 'source manifest mismatch'):
            self.guard(manifest={'files': {'src/physics.py': 'different'}})

    def test_foreign_observation_schema_rejected(self):
        dry = copy.deepcopy(self.dry)
        dry['obs_schema_hash'] = 'foreign-schema'
        with self.assertRaisesRegex(ValueError, 'obs_schema_hash'):
            self.guard(dry=dry)

    def test_foreign_base_physics_rejected(self):
        dry = copy.deepcopy(self.dry)
        dry['base_source_digest'] = 'foreign-physics'
        with self.assertRaisesRegex(ValueError, 'base_source_digest'):
            self.guard(dry=dry)

    def test_foreign_wrapper_source_rejected(self):
        dry = copy.deepcopy(self.dry)
        dry['sources']['v2p1_legality.py'] = 'foreign'
        with self.assertRaisesRegex(ValueError, 'sources'):
            self.guard(dry=dry)

    def test_foreign_rain_environment_rejected(self):
        rain = copy.deepcopy(self.rain)
        rain['config']['rain'] = False
        with self.assertRaisesRegex(ValueError, 'actual released Rain'):
            self.guard(rain=rain)

    def test_changed_base_reward_rejected(self):
        dry = copy.deepcopy(self.dry)
        dry['effective_base_reward']['clear_reward'] += 1
        with self.assertRaisesRegex(ValueError, 'effective_base_reward'):
            self.guard(dry=dry)

    def test_decoder_or_other_training_wrapper_rejected(self):
        dry = copy.deepcopy(self.dry)
        dry['config']['use_safe_targets'] = True
        with self.assertRaisesRegex(ValueError, 'dry direct policy'):
            self.guard(dry=dry)

    def test_unknown_semantics_not_silently_accepted(self):
        dry = copy.deepcopy(self.dry)
        dry['new_physics'] = True
        with self.assertRaisesRegex(ValueError, 'Unknown transfer wrapper'):
            self.guard(dry=dry)

    def test_matched_initial_hashes_required(self):
        expected = dict(initial_observation_sha256='obs', initial_physical_state_sha256='physical')
        worker.require_initial_match('obs', 'physical', expected)
        with self.assertRaisesRegex(ValueError, 'initial_observation'):
            worker.require_initial_match('foreign', 'physical', expected)
        with self.assertRaisesRegex(ValueError, 'initial_physical'):
            worker.require_initial_match('obs', 'foreign', expected)

    def test_ordinary_dry_loader_still_rejects_rain_wrapper(self):
        # Keep frozen-source loading isolated from other tests' simulator imports.
        # The real compatibility guard must remain active in the full suite.
        import os
        import subprocess
        if os.environ.get('REDLIGHT_AUDIT_CHILD') != 'rain_transfer':
            result = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()),
                 'TransferGuards.test_ordinary_dry_loader_still_rejects_rain_wrapper'],
                env=dict(os.environ, PYTHONPATH=str(PATH.parent),
                         REDLIGHT_AUDIT_CHILD='rain_transfer', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1'),
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            return
        sys.path.insert(0, str(PATH.parent))
        from legal_policy_release import load_policy
        model, env, provenance = load_policy(worker.RELEASE, 'sac', record=False)
        try:
            env.assert_compatible(model.wrapper_semantics)
            self.assertEqual(provenance['checkpoint_sha256'], worker.DRY_SHA)
            with self.assertRaisesRegex(ValueError, 'Wrapper semantics mismatch'):
                env.assert_compatible(self.rain)
        finally:
            env.close()

    def test_real_closed_archives_bind_results_and_exact_initial_state(self):
        import numpy as np
        out = PATH.parents[1] / '.viz/rain-transfer'
        if not (out / 'COMPLETED.json').is_file():
            self.skipTest('Run the one-case collection before its artifact audit')
        rain_result = json.loads((worker.CASE / 'rain-d10.result.json').read_text())
        transfer_result = json.loads((out / 'dry-sac-transferred-to-rain-6801-d1.result.json').read_text())
        for path, result in [(worker.CASE / 'rain-d10.npz', rain_result),
                             (out / 'dry-sac-transferred-to-rain-6801-d1.npz', transfer_result)]:
            self.assertEqual(worker.sha(path), result['archive_sha256'])
            with np.load(path, allow_pickle=False) as a:
                meta = json.loads(str(a['metadata_json']))
                for key, value in result.items():
                    if key != 'archive_sha256':
                        self.assertEqual(meta['comparison'][key], value, key)
                self.assertTrue(a['terminated'][-1] or a['truncated'][-1])
                self.assertTrue(np.isfinite(a['observations']).all())
                self.assertTrue(np.isfinite(a['actions']).all())
                self.assertTrue((abs(a['actions']) <= 1).all())
                self.assertEqual(a['observations'].shape[1:], (1000,))
                self.assertEqual(a['actions'].shape[1:], (2,))
                self.assertTrue(meta['rain'])
                self.assertEqual(meta['wrapper_semantics'], self.rain)
                self.assertEqual(meta['source_digest'], self.rain['base_source_digest'])
                self.assertEqual(str(a['obs_schema_hash']), self.rain['obs_schema_hash'])
                worker.require_initial_match(worker.digest_arrays(a['observations'][0]),
                    worker.digest_arrays(a['qpos_hi'][0], a['qvel_hi'][0]), rain_result)
                if result['policy'] == 'sac':
                    self.assertEqual(meta['controller_provenance']['wrapper_semantics'], self.dry)
                    self.assertTrue(meta['controller_provenance']['explicit_transfer']['explicit_transfer'])
                    self.assertEqual(meta['controller_provenance']['checkpoint_sha256'], worker.DRY_SHA)
                else:
                    self.assertEqual(meta['controller_provenance']['checkpoint_sha256'], worker.RAIN_SHA)


if __name__ == '__main__':
    unittest.main()
