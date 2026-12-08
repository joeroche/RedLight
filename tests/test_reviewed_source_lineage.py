"""A training variant cannot inherit review after changing simulation inputs."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from legal_policy_release import reviewed_contract


class ReviewedSourceLineage(unittest.TestCase):
    def setUp(self):
        wrappers = {'src/streetcraft/'+name: str(i)*64 for i, name in enumerate(
            ('v2p1_unified.py','v2p2_triage.py','v2p1_legality.py'), 1)}
        self.parent = dict(legal_ready=dict(ready=True, source_hashes=wrappers),
                           files=dict(wrappers, **{'assets/car.obj':'4'*64}))
        self.variant = dict(base_source_manifest=copy.deepcopy(self.parent),
            parent_v4_manifest_sha256=hashlib.sha256(json.dumps(self.parent,indent=2).encode()).hexdigest(),
            files=copy.deepcopy(self.parent['files']))

    def test_training_only_variant_inherits_bound_review(self):
        self.variant['files']['scripts/new_actor_initializer.py'] = '5'*64
        self.assertEqual(reviewed_contract(self.variant), self.parent['legal_ready'])

    def test_changed_simulation_asset_requires_new_review(self):
        self.variant['files']['assets/car.obj'] = '6'*64
        with self.assertRaisesRegex(ValueError,'differs from reviewed parent'):
            reviewed_contract(self.variant)

    def test_nested_review_cannot_be_substituted_without_parent_digest(self):
        self.variant['base_source_manifest']['frozen_at'] = 123
        with self.assertRaisesRegex(ValueError,'parent manifest SHA'):
            reviewed_contract(self.variant)

    def test_flat_review_cannot_cover_replaced_legality_wrapper(self):
        self.parent['files']['src/streetcraft/v2p1_legality.py'] = '7'*64
        with self.assertRaisesRegex(ValueError,'wrapper SHA'):
            reviewed_contract(self.parent)


if __name__ == '__main__':
    unittest.main()
