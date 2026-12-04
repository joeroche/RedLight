"""Expanded replay and BC share the same validated row offsets and training split."""
import tempfile,unittest
from pathlib import Path
import numpy as np
from test_offline_coverage import bank
from streetcraft.sac_rlpd import StratifiedDemoBank
from streetcraft.bc_retention import clean_groups_many
from streetcraft.multi_bank import load_many


class MultiBankTests(unittest.TestCase):
    def test_single_shard_exact_and_two_shards_sample_all_bands(self):
        with tempfile.TemporaryDirectory() as d:
            paths=[Path(d)/'one.npz',Path(d)/'two.npz'];bank(paths[0],1000);bank(paths[1],1100)
            one=StratifiedDemoBank.load(paths[0]);same=load_many(paths[:1])
            self.assertEqual(one.bank_hash,same.bank_hash)
            both=load_many(paths);self.assertEqual(len(both.actions),192)
            np.testing.assert_array_equal(both.observations[:96],one.observations)
            for band,table in enumerate(both._episodes):
                self.assertEqual(len(table),64);self.assertTrue(any(table[:,0]>=96))
            sampled=np.concatenate([both.sample_indices() for _ in range(100)])
            self.assertTrue(any(sampled>=96));self.assertTrue(any(sampled<96))
            groups=clean_groups_many(paths)
            self.assertEqual(sum(len(g) for g in groups),190)
            self.assertFalse(set(np.concatenate(groups)[:,0])&{5,101})

    def test_overlapping_training_shards_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            paths=[Path(d)/'one.npz',Path(d)/'two.npz'];bank(paths[0],1000);bank(paths[1],1000)
            with self.assertRaisesRegex(ValueError,'Overlapping'):
                load_many(paths)


if __name__=='__main__':unittest.main()
