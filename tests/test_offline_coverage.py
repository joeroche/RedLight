import tempfile,unittest,json
from pathlib import Path
from dataclasses import asdict
import numpy as np
from streetcraft.offline_coverage import corpus,sample
from streetcraft.exp_graph import physics_hash
from streetcraft.v2_contract import RewardConfig,OBS_SCHEMA_HASH

def bank(path,start):
    x=np.zeros((96,776),np.float32);actions=np.zeros((96,2),np.float32);mask=np.zeros((96,1),np.float32);mask[-1]=1
    features=np.zeros((96,4));features[:,1]=1
    np.savez_compressed(path,observations=x,actions=actions,rewards=np.ones((96,1),np.float32),next_observations=x,
        bootstrap_masks=mask,episode_lengths=np.ones(96,np.int64),difficulties=(np.arange(96)+.5)/96,seeds=np.arange(start,start+96),
        features=features,impacts=np.array([[5,0,1,4.]]),physics_hash=physics_hash(),obs_schema_hash=OBS_SCHEMA_HASH,
        reward_config=json.dumps(asdict(RewardConfig())))

class CoverageTests(unittest.TestCase):
    def test_merging_offsets_excludes_contact_actor_and_truncated_mc(self):
        with tempfile.TemporaryDirectory() as d:
            paths=[Path(d)/'one.npz',Path(d)/'two.npz'];bank(paths[0],1000);bank(paths[1],1100)
            x,a,r,ag,cg,receipts=corpus(paths,.9)
            self.assertEqual(x.shape,(192,776));self.assertEqual(sum(len(g) for g in ag),188);self.assertEqual(sum(len(g) for g in cg),190)
            self.assertTrue(any(p[0]>=96 for g in ag for p in g));self.assertEqual(r[95],0);self.assertEqual(r[191],0);self.assertEqual(r[0],1)
            rows=sample(ag,np.random.RandomState(0),4096);self.assertFalse(set(rows)&{5,95,101,191});self.assertEqual(len(receipts),2)
    def test_duplicate_training_seeds_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            paths=[Path(d)/'one.npz',Path(d)/'two.npz'];bank(paths[0],1000);bank(paths[1],1000)
            with self.assertRaisesRegex(ValueError,'Overlapping'):corpus(paths,.9)
    def test_no_eligible_episodes_fails(self):
        with self.assertRaisesRegex(ValueError,'No eligible'):sample([np.empty((0,2),np.int64)],np.random.RandomState(0))

if __name__=='__main__':unittest.main()
