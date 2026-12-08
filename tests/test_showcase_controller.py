"""Causal-controller contracts independent of simulator/renderer execution."""
from pathlib import Path
import sys
import unittest
import tempfile
import json
import hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from showcase_controller import classical_action, feedback, load_release
from streetcraft import v2p1_contract as c

class ShowcaseControllerTests(unittest.TestCase):
    def obs(self):
        obs=np.zeros(c.OBS_DIM,np.float32);obs[-c.OBS_FRAME_DIM+5]=1.
        return obs
    def test_hidden_actor_payload_cannot_change_braking(self):
        obs=self.obs();obs[-c.OBS_FRAME_DIM]=.4
        clear=classical_action(obs)
        slots=obs[-c.OBS_FRAME_DIM+24:].reshape(-1,14)
        slots[:,0]=1;slots[:,2:]=1;slots[:,4]=-.4
        self.assertTrue(np.array_equal(clear,classical_action(obs)))
        slots[0,1]=1;slots[0,2]=8/70;slots[0,3]=0;slots[0,4]=-.4;slots[0,5]=0
        self.assertLess(classical_action(obs)[1],0)
    def test_rotated_velocity_uses_street_axes(self):
        # At90deg, body lateral-10m/s means world+10m/s. Brake toward8m/s.
        obs=self.obs();f=obs[-c.OBS_FRAME_DIM:]
        f[0]=0;f[1]=-.4;f[5]=0;f[6]=1
        self.assertLess(feedback(obs,speed=8)[1],0)
        self.assertLess(feedback(obs,speed=8)[0],0)
    def test_lane_error_steers_toward_right_lane(self):
        obs=self.obs();f=obs[-c.OBS_FRAME_DIM:];f[0]=.4
        f[7]=1/70
        self.assertGreater(feedback(obs)[0],0)
        f[7]=-1/70
        self.assertLess(feedback(obs)[0],0)
    def test_rejects_wrong_or_nonfinite_schema(self):
        for obs in (np.zeros(776),np.full(c.OBS_DIM,np.nan)):
            with self.assertRaises(ValueError):classical_action(obs)

    def test_incompatible_release_rejected_before_weight_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);model=root/'model.zip';model.write_bytes(b'not weights')
            meta=dict(arm='direct',obs_schema_hash=c.OBS_SCHEMA_HASH,source_digest='wrong-physics')
            metadata=root/'model.json';metadata.write_text(json.dumps(meta))
            digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
            release=root/'release.json';release.write_text(json.dumps(dict(policies=dict(rl=dict(
                model='model.zip',metadata='model.json',sha256=digest(model),metadata_sha256=digest(metadata))))))
            with self.assertRaisesRegex(ValueError,'simulator contract mismatch'):load_release('rl',release)
            # A valid archive cannot escape its immutable release directory.
            item=json.loads(release.read_text());item['policies']['rl']['model']='../outside.zip'
            outside=root.parent/'outside.zip'
            # Resolve test uses an existing file owned by its temporary parent only.
            with tempfile.NamedTemporaryFile(dir=root.parent,suffix='.zip') as external:
                item['policies']['rl']['model']='../'+Path(external.name).name
                release.write_text(json.dumps(item))
                with self.assertRaisesRegex(ValueError,'release directory'):load_release('rl',release)
