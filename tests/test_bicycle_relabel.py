import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from streetcraft.bicycle_relabel import validate_episode
from streetcraft.bicycle_recovery import observable_bicycle_targets
from streetcraft.target_control import encode_targets

class BicycleRelabelIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.meta = dict(clean_recovered=True, controller='historical original teacher')
        obs = np.zeros((2,776),np.float32);obs[:,388+5]=1.
        self.original = dict(observations=obs, target_actions=np.zeros((2,2),np.float32),
                             actions=np.zeros((2,2),np.float32),phase=np.array([0,1],np.int8),
                             metadata_json=np.array(json.dumps(self.meta,sort_keys=True)))
        self.derived = {k:v.copy()for k,v in self.original.items()}
        self.derived['target_actions']=np.asarray([encode_targets(*observable_bicycle_targets(x))for x in obs])
    def validate(self,mode='corrected'):
        with TemporaryDirectory()as tmp:
            a,c=Path(tmp)/'original.npz',Path(tmp)/'derived.npz'
            np.savez_compressed(a,**self.original);np.savez_compressed(c,**self.derived)
            with np.load(a,allow_pickle=False)as first,np.load(c,allow_pickle=False)as second:
                return validate_episode(first,second,self.meta,mode)
    def test_accepts_only_corrected_targets_with_historical_arrays(self):
        self.assertEqual(self.validate(),2)
    def test_rejects_changed_sampling_phase(self):
        self.derived['phase'][0]=1
        with self.assertRaises(AssertionError):self.validate()
    def test_rejects_rewritten_historical_metadata(self):
        self.derived['metadata_json']=np.array(json.dumps(dict(self.meta,controller='pretend corrected rollout')))
        with self.assertRaises(AssertionError):self.validate()
    def test_rejects_replaced_executed_action_or_observation(self):
        for name in ['actions','observations']:
            with self.subTest(name=name):
                self.derived[name][0,0]=1.
                with self.assertRaises(AssertionError):self.validate()
                self.derived[name][0,0]=0.
    def test_rejects_incorrect_corrected_supervision(self):
        self.derived['target_actions'][0,1]=-.5
        with self.assertRaises(AssertionError):self.validate()

    def test_explicit_historical_control_keeps_original_targets(self):
        self.derived['target_actions']=self.original['target_actions'].copy()
        self.assertEqual(self.validate('original'),0)
        with self.assertRaises(AssertionError):self.validate('corrected')
