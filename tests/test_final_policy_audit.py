"""Fail-closed JSON guards and absent-tier denominators for final audit evidence."""
import json
import tempfile
import hashlib
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import final_policy_audit as audit

class FinalAuditGuards(unittest.TestCase):
    def fixture(self,steps=400000,policy='ppo'):
        source='/public/legal-source-v4'
        model='/public/ppo_step_0400000.zip' if policy=='ppo' else '/public/sac_final.zip'
        g=dict(source=source,source_sha256=audit.SOURCE_HASHES['legal-source-v4'],model=model,model_sha256='a'*64,model_evidence_sha256='b'*64,policy=policy)
        manifest={'files':{'source':'a'*64}}
        data=dict(num_timesteps=steps,training_source_manifest=manifest)
        def read(path):
            name=str(path)
            if name.endswith('source-manifest.json'):return manifest
            if name.endswith('.semantics.json'):return {'checkpoint_sha256':'a'*64}
            return g
        def sha(path):
            name=str(path)
            if name.endswith('source-manifest.json'):return g['source_sha256']
            return 'b'*64 if name.endswith('.semantics.json') else 'a'*64
        return g,data,read,sha
    def call_guard(self,steps=400000,policy='ppo'):
        g,data,read,sha=self.fixture(steps,policy)
        with patch.object(audit,'read',side_effect=read),patch.object(audit,'sha',side_effect=sha),patch.object(audit,'verify_source'),patch.object(audit,'embedded_data',return_value=data),patch.object(audit,'inspect_model',side_effect=AssertionError('must not unpickle')):
            return audit.guard_input('/public/guard.json')
    def test_final_zip_waits_for_matching_sidecar_before_pinning_guard(self):
        import final_audit_dispatch as dispatch
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);model=base/'model/sac_final.zip';model.parent.mkdir();model.write_bytes(b'partially published final pair')
            Path(str(model)+'.semantics.json').write_text(json.dumps({'checkpoint_sha256':'old-sha'}))
            with patch.object(dispatch,'BASE',base),patch.object(dispatch,'ROOT',base/'audit'),patch.object(dispatch,'guard_input',side_effect=AssertionError('not ready; must not inspect')):
                self.assertIsNone(dispatch.prepare(('dry','legal-source-v4','model/sac_final.zip','sac')))
                self.assertFalse((base/'audit/dry/guard.json').exists())

    def test_exact_ppo_primary(self):self.assertEqual(self.call_guard()['policy'],'ppo')
    def test_source_final_402256_not_primary(self):
        with self.assertRaisesRegex(ValueError,'budget mismatch'):self.call_guard(402256)
    def test_sac_actual_budget_no_arbitrary_upper_gate(self):self.assertEqual(self.call_guard(260000,'sac')['policy'],'sac')
    def test_intermediate_sac_rejected(self):
        with self.assertRaisesRegex(ValueError,'budget mismatch'):self.call_guard(199999,'sac')
    def test_foreign_json_association_before_unpickle(self):
        g,data,read,sha=self.fixture();data['training_source_manifest']={'foreign':True}
        with patch.object(audit,'read',side_effect=read),patch.object(audit,'sha',side_effect=sha),patch.object(audit,'verify_source'),patch.object(audit,'embedded_data',return_value=data),patch.object(audit,'inspect_model',side_effect=AssertionError('must not unpickle')):
            with self.assertRaisesRegex(ValueError,'JSON training source mismatch'):audit.guard_input('/public/guard.json')
    def test_failed_rows_are_explicit_and_not_zero_results(self):
        s=audit.summarize([dict(seed=7000,difficulty=.15,status='failed',error='actual failure')])['0.15']
        self.assertEqual(s['failed_evaluation_seeds'],[7000]);self.assertIsNone(s['valid_clears']);self.assertEqual(s['successful_rows'],0)

if __name__=='__main__':unittest.main()
