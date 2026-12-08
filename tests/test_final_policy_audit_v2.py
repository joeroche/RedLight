"""Observational PPO clipping and exact source guard tests; no local episodes."""
from pathlib import Path
import json,os,subprocess,sys,tempfile,unittest
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import final_policy_audit_v2 as audit
import legal_policy_release as legal
FIX=Path('/tmp/streetcraft-exp-sim-v2p1-showcase/.viz/cinema-opener/overnight/adopted-training')
V1_CASES=Path(os.environ.get('REDLIGHT_PPO_V1_CASES','/tmp/streetcraft-exp-final-policy-audit/.viz/final-audits/ppo400k-final/cases.jsonl'))
CANDIDATE=Path('/tmp/streetcraft-overnight-adoption/stall-source-release/candidate-mac64-release/release.json')

class ObservationalTests(unittest.TestCase):
    def test_actual400k_raw_mode_no_actions_or_rng_change_and_negative_shape(self):
        # Frozen sources must load before any simulator module. Run this real-model
        # integration check in a clean interpreter when the full suite has already
        # imported the checkout's simulator; never relax the production guard.
        if os.environ.get('REDLIGHT_AUDIT_CHILD') != 'ppo_mode':
            result = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()),
                 'ObservationalTests.test_actual400k_raw_mode_no_actions_or_rng_change_and_negative_shape'],
                env=dict(os.environ, PYTHONPATH=str(ROOT/'scripts'),
                         REDLIGHT_AUDIT_CHILD='ppo_mode', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1'),
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            return
        model,env,facts=legal.inspect_model(FIX/'legal-v4/ppo-unified/ppo_step_0400000.zip','ppo',FIX/'legal-source-v4','c73048ec8454afe8cf3be06ddf785c29c35ce94cea852e22445b7701cd4b3159')
        try:
            import torch
            rng=np.random.default_rng(19)
            for obs in [np.zeros(1000,np.float32),rng.uniform(-1,1,1000).astype(np.float32),np.ones(1000,np.float32)]:
                action,_=model.predict(obs,deterministic=True);before=action.copy();state=torch.get_rng_state().clone()
                measured=audit.ppo_raw_measurement(model,obs,action)
                self.assertEqual(measured['actualpolicy_steps'],1)
                self.assertEqual(action.tobytes(),before.tobytes());self.assertTrue(torch.equal(state,torch.get_rng_state()))
                after,_=model.predict(obs,deterministic=True);self.assertEqual(after.tobytes(),action.tobytes())
                with self.assertRaisesRegex(ValueError,'shape'):audit.ppo_raw_measurement(model,obs,action.reshape(1,2))
            with torch.no_grad():
                saved=model.policy.action_net.bias.clone();model.policy.action_net.bias.fill_(10.)
            action,_=model.predict(np.zeros(1000,np.float32),deterministic=True)
            measured=audit.ppo_raw_measurement(model,np.zeros(1000,np.float32),action)
            self.assertEqual(measured['library_clipped_steps'],1);self.assertEqual(measured['raw_outofbounds_steps'],1);self.assertGreater(measured['maxovershoot'],0)
            with torch.no_grad():model.policy.action_net.bias.copy_(saved)
        finally:env.close()
    def test_preserved_v1_trace_identity_fixture_and_mutation_rejected(self):
        rows=[json.loads(x) for x in V1_CASES.read_text().splitlines()]
        row=next(r for r in rows if r['seed']==7000 and r['difficulty']==.15)
        self.assertEqual(row['trace_sha256'],'c300b736e3cd4aad626a365313f2a5a0e6168a648c09a95d39d2a042d401b333')
        self.assertTrue(audit.compare_v1([row],rows,row['model_sha256'])['all_identical'])
        altered=dict(row,trace_sha256='0'*64)
        with self.assertRaisesRegex(AssertionError,'changed'):audit.compare_v1([altered],rows,row['model_sha256'])
    def test_failed_rows_do_not_fabricate_zero(self):
        summary=audit.summarize([dict(seed=7000,difficulty=.15,status='failed',error='fixture failure')])['0.15']
        self.assertIsNone(summary['valid_clears']);self.assertIsNone(summary['control_totals']);self.assertIsNone(summary['ppo_library_clip_measurement']);self.assertEqual(summary['failed_evaluation_seeds'],[7000])
    def test_wrong_hash_and_source_before_torch_import_fresh(self):
        code=r'''
from pathlib import Path
import sys,json,tempfile
import final_policy_audit_v2 as a
b=Path(sys.argv[1]).resolve();m=b/'legal-v4/ppo-unified/ppo_step_0400000.zip'
g=dict(source=str(b/'legal-source-v4'),source_sha256=a.SOURCE_HASHES['legal-source-v4'],model=str(m),model_sha256='0'*64,policy='ppo')
class DenyTorch:
 def find_spec(self,fullname,*args):
  if fullname.split('.')[0] in ('torch','stable_baselines3'):raise AssertionError('Imported Torch/SB3 before JSON rejection')
sys.meta_path.insert(0,DenyTorch())
with tempfile.TemporaryDirectory() as t:
 p=Path(t)/'guard.json';p.write_text(json.dumps(g))
 try:a.guard_input(p)
 except ValueError as e:assert 'Model SHA mismatch' in str(e)
 else:raise AssertionError('wrong hash accepted')
 release=Path(sys.argv[2]).resolve();data=a.read(release);foreign=release.parent/data['policies']['sac']['model']
 g.update(model=str(foreign),model_sha256=a.sha(foreign));p.write_text(json.dumps(g))
 try:a.guard_input(p)
 except ValueError as e:assert 'JSON training source mismatch' in str(e),str(e)
 else:raise AssertionError('wrong source accepted')
assert 'torch' not in sys.modules
'''
        r=subprocess.run([sys.executable,'-c',code,str(FIX),str(CANDIDATE)],env=dict(os.environ,PYTHONPATH=str(ROOT/'scripts')),capture_output=True,text=True)
        self.assertEqual(r.returncode,0,r.stdout+r.stderr)
    def test_candidate64_constructor_exact_factory_without_budget_faking(self):
        code=r'''
from pathlib import Path
import sys
import legal_policy_release as l
p=Path(sys.argv[1]);m,e,f=l.load_policy(p,'sac',True)
try:
 assert (m.num_timesteps,m._n_updates)==(64,28)
 assert e.observation_space.shape==(1000,) and e.action_space.shape==(2,)
 assert e.semantics['config']['stall_cost_per_s']==1.5
 assert f['source_manifest_sha256']=='29a1a50217a3ac9ac7b60c445b47392c17addaebaacf07941f4558196b3c609d'
finally:e.close()
d,sources=l.release_contract(p,True);e=l.factory(sources['sac'],'sac_rain')
try:assert e.semantics['config']['stall_cost_per_s']==3.
finally:e.close()
'''
        r=subprocess.run([sys.executable,'-c',code,str(CANDIDATE)],env=dict(os.environ,PYTHONPATH=str(ROOT/'scripts'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),capture_output=True,text=True)
        self.assertEqual(r.returncode,0,r.stdout+r.stderr)
    def test_actual_candidate64_not_accepted_as_full_budget(self):
        import shutil
        data,sources=legal.release_contract(CANDIDATE,True)
        model=CANDIDATE.parent/data['policies']['sac']['model']
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'legal-stall-source-v1'
            shutil.copytree('/tmp/streetcraft-overnight-adoption/stall-source-release/frozen-source',source)
            guard=Path(tmp)/'guard.json'
            guard.write_text(json.dumps(dict(source=str(source),source_sha256=audit.SOURCE_HASHES['legal-stall-source-v1'],model=str(model),model_sha256=legal.sha(model),policy='sac')))
            with self.assertRaisesRegex(ValueError,'actual model budget mismatch: 64'):audit.guard_input(guard)
    def test_warm_resume_timing_uses_checkpoint_segment(self):
        import final_audit_dispatch_v2 as d
        p=FIX/'legal-v4/ppo-unified/ppo_step_0400000.zip';t=d.training_timing(p,'ppo')
        self.assertEqual(t['segment_transitions'],350000)
        self.assertAlmostEqual(t['derived_segment_transitions_per_s'],350000/5309.812343158992)
        self.assertIn('restored50000',t['source_progress_issue'])

if __name__=='__main__':unittest.main()
