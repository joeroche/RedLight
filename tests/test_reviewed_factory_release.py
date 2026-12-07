"""Exact-reviewed alternate factories; integration uses unchanged Mac 64 smoke."""
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import legal_policy_release as legal

SOURCE=Path(os.environ.get('REDLIGHT_STALL_TEST_SOURCE','/tmp/streetcraft-overnight-adoption/stall-source-release/frozen-source'))
RELEASE=Path(os.environ.get('REDLIGHT_STALL_TEST_RELEASE','/tmp/streetcraft-overnight-adoption/stall-source-release/candidate-mac64-release/release.json'))
OLD=Path(os.environ.get('REDLIGHT_TEST_RELEASE','/tmp/streetcraft-exp-sim-v2p1-showcase/.viz/live-integration/parent-v4-smoke-release/release.json'))
DIGEST='29a1a50217a3ac9ac7b60c445b47392c17addaebaacf07941f4558196b3c609d'

@unittest.skipUnless(SOURCE.is_dir() and RELEASE.is_file(),'Actual frozen candidate and real Mac64 release required')
class ReviewedFactoryGuards(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name).resolve()/'release'
        shutil.copytree(RELEASE.parent,self.root)
        self.path=self.root/'release.json'
        self.data=legal.read(self.path)
        self.source=self.root/self.data['source']
        self.manifest=legal.read(self.source/'source-manifest.json')
    def tearDown(self):self.tmp.cleanup()
    def save(self):self.path.write_text(json.dumps(self.data))
    def mutate_manifest(self,fn):
        fn(self.manifest)
        p=self.source/'source-manifest.json';p.write_text(json.dumps(self.manifest))
        self.data['source_manifest_sha256']=legal.sha(p);self.save()
    def test_actual_review_and_source_factory(self):
        self.assertEqual(legal.sha(self.source/'source-manifest.json'),DIGEST)
        review=legal.reviewed_contract(self.manifest)
        self.assertTrue(review['ready'])
        for policy,kind in [('sac','unified'),('sac_rain','triage')]:
            b=legal.factory_binding(self.manifest,policy)
            self.assertEqual(b['module'],'scripts/legal_stall_variants.py')
            self.assertEqual(b['policies'][policy],kind)
        data,_=legal.release_contract(self.path,True)
        f=data['policies']['sac']['facts']
        self.assertEqual((f['steps'],f['optimizer_updates']),(64,28))
        self.assertEqual(f['source_manifest_sha256'],DIGEST)
        self.assertEqual(f['wrapper_semantics']['config']['stall_cost_per_s'],1.5)
        self.assertEqual(data['source_review_registry_sha256'],legal.REVIEW_REGISTRY_SHA256)
    def test_ppo_not_authorized_on_candidate(self):
        with self.assertRaisesRegex(ValueError,'not authorized'):legal.factory_binding(self.manifest,'ppo')
    def test_unknown_manifest_cannot_claim_ready(self):
        self.mutate_manifest(lambda m:m.update(legal_ready=legal.reviewed_contract(m)))
        with self.assertRaisesRegex(ValueError,'Unregistered'):legal.release_contract(self.path,True)
    def test_version_swap_cannot_fall_back_to_baseline_with_ready_claim(self):
        review=legal.reviewed_contract(self.manifest)
        self.mutate_manifest(lambda m:m.update(version='pretend-baseline',legal_ready=review))
        with self.assertRaisesRegex(ValueError,'Unregistered'):legal.release_contract(self.path,True)
    def test_parent_swap(self):
        self.mutate_manifest(lambda m:m.update(parent_manifest_sha256='0'*64))
        with self.assertRaisesRegex(ValueError,'Unregistered'):legal.release_contract(self.path,True)
    def test_wrapper_swap(self):
        self.mutate_manifest(lambda m:m['files'].update({'src/streetcraft/v2p1_unified.py':'0'*64}))
        with self.assertRaisesRegex(ValueError,'Unregistered'):legal.release_contract(self.path,True)
    def test_factory_manifest_hash_swap(self):
        self.mutate_manifest(lambda m:m['files'].update({'scripts/legal_stall_variants.py':'0'*64}))
        with self.assertRaisesRegex(ValueError,'Unregistered'):legal.release_contract(self.path,True)
    def test_exact_manifest_bytes_required(self):
        self.mutate_manifest(lambda m:None)
        with self.assertRaisesRegex(ValueError,'Registered source manifest SHA'):legal.release_contract(self.path,True)
    def test_factory_bytes_tamper_before_import(self):
        p=self.source/'scripts/legal_stall_variants.py';p.write_text('raise AssertionError("must not execute")')
        with self.assertRaisesRegex(ValueError,'source hash mismatch'):legal.factory(self.source,'sac')
    def test_trainer_bytes_tamper(self):
        p=self.source/'scripts/train_legal_stall.py';p.write_text('raise AssertionError("must not execute")')
        with self.assertRaisesRegex(ValueError,'source hash mismatch'):legal.release_contract(self.path,True)
    def test_unknown_code_rejected(self):
        (self.source/'scripts/unknown.py').write_text('raise AssertionError("must not execute")')
        with self.assertRaisesRegex(ValueError,'Unknown training source'):legal.release_contract(self.path,True)
    def test_tampered_installed_registry(self):
        p=Path(self.tmp.name)/'registry.json';p.write_text('{}')
        with patch.object(legal,'REVIEW_REGISTRY',p):
            with self.assertRaisesRegex(ValueError,'registry SHA'):legal.release_contract(self.path,True)
    def test_shipped_registry_tamper(self):
        (self.root/'source-review-registry.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'registry SHA'):legal.release_contract(self.path,True)
    def test_release_registry_digest_cannot_be_relabelled(self):
        self.data['source_review_registry_sha256']='0'*64;self.save()
        with self.assertRaisesRegex(ValueError,'registry SHA'):legal.release_contract(self.path,True)
    def test_fact_factory_cannot_be_swapped(self):
        self.data['policies']['sac']['facts']['source_factory_binding']['module']=legal.TRAINER;self.save()
        with self.assertRaisesRegex(ValueError,'factory mismatch'):legal.release_contract(self.path,True)
    def test_registry_in_cache_evidence(self):
        self.assertIn(self.root/'source-review-registry.json',legal.release_files(self.path,True))
        from live_runner_server import fingerprint
        first=fingerprint(policy_release=self.path)
        self.data['note']='new release identity';self.save()
        self.assertNotEqual(first,fingerprint(policy_release=self.path))
    def test_old_model_new_source_rejected_before_unpickle(self):
        if not OLD.is_file():self.skipTest('Actual v1 source fixture required')
        old=legal.read(OLD);model=OLD.parent/old['policies']['sac']['model']
        with patch.object(legal,'install_source',side_effect=AssertionError('must reject before imports')):
            with self.assertRaisesRegex(ValueError,'Training source manifest mismatch'):
                legal.inspect_model(model,'sac',self.source,legal.sha(model))
    def test_new_model_old_source_rejected_before_unpickle(self):
        if not OLD.is_file():self.skipTest('Actual v1 source fixture required')
        old=legal.read(OLD);source=OLD.parent/old['source'];model=self.root/self.data['policies']['sac']['model']
        with patch.object(legal,'install_source',side_effect=AssertionError('must reject before imports')):
            with self.assertRaisesRegex(ValueError,'Training source manifest mismatch'):
                legal.inspect_model(model,'sac',source,legal.sha(model))
    def test_constructor_shapes_coefficients_baseline_and_module_guard_fresh(self):
        # Constructor and model load only. No reset, rollout or training.
        code=r'''
import sys
from pathlib import Path
import legal_policy_release as legal
path,policy=sys.argv[1:]
data,sources=legal.release_contract(path,True);source=sources['sac']
if policy=='sac':
 model,env,facts=legal.load_policy(path,policy,True)
 try:
  assert env.observation_space.shape==model.observation_space.shape==(1000,)
  assert env.action_space.shape==model.action_space.shape==(2,)
  assert model.num_timesteps==64 and model._n_updates==28
  assert model.buffer_size==1
  assert env.semantics['config']['stall_cost_per_s']==1.5
  import importlib.util
  spec=importlib.util.spec_from_file_location('baseline_check',source/legal.TRAINER)
  module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
  baseline=module.factory('unified')
  try:
   assert baseline.semantics['config']['stall_cost_per_s']==.5
   try:baseline.assert_compatible(model.wrapper_semantics)
   except ValueError:pass
   else:raise AssertionError('baseline .5 accepted candidate 1.5 model')
  finally:baseline.close()
 finally:env.close()
else:
 env=legal.factory(source,policy)
 try:
  assert env.semantics['config']['stall_cost_per_s']==3.
  assert env.observation_space.shape==(1000,) and env.action_space.shape==(2,)
  assert type(env).__name__=='MaxDifficultyRainV2p2Env' and env.rain
 finally:env.close()
import streetcraft.v2p1_env as sim
assert Path(sim.__file__).resolve().is_relative_to(source/'src')
try:legal.factory(sys.argv[1]+'/../outside','sac')
except ValueError:pass
else:raise AssertionError('missing source accepted')
'''
        for policy in ('sac','sac_rain'):
            p=subprocess.run([sys.executable,'-c',code,str(self.path),policy],capture_output=True,text=True,
                env=dict(os.environ,PYTHONPATH=str(ROOT/'scripts'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'),timeout=60)
            self.assertEqual(p.returncode,0,p.stdout+p.stderr)

V2_RELEASE=Path(os.environ.get('REDLIGHT_STALL_TEST_V2_RELEASE','/tmp/streetcraft-overnight-adoption/stall-source-release/candidate-mac64-v2-release/release.json'))

@unittest.skipUnless(V2_RELEASE.is_file(),'Actual unchanged candidate v2 release required')
class ReviewedFactoryV2Guards(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name).resolve()/'release'
        shutil.copytree(V2_RELEASE.parent,self.root);self.path=self.root/'release.json';self.data=legal.read(self.path)
    def tearDown(self):self.tmp.cleanup()
    def test_candidate_v2_exact_per_policy_association_and_cache(self):
        data,sources=legal.release_contract(self.path,True)
        self.assertEqual(data['format'],legal.FORMAT_V2)
        self.assertEqual(data['policies']['sac']['source_manifest_sha256'],DIGEST)
        self.assertEqual(legal.sha(sources['sac']/'source-manifest.json'),DIGEST)
        self.assertEqual(data['policies']['sac']['facts']['source_review_registry_sha256'],legal.REVIEW_REGISTRY_SHA256)
        self.assertIn(sources['sac']/'scripts/legal_stall_variants.py',legal.release_files(self.path,True))
        from live_runner_server import fingerprint
        self.assertTrue(fingerprint(policy_release=self.path))
    def test_candidate_v2_missing_registry_rejected_before_unpickle(self):
        del self.data['source_review_registry_sha256'];self.path.write_text(json.dumps(self.data))
        with patch.object(legal,'inspect_model',side_effect=AssertionError('must not unpickle')):
            with self.assertRaisesRegex(ValueError,'registry SHA'):legal.load_policy(self.path,'sac',True)
    def test_candidate_v2_wrapper_metadata_swap_rejected_before_unpickle(self):
        item=self.data['policies']['sac'];item['facts']['wrapper_semantics']['config']['stall_cost_per_s']=.5
        (self.root/item['metadata']).write_text(json.dumps(item['facts']));self.path.write_text(json.dumps(self.data))
        with patch.object(legal,'inspect_model',side_effect=AssertionError('must not unpickle')):
            with self.assertRaisesRegex(ValueError,'reward'):legal.load_policy(self.path,'sac',True)
    def test_candidate_v2_source_digest_swap(self):
        self.data['policies']['sac']['source_manifest_sha256']='0'*64;self.path.write_text(json.dumps(self.data))
        with patch.object(legal,'inspect_model',side_effect=AssertionError('must not unpickle')):
            with self.assertRaisesRegex(ValueError,'Source manifest SHA'):legal.load_policy(self.path,'sac',True)

if __name__=='__main__':unittest.main()
