"""Real-checkpoint release guards; set REDLIGHT_TEST_RELEASE for integration checks."""
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import legal_policy_release as legal
from live_runner_server import Runner,validate_request
RELEASE=Path(os.environ.get('REDLIGHT_TEST_RELEASE',str(ROOT/'.viz/live-integration/verified-smoke-release/release.json')))

class LegalRoutingTests(unittest.TestCase):
    def test_all_algorithms_keep_seed_and_continuous_difficulty(self):
        for policy in legal.BUDGETS:
            for difficulty in (0.,.299,.301,.63,1.):
                spec=validate_request(dict(policy=policy,seed=10001,difficulty=difficulty),True)
                self.assertEqual((spec['seed'],spec['difficulty'],spec['mode']),(10001,difficulty,'unified'))
                with self.assertRaisesRegex(ValueError,'unified'):
                    validate_request(dict(policy=policy,mode='gauntlet'),True)
                with self.assertRaisesRegex(ValueError,'sealed'):
                    validate_request(dict(policy=policy,seed=9000),True)
    def test_protected_paths_rejected_before_read(self):
        for name in ('sealed','legacyseal','holdout','checkpoints','pass4'):
            with self.assertRaisesRegex(ValueError,'Protected'):
                legal.read(Path('/tmp')/name/'not-opened.json')
    def test_live_service_refuses_legacy_learned_requests(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner=Runner(tmp)
            for policy in ('rl','rl_classical'):
                with self.assertRaisesRegex(ValueError,'Legacy/prelegal'):
                    runner.roll(dict(policy=policy,mode='cyclist',seed=6000))
            runner.checkpoint=Path('/tmp/unused-legacy-model.pt')
            with self.assertRaisesRegex(ValueError,'Legacy/prelegal'):
                runner.roll(dict(policy='geometry10k',mode='cyclist',seed=6000))

    def test_missing_manifest_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError,'Missing or invalid'):
                legal.release_contract(Path(tmp)/'release.json',True)

@unittest.skipUnless(RELEASE.is_file(),'Set REDLIGHT_TEST_RELEASE to an actual legal-source release')
class ActualReleaseGuards(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)/'release'
        shutil.copytree(RELEASE.parent,self.root)
        self.path=self.root/'release.json';self.data=json.loads(self.path.read_text())
    def tearDown(self):self.tmp.cleanup()
    def save(self):self.path.write_text(json.dumps(self.data))
    def facts(self,key,edit):
        item=self.data['policies'][key];edit(item['facts'])
        (self.root/item['metadata']).write_text(json.dumps(item['facts']));self.save()
    def test_actual_release_metadata_and_stage(self):
        data,_=legal.release_contract(self.path,True)
        self.assertEqual(set(data['policies']),set(legal.BUDGETS))
        self.assertTrue(all(p['facts']['arm']=='direct' for p in data['policies'].values()))
        if data['stage']!='final':
            with self.assertRaisesRegex(ValueError,'explicit'):legal.release_contract(self.path)
    def test_missing_source_manifest(self):
        (self.root/'source/source-manifest.json').unlink()
        with self.assertRaisesRegex(ValueError,'Missing or invalid'):legal.release_contract(self.path,True)
    def test_wrong_checkpoint_sha(self):
        (self.root/self.data['policies']['sac']['model']).write_bytes(b'corrupt checkpoint')
        with self.assertRaisesRegex(ValueError,'Checkpoint SHA'):legal.release_contract(self.path,True)
    def test_wrong_source_hash(self):
        source=self.root/'source/src/streetcraft/v2p1_legality.py';source.write_text(source.read_text()+'\n# mutation\n')
        with self.assertRaisesRegex(ValueError,'source hash'):legal.release_contract(self.path,True)
    def test_wrong_manifest_bound_to_model(self):
        source=self.root/'source/source-manifest.json';manifest=json.loads(source.read_text());manifest['test_mutation']=True
        source.write_text(json.dumps(manifest));self.data['source_manifest_sha256']=legal.sha(source);self.save()
        with self.assertRaisesRegex(ValueError,'Training source manifest mismatch'):legal.release_contract(self.path,True)
    def test_wrong_effective_reward(self):
        self.facts('sac',lambda f:f['wrapper_semantics']['effective_base_reward'].update(clear_reward=21.))
        with self.assertRaisesRegex(ValueError,'reward/wrapper'):legal.release_contract(self.path,True)
    def test_wrong_rain_factory_kind(self):
        self.facts('sac_rain',lambda f:f['wrapper_semantics'].update(kind='TriageRainV2p2Env'))
        with self.assertRaisesRegex(ValueError,'reward/wrapper'):legal.release_contract(self.path,True)
    def test_wrong_actual_counters(self):
        self.facts('sac',lambda f:f.update(steps=f['steps']+1))
        with self.assertRaisesRegex(ValueError,'counters'):legal.release_contract(self.path,True)
    def test_smoke_cannot_claim_final_budget(self):
        if any(p['facts']['steps']<legal.BUDGETS[k] for k,p in self.data['policies'].items()):
            self.data['stage']='final';self.save()
            with self.assertRaisesRegex(ValueError,'budget'):legal.release_contract(self.path,True)
    def test_legacy_release_rejected(self):
        self.data['format']='old-prelegal';self.save()
        with self.assertRaisesRegex(ValueError,'legal-source'):legal.release_contract(self.path,True)
    def test_cache_tracks_release_and_stage(self):
        a=Runner(self.root/'cache-a',policy_release=self.path,allow_intermediate=True)
        self.data['release_note']='Distinct reviewed release identity';self.save()
        b=Runner(self.root/'cache-b',policy_release=self.path,allow_intermediate=True)
        spec=validate_request(dict(policy='sac'),True)
        self.assertNotEqual(a.key(spec),b.key(spec))
        with self.assertRaisesRegex(ValueError,'Release changed'):a.roll(spec)
    def test_real_factory_actions_rewards_and_rain_reset(self):
        code=r'''
import json,sys,numpy as np
from dataclasses import replace
from legal_policy_release import load_policy
path=sys.argv[1]
for policy in ('ppo','sac','sac_rain'):
 model,env,provenance=load_policy(path,policy,True,record=True)
 try:
  assert provenance['steps']==model.num_timesteps and provenance['optimizer_updates']==model._n_updates
  if policy=='sac':
   import legal_policy_release as legal
   from gymnasium.spaces import Box
   original=legal.factory
   def wrong_shape(*args,**kwargs):
    wrong=original(*args,**kwargs);wrong.action_space=Box(-1.,1.,shape=(3,),dtype=np.float32);return wrong
   legal.factory=wrong_shape
   try:
    try:legal.inspect_model(legal.public(path).parent/'sac/model.zip',policy,legal.public(path).parent/'source',provenance['checkpoint_sha256'])
    except ValueError as error:assert 'shape' in str(error)
    else:raise AssertionError('action shape mismatch accepted')
   finally:legal.factory=original

  if policy=='sac_rain':
   assert type(env).__name__=='MaxDifficultyRainV2p2Env' and env.rain
   from streetcraft.v2p2_triage import TriageRainV2p2Env
   other=TriageRainV2p2Env(rain=True)
   try:
    try:other.assert_compatible(model.wrapper_semantics)
    except ValueError:pass
    else:raise AssertionError('base rain class falsely accepted trainer subclass')
   finally:other.close()
  obs,info=env.reset(seed=10001,options=dict(difficulty=.63,record_trajectory=True,controller_provenance=provenance))
  assert env.unwrapped.difficulty==.63
  action=model.predict(obs,deterministic=True)[0]
  obs,reward,term,trunc,info=env.step(action)
  np.testing.assert_allclose(env.unwrapped.recorder.policy[-1]['actions'],action)
  assert info['wrapper_semantics_hash']==provenance['wrapper_semantics']['semantics_hash']
  assert np.isclose(reward,sum(info['reward_parts'].values()))
  env.env.reward_config=replace(env.env.reward_config,clear_reward=21.)
  try:env.assert_compatible(model.wrapper_semantics)
  except ValueError:pass
  else:raise AssertionError('effective reward mutation accepted')
 finally:env.close()
print('actual algorithms, direct actions, exact rain factory, explicit difficulty and reward guards passed')
'''
        env=dict(os.environ,PYTHONPATH=str(ROOT/'scripts'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        proc=subprocess.run([sys.executable,'-c',code,str(self.path)],env=env,cwd=ROOT,text=True,capture_output=True,timeout=60)
        self.assertEqual(proc.returncode,0,proc.stdout+proc.stderr)

if __name__=='__main__':unittest.main()
