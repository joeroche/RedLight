"""Multi-source routing and fail-closed tests using actual unchanged v1 checkpoints."""
import copy
import json
import os
from pathlib import Path
import shutil
import sys
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import legal_policy_release as legal
from live_runner_server import fingerprint,Runner
RELEASE=Path(os.environ.get('REDLIGHT_TEST_RELEASE',str(ROOT/'.viz/missing-release.json')))

@unittest.skipUnless(RELEASE.is_file(),'REDLIGHT_TEST_RELEASE actual fixture required')
class MultiSourceGuards(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name).resolve()/'release'
        shutil.copytree(RELEASE.parent,self.root)
        self.path=self.root/'release.json';self.data=json.loads(self.path.read_text())
        self.assertEqual(self.data['format'],legal.FORMAT)
        self.data.update(format=legal.FORMAT_V2,primary_policy='ppo')
        for key,item in self.data['policies'].items():
            item.update(source=f'sources/{key}',source_manifest_sha256=self.data['source_manifest_sha256'])
            shutil.copytree(self.root/'source',self.root/item['source'])
        del self.data['source'];del self.data['source_manifest_sha256'];self.save()
    def tearDown(self):self.tmp.cleanup()
    def save(self):self.path.write_text(json.dumps(self.data))
    def facts(self,key,edit):
        item=self.data['policies'][key];edit(item['facts'])
        (self.root/item['metadata']).write_text(json.dumps(item['facts']));self.save()
    def test_all_policies_resolve_own_source_and_classical_primary(self):
        data,sources=legal.release_contract(self.path,True)
        self.assertEqual(set(sources),set(legal.BUDGETS))
        for key in sources:self.assertEqual(sources[key],self.root/'sources'/key)
        self.assertEqual(legal.select_source(data,sources,'classical'),sources['ppo'])
    def test_foreign_manifest_fails_before_inspection(self):
        source=self.root/'sources/sac';manifest=legal.read(source/'source-manifest.json');manifest['foreign_test_only']=True
        (source/'source-manifest.json').write_text(json.dumps(manifest))
        self.data['policies']['sac']['source_manifest_sha256']=legal.sha(source/'source-manifest.json');self.save()
        with patch.object(legal,'inspect_model',side_effect=AssertionError('must not unpickle')):
            with self.assertRaisesRegex(ValueError,'Training source manifest mismatch'):legal.load_policy(self.path,'sac',True)
        with patch.object(legal,'inspect_fresh',side_effect=AssertionError('must not spawn inspector')):
            model=self.root/'sac/model.zip'
            shutil.copyfile(self.root/'sac/checkpoint-evidence.json',self.root/'sac/SMOKE_READY.json')
            with self.assertRaisesRegex(ValueError,'Training source manifest mismatch'):
                legal.build(source,{'sac':model},self.root/'rejected',True)
            self.assertFalse((self.root/'rejected').exists())
    def test_secondary_source_tamper(self):
        p=self.root/'sources/sac/src/streetcraft/v2p1_legality.py';p.write_text(p.read_text()+'\n# tamper\n')
        with self.assertRaisesRegex(ValueError,'source hash'):legal.release_contract(self.path,True)
    def test_unknown_source_file(self):
        p=self.root/'sources/sac/scripts/foreign.py';p.write_text('raise RuntimeError("must not import")')
        with self.assertRaisesRegex(ValueError,'Unknown training source'):legal.release_contract(self.path,True)
    def test_unknown_source(self):
        self.data['policies']['sac']['source']='unknown';self.save()
        with self.assertRaisesRegex(ValueError,'Missing or invalid'):legal.release_contract(self.path,True)
    def test_missing_binding(self):
        del self.data['policies']['sac']['source_manifest_sha256'];self.save()
        with self.assertRaisesRegex(ValueError,'association'):legal.release_contract(self.path,True)
    def test_escape(self):
        self.data['policies']['sac']['source']='../outside';self.save()
        with self.assertRaisesRegex(ValueError,'escapes'):legal.release_contract(self.path,True)
    def test_stage_gate(self):
        with self.assertRaisesRegex(ValueError,'explicit'):legal.release_contract(self.path)
    def test_final_requires_requested_budgets(self):
        self.data['stage']='final';self.save()
        with self.assertRaisesRegex(ValueError,'budget'):legal.release_contract(self.path,True)
    def test_completed_budget_preserves_actual_counter(self):
        self.data['stage']='final';self.save()
        with patch.dict(legal.BUDGETS,{key:63 for key in legal.BUDGETS}):
            data,_=legal.release_contract(self.path,True)
            self.assertEqual(data['policies']['ppo']['facts']['steps'],64)
    def test_each_actual_policy_uses_its_own_package_in_fresh_process(self):
        code="""
import sys
from pathlib import Path
from legal_policy_release import load_policy,release_contract
path,policy=sys.argv[1:]
model,env,facts=load_policy(path,policy,True)
try:
 import streetcraft.v2p1_env as sim
 _,sources=release_contract(path,True)
 assert Path(sim.__file__).resolve().is_relative_to(sources[policy])
 obs,_=env.reset(seed=10001,options={'difficulty':.63})
 obs,reward,done,trunc,info=env.step(model.predict(obs,deterministic=True)[0])
 assert env.unwrapped.difficulty==.63
 assert facts['steps']==64
finally:env.close()
"""
        for policy in legal.BUDGETS:
            proc=subprocess.run([sys.executable,'-c',code,str(self.path),policy],capture_output=True,text=True,env=dict(os.environ,PYTHONPATH=str(ROOT/'scripts'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),timeout=60)
            self.assertEqual(proc.returncode,0,proc.stdout+proc.stderr)
    def test_hash_tamper(self):
        (self.root/'sac_rain/model.zip').write_bytes(b'tamper')
        with self.assertRaisesRegex(ValueError,'Checkpoint SHA'):legal.release_contract(self.path,True)
    def test_effective_reward(self):
        self.facts('sac',lambda f:f['wrapper_semantics']['effective_base_reward'].update(clear_reward=99))
        with self.assertRaisesRegex(ValueError,'reward/wrapper'):legal.release_contract(self.path,True)
    def test_counters(self):
        self.facts('sac',lambda f:f.update(steps=f['steps']+1,actual_transitions=f['steps']+1))
        with self.assertRaisesRegex(ValueError,'counters'):legal.release_contract(self.path,True)
    def test_initialization_cannot_be_invented(self):
        self.facts('sac',lambda f:f.update(initialization_provenance={'policy_initialization':{'label':'invented'}}))
        with self.assertRaisesRegex(ValueError,'initialization'):legal.release_contract(self.path,True)
    def test_algorithm_cannot_be_relabelled(self):
        self.facts('sac',lambda f:f.update(algorithm='PPO'))
        with self.assertRaisesRegex(ValueError,'algorithm'):legal.release_contract(self.path,True)
    def test_all_source_and_evidence_files_bind_fingerprint(self):
        files=legal.release_files(self.path,True)
        for p in legal.BUDGETS:
            self.assertIn(self.root/f'sources/{p}/source-manifest.json',files)
            self.assertIn(self.root/f'{p}/checkpoint-evidence.json',files)
        before=fingerprint(policy_release=self.path)
        self.data['primary_policy']='sac';self.save()
        self.assertNotEqual(before,fingerprint(policy_release=self.path))
    def test_server_startup_does_not_import_simulators(self):
        with patch.object(legal,'inspect_model',side_effect=AssertionError('must not unpickle')):
            runner=Runner(self.root/'cache',policy_release=self.path,allow_intermediate=True)
            self.assertEqual(runner.release_data['format'],legal.FORMAT_V2)
    def test_immutable_destination(self):
        with self.assertRaisesRegex(ValueError,'already exists'):legal.build(self.root/'sources/ppo',{},self.root,True)

class NumericPathGuards(unittest.TestCase):
    def test_numeric_sealed_paths(self):
        for n in (9000,9011,9023):
            with self.assertRaisesRegex(ValueError,'Protected'):legal.public(Path('/tmp')/str(n)/'artifact')

if __name__=='__main__':unittest.main()
