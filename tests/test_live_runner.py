"""Fast HTTP/contract tests; importing the runner never starts a render."""
import importlib.util
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from http.server import ThreadingHTTPServer

MODULE = Path(__file__).resolve().parents[1]/'scripts/live_runner_server.py'
spec = importlib.util.spec_from_file_location('live_runner_server', MODULE)
runner_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner_module)


class LiveRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.runner = runner_module.Runner(self.temp.name)
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), runner_module.handler_for(self.runner))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f'http://127.0.0.1:{self.server.server_port}'

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.temp.cleanup()

    def request(self, path, data=None, headers=None):
        req = Request(self.url+path, data=None if data is None else json.dumps(data).encode(),
                      headers=headers or {})
        try:
            response = urlopen(req)
        except HTTPError as error:
            response = error
        with response:
            return response.status, response.headers, response.read()

    def cache_fixture(self):
        request = runner_module.validate_request(runner_module.PRESETS[0])
        key = self.runner.key(request)
        (self.runner.cache/f'{key}.mp4').write_bytes(b'0123456789')
        (self.runner.cache/f'{key}.json').write_text(json.dumps(dict(revision=self.runner.revision, spec=request)))
        return request, key

    def test_health_and_presets(self):
        status, _, body = self.request('/api/health')
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)['status'], 'ok')
        _, _, body = self.request('/api/presets')
        presets = json.loads(body)['presets']
        self.assertEqual(len(presets), 6)
        self.assertEqual([p['difficulty'] for p in presets], [.15, .3, .5, .65, .8, .95])
        self.assertFalse(any(p['cached'] for p in presets))

    def test_all_sealed_seed_numbers_blocked_without_files(self):
        with patch.object(self.runner, 'run_job') as worker:
            for seed in range(9000, 9024):
                status, _, body = self.request('/api/roll', {'seed': seed})
                self.assertEqual(status, 400)
                self.assertIn('sealed', json.loads(body)['error'])
            worker.assert_not_called()

    def test_invalid_payloads(self):
        for data in ([], {'seed': True}, {'seed': -1}, {'seed': 1.2}, {'seed': 2**53},
                     {'difficulty': float('nan')}, {'difficulty': 1.1}, {'difficulty': True},
                     {'camera': '../private'}, {'policy': 'fake'}, {'mode': ['bad']}):
            self.assertEqual(self.request('/api/roll', data)[0], 400, data)

    def test_cache_returns_immediately_without_subprocess(self):
        request, key = self.cache_fixture()
        with patch.object(self.runner, 'run_job') as worker:
            start = time.perf_counter()
            status, _, body = self.request('/api/roll', request)
            latency = time.perf_counter()-start
            data = json.loads(body)
            self.assertEqual(status, 200)
            self.assertTrue(data['cached'])
            self.assertEqual(data['video'], f'/video/{key}.mp4')
            worker.assert_not_called()
            # HARD LIMIT: why: assigned cached-response acceptance target; drop when: requirement changes.
            self.assertLess(latency, .1)
            print(f' cache-hit HTTP latency: {latency*1000:.2f} ms', end='')

    def test_video_range_and_traversal(self):
        _, key = self.cache_fixture()
        status, headers, body = self.request(f'/video/{key}.mp4', headers={'Range': 'bytes=2-5'})
        self.assertEqual((status, body), (206, b'2345'))
        self.assertEqual(headers['Content-Range'], 'bytes 2-5/10')
        self.assertEqual(self.request(f'/video/{key}.mp4', headers={'Range': 'bytes=99-'})[0], 416)
        self.assertEqual(self.request('/video/../../VISION.md')[0], 404)
        self.assertEqual(self.request('/api/jobs/../../VISION.md')[0], 404)

    def test_cache_identity_tracks_every_selection(self):
        baseline = runner_module.validate_request({})
        key = self.runner.key(baseline)
        for field, value in [('seed', 6001), ('difficulty', .56), ('mode', 'child'),
                             ('camera', 'dad'), ('policy', 'geometry10k')]:
            self.assertNotEqual(key, self.runner.key(dict(baseline, **{field: value})))
        self.runner.smoke = True
        self.assertNotEqual(key, self.runner.key(baseline))

    def test_corrupt_or_stale_receipt_is_not_cached(self):
        request, key = self.cache_fixture()
        (self.runner.cache/f'{key}.json').write_text('{')
        self.assertIsNone(self.runner.cached(key))
        (self.runner.cache/f'{key}.json').write_text('{"revision":"old"}')
        self.assertIsNone(self.runner.cached(key))

    def test_missing_checkpoint_is_honest(self):
        status, _, body = self.request('/api/roll', {'policy': 'geometry10k', 'mode': 'cyclist'})
        self.assertEqual(status, 400)
        self.assertIn('checkpoint is not configured', json.loads(body)['error'])
        self.assertFalse(self.runner.jobs)

    def test_worker_errors_are_reported(self):
        with patch.object(runner_module.subprocess, 'run', side_effect=RuntimeError('source guard failed')):
            self.runner.run_job('a'*24, runner_module.PRESETS[0])
        status, _, body = self.request('/api/jobs/'+'a'*24)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)['error'], 'source guard failed')

    def test_cross_origin_roll_blocked(self):
        self.assertEqual(self.request('/api/roll', {}, {'Origin': 'https://example.com'})[0], 403)

    def test_page_video_brand_and_controls(self):
        status, _, body = self.request('/')
        self.assertEqual(status, 200)
        for text in (b'#0B0D12', b'playsinline', b'id="roll"', b'id="difficulty"', b'/brand.svg'):
            self.assertIn(text, body)

class MatchedV2ContractTests(unittest.TestCase):
    def test_bicycle_modes_are_explicit(self):
        for policy in ('classical','geometry10k','rl','rl_classical'):
            with self.assertRaisesRegex(ValueError,'require mode'):
                runner_module.validate_request(dict(policy=policy))
            spec=runner_module.validate_request(dict(policy=policy,mode='cyclist',seed=6000,difficulty=.85))
            self.assertEqual(spec['difficulty'],.85)
            with self.assertRaisesRegex(ValueError,'public seeds'):
                runner_module.validate_request(dict(policy=policy,mode='cyclist',seed=8000))

    def test_protected_checkpoint_paths_refused_before_reads(self):
        for path in ('/tmp/runs/fake','/tmp/checkpoints/model.pt','/tmp/sealed/model.pt'):
            with self.assertRaises(ValueError):
                runner_module.fingerprint(path)

    def test_v2_worker_routes_before_v21_import(self):
        from types import SimpleNamespace
        args=SimpleNamespace(worker=json.dumps(dict(policy='classical',mode='cyclist')))
        with patch.object(runner_module,'render_v2_worker',return_value='matched') as worker:
            self.assertEqual(runner_module.render_worker(args),'matched')
            self.assertEqual(worker.call_args.args[1]['policy'],'classical')

class SelectedWitnessTests(unittest.TestCase):
    def test_selected_witness_requires_its_named_parameters(self):
        for policy in ('classical','geometry10k','rl','rl_classical'):
            good=dict(policy=policy,mode='forced_swerve',seed=6000,difficulty=.85)
            self.assertEqual(runner_module.validate_request(good)['mode'],'forced_swerve')
            for change in ({'seed':6001},{'difficulty':.84},{'policy':'reference'}):
                with self.assertRaisesRegex(ValueError,'Selected forced-swerve'):
                    runner_module.validate_request(dict(good,**change))

class BicycleIntegrationTests(unittest.TestCase):
    def test_actual_observation_controller_and_matched_scene(self):
        import os, subprocess
        source=runner_module.DEFAULT_GEOMETRY_SOURCE
        python=runner_module.DEFAULT_PYTHON
        if not (source/'src/streetcraft/bicycle_recovery.py').is_file() or not python.is_file():
            self.skipTest('Compatible external bicycle source/interpreter not available')
        code=r'''
import sys,tempfile,json,numpy as np,torch
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'scripts'))
import compare_classical_learned as c
c.install_source(sys.argv[1])
from streetcraft.bicycle_recovery import BicycleRecoveryEnv
from streetcraft.v2_contract import OBS_DIM,OBS_FRAME_DIM
p=c.parameters(6000,.85)
a=BicycleRecoveryEnv(**p);b=BicycleRecoveryEnv(**c.parameters(6000,.85))
try:
 x,_=a.reset(seed=6000,options={'difficulty':.85});y,_=b.reset(seed=6000,options={'difficulty':.85})
 assert np.array_equal(x,y) and np.array_equal(a.data.qpos,b.data.qpos)
 original=c.classical_action(x)
 assert np.isfinite(original).all() and (np.abs(original)<=1).all()
 # Occluded/absent slots cannot affect braking even if their masked payload is poisoned.
 z=np.zeros(OBS_DIM,np.float32);z[-OBS_FRAME_DIM+5]=1.
 clear=c.classical_action(z);slots=z[-OBS_FRAME_DIM+24:].reshape(-1,14)
 slots[:,2:]=1.;slots[:,0]=1.;slots[:,1]=0.
 assert np.array_equal(clear,c.classical_action(z))
 # A visible closing car on the lane must trigger an emergency brake.
 z[-OBS_FRAME_DIM]=.4
 slots[:]=0.;slots[0,[0,1,12]]=1.;slots[0,2]=8/70;slots[0,4]=-10/25
 assert c.classical_action(z)[1]<0
 for seed in range(9000,9024):
  try:c.parameters(seed,.85)
  except ValueError:pass
  else:raise AssertionError('sealed seed accepted')
 # Real loader rejects schema mismatch, after checksum succeeds, before inference.
 with tempfile.TemporaryDirectory() as tmp:
  path=Path(tmp)/'model.pt';torch.save({'format':'geometry-lateral-bc-v1','obs_schema_hash':'v2.1-wrong'},path)
  c.EXPECTED_MODEL=c.sha(path)
  try:c.load_geometry(path)
  except ValueError as error:assert 'schema' in str(error)
  else:raise AssertionError('schema mismatch accepted')
finally:a.close();b.close()
print('Actual matched environments, bounded observation braking, masked inputs, sealed seeds and schema guard verified')
'''
        env=dict(os.environ,PYTHONPATH=str(source/'src'),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
        result=subprocess.run(['nice','-n','10',str(python),'-c',code,str(source)],cwd=runner_module.ROOT,env=env,text=True,capture_output=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)


class NativeV21RequestTests(unittest.TestCase):
    def test_full_scenes_keep_requested_public_settings_for_every_primary_policy(self):
        for mode in ('full_street','gauntlet','child','triage'):
            for policy in ('classical','rl','rl_classical'):
                request=dict(seed=8675309,difficulty=.63,mode=mode,camera='chase',policy=policy)
                self.assertEqual(runner_module.validate_request(request,v21_release=True),request)
        for seed in range(9000,9024):
            with self.assertRaisesRegex(ValueError,'sealed'):
                runner_module.validate_request(dict(seed=seed,policy='rl',mode='full_street'),v21_release=True)
        with self.assertRaisesRegex(ValueError,'full-street scene'):
            runner_module.validate_request(dict(policy='rl',mode='cyclist'),v21_release=True)

    def test_v21_release_routes_to_its_own_collector_before_native_v2_imports(self):
        from types import SimpleNamespace
        args=SimpleNamespace(worker=json.dumps(dict(policy='rl_classical',mode='gauntlet')),policy_release=Path('/tmp/test-release.json'))
        with patch.object(runner_module,'render_showcase_worker',return_value='v21') as worker:
            self.assertEqual(runner_module.render_worker(args),'v21')
            self.assertEqual(worker.call_args.args[1]['mode'],'gauntlet')

class UnifiedLiveContractTests(unittest.TestCase):
    def test_native_default_is_one_difficulty_route_and_preserves_public_seed(self):
        for difficulty in (0., .15, .30, .31, .65, 1.):
            spec=runner_module.validate_request(dict(seed=10001, difficulty=difficulty, policy='rl'),v21_release=True)
            self.assertEqual(spec['mode'],'unified')
            self.assertEqual(spec['difficulty'],difficulty)
            self.assertEqual(spec['seed'],10001)
        with self.assertRaisesRegex(ValueError,'sealed'):
            runner_module.validate_request(dict(seed=9000,mode='unified',policy='rl'),v21_release=True)


class DemoLaunchReleaseTests(unittest.TestCase):
    def assert_routed_release(self, arguments, expected):
        class StopBeforeServer(Exception):
            pass
        with patch.object(runner_module, 'Runner', side_effect=StopBeforeServer) as constructor:
            with self.assertRaises(StopBeforeServer):
                runner_module.main(arguments)
        self.assertEqual(constructor.call_args.args[5], expected)

    def test_normal_launch_selects_real_full_budget_release(self):
        from legal_policy_release import release_contract
        release = runner_module.DEFAULT_POLICY_RELEASE
        data, _ = release_contract(release)
        self.assertEqual(data['stage'], 'final')
        self.assertEqual({key: item['facts']['steps'] for key, item in data['policies'].items()},
                         dict(ppo=400000, sac=200000, sac_rain=200000))
        self.assert_routed_release(['--no-open'], release)

    def test_missing_release_stops_before_legacy_server(self):
        import io
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory)/'missing-release.json'
            with patch.object(runner_module, 'DEFAULT_POLICY_RELEASE', missing), \
                    patch.object(runner_module, 'Runner') as constructor, \
                    patch('sys.stderr', new_callable=io.StringIO) as stderr:
                with self.assertRaises(SystemExit) as result:
                    runner_module.main(['--no-open'])
            self.assertEqual(result.exception.code, 2)
            self.assertIn('Verified policy release not found:', stderr.getvalue())
            constructor.assert_not_called()

    def test_explicit_release_override_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            override = Path(directory)/'release.json'
            override.write_text('{}')
            self.assert_routed_release(['--no-open', '--policy-release', str(override)], override)


if __name__ == '__main__':
    unittest.main()
