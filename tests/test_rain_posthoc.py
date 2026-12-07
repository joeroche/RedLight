"""Temporary mock safety tests. Synthetic files are never performance evidence."""
import json
import os
from pathlib import Path
import signal
import shlex
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import rain_posthoc_publish as pub
import rain_posthoc_capture as capture


class KeptTemporaryDirectory:
    """Keep test fixtures for parent inspection; never use training directories."""
    def __init__(self, prefix='fixture-'):
        base=Path('/tmp/streetcraft-overnight-adoption/rain-posthoc-supplements/test-artifacts') if sys.platform=='darwin' else Path('/tmp/streetcraft-rain-watchdog-fixtures')
        base.mkdir(parents=True,exist_ok=True)
        self.name=tempfile.mkdtemp(prefix=prefix,dir=base)
    def cleanup(self):pass
    def __enter__(self):return self.name
    def __exit__(self,*args):return False


class MockLease:
    """Explicit injected lease for synthetic/non-Linux metadata-only tests."""
    def __init__(self,kill,pid):self.kill=kill;self.pid=pid
    def stop(self):self.kill(self.pid,signal.SIGSTOP)
    def resume(self):self.kill(self.pid,signal.SIGCONT)


class PublisherSafety(unittest.TestCase):
    def setUp(self):
        self.tmp=KeptTemporaryDirectory(prefix='mac-publish-mock-')
        self.root=Path(self.tmp.name);self.out=self.root/'mock-output'
        (self.out/'trajectories').mkdir(parents=True)
        self.checkpoint=self.out/'sac_step_0025000.zip'
        self.payload=self.root/'mock-payload.held';self.payload.write_bytes(b'explicit synthetic fixture')
        self.side=self.root/'mock-sidecar';self.side.write_text('{}')
        self.req=dict(out=str(self.out),checkpoint=str(self.checkpoint),trainer=str(self.root/'mock-trainer.py'),
                      sample=2,checkpoint_sha256='synthetic-not-a-model',staged_npz=str(self.payload),staged_sidecar=str(self.side))
        self.signals=[]
        self.discover=lambda *args:[123456789]
    def tearDown(self):self.tmp.cleanup()
    def publish(self,**kwargs):
        return pub.publish_preverified(self.req,discover=self.discover,stopped=lambda pid:None,watchdog=lambda req,pid:MockLease(lambda pid,sig:self.signals.append(sig),pid),**kwargs)
    def target(self,sample):return pub.target_path(self.out,self.checkpoint.stem,sample)
    def test_future_publish_and_resume(self):
        row=self.publish();self.assertEqual(row['decision'],'published')
        self.assertEqual(self.signals,[signal.SIGSTOP,signal.SIGCONT])
        self.assertTrue(self.target(2).is_symlink());self.assertEqual(self.target(2).read_bytes(),self.payload.read_bytes())
    def test_current_and_deterministic_rejected_without_signal(self):
        for sample in (0,):
            self.req['sample']=sample;self.assertIn('declined',self.publish()['decision'])
        self.req['sample']=1
        self.target(0).write_bytes(b'closed');Path(str(self.target(0))+'.provenance.json').write_text('{}')
        self.assertIn('current',self.publish()['decision']);self.assertEqual(self.signals,[])
    def test_open_current_npz_protected(self):
        self.target(0).write_bytes(b'open partial')
        self.req['sample']=1
        self.assertEqual(self.publish()['decision'],'published')
        self.assertEqual(self.target(0).read_bytes(),b'open partial')
    def test_existing_file_symlink_and_sidecar_never_overwritten(self):
        for kind in ('file','dangling','sidecar'):
            with self.subTest(kind=kind):
                target=self.target(2);side=Path(str(target)+'.provenance.json')
                if kind=='file':target.write_bytes(b'keep')
                elif kind=='dangling':target.symlink_to(self.root/'absent')
                else:side.write_text('keep side')
                self.assertIn('existing',self.publish()['decision']);self.assertEqual(self.signals,[])
                if os.path.lexists(target):target.unlink()
                if side.exists():side.unlink()
    def test_recompute_current_after_stop(self):
        def race():
            for i in range(2):
                self.target(i).write_bytes(b'done');Path(str(self.target(i))+'.provenance.json').write_text('{}')
        row=self.publish(hook=race)
        self.assertIn('after pause',row['decision']);self.assertFalse(self.target(2).exists())
        self.assertEqual(self.signals[-1],signal.SIGCONT)
    def test_resume_on_exception_and_no_overwrite_race(self):
        def race():self.target(2).write_bytes(b'other publisher')
        self.assertIn('appeared',self.publish(hook=race)['decision'])
        self.assertEqual(self.target(2).read_bytes(),b'other publisher')
        self.assertEqual(self.signals[-1],signal.SIGCONT)
        self.target(2).unlink();self.signals.clear()
        with patch.object(pub.os,'symlink',side_effect=OSError('injected metadata failure')):
            with self.assertRaisesRegex(OSError,'injected metadata failure'):self.publish()
        self.assertEqual(self.signals,[signal.SIGSTOP,signal.SIGCONT])
    def test_missing_or_ambiguous_collector_no_signal(self):
        for pids in ([],[11,12]):
            self.discover=lambda *args:pids
            self.assertIn('pending',self.publish()['decision'])
        self.assertEqual(self.signals,[])
    def test_stopped_identity_change_resumes(self):
        count=[0]
        def discover(*args):
            count[0]+=1;return [123456789] if count[0]==1 else []
        self.discover=discover
        self.assertIn('identity',self.publish()['decision'])
        self.assertEqual(self.signals[-1],signal.SIGCONT)
    def test_real_mock_process_stop_resume_success_and_failure(self):
        # This child is the only process ever signalled in integration tests.
        child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'])
        def state():return subprocess.check_output(['ps','-o','state=','-p',str(child.pid)],text=True).strip()
        def stopped(pid):
            deadline=time.monotonic()+2
            while time.monotonic()<deadline:
                if 'T' in state():return
                time.sleep(.01)
            raise AssertionError('mock child failed to stop')
        try:
            args=dict(discover=lambda *args:[child.pid],stopped=stopped,watchdog=lambda req,pid:MockLease(os.kill,pid))
            result=pub.publish_preverified(self.req,**args)
            self.assertEqual(result['decision'],'published')
            for _ in range(100):
                if 'T' not in state():break
                time.sleep(.01)
            self.assertNotIn('T',state())
            self.req['sample']=3
            def fail():raise RuntimeError('injected stopped failure')
            with self.assertRaisesRegex(RuntimeError,'injected stopped failure'):
                pub.publish_preverified(self.req,hook=fail,**args)
            for _ in range(100):
                if 'T' not in state():break
                time.sleep(.01)
            self.assertNotIn('T',state())
        finally:
            child.send_signal(signal.SIGCONT);child.terminate();child.wait(timeout=5)


@unittest.skipUnless(sys.platform.startswith('linux'),'Linux /proc and pidfd integration fixture')
class LinuxDeathWatchdog(unittest.TestCase):
    def test_detached_watchdog_recovers_kill_and_hup(self):
        for death in (signal.SIGKILL,signal.SIGHUP):
            with self.subTest(death=death),KeptTemporaryDirectory(prefix='linux-death-') as tmp:
                root=Path(tmp);out=root/'output';(out/'trajectories').mkdir(parents=True)
                checkpoint=out/'sac_step_0025000.zip';trainer=root/'mock-trainer.py'
                trainer.write_text('import time,sys\nfrom pathlib import Path\np=Path(__file__).with_name("heartbeat")\ni=0\nwhile True:\n i+=1;p.write_text(str(i));time.sleep(.02)\n')
                beat=root/'heartbeat';marker=root/'publisher-paused'
                collector=subprocess.Popen([sys.executable,str(trainer),'--collect-only',str(checkpoint),'--out',str(out),'--algorithm','SAC','--environment','triage','--steps','0'])
                payload=root/'synthetic.held';payload.write_bytes(b'explicit temporary synthetic fixture')
                side=root/'synthetic.side';side.write_text('{}')
                req=dict(out=str(out),checkpoint=str(checkpoint),trainer=str(trainer),sample=2,checkpoint_sha256='mock-only',staged_npz=str(payload),staged_sidecar=str(side))
                runner=root/'publisher.py'
                runner.write_text('import sys,json,time\nfrom pathlib import Path\nsys.path.insert(0,'+repr(str(Path(pub.__file__).parent))+')\nimport rain_posthoc_publish as p\nr=json.loads('+repr(json.dumps(req))+')\ndef hook():\n Path('+repr(str(marker))+').write_text("paused");time.sleep(120)\np.publish_preverified(r,hook=hook)\n')
                publisher=subprocess.Popen([sys.executable,str(runner)],start_new_session=True)
                try:
                    deadline=time.monotonic()+10
                    while not marker.exists() and time.monotonic()<deadline:
                        if publisher.poll() is not None:raise AssertionError('publisher exited before STOP fixture')
                        time.sleep(.01)
                    self.assertTrue(marker.exists())
                    self.assertIn('T',Path(f'/proc/{collector.pid}/stat').read_text().rsplit(')',1)[1].split()[0])
                    leases=list(root.glob('resume-lease-*.json'));self.assertEqual(len(leases),1)
                    row=json.loads(leases[0].read_text());self.assertEqual(row['state'],'armed')
                    self.assertEqual(row['publisher'],pub.process_identity(publisher.pid));self.assertEqual(row['collector'],pub.process_identity(collector.pid))
                    before=beat.read_text();os.kill(publisher.pid,death);publisher.wait(timeout=5)
                    deadline=time.monotonic()+5
                    while time.monotonic()<deadline:
                        row=json.loads(leases[0].read_text())
                        if row['state']=='complete' and beat.read_text()!=before:break
                        time.sleep(.02)
                    self.assertEqual(row['state'],'complete');self.assertTrue(row['recovered_by_watchdog'])
                    self.assertNotEqual(beat.read_text(),before)
                    self.assertNotEqual(Path(f'/proc/{collector.pid}/stat').read_text().rsplit(')',1)[1].split()[0],'T')
                    (root/'RECOVERY_VERIFIED.json').write_text(json.dumps(dict(signal=int(death),lease=row,heartbeat_before=before,heartbeat_after=beat.read_text(),result='resumed same mock collector after publisher death'),indent=2))
                finally:
                    if publisher.poll() is None:publisher.kill();publisher.wait(timeout=5)
                    collector.send_signal(signal.SIGCONT);collector.terminate();collector.wait(timeout=5)



class RainContract(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.np=np
        self.tmp=KeptTemporaryDirectory(prefix='rain-qc-');self.root=Path(self.tmp.name)
        self.manifest=json.loads(Path('/tmp/streetcraft-exp-sim-v2p1-showcase/.viz/cinema-opener/overnight/adopted-training/legal-source-v4/source-manifest.json').read_text()) if sys.platform=='darwin' else {}
        if not self.manifest:self.skipTest('Actual v4 manifest stays on Mac; Linux tests target process safety')
        evidence=json.loads(Path('/tmp/streetcraft-exp-sim-v2p1-showcase/.viz/cinema-opener/overnight/adopted-training/legal-v4/sac-rain/sac_step_0150000.zip.semantics.json').read_text())
        self.row={k:evidence[k] for k in ('checkpoint_sha256','source_manifest','actual_transitions','optimizer_updates','wrapper_semantics')}
        self.row.update(policy='sac_rain',algorithm='SAC',steps=150000,outcome='synthetic',ego_harm=0,posthoc_collection=dict(origin='macOS',inference_only=True,sample_index=4,torch_seed=314163,deterministic=False,source_manifest_sha256=capture.V4_MANIFEST_SHA))
        self.arrays=dict(seed=np.array(6001),difficulty=np.array(1.),capture_hz=np.array(250),observations=np.zeros((1,1000)),actions=np.zeros((1,2)),time_hi=np.array([0.,.004]),qpos_hi=np.zeros((2,2)),qvel_hi=np.zeros((2,2)),terminated=np.array([True]),truncated=np.array([False]),time_20hz=np.array([.004]),physical_actions=np.zeros((1,2)),rewards=np.zeros(1),policy_step=np.ones(1))
    def write(self):
        for key in capture.TRAJ_REQUIRED_KEYS:
            if key != 'metadata_json' and key not in self.arrays:self.arrays[key]=self.np.zeros(2)
        self.arrays['schema_version']=self.np.array('v2.1-hi')
        self.arrays['obs_schema_hash']=self.np.array(self.row['wrapper_semantics']['obs_schema_hash'])
        p=self.root/('synthetic-'+str(time.time_ns())+'.npz')
        self.np.savez(p,**self.arrays,metadata_json=self.np.array(json.dumps(self.row)))
        capture.exclusive_json(capture.sidecar(p),dict(self.row,trajectory_sha256=capture.sha(p)))
        return p
    def test_rain_without_dry_safe_targets_key_valid(self):
        self.assertNotIn('use_safe_targets',self.row['wrapper_semantics']['config'])
        self.assertEqual(capture.qc(self.write())['sample_index'],4)
    def test_dry_config_and_wrong_policy_rejected(self):
        for kind in ('dry','policy'):
            with self.subTest(kind=kind):
                old=json.loads(json.dumps(self.row))
                if kind=='dry':self.row['wrapper_semantics']['config']['use_safe_targets']=False
                else:self.row['policy']='sac'
                with self.assertRaisesRegex(ValueError,'Rain policy/wrapper'):capture.qc(self.write())
                self.row=old
    def test_seed_and_difficulty_no_point15_substitute(self):
        for key,value in [('seed',6002),('difficulty',.15),('capture_hz',500)]:
            original=self.arrays[key];self.arrays[key]=self.np.array(value)
            with self.assertRaisesRegex(ValueError,'Seed/difficulty'):capture.qc(self.write())
            self.arrays[key]=original
    def test_wrong_hash_source_counter(self):
        p=self.write()
        for key,value in [('checkpoint_sha256','0'*64),('actual_transitions',200000),('source_manifest',{})]:
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,'Expected provenance'):capture.qc(p,{key:value})
        self.row['source_manifest']={}
        with self.assertRaisesRegex(ValueError,'source manifest mismatch'):capture.qc(self.write())
    def test_noninteger_counter_rejected(self):
        self.row['optimizer_updates']='18493'
        with self.assertRaisesRegex(ValueError,'Invalid actual checkpoint counter'):capture.qc(self.write())
    def test_partial_foreign_corrupt_and_nonfinite(self):
        self.arrays['terminated']=self.np.array([False])
        with self.assertRaisesRegex(ValueError,'Incomplete episode'):capture.qc(self.write())
        self.arrays['terminated']=self.np.array([True]);self.arrays['actions'][0,0]=self.np.nan
        with self.assertRaisesRegex(ValueError,'Invalid numeric'):capture.qc(self.write())
        self.arrays['actions'][0,0]=0;p=self.write()
        with p.open('ab') as f:f.write(b'corruption')
        with self.assertRaisesRegex(ValueError,'Trajectory SHA mismatch'):capture.qc(p)
    def test_future_path_is_rain_difficulty_one(self):
        self.assertEqual(pub.target_path('/tmp/out','sac_step_0150000',4).name,'sac_step_0150000_s6001_d1.00_4.npz')

class IdentitySafety(unittest.TestCase):
    def test_exact_triage_only_not_unified_or_learner_or_duplicate_flags(self):
        out=Path('/tmp/mock-out');checkpoint=out/'sac.zip';trainer='/tmp/mock-trainer.py'
        args=['python',trainer,'--out',str(out),'--algorithm','SAC','--environment','triage','--steps','0','--collect-only',str(checkpoint)]
        self.assertTrue(pub.collector_args_match(args,out,checkpoint,trainer))
        for flag,value in [('--environment','unified'),('--steps','200000'),('--algorithm','PPO'),('--collect-only','/tmp/foreign.zip')]:
            changed=args.copy();changed[changed.index(flag)+1]=value
            self.assertFalse(pub.collector_args_match(changed,out,checkpoint,trainer))
        self.assertFalse(pub.collector_args_match(args+['--steps','200000'],out,checkpoint,trainer))
    def test_pid_reuse_never_signals(self):
        with patch.object(pub.os,'pidfd_open',return_value=77,create=True),patch.object(pub.os,'close'),patch.object(pub,'process_identity',return_value=dict(pid=22,startticks=999)),patch.object(pub.signal,'pidfd_send_signal',create=True) as send:
            with self.assertRaisesRegex(RuntimeError,'identity changed'):pub.signal_identity(dict(pid=22,startticks=123),signal.SIGSTOP)
            send.assert_not_called()
    def test_quota_real_hard_limit_and_missing(self):
        class FS:f_bavail=10000000;f_frsize=4096
        with patch.object(pub.os,'statvfs',return_value=FS()),patch.object(pub.subprocess,'check_output',side_effect=['/dev/mock 1 2 3 /tmp\n','/dev/mock 10485760 15728640 10485760 1 0 0\n']):
            with self.assertRaisesRegex(ValueError,'quota cannot'):pub.stage_preflight(1)
        with patch.object(pub.subprocess,'check_output',side_effect=['/dev/mock 1 2 3 /tmp\n','missing quota']):
            with self.assertRaisesRegex(ValueError,'Cannot verify actual'):pub.stage_preflight(1)

class ActualRainEvidence(unittest.TestCase):
    def test_actual_private_capture_complete_and_model_bound(self):
        p=Path('/tmp/streetcraft-overnight-adoption/rain-posthoc-supplements/private/trajectories/sac_step_0150000_s6001_d1.00_4.npz')
        if sys.platform!='darwin' or not p.exists():self.skipTest('Private Mac capture not shipped to Linux')
        row=capture.qc(p,dict(checkpoint_sha256='9b75c851b80055a7cb75a421cc493d692b2d7c87436426f6f280b9190e920f25',actual_transitions=150000,optimizer_updates=18493))
        self.assertEqual(row['policy_steps'],1200);self.assertEqual(row['frames'],15001)
        self.assertAlmostEqual(row['duration_s'],60.)


class NativePressureAdmission(unittest.TestCase):
    def preflight(self, level):
        def answer(args, **kwargs):
            if args[0] == '/usr/bin/memory_pressure':
                return 'System-wide memory free percentage: 5%\n'
            if args[0] == '/usr/sbin/sysctl':
                return str(level)+'\n'
            if args[0] == 'ps':
                return ''
            raise AssertionError(args)
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(capture.platform, 'system', return_value='Darwin'), \
                patch('subprocess.check_output', side_effect=answer), \
                patch.object(capture.os, 'getpriority', return_value=10):
            return capture.native_preflight(Path(directory))

    def test_os_normal_admits_without_invented_free_percent_cutoff(self):
        result = self.preflight(1)
        self.assertEqual(result['free_ram_percent'], 5)
        self.assertEqual(result['memory_pressure_dispatch_flag'], 1)

    def test_os_pressure_or_unknown_flag_defers_before_native_work(self):
        for level in (2, 4, 0, 99):
            with self.subTest(level=level), self.assertRaisesRegex(RuntimeError, 'pressure is not normal'):
                self.preflight(level)

@unittest.skipUnless(sys.platform.startswith('linux'),'Linux own mock process inventory')
class LinuxForeignIdentity(unittest.TestCase):
    def test_actual_learner_and_dry_collector_never_stopped(self):
        with KeptTemporaryDirectory(prefix='linux-foreign-') as tmp:
            root=Path(tmp);out=root/'out';(out/'trajectories').mkdir(parents=True)
            trainer=root/'mock-trainer.py';trainer.write_text('import time;time.sleep(30)')
            checkpoint=out/'sac.zip';children=[]
            try:
                for environment,steps in [('triage','200000'),('unified','0')]:
                    children.append(subprocess.Popen([sys.executable,str(trainer),'--out',str(out),'--algorithm','SAC','--environment',environment,'--steps',steps,'--collect-only',str(checkpoint)]))
                self.assertEqual(pub.matching_collectors(out,checkpoint,str(trainer)),[])
                req=dict(out=str(out),checkpoint=str(checkpoint),trainer=str(trainer),sample=4,checkpoint_sha256='mock')
                with patch.object(pub,'signal_identity') as signaler:
                    self.assertIn('pending',pub.publish_preverified(req)['decision']);signaler.assert_not_called()
                for child in children:self.assertNotEqual(Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[0],'T')
            finally:
                for child in children:child.terminate();child.wait(timeout=5)
