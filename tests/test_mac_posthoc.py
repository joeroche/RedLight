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
import mac_posthoc_publish as pub
import mac_posthoc_manager as manager
import mac_posthoc_capture as capture


class KeptTemporaryDirectory:
    """Keep test fixtures for parent inspection; never use training directories."""
    def __init__(self, prefix='fixture-'):
        base=Path(__file__).resolve().parents[1]/'.viz/mac-capture/test-artifacts'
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


class DiscoverySafety(unittest.TestCase):
    def test_nested_ssh_preserves_multiline_python_argument(self):
        args=['/known/node/python','-c','import json\nprint(json.dumps({"status":"ok"}))']
        with patch.object(pub.subprocess,'run') as run:
            pub.ssh_node('jdr317@ilab.cs.rutgers.edu',args)
        inner=shlex.split(run.call_args.args[0][-1])
        self.assertEqual(inner[-2],pub.NODE)
        self.assertEqual(shlex.split(inner[-1]),args)
    def test_curated_native_collections_consume_global_slots(self):
        fixture='21 python collect_legal_policy.py --archive one\n22 python collect_showcase.py --out two\n23 python render_showcase.py --output movie\n'
        with patch.object(manager.subprocess,'check_output',return_value=fixture):
            self.assertEqual(manager.process_inventory()['collectors'],[21,22])
    def test_reserved_curated_slot_and_existing_native_collectors(self):
        self.assertEqual(manager.available_slots({'max_workers':1},{'collectors':[]},{}),1)
        self.assertEqual(manager.available_slots({'max_workers':1},{'collectors':[21]},{21:None}),0)
        self.assertEqual(manager.available_slots({'max_workers':1},{'collectors':[21,22]},{}),0)
        self.assertEqual(manager.available_slots({'max_workers':2},{'collectors':[21]},{21:None}),1)
    def test_inventory_counts_only_collection_and_old_loop(self):
        fixture='10 python local_capture_loop.py\n11 python train_corrected_v2p1.py --collect-only model\n12 python mac_posthoc_capture.py --samples 1\n13 python train_corrected_v2p1.py --steps 200000\n'
        with patch.object(manager.subprocess,'check_output',return_value=fixture):
            self.assertEqual(manager.process_inventory(),dict(collectors=[11,12],old_loop=[10],active_samples=[(str(Path('model').resolve()),s) for s in range(5)]))
    def test_unclosed_producer_not_discovered(self):
        with KeptTemporaryDirectory() as tmp:
            root=Path(tmp);(root/'source').mkdir();(root/'models').mkdir()
            (root/'source/source-manifest.json').write_text('{}')
            (root/'models/sac_step_0050000.zip').write_bytes(b'not producer complete')
            config=dict(arms=[dict(policy='sac',source=str(root/'source'),models=str(root/'models'),out=str(root/'out'),required_stems=['sac_step_0050000'])])
            tasks,status=manager.discover(config)
            self.assertEqual(tasks,[]);self.assertFalse(manager.completion(config,status))
    def test_completion_requires_actual_every_sample_and_all_models(self):
        config=dict(arms=[dict(required_stems=['a','b'])])
        self.assertFalse(manager.completion(config,[dict(verified=5,required=5)]))
        self.assertFalse(manager.completion(config,[dict(verified=5,required=5),dict(verified=4,required=5)]))
        self.assertTrue(manager.completion(config,[dict(verified=5,required=5),dict(verified=5,required=5)]))
    def test_live_manager_requires_old_loop_retirement(self):
        with KeptTemporaryDirectory() as tmp:
            with patch.object(manager,'MANAGER_LOCK',Path(tmp)/'manager.lock'),patch.object(manager,'discover',return_value=([],[])),patch.object(manager,'process_inventory',return_value=dict(collectors=[],old_loop=[9])):
                with self.assertRaisesRegex(RuntimeError,'retire'):
                    manager.run(dict(arms=[]),Path(tmp),Path(tmp)/'STOP',execute=True,retired=True)

@unittest.skipUnless(sys.platform.startswith('linux'),'Linux /proc and pidfd integration fixture')
class LinuxDeathWatchdog(unittest.TestCase):
    def test_detached_watchdog_recovers_kill_and_hup(self):
        for death in (signal.SIGKILL,signal.SIGHUP):
            with self.subTest(death=death),KeptTemporaryDirectory(prefix='linux-death-') as tmp:
                root=Path(tmp);out=root/'output';(out/'trajectories').mkdir(parents=True)
                checkpoint=out/'sac_step_0025000.zip';trainer=root/'mock-trainer.py'
                trainer.write_text('import time,sys\nfrom pathlib import Path\np=Path(sys.argv[-1])\ni=0\nwhile True:\n i+=1;p.write_text(str(i));time.sleep(.02)\n')
                beat=root/'heartbeat';marker=root/'publisher-paused'
                collector=subprocess.Popen([sys.executable,str(trainer),'--collect-only',str(checkpoint),'--out',str(out),'--algorithm','SAC','--environment','unified','--steps','0',str(beat)])
                payload=root/'synthetic.held';payload.write_bytes(b'explicit temporary synthetic fixture')
                side=root/'synthetic.side';side.write_text('{}')
                req=dict(out=str(out),checkpoint=str(checkpoint),trainer=str(trainer),sample=2,checkpoint_sha256='mock-only',staged_npz=str(payload),staged_sidecar=str(side))
                runner=root/'publisher.py'
                runner.write_text('import sys,json,time\nfrom pathlib import Path\nsys.path.insert(0,'+repr(str(Path(pub.__file__).parent))+')\nimport mac_posthoc_publish as p\nr=json.loads('+repr(json.dumps(req))+')\ndef hook():\n Path('+repr(str(marker))+').write_text("paused");time.sleep(120)\np.publish_preverified(r,hook=hook)\n')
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


class FollowupSafety(unittest.TestCase):
    def test_manager_enforces_two_total_slots_across_existing_collectors(self):
        for external,expected in (([],2),([999999],1),([999998,999999],0)):
            with self.subTest(external=external),KeptTemporaryDirectory() as tmp:
                root=Path(tmp);stop=root/'STOP'
                tasks=[dict(model='/tmp/synthetic-sac.zip',source='/tmp/synthetic-source',out=str(root/'out'),policy='sac',samples=[1,4,3,2])]
                class Child:
                    serial=100
                    def __init__(self,*args,**kwargs):
                        Child.serial+=1;self.pid=Child.serial
                    def poll(self):return 0
                def pause(*args):stop.write_text('drain')
                with patch.object(manager,'MANAGER_LOCK',root/'manager.lock'),patch.object(manager,'discover',return_value=(tasks,[])),patch.object(manager,'process_inventory',return_value=dict(collectors=external,old_loop=[],active_samples=[])),patch.object(manager,'write_receipts'),patch.object(manager,'completion',return_value=False),patch.object(manager.subprocess,'Popen',side_effect=Child) as spawn,patch.object(manager.time,'sleep',side_effect=pause):
                    manager.run(dict(arms=[]),root,stop,execute=True,retired=True,poll=0)
                self.assertEqual(spawn.call_count,expected)
                if expected==2:
                    commands=[call.args[0] for call in spawn.call_args_list]
                    self.assertEqual([cmd[cmd.index('--samples')+1] for cmd in commands],['1','4'])
                    self.assertTrue(all(cmd[:3]==['nice','-n','10'] for cmd in commands))
    def test_inventory_reserves_live_model_samples_and_excludes_learner(self):
        text='11 /bin/python scripts/mac_posthoc_capture.py --model /tmp/m.zip --samples 1 4 --out /tmp/out\n12 /bin/python scripts/train_corrected_v2p1.py --steps 200000 --out /tmp/out\n'
        with patch.object(manager.subprocess,'check_output',return_value=text):
            row=manager.process_inventory()
        self.assertEqual(row['collectors'],[11])
        self.assertEqual(row['active_samples'],[(str(Path('/tmp/m.zip').resolve()),s) for s in (1,4)])
    def test_rain_collector_reserves_a_global_slot_and_its_actual_samples(self):
        text = '31 /bin/python scripts/rain_posthoc_capture.py --model /tmp/rain.zip --samples 1 4 3 2 --out /tmp/rain-out\n'
        with patch.object(manager.subprocess, 'check_output', return_value=text):
            row = manager.process_inventory()
        self.assertEqual(row['collectors'], [31])
        self.assertEqual(row['active_samples'], [(str(Path('/tmp/rain.zip').resolve()), s) for s in (1, 4, 3, 2)])
        self.assertEqual(manager.available_slots({'max_workers': 1}, row, {}), 1)
    def test_partial_producer_sidecar_waits_without_dispatch(self):
        import zipfile
        with KeptTemporaryDirectory() as tmp:
            root=Path(tmp);model=root/'m.zip';source=root/'source';source.mkdir()
            (source/'source-manifest.json').write_text('{}')
            with zipfile.ZipFile(model,'w') as archive:archive.writestr('data','{}')
            Path(str(model)+'.semantics.json').write_text('{"still_open":')
            self.assertIsNone(manager.complete_model(model,source))
    def test_active_own_partial_never_quarantined_by_discovery(self):
        with KeptTemporaryDirectory() as tmp:
            root=Path(tmp);out=root/'out';(out/'trajectories').mkdir(parents=True)
            model=root/'models/sac_step_0025000.zip';path=out/'trajectories/sac_step_0025000_s6001_d0.15_1.npz'
            path.write_bytes(b'open-owned')
            cfg=dict(arms=[dict(policy='sac',source=str(root/'source'),models=str(model.parent),out=str(out),samples=[1],required_stems=[model.stem])])
            with patch.object(manager,'complete_model',return_value={'checkpoint_sha256':'mock'}),patch.object(manager,'preserve_interrupted') as preserve:
                tasks,_=manager.discover(cfg,active_samples=[(str(model.resolve()),1)],recover=True)
                preserve.assert_not_called()
            self.assertEqual(tasks,[]);self.assertEqual(path.read_bytes(),b'open-owned')
    def test_two_samples_same_sac_arm_no_duplicates(self):
        tasks=[dict(model='/tmp/mock-model.zip',samples=[1,4,3],policy='sac')]
        selected=list(manager.dispatchable(tasks))[:2]
        self.assertEqual([t['samples'][0] for t in selected],[1,4])
        selected=list(manager.dispatchable(tasks,[('/tmp/mock-model.zip',1)]))
        self.assertEqual([t['samples'][0] for t in selected],[4,3])
    def test_sample_lock_excludes_duplicate_active_capture(self):
        with capture.sample_lock('synthetic-test',1):
            with self.assertRaises(BlockingIOError):
                with capture.sample_lock('synthetic-test',1):pass
    def test_watchdog_arm_failure_never_stops_collector(self):
        with KeptTemporaryDirectory() as tmp:
            root=Path(tmp);out=root/'out';(out/'trajectories').mkdir(parents=True)
            req=dict(out=str(out),checkpoint=str(out/'sac.zip'),sample=2,checkpoint_sha256='mock',trainer='mock')
            with patch.object(pub,'signal_identity') as signaler:
                with self.assertRaisesRegex(RuntimeError,'arm failure'):
                    pub.publish_preverified(req,discover=lambda *args:[123],watchdog=lambda *args:(_ for _ in ()).throw(RuntimeError('arm failure')))
                signaler.assert_not_called()
    def test_quota_preflight_uses_actual_hard_cap_and_free_space(self):
        class FS:f_bavail=100000000;f_frsize=4096
        with patch.object(pub.os,'statvfs',return_value=FS()),patch.object(pub.subprocess,'check_output',side_effect=['Filesystem blocks\n/dev/mock 1 2 3 /tmp\n','/dev/mock 1048575 15728640 10485760 1 0 0\n']):
            row=pub.stage_preflight(1024)
            self.assertEqual(row['available_bytes'],10*1024**3-1048575*1024)
        with patch.object(pub.os,'statvfs',return_value=FS()),patch.object(pub.subprocess,'check_output',side_effect=['Filesystem blocks\n/dev/mock 1 2 3 /tmp\n','/dev/mock 10485760 15728640 10485760 1 0 0\n']):
            with self.assertRaisesRegex(ValueError,'quota cannot'):pub.stage_preflight(1)
    def test_quota_missing_declines(self):
        with patch.object(pub.subprocess,'check_output',side_effect=['/dev/mock 1 2 3 /tmp\n','no quota evidence']):
            with self.assertRaisesRegex(ValueError,'Cannot verify actual'):pub.stage_preflight(1)
    def test_canonical_fallback_preserves_origin_and_skips_duplicate(self):
        with KeptTemporaryDirectory() as tmp:
            root=Path(tmp);canon=root/'canonical';canon.mkdir()
            name='sac_step_0025000_s6001_d0.15_1.npz';(canon/name).write_bytes(b'fixture');capture.sidecar(canon/name).write_text('{}')
            cfg=dict(arms=[dict(policy='sac',source=str(root/'source'),models=str(root/'models'),out=str(root/'out'),samples=[1,4],required_stems=['sac_step_0025000'],canonical_captures=str(canon))])
            evidence=dict(checkpoint_sha256='synthetic')
            with patch.object(manager,'complete_model',return_value=evidence),patch.object(manager,'verified_sample',return_value=dict(path=str(canon/name),origin='Linux-original')):
                tasks,status=manager.discover(cfg)
            self.assertEqual(tasks[0]['samples'],[4]);self.assertEqual(status[0]['rows'][0]['origin'],'Linux-original')
            self.assertFalse((root/'out').exists())
    def test_owned_interrupted_output_preserved_before_retry(self):
        with KeptTemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'sample.npz';path.write_bytes(b'interrupted')
            evidence=dict(checkpoint_sha256='mock',source_manifest={'fixture':1})
            capture.exclusive_json(capture.sidecar(path),dict(evidence,posthoc_collection=dict(origin='macOS',inference_only=True)))
            self.assertTrue(manager.preserve_interrupted(path,evidence));self.assertFalse(path.exists())
            held=list(root.glob('.interrupted-*'));self.assertEqual(len(held),1)
            self.assertEqual((held[0]/path.name).read_bytes(),b'interrupted')
    def test_unknown_interrupted_output_not_moved(self):
        with KeptTemporaryDirectory() as tmp:
            path=Path(tmp)/'sample.npz';path.write_bytes(b'foreign incomplete')
            self.assertFalse(manager.preserve_interrupted(path,{}));self.assertTrue(path.exists())

class ActualPrivateEvidence(unittest.TestCase):
    """The private genuine capture is optional outside this bounded worker."""
    def setUp(self):
        self.root=Path(__file__).resolve().parents[1]
        self.artifact=self.root/'.viz/mac-capture/private/sac_step_0025000_s6001_d0.15_1.npz'
        if not self.artifact.is_file():self.skipTest('private actual diagnostic not shipped with source patch')
    def test_actual_qc_binds_model_and_protocol(self):
        result=capture.qc(self.artifact,dict(checkpoint_sha256='4f0059c38c44d11f7c5e3202cc17da7a18c5ddcef800c75ffd70f98740308195',actual_transitions=25000,optimizer_updates=2868))
        self.assertEqual(result['sample_index'],1);self.assertEqual(result['policy_steps'],36)
        self.assertEqual(result['frames'],451);self.assertAlmostEqual(result['duration_s'],1.8)
    def test_actual_tampered_trajectory_rejected(self):
        import shutil
        with KeptTemporaryDirectory() as tmp:
            target=Path(tmp)/self.artifact.name
            shutil.copy2(self.artifact,target);shutil.copy2(capture.sidecar(self.artifact),capture.sidecar(target))
            with target.open('ab') as stream:stream.write(b'actual-byte-tamper')
            with self.assertRaisesRegex(ValueError,'Trajectory SHA mismatch'):capture.qc(target)
    def test_actual_counter_expectation_rejected(self):
        with self.assertRaisesRegex(ValueError,'Expected provenance mismatch: actual_transitions'):
            capture.qc(self.artifact,dict(actual_transitions=200000))
    def test_checkpoint_sidecar_rejected_before_model_inspection(self):
        import shutil
        import legal_policy_release
        model=Path('/tmp/streetcraft-exp-sim-v2p1-showcase/.viz/cinema-opener/overnight/adopted-training/legal-v4/sac-unified/sac_step_0025000.zip')
        source=model.parents[2]/'legal-source-v4'
        with KeptTemporaryDirectory() as tmp:
            target=Path(tmp)/model.name;shutil.copy2(model,target)
            evidence=json.loads(Path(str(model)+'.semantics.json').read_text());evidence['checkpoint_sha256']='0'*64
            Path(str(target)+'.semantics.json').write_text(json.dumps(evidence))
            with patch.object(legal_policy_release,'inspect_model',side_effect=AssertionError('must not inspect')):
                with self.assertRaisesRegex(ValueError,'Checkpoint sidecar SHA/source mismatch'):
                    capture.collect(target,source,'sac',[1],Path(tmp)/'out')


if __name__=='__main__':unittest.main()
