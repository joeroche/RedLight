#!/usr/bin/env python3
"""Future-index-only Mac supplement publisher. Default is private dry-run.

Live transport uses existing SSH ControlMaster and nested node SSH, never srun
stdio. Large payload validation/copy/hash happens before the collector pause.
"""
import argparse
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
import uuid

STAGE = Path('/tmp/jdr317-streetcraft-rain-mac-supplements-1663157')
CANONICAL = Path('/common/users/jdr317/streetcraft-adopted-20261206/legal-v4/sac-rain')
TRAINER = '/common/users/jdr317/streetcraft-adopted-20261206/legal-source-v4/scripts/train_corrected_v2p1.py'
MASTER = '/Users/joeroche/.ssh/cm-hearing-jdr317'
NODE = 'rlab3.cs.rutgers.edu'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def lexists(path):
    return os.path.lexists(path)


def target_path(out, stem, sample):
    return Path(out)/'trajectories'/f'{stem}_s6001_d1.00_{sample}.npz'


def lowest_missing(out, stem):
    # An open or incomplete current NPZ counts as present, conservatively; the
    # sidecar-less current case below is also protected explicitly.
    for sample in range(5):
        path = target_path(out, stem, sample)
        if not lexists(path):
            return sample
        if not lexists(str(path)+'.provenance.json'):
            return sample
    return 5


def collector_args_match(args, out, checkpoint, trainer):
    expected={'--out':str(out),'--collect-only':str(checkpoint),'--algorithm':'SAC','--environment':'triage','--steps':'0'}
    if len(args)!=12 or args[1]!=trainer:return False
    pairs=list(zip(args[2::2],args[3::2]))
    return len({k for k,v in pairs})==5 and dict(pairs)==expected


def matching_collectors(out, checkpoint, trainer):
    found = []
    # Inspect only own UID; never expose unrelated command lines.
    for proc in Path('/proc').iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            args = (proc/'cmdline').read_bytes().decode().rstrip('\0').split('\0')
            if collector_args_match(args,out,checkpoint,trainer):
                found.append(int(proc.name))
        except (OSError, ValueError, IndexError, UnicodeError):
            pass
    return found


def wait_stopped(pid):
    # HARD LIMIT: why: do not touch producer files until SIGSTOP is observed;
    # drop when: producer implements a cooperative metadata lock.
    deadline = time.monotonic()+2
    while time.monotonic() < deadline:
        state = Path(f'/proc/{pid}/status').read_text()
        if '\nState:\tT' in state or '\nState:\tt' in state:
            return
        time.sleep(.005)
    raise RuntimeError('Collector did not stop; publish declined')


def process_identity(pid):
    """Linux UID/startticks identify a process across PID reuse; zombies are dead."""
    try:
        root=Path('/proc')/str(pid)
        if root.stat().st_uid!=os.getuid():return None
        fields=(root/'stat').read_text().rsplit(')',1)[1].split()
        if fields[0] in ('Z','X'):return None
        return dict(pid=pid,startticks=int(fields[19]))
    except (OSError,ValueError,IndexError):return None


def signal_identity(identity,sig):
    # The pidfd binds the actual process, closing the identity-check/signal race.
    fd=os.pidfd_open(identity['pid'])
    try:
        if process_identity(identity['pid'])!=identity:raise RuntimeError('Process identity changed; signal declined')
        signal.pidfd_send_signal(fd,sig)
    finally:os.close(fd)


def finish_lease(path,row,**extra):
    # This is called only AFTER successful CONT.
    held=path.with_name(path.name+'.'+uuid.uuid4().hex)
    with held.open('x') as stream:json.dump(dict(row,state='complete',**extra),stream)
    held.replace(path)


def watchdog_main(path):
    row=json.loads(path.read_text());publisher=row['publisher'];collector=row['collector']
    if process_identity(collector['pid'])!=collector:raise RuntimeError('Watchdog collector identity mismatch')
    with Path(str(path)+'.ready').open('x') as stream:stream.write('armed')
    while True:
        current=json.loads(path.read_text())
        if current['state']=='complete':return
        if process_identity(publisher['pid'])!=publisher:
            # Revalidate exact own posthoc child as well as startticks. Never
            # signal a learner, even if a stale/malformed lease is supplied.
            if process_identity(collector['pid'])==collector:
                if collector['pid'] not in matching_collectors(Path(row['out']),Path(row['checkpoint']),row['trainer']):
                    raise RuntimeError('Watchdog exact collect-only identity mismatch')
                signal_identity(collector,signal.SIGCONT)
                finish_lease(path,row,recovered_by_watchdog=True)
            return
        # TEMP: why: process-death recovery must be independent of SSH/publisher;
        # drop when: a cooperative collector lock replaces process suspension.
        time.sleep(.05)


class ResumeLease:
    def __init__(self,request,pid):
        self.publisher=process_identity(os.getpid());self.collector=process_identity(pid)
        self.request=request
        if self.publisher is None or self.collector is None:raise RuntimeError('Linux process identity unavailable')
        self.lock=Path(f'/tmp/streetcraft-publisher-{os.getuid()}-{pid}-{self.collector["startticks"]}.lock').open('a')
        fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]
        if state in ('T','t'):raise RuntimeError('Collector already stopped; resume ownership declined')
        if pid not in matching_collectors(Path(request['out']),Path(request['checkpoint']),request['trainer']):
            raise RuntimeError('Exact collect-only identity changed before arming')
        self.path=Path(request['staged_npz']).parent/('resume-lease-'+uuid.uuid4().hex+'.json')
        self.row=dict(state='armed',publisher=self.publisher,collector=self.collector,
                      out=request['out'],checkpoint=request['checkpoint'],trainer=request['trainer'])
        with self.path.open('x') as stream:json.dump(self.row,stream)
        self.child=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'_watchdog',str(self.path)],
            stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
            start_new_session=True,close_fds=True)
        # HARD LIMIT: why: never STOP without an independently armed watchdog;
        # drop when: process suspension is removed from the protocol.
        deadline=time.monotonic()+5
        while not Path(str(self.path)+'.ready').exists():
            if self.child.poll() is not None or time.monotonic()>deadline:
                raise RuntimeError('Independent resume watchdog failed to arm; collector not paused')
            time.sleep(.01)
    def stop(self):
        if self.child.poll() is not None:raise RuntimeError('Resume watchdog died before STOP')
        request=self.request
        if self.collector['pid'] not in matching_collectors(Path(request['out']),Path(request['checkpoint']),request['trainer']):
            raise RuntimeError('Exact collect-only identity changed before STOP')
        signal_identity(self.collector,signal.SIGSTOP)
    def resume(self):
        if process_identity(self.collector['pid'])==self.collector:
            signal_identity(self.collector,signal.SIGCONT)
            finish_lease(self.path,self.row,resumed_by_publisher=True)
        self.lock.close()


def publish_preverified(request, discover=matching_collectors, stopped=wait_stopped, hook=None, watchdog=ResumeLease):
    """Only small filesystem metadata operations occur between STOP and CONT.

    Caller MUST validate staged bytes/NPZ/provenance/model before entering.
    Injectable operations exist solely for explicit temporary mock tests.
    """
    out, checkpoint = Path(request['out']), Path(request['checkpoint'])
    sample = request['sample']; stem = checkpoint.stem
    target = target_path(out, stem, sample); side = Path(str(target)+'.provenance.json')
    result = dict(sample=sample, checkpoint_sha256=request['checkpoint_sha256'], origin='macOS', inference_only=True)
    if sample not in (1,2,3,4):
        return dict(result, decision='declined: only stochastic future indices 1..4 supported')
    if lexists(target) or lexists(side):
        return dict(result, decision='declined: existing target or sidecar')
    pids = discover(out, checkpoint, request['trainer'])
    if len(pids) != 1:
        return dict(result, decision='pending: exactly one matching collect-only process required', matching_count=len(pids))
    pid = pids[0]
    if sample <= lowest_missing(out, stem):
        return dict(result, decision='declined: sample is current or past')
    # The independent detached watchdog acknowledges its lease before STOP.
    lease=watchdog(request,pid)
    paused = False
    try:
        # Set before STOP so a failing signal call still attempts CONT safely.
        paused = True
        lease.stop(); stopped(pid)
        if hook:
            hook()
        # Recheck exact process identity after stopping, and all paths while paused.
        if discover(out, checkpoint, request['trainer']) != [pid]:
            return dict(result, decision='declined: collector identity changed')
        first = lowest_missing(out, stem)
        if sample <= first or first == 5:
            return dict(result, decision='declined: sample is current/past after pause', lowest_missing=first)
        if lexists(target) or lexists(side):
            return dict(result, decision='declined: target appeared while pausing')
        # symlink is O_EXCL: even a competing publisher cannot replace an entry.
        os.symlink(request['staged_sidecar'], side)
        try:
            os.symlink(request['staged_npz'], target)
        except BaseException:
            # Our newly created sidecar remains explicit evidence if target fails.
            raise
        return dict(result, decision='published', target=str(target), lowest_missing=first, collector_pid=pid,resume_lease=str(getattr(lease,'path','explicit test lease')))
    finally:
        if paused:
            lease.resume()


def node_publish(request):
    from rain_posthoc_capture import qc
    out, checkpoint = Path(request['out']), Path(request['checkpoint'])
    if out != CANONICAL or checkpoint.parent != out or request['trainer'] != TRAINER:
        raise ValueError('Only canonical v4 Rain SAC collect-only is supported')
    for key in ('staged_npz','staged_sidecar'):
        if not Path(request[key]).resolve().is_relative_to(STAGE):
            raise ValueError('Payload escapes allocated node stage')
    path = Path(request['staged_npz'])
    if str(path)+'.provenance.json' != request['staged_sidecar']:
        raise ValueError('Sidecar path mismatch')
    row = json.loads(Path(request['staged_sidecar']).read_text())
    evidence = json.loads(Path(str(checkpoint)+'.semantics.json').read_text())
    if sha(checkpoint) != request['checkpoint_sha256'] or evidence['checkpoint_sha256'] != request['checkpoint_sha256']:
        raise ValueError('Canonical checkpoint SHA mismatch')
    for key in ('source_manifest','actual_transitions','optimizer_updates','wrapper_semantics'):
        if row[key] != evidence[key]:
            raise ValueError('Canonical evidence mismatch: '+key)
    if sha(request['staged_sidecar']) != request['sidecar_sha256']:
        raise ValueError('Staged sidecar SHA mismatch')
    result = qc(path, dict(checkpoint_sha256=request['checkpoint_sha256']))
    if result['sample_index'] != request['sample']:
        raise ValueError('Requested sample mismatch')
    pids=matching_collectors(out,checkpoint,request['trainer'])
    for pid in pids:
        state=Path(f'/proc/{pid}/status').read_text()
        if '\nState:\tT' in state or '\nState:\tt' in state:
            return dict(decision='pending: matching collector already stopped; do not take resume ownership')
    space=stage_preflight(0)
    decision=publish_preverified(request)
    decision['node_preflight_before_stop']=space
    return dict(decision,trajectory_sha256=row['trajectory_sha256'],
        actual_transitions=row['actual_transitions'],optimizer_updates=row['optimizer_updates'],
        source_manifest_sha256=row['posthoc_collection']['source_manifest_sha256'],
        recording_helper_sha256=row['posthoc_collection']['recording_helper_sha256'],
        publisher_sha256=sha(__file__))


def ssh_node(host, args, **kwargs):
    command = ['ssh','-S',MASTER,'-o','BatchMode=yes',host,
               shlex.join(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=5',NODE,shlex.join(args)])]
    return subprocess.run(command, check=True, **kwargs)


def stage_preflight(needed):
    """Check live quota on the node /tmp filesystem, fail closed if unavailable."""
    # HARD LIMIT: why: user allocated max 10GiB of actual node quota;
    # drop when: the user allocates a different storage budget.
    cap=10*1024**3
    stat=os.statvfs('/tmp');fsfree=stat.f_bavail*stat.f_frsize
    device=subprocess.check_output(['df','-P','/tmp'],text=True).splitlines()[-1].split()[0]
    quota=subprocess.check_output(['quota','-w','-v'],text=True)
    rows=[]
    for line in quota.splitlines():
        fields=line.split()
        if fields and fields[0]==device and len(fields)>=4:
            try:rows.append(tuple(int(value.rstrip('*'))*1024 for value in fields[1:4]))
            except ValueError:continue
    if len(rows)!=1:raise ValueError('Cannot verify actual node /tmp quota; stage declined')
    used,soft,hard=rows[0]
    if not hard:raise ValueError('Node hard quota unavailable; stage declined')
    free=min(fsfree,max(0,min(cap,hard)-used))
    if needed>free:raise ValueError('Actual node quota cannot accommodate stage')
    return dict(actual_used_bytes=used,quota_hard_bytes=hard,allocated_cap_bytes=cap,filesystem_free_bytes=fsfree,available_bytes=free,needed_bytes=needed)


def main():
    if len(sys.argv)>1 and sys.argv[1]=='_watchdog':
        watchdog_main(Path(sys.argv[2]));return
    if len(sys.argv)>1 and sys.argv[1]=='_preflight':
        print(json.dumps(stage_preflight(int(sys.argv[2]))));return
    if len(sys.argv)>1 and sys.argv[1]=='_node':
        # Convert ordinary shutdown/disconnect into an exception so finally resumes.
        def interrupted(signum, frame):
            raise InterruptedError('Publisher interrupted by signal '+str(signum))
        signal.signal(signal.SIGTERM,interrupted)
        signal.signal(signal.SIGHUP,interrupted)
        request=json.load(sys.stdin)
        result=node_publish(request)
        receipt=Path(request['staged_npz']).parent/('publish-decision-'+str(time.time_ns())+'.json')
        with receipt.open('x') as stream:json.dump(result,stream,indent=2)
        print(json.dumps(result,indent=2)); return
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--npz',type=Path,required=True); p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--live',action='store_true');p.add_argument('--host');p.add_argument('--node-python')
    args=p.parse_args()
    from rain_posthoc_capture import qc, sidecar
    result=qc(args.npz);row=json.loads(sidecar(args.npz).read_text())
    if args.checkpoint.parent != CANONICAL or args.npz.name != target_path(CANONICAL,args.checkpoint.stem,result['sample_index']).name:
        raise ValueError('Canonical checkpoint/trajectory name mismatch')
    request=dict(out=str(CANONICAL),checkpoint=str(args.checkpoint),trainer=TRAINER,sample=result['sample_index'],
                 checkpoint_sha256=row['checkpoint_sha256'],sidecar_sha256=sha(sidecar(args.npz)))
    if not args.live:
        print(json.dumps(dict(decision='dry-run; no remote staging or signals',qc=result,request=request),indent=2));return
    if not args.host or not args.node_python:
        p.error('--live requires --host and --node-python')
    files=[args.npz,sidecar(args.npz),Path(__file__),Path(__file__).with_name('rain_posthoc_capture.py')]
    needed=sum(f.stat().st_size for f in files)
    # Query actual node quota/free bytes immediately before staging. Never use
    # an operator-supplied number as evidence that the quota is currently free.
    code='import os,json,subprocess\nfrom pathlib import Path\n'+inspect.getsource(stage_preflight)+'\nprint(json.dumps(stage_preflight('+str(needed)+')))'
    preflight=ssh_node(args.host,[args.node_python,'-c',code],capture_output=True,text=True)
    space=json.loads(preflight.stdout)
    stage=STAGE/(result['sha256']+'-'+sha(__file__)[:16]+'-'+sha(Path(__file__).with_name('rain_posthoc_capture.py'))[:16])
    ssh_node(args.host,['mkdir','-p',str(stage)])
    # Unique content-addressed stage; --ignore-existing protects prior stage receipts.
    command=['rsync','--ignore-existing','--rsync-path=ssh -T -o BatchMode=yes -o ConnectTimeout=5 '+NODE+' rsync',
             '-e','ssh -S '+MASTER,*map(str,files),args.host+':'+str(stage)+'/']
    subprocess.run(command,check=True)
    request.update(staged_npz=str(stage/args.npz.name),staged_sidecar=str(stage/sidecar(args.npz).name),stage_preflight=space)
    response=ssh_node(args.host,[args.node_python,str(stage/Path(__file__).name),'_node'],input=json.dumps(request),text=True,capture_output=True)
    result=dict(json.loads(response.stdout),stage_preflight=space)
    receipt=Path(str(args.npz)+'.publish-decision-'+str(time.time_ns())+'.json')
    with receipt.open('x') as stream:json.dump(result,stream,indent=2)
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main()
