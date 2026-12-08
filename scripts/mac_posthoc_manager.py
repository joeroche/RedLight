#!/usr/bin/env python3
"""Durable two-slot posthoc manager. Inspect with default dry-run before --run.

Replace the old loop only after the parent confirms it is idle and retires it.
No service is installed or removed here. SAC samples have dispatch priority.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import shlex
import time
import zipfile
import zlib
from mac_posthoc_capture import qc, sha, sidecar, exclusive_json, THREAD_ENV, sample_lock

# One real manager per user. Tests replace this constant with a retained fixture
# path so they exercise locking without taking the live manager's lock.
MANAGER_LOCK=Path(f'/tmp/streetcraft-mac-posthoc-manager-{os.getuid()}.lock')


def process_inventory():
    # Only return task-related PID facts; unrelated command lines stay private.
    text=subprocess.check_output(['ps','-u',str(os.getuid()),'-o','pid=,command='],text=True)
    collectors=[]; old=[]; cases=[]
    for line in text.splitlines():
        words=line.strip().split(None,1)
        if len(words)!=2:continue
        pid,command=int(words[0]),words[1]
        try:args=shlex.split(command)
        except ValueError:continue
        if not args or not Path(args[0]).name.lower().startswith('python'):continue
        def value(flag):
            return args[args.index(flag)+1] if flag in args else None
        if any(Path(arg).name=='local_capture_loop.py' for arg in args):old.append(pid)
        helper=any(Path(arg).name in ('mac_posthoc_capture.py','rain_posthoc_capture.py') for arg in args)
        frozen=any(Path(arg).name=='train_corrected_v2p1.py' for arg in args) and '--collect-only' in args
        curated=any(Path(arg).name in ('collect_legal_policy.py','collect_showcase.py','collect_rain_transfer_baseline.py') for arg in args)
        if curated:collectors.append(pid)
        if helper or frozen:
            collectors.append(pid)
            try:
                model=value('--model') if helper else value('--collect-only')
                if helper:
                    start=args.index('--samples')+1; samples=[]
                    for arg in args[start:]:
                        if arg.startswith('--'):break
                        samples.append(int(arg))
                else:samples=list(range(5))
                cases.extend((str(Path(model).resolve()),sample) for sample in samples)
            except (ValueError,TypeError,IndexError):pass
    return dict(collectors=collectors,old_loop=old,active_samples=cases)



def complete_model(model, source):
    try:
        side=Path(str(model)+'.semantics.json')
        if not side.is_file() or not model.is_file() or not zipfile.is_zipfile(model):return None
        evidence=json.loads(side.read_text())
        manifest=json.loads((source/'source-manifest.json').read_text())
        if evidence.get('checkpoint_sha256')!=sha(model) or evidence.get('source_manifest')!=manifest:return None
        return evidence
    except (OSError,ValueError,zipfile.BadZipFile):
        # TEMP: why: producer sidecars arrive asynchronously and can be open;
        # drop when: all checkpoint producers atomically promote their sidecars.
        return None



VERIFIED_CACHE = {}


def verified_sample(path, evidence):
    def stamp(file):
        info=file.stat()
        return (info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns)
    key=(str(path),stamp(path),stamp(sidecar(path)),hashlib.sha256(json.dumps(evidence,sort_keys=True).encode()).hexdigest())
    if key not in VERIFIED_CACHE:
        VERIFIED_CACHE[key]=verify_sample_uncached(path,evidence)
    return VERIFIED_CACHE[key]


def verify_sample_uncached(path, evidence):
    """Preserve existing authentic Linux PPO files without relabeling their origin."""
    import numpy as np
    row=json.loads(sidecar(path).read_text())
    if row['checkpoint_sha256']!=evidence['checkpoint_sha256'] or row['trajectory_sha256']!=sha(path) or row['source_manifest']!=evidence['source_manifest']:
        raise ValueError('Existing trajectory provenance mismatch: '+str(path))
    for key in ('actual_transitions','optimizer_updates','wrapper_semantics'):
        if row[key]!=evidence[key]:raise ValueError('Existing checkpoint evidence mismatch: '+key)
    if 'posthoc_collection' in row:return qc(path,{key:evidence[key] for key in ('checkpoint_sha256','source_manifest','actual_transitions','optimizer_updates','wrapper_semantics')})
    with np.load(path,allow_pickle=False) as archive:
        metadata=json.loads(str(archive['metadata_json']))
        for key in ('checkpoint_sha256','source_manifest','wrapper_semantics','actual_transitions','optimizer_updates'):
            if metadata[key]!=row[key]:raise ValueError('Existing embedded provenance mismatch: '+key)
        for key in archive.files:
            value=archive[key]
            if value.dtype.kind=='O' or (value.dtype.kind in 'fc' and not np.isfinite(value).all()):raise ValueError('Existing invalid numeric trajectory: '+key)
        obs,actions=archive['observations'],archive['actions']
        if obs.ndim!=2 or obs.shape[1:]!=(1000,) or actions.shape!=(len(obs),2) or not len(obs):raise ValueError('Existing shape mismatch')
        if (np.abs(actions)>1.0).any() or row['wrapper_semantics']['config']['use_safe_targets'] is not False:raise ValueError('Existing direct normalized action mismatch')
        if int(archive['seed'])!=6001 or float(archive['difficulty'])!=.15 or int(archive['capture_hz']) not in (250,500):raise ValueError('Existing native capture protocol mismatch')
        if not(bool(archive['terminated'][-1]) or bool(archive['truncated'][-1])):raise ValueError('Existing incomplete episode')
    return dict(path=str(path),sha256=row['trajectory_sha256'],origin='preserved existing artifact; original provenance authoritative')


def discover(config, active_samples=(), recover=False):
    tasks=[];status=[]
    for arm in sorted(config['arms'],key=lambda x:x['policy']!='sac'):
        source,models,out=map(Path,(arm['source'],arm['models'],arm['out']))
        for stem in arm['required_stems']:
            model=models/(stem+'.zip');evidence=complete_model(model,source)
            if evidence is None:
                status.append(dict(model=str(model),status='pending producer-complete ZIP+sidecar'));continue
            selected=arm.get('samples',[1,4,3,2] if arm['policy']=='sac' else list(range(5)))
            rows=[];missing=[]
            for sample in selected:
                path=out/'trajectories'/f'{stem}_s6001_d0.15_{sample}.npz'
                fallback=arm.get('canonical_captures',config.get('canonical_captures'))
                canonical=Path(fallback)/path.name if fallback else None
                valid=False
                for candidate in ([canonical,path] if canonical else [path]):
                    if not (os.path.lexists(candidate) or os.path.lexists(sidecar(candidate))):continue
                    try:
                        row=verified_sample(candidate,evidence)
                        rows.append(dict(row,sample_index=sample));valid=True;break
                    except Exception as exc:
                        # Only this helper's interrupted outputs may be moved, and
                        # never while any collector owns this model/sample.
                        own=candidate==path and (str(model.resolve()),sample) not in active_samples
                        if recover and own and recover_inactive(path,evidence,sample):
                            status.append(dict(model=str(model),sample=sample,status='preserved interrupted own artifact',error=str(exc)))
                        else:
                            status.append(dict(model=str(model),sample=sample,status='blocked existing artifact',error=str(exc)))
                if valid:continue
                if (str(model.resolve()),sample) in active_samples:continue
                if os.path.lexists(path) or os.path.lexists(sidecar(path)):continue
                # Invalid canonical evidence is preserved, never counted or changed.
                missing.append(sample)

            if missing:
                tasks.append(dict(model=str(model),source=str(source),policy=arm['policy'],out=str(out/'trajectories'),
                                  samples=missing,checkpoint_sha256=evidence['checkpoint_sha256']))
            status.append(dict(model=str(model),verified=len(rows),required=len(selected),missing=missing,rows=rows))
    return tasks,status


def recover_inactive(path,evidence,sample):
    try:
        with sample_lock(evidence['checkpoint_sha256'],sample):
            return preserve_interrupted(path,evidence)
    except BlockingIOError:
        return False


def preserve_interrupted(path,evidence):
    """Quarantine only recognizably owned outputs. Keep all original bytes."""
    try:
        row=json.loads(sidecar(path).read_text())
        origin=row['posthoc_collection']
        if origin.get('origin')!='macOS' or origin.get('inference_only') is not True:return False
        if row['checkpoint_sha256']!=evidence['checkpoint_sha256'] or row['source_manifest']!=evidence['source_manifest']:return False
        # A valid completed capture must never be moved by a retry.
        try:qc(path);return False
        except (OSError,ValueError,KeyError,zipfile.BadZipFile,EOFError,IndexError,zlib.error):pass
    except (OSError,ValueError,KeyError):return False
    import uuid
    held=path.parent/('.interrupted-'+uuid.uuid4().hex);held.mkdir()
    for entry in (path,sidecar(path)):
        if os.path.lexists(entry):entry.rename(held/entry.name)
    exclusive_json(held/'preservation.json',dict(original=str(path),reason='interrupted own capture; retained before retry'))
    return True


def dispatchable(tasks,active_samples=()):
    busy={(str(Path(model).resolve()),sample) for model,sample in active_samples}
    for task in tasks:
        for sample in task['samples']:
            key=(str(Path(task['model']).resolve()),sample)
            if key in busy:continue
            busy.add(key)
            yield dict(task,samples=[sample])


def write_receipts(config, status):
    by_model={row.get('model'):row for row in status if 'verified' in row}
    for arm in config['arms']:
        out=Path(arm['out']); completed=[]
        for stem in arm['required_stems']:
            row=by_model.get(str(Path(arm['models'])/(stem+'.zip')))
            if row is None or row['verified']!=row['required']:continue
            evidence=complete_model(Path(row['model']),Path(arm['source']))
            if evidence is None:continue
            out.mkdir(parents=True,exist_ok=True)
            receipt=out/(stem+'-CAPTURE_COMPLETE.json')
            if not receipt.exists():
                exclusive_json(receipt,dict(checkpoint_sha256=evidence['checkpoint_sha256'],
                    actual_transitions=evidence['actual_transitions'], samples=row['rows'],
                    note='Actual per-file origin remains in original provenance. No cross-platform identity claim.'))
            elif json.loads(receipt.read_text())['checkpoint_sha256']!=evidence['checkpoint_sha256']:
                raise ValueError('Existing completion receipt SHA mismatch: '+str(receipt))
            completed.append(str(receipt))
        if len(completed)==len(arm['required_stems']):
            ready=out/'SOURCE_CAPTURE_READY.json'
            if not ready.exists():exclusive_json(ready,dict(actual_models=len(completed),
                actual_samples=sum(by_model[str(Path(arm['models'])/(stem+'.zip'))]['verified'] for stem in arm['required_stems']),receipts=completed))


def completion(config,status):
    rows=[row for row in status if 'verified' in row or row.get('status')=='pending producer-complete ZIP+sidecar']
    return len(rows)==sum(len(a['required_stems']) for a in config['arms']) and all(row.get('verified')==row.get('required') and 'verified' in row for row in rows)


def available_slots(config,inventory,active):
    # HARD LIMIT: why: this16GiB Mac must retain macOS headroom. A configured
    # single worker reserves the other slot for curated final-policy captures;
    # drop when: actual host capacity or concurrent task allocation changes.
    maximum=config.get('max_workers',2)
    if type(maximum) is not int or maximum not in (1,2):
        raise ValueError('Mac native worker allocation must be one or two')
    return max(0,min(maximum-len(active),2-len(set(inventory['collectors'])|set(active))))


def run(config,path,stop,execute=False,retired=False,poll=30):
    path.mkdir(parents=True,exist_ok=True)
    # One manager per Mac user, even if launched with a different state directory.
    lock=MANAGER_LOCK.open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    active={}
    def event(**row):
        with (path/'events.jsonl').open('a') as stream:stream.write(json.dumps(dict(at=time.time(),**row))+'\n')
    while True:
        inventory=process_inventory()
        busy=set(map(tuple,inventory.get('active_samples',[])))
        busy.update((str(Path(task['model']).resolve()),task['samples'][0]) for _,task,_ in active.values())
        if execute and (not retired or inventory['old_loop']):
            raise RuntimeError('Parent must verify idle old loop and retire it before --run --old-loop-retired')
        tasks,status=discover(config,busy,recover=execute)
        if not execute:return dict(tasks=tasks,status=status,inventory=inventory,decision='dry-run; no jobs launched')
        write_receipts(config,status)
        for pid,(proc,task,log) in list(active.items()):
            code=proc.poll()
            if code is not None:
                log.close();event(event='child_exit',pid=pid,exit_code=code,task=task);del active[pid]
        if stop.exists():
            # Do not kill an active case. STOP prevents new dispatch and drains.
            if not active:return dict(decision='stopped after active cases drained')
        elif completion(config,status) and not active:
            receipt=dict(decision='actual target complete',status=status,actual_samples=sum(x['verified'] for x in status if 'verified' in x))
            marker=path/'SOURCE_CAPTURE_READY.json'
            if not marker.exists():exclusive_json(marker,receipt)
            return receipt
        else:
            # HARD LIMIT: why: user requires max TWO native collectors total;
            # drop when: the machine allocation requirement changes.
            slots=available_slots(config,inventory,active)
            for task in dispatchable(tasks,busy):
                if slots<=0:break
                # One case per child, even if five samples remain. Rediscover each pass.
                sample=task['samples'][0]
                command=['nice','-n','10',sys.executable,str(Path(__file__).with_name('mac_posthoc_capture.py')),
                         '--model',task['model'],'--source',task['source'],'--policy',task['policy'],
                         '--samples',str(sample),'--out',task['out']]
                env=dict(os.environ,**{key:'1' for key in THREAD_ENV},PYTHONDONTWRITEBYTECODE='1')
                log=(path/(Path(task['model']).stem+f'-{sample}.log')).open('a')
                proc=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
                active[proc.pid]=(proc,task,log);slots-=1
                event(event='dispatch',pid=proc.pid,sample=sample,task=task)
        # TEMP: why: producer checkpoints arrive asynchronously; drop when: queue completes.
        time.sleep(poll)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--state',type=Path,required=True)
    p.add_argument('--stop',type=Path,required=True);p.add_argument('--run',action='store_true')
    p.add_argument('--old-loop-retired',action='store_true')
    args=p.parse_args()
    print(json.dumps(run(json.loads(args.config.read_text()),args.state,args.stop,args.run,args.old_loop_retired),indent=2))

if __name__=='__main__':main()
