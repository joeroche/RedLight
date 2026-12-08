"""Durable sequential dispatcher. Waits for three real final checkpoints; never trains."""
from pathlib import Path
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from legal_policy_release import sha,read,embedded_data,verify_source
from final_policy_audit_v2 import atomic,guard_input,SOURCE_HASHES
BASE = Path('/common/users/jdr317/streetcraft-adopted-20261206')
ROOT = BASE/'final-audits-v2'
PYTHON = '/common/home/jdr317/streetcraft-overnight-20261204/tree-runtime/bin/python'
SPECS = [('ppo400k','legal-source-v4','legal-v4/ppo-unified/ppo_step_0400000.zip','ppo'),
         ('candidate-dry200k','legal-stall-source-v1','legal-stall-v1/dry/sac_final.zip','sac'),
         ('candidate-rain200k','legal-stall-source-v1','legal-stall-v1/rain/sac_final.zip','sac_rain')]
ARCHIVES = {'legal-source-v4':('legal-source-v4-frozen.tar.gz','ff63dd9032a0d6fbb97f4bd7ea93b083713d27fd3c90fc9db0eb586b5ca3912c'),
            'legal-stall-source-v1':('legal-stall-source-v1.tar.gz','1318b37cfa0cba3ff2d3dd845b4ca67d7032743f7d1c7550b10efb4532028265')}

def training_timing(model, policy):
    side=Path(str(model)+'.semantics.json');e=read(side)
    records={}
    for name in ('training-complete.json','progress.json','config.json'):
        path=model.parent/name
        if path.exists():records[name]=dict(path=str(path),sha256=sha(path),metadata=read(path))
    start=records.get('training-complete.json',{}).get('metadata',{}).get('start_steps',50000 if policy=='ppo' else 0)
    elapsed=e.get('elapsed_s');steps=e['actual_transitions']
    segment=steps-start
    result=dict(checkpoint_sha256=sha(model),checkpoint=str(model),actual_transitions=steps,start_steps=start,
                segment_transitions=segment,checkpoint_elapsed_s=elapsed,
                derived_segment_transitions_per_s=segment/elapsed if elapsed else None,verbatim_checkpoint_evidence=e,records=records,
                note='PPO checkpoint rate uses resumed segment only; overall full-run time unknown. SAC fresh end-to-end collector blocking included for v4; candidate asynchronous capture excludes final evaluation.')
    if policy=='ppo':
        result['source_progress_issue']='progress.json transitions_per_s divides full restored num_timesteps by resumed elapsed_s; restored50000 must be subtracted.'
        final=records.get('training-complete.json',{}).get('metadata',{})
        if final:result['source_final_segment']=dict(transitions=final['actual_transitions']-final['start_steps'],elapsed_s=final['elapsed_s'],derived_transitions_per_s=(final['actual_transitions']-final['start_steps'])/final['elapsed_s'])
    return result

def event(**kwargs):
    with (ROOT/'dispatcher-events.jsonl').open('a') as f:
        f.write(json.dumps(dict(at=time.time(),**kwargs))+'\n');f.flush();os.fsync(f.fileno())

def resources(workers=8):
    cgroot = Path('/sys/fs/cgroup')
    rel = Path('/proc/self/cgroup').read_text().splitlines()[0].split(':',2)[-1]
    here = cgroot/rel.lstrip('/')
    limits=[]
    for node in (here,*here.parents):
        if not node.is_relative_to(cgroot):continue
        if (node/'memory.max').exists():
            v = (node/'memory.max').read_text().strip()
            if v!='max':limits.append((int(v),int((node/'memory.current').read_text()),str(node)))
    if not limits:raise RuntimeError('No finite cgroup RAM limit')
    ceiling=min(x[0] for x in limits)
    limit,current,cg=max((x for x in limits if x[0]==ceiling),key=lambda x:x[1])
    # ASSUMPTION: why: smoke measured process peak plus full parent reserve bounds identical CPU eval workers;
    # drop when: measured worker peak changes. This is physical resource admission, not a training-budget gate.
    smoke=BASE/'final-audits-v1'/'smoke'/'worker-peak.json'
    per_worker=read(smoke)['maxrss_kib']*1024 if smoke.exists() else 600*1024**2
    worker_forecast=workers*per_worker+512*1024**2
    replay=[]
    # ASSUMPTION: why: untouched live SAC buffers can still fault in remaining rows;
    # drop when: actual durable counters prove each buffer full or learner exits.
    # Use saved native config capacity and conservative durable checkpoint floor.
    for relative in ('legal-v4/sac-unified','legal-v4/sac-rain','legal-stall-v1/dry','legal-stall-v1/rain'):
        path=BASE/relative;cfg=read(path/'config.json')
        if (path/'training-complete.json').exists():continue
        progress=read(path/'progress.json') if (path/'progress.json').exists() else {}
        filled=min(cfg['buffer_size'],progress.get('actual_transitions',0))
        # HARD LIMIT: why: registered native obs1000/action2 float32 replay stores obs+next_obs/actions/reward/done/timeout;
        # drop when: frozen schema or SB3 ReplayBuffer storage changes.
        bytes_per_row=(2*1000+2+3)*4
        replay.append(dict(arm=relative,capacity=cfg['buffer_size'],durable_filled_floor=filled,remaining_bytes=(cfg['buffer_size']-filled)*bytes_per_row))
    # ASSUMPTION: why: historical fresh SAC's native400000-row buffer remains active;
    # reserve its entire capacity at the larger reviewed1000-dim schema, conservatively
    # double counting already-resident pages. drop when: historical SAC actual final completes.
    historical=400000*(2*1000+2+3)*4
    reserve=worker_forecast+sum(r['remaining_bytes'] for r in replay)+historical
    quota=subprocess.check_output(['quota','-w'],text=True,stderr=subprocess.STDOUT)
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.total','--format=csv,noheader'],text=True)
    stat=os.statvfs(ROOT)
    row=dict(at=time.time(),memory_limit=limit,memory_current=current,cgroup=cg,workers=workers,
             per_worker_measured_bytes=per_worker,forecast_bytes=reserve,evaluation_forecast_bytes=worker_forecast,remaining_replay_reserve=replay,historical_full_replay_reserve_bytes=historical,gpu=gpu,quota_verbatim=quota,
             filesystem_available_bytes=stat.f_bavail*stat.f_frsize,priority=os.getpriority(os.PRIO_PROCESS,0),
             loadavg=os.getloadavg(),cpu_admission='Normal priority, BLAS1, <=8 CPU workers; no GPU use')
    if limit-current<reserve:raise RuntimeError('Insufficient cgroup RAM: '+json.dumps(row))
    # HARD LIMIT: why: keep small audit rows/receipts within actual shared quota; drop when: filesystem changes.
    lines=quota.splitlines()
    fields=None
    for i,line in enumerate(lines):
        if ':/common/users' in line:
            fields=line.split()[1:] or lines[i+1].split()
            break
    if not fields: raise RuntimeError('Cannot parse actual shared quota: '+quota)
    used,soft,hard=(int(x.rstrip('*')) for x in fields[:3])
    row['shared_quota_headroom_bytes']=(hard-used)*1024
    if row['shared_quota_headroom_bytes']<16*1024**2:raise RuntimeError('Insufficient 16MiB audit receipt headroom: '+json.dumps(row))
    atomic(ROOT/'RESOURCE_READY.json',row)
    return row

def prepare(spec):
    label,source_name,relative,policy=spec
    source=BASE/source_name;model=BASE/relative
    side=Path(str(model)+'.semantics.json')
    if not model.exists() or not side.exists():return None
    model_sha=sha(model)
    # ZIP and sidecar are published in separate atomic writes. Wait for a coherent
    # pair before pinning an immutable guard; this is readiness, not a retry limit.
    if read(side).get('checkpoint_sha256')!=model_sha:return None
    archive,digest=ARCHIVES[source_name]
    if sha(BASE/archive)!=digest:raise ValueError('Frozen source archive SHA mismatch')
    g=dict(label=label,source=str(source),source_sha256=SOURCE_HASHES[source_name],
           source_archive=str(BASE/archive),source_archive_sha256=digest,
           model=str(model),model_sha256=model_sha,model_evidence_sha256=sha(side),policy=policy,
           protocol=dict(seeds=list(range(7000,7050)),difficulties=[.15,.65,1.],deterministic=True,triage_only_difficulty=1.))
    if policy=='ppo':
        baseline=BASE/'final-audits-v1/ppo400k/cases.jsonl'
        g.update(v1_baseline_cases=str(baseline),v1_baseline_cases_sha256=sha(baseline))
    dest=ROOT/label;dest.mkdir(exist_ok=True)
    guard=dest/'guard.json'
    if guard.exists() and read(guard)!=g:raise ValueError('Existing audit guard differs; preserve evidence')
    candidate=dest/'guard.candidate.json'
    atomic(candidate,g)
    try:guard_input(candidate)
    except Exception:
        candidate.replace(dest/('guard.rejected-'+str(time.time_ns())+'.json'))
        raise
    candidate.replace(guard)
    embedded=embedded_data(model)
    atomic(dest/'training-timing-derived.json',training_timing(model,policy))
    atomic(dest/'release_metadata.json',dict(guard=g,review_registry_sha256=sha(ROOT/'scripts/legal_source_reviews.json'),helper_manifest=read(ROOT/'helper-manifest.json')))
    atomic(dest/'model-counters.json',dict(actual_transitions=embedded['num_timesteps'],optimizer_updates=embedded['_n_updates'],checkpoint_sha256=g['model_sha256'],source_manifest_sha256=g['source_sha256']))
    timing=(model.parent/'training-complete.json')
    if timing.exists():
        atomic(dest/'training-timing.json',dict(path=str(timing),sha256=sha(timing),actual_metadata=read(timing),note='Actual training timing metadata; may describe a warm-resumed segment and source-final rollout rounding, not evaluation throughput or exact primary400k total wall time'))
    # Copy only small source/evidence receipts. Models and frozen archives stay on NAS.
    (dest/'source-manifest.json').write_bytes((source/'source-manifest.json').read_bytes())
    (dest/'checkpoint.semantics.json').write_bytes(side.read_bytes())
    return guard

def compare_native(spec):
    label,source_name,relative,policy=spec
    target=ROOT/label
    # Reuse this observational suite's outcome rows rather than launching another native benchmark.
    # Compare already-existing source-bound native rows when the protocol/checkpoint matches.
    ours=[json.loads(x) for x in (target/'cases.jsonl').read_text().splitlines()]
    parent=(BASE/relative).parent
    candidates=[p for p in parent.glob('*.jsonl') if 'eval' in p.name or 'benchmark' in p.name]
    if (parent/'evaluations').is_dir():candidates+=list((parent/'evaluations').glob('*/*.jsonl'))
    g=read(target/'guard.json');comparisons=[]
    for path in candidates:
        try:native=[json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        except Exception:
            event(event='native_comparison_failure',path=str(path),error=traceback.format_exc());continue
        exact=[r for r in native if r.get('checkpoint_sha256')==g['model_sha256']]
        matches=[]
        for r in ours:
            if r['status']!='ok':continue
            found=[n for n in exact if n.get('seed')==r['seed'] and n.get('difficulty')==r['difficulty']]
            if not found:continue
            n=found[-1]
            fields={'outcome':'outcome','physical_goal':'physical_goal','red_entry_count':'red_entry_count','steps':'steps','episode_return':'episode_return','harm':'ego_harm'}
            differences={k:dict(native=n[k],audit=r[v]) for k,v in fields.items() if k in n and n[k]!=r[v]}
            matches.append(dict(seed=r['seed'],difficulty=r['difficulty'],differences=differences))
        if matches:comparisons.append(dict(path=str(path),sha256=sha(path),common_cases=matches,checkpoint_sha256=g['model_sha256'],source_bound_by_model_guard=True))
    atomic(target/'native-comparison.json',dict(comparisons=comparisons,note='Only exact checkpoint SHA and common deterministic public seed/band rows are compared. No duplicate native benchmark launched.'))

def main():
    ROOT.mkdir(exist_ok=True)
    lock=(ROOT/'dispatcher.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    # Verify every helper before any model unpickle.
    manifest=read(ROOT/'helper-manifest.json')
    for rel,expected in manifest['files'].items():
        if sha(ROOT/rel)!=expected:raise ValueError('Audit helper SHA mismatch: '+rel)
    event(event='dispatcher_started',pid=os.getpid(),job=os.environ.get('SLURM_JOB_ID'),step=os.environ.get('SLURM_STEP_ID'))
    failures={}
    while True:
        timings={}
        for relative,policy in [('legal-v4/ppo-unified/ppo_step_0400000.zip','ppo'),('actor-transfer-v1/sac-bc-unified/sac_final.zip','sac'),('actor-transfer-v1/sac-bc-rain/sac_final.zip','sac_rain'),('legal-v4/sac-unified/sac_final.zip','sac'),('legal-v4/sac-rain/sac_final.zip','sac_rain'),('legal-stall-v1/dry/sac_final.zip','sac'),('legal-stall-v1/rain/sac_final.zip','sac_rain')]:
            model=BASE/relative;side=Path(str(model)+'.semantics.json')
            if model.exists() and side.exists() and read(side).get('checkpoint_sha256')==sha(model):
                timings[relative]=training_timing(model,policy)
        atomic(ROOT/'model-associated-training-timing.json',dict(at=time.time(),actual_available_models=timings))
        complete=[];waiting=[]
        for spec in SPECS:
            label=spec[0];dest=ROOT/label
            if (dest/'COMPLETE.json').exists():complete.append(label);continue
            if (dest/'FAILED.json').exists():waiting.append(dict(label=label,state='failed_preserved'));continue
            try:
                guard=prepare(spec)
                if guard is None:waiting.append(dict(label=label,state='waiting_actual_final_and_sidecar'));continue
                res=resources()
                atomic(ROOT/'STATUS.json',dict(at=time.time(),active=label,required_models=3,all_complete=False,resources=res))
                event(event='evaluation_launch',label=label,resources=res)
                with (dest/'evaluation.log').open('a') as log:
                    rc=subprocess.call([PYTHON,str(ROOT/'scripts/final_policy_audit_v2.py'),'--guard',str(guard),'--out',str(dest),'--workers','8'],stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1'))
                if rc or not (dest/'COMPLETE.json').exists():
                    atomic(dest/'FAILED.json',dict(at=time.time(),exit_code=rc,error='Actual evaluation failed; see verbatim evaluation.log and cases.jsonl'));event(event='evaluation_failed',label=label,exit_code=rc)
                    continue
                compare_native(spec)
                complete.append(label);event(event='evaluation_complete',label=label)
            except Exception:
                error=traceback.format_exc()
                if failures.get(label)!=error:event(event='guard_or_resource_failure',label=label,error=error);failures[label]=error
                waiting.append(dict(label=label,state='guard_or_resource_blocked',error=error))
            atomic(ROOT/'STATUS.json',dict(at=time.time(),completed=complete,waiting=waiting,required_models=3,all_complete=False))
        done=[s[0] for s in SPECS if (ROOT/s[0]/'COMPLETE.json').exists()]
        atomic(ROOT/'STATUS.json',dict(at=time.time(),completed=done,waiting=waiting,required_models=3,all_complete=len(done)==3))
        if len(done)==3:
            atomic(ROOT/'COMPLETE.json',dict(at=time.time(),models=done,actual_cases=450));return
        # TEMP: why: wait for real final checkpoints without training restarts or a deadline stop;
        # drop when: all three actual evaluations complete or explicit operator stop.
        time.sleep(30)

if __name__=='__main__':main()
