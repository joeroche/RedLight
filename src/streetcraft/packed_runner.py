"""Measured, GPU-isolated packed workers inside one existing Slurm allocation."""
import argparse,json,os,re,signal,subprocess,time
from datetime import datetime,timezone
from pathlib import Path
from streetcraft.exp_graph import read_graph,edit,write_atomic
from streetcraft.v2_contract import OBS_DIM

def pss_mb():
 total=0.
 for p in Path('/proc').iterdir():
  if not p.name.isdigit():continue
  try:
   if p.stat().st_uid!=os.getuid():continue
   for line in (p/'smaps_rollup').read_text().splitlines():
    if line.startswith('Pss:'):total+=int(line.split()[1])/1024;break
  except (OSError,PermissionError,ProcessLookupError):pass
 return total

def replay_mb(config,steps=None):
 rows=config['buffer_size'] if steps is None else min(config['buffer_size'],steps)
 return rows*(2*OBS_DIM+2+3)*4/1024**2

def run(root,arms):
 store=root/'graph';gpus=[s for s in os.environ.get('CUDA_VISIBLE_DEVICES','').split(',') if s and s!='-1']
 if not gpus:raise RuntimeError('No allocated CUDA devices are visible')
 budget=float(os.environ['SLURM_MEM_PER_NODE']);remaining=list(arms);active={};started=time.monotonic();last_launch=0.;failed=False;calibration_steps={}
 def log(s):
  line=datetime.now(timezone.utc).isoformat()+' '+s;print(line,flush=True)
  with (root/'PACKED_OPERATIONS.log').open('a') as f:f.write(line+'\n')
 def launch():
  nonlocal last_launch,calibration_steps
  arm=remaining.pop(0);graph=read_graph(store)
  counts=[sum(v['gpu']==gpu for v in active.values()) for gpu in gpus];gpu=gpus[counts.index(min(counts))]
  path=root/f'{arm}-{os.environ["SLURM_JOB_ID"]}.worker.log';handle=path.open('x')
  env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,STAGE3_REVISION=graph[arm]['git_sha'])
  p=subprocess.Popen([os.sys.executable,'-m','streetcraft.train_v2','--store',str(store),'--node',arm,'--device','cuda'],env=env,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
  calibration_steps={}
  for name,value in active.items():
   markers=re.findall(r'PROGRESS .*?steps=(\d+)',value['path'].read_text())
   calibration_steps[name]=int(markers[-1]) if markers else 0
  active[arm]=dict(process=p,handle=handle,path=path,gpu=gpu,started=time.monotonic());last_launch=time.monotonic()
  with edit(store) as ns:ns[arm].update(worker_pid=p.pid,allocated_gpu=gpu,worker_log=str(path))
  log(f'LAUNCH arm={arm} pid={p.pid} gpu={gpu} job={os.environ["SLURM_JOB_ID"]} host={os.uname().nodename}')
 def interrupted(signum,frame):raise SystemExit(128+signum)
 signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
 try:
  for _ in range(min(len(gpus),len(remaining))):launch()
  while active or remaining:
   for arm,v in list(active.items()):
    code=v['process'].poll()
    if code is None:continue
    v['handle'].close();row=read_graph(store)[arm];expected_stop=row['status'].startswith('stopped_')
    if code and not expected_stop:
     failed=True
     with edit(store) as ns:ns[arm].update(status='failed',error=f'Packed worker exit code {code}; see {v["path"]}')
     log('WORKER_ERROR_VERBATIM '+v['path'].read_text()[-8000:])
    elif not code and row['status']!='complete':
     failed=True
     with edit(store) as ns:ns[arm].update(status='failed',error='Worker exited0 without verified complete graph state')
    log(f'EXIT arm={arm} code={code} expected_stop={expected_stop}');del active[arm];last_launch=time.monotonic()-180.
   graph=read_graph(store);steps={};progressing=True
   for arm,v in active.items():
    points=re.findall(r'PROGRESS .*?steps=(\d+) transitions/s=([\d.]+)',v['path'].read_text())
    steps[arm]=int(points[-1][0]) if points else 0
    if not points or steps[arm]<=calibration_steps.get(arm,0):progressing=False
   memory=pss_mb();unfilled=sum(replay_mb(graph[k]['config'])-replay_mb(graph[k]['config'],steps[k]) for k in active)
   if remaining and not active:
    for _ in range(min(len(gpus),len(remaining))):launch()
   # ASSUMPTION: why: require three minutes of advancement/resource evidence between packing waves; drop when: measured stable footprints justify a faster ramp.
   elif remaining and time.monotonic()-last_launch>=180:
    target=min(len(active)+len(gpus),len(active)+len(remaining))
    filled=sum(replay_mb(graph[k]['config'],steps[k]) for k in active)
    runtime=max(0.,memory-filled)/len(active)
    extra=target-len(active)
    future_replay=sum(replay_mb(graph[k]['config']) for k in remaining[:extra])
    # ASSUMPTION: why: the measured prior+four-case eval raised PSS by~1.9GiB; reserve2GiB for bounded eval pools; drop when: new peak measurements replace it.
    projected=memory+unfilled+extra*runtime+future_replay+2048.
    gpu_safe=False
    try:
     raw=subprocess.check_output(['nvidia-smi','--id='+','.join(gpus),'--query-gpu=memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True)
     log('GPU_RESOURCE '+raw.strip().replace('\n','; '));gpu_safe=True
     for line in raw.splitlines():
      used,total,util=map(float,line.split(','))
      # ASSUMPTION: why: extrapolate observed VRAM per worker with15%workspace reserve; drop when: measured peaks allow tighter packing.
      if used*target/max(1,len(active))>total*.85:gpu_safe=False
    except (OSError,subprocess.CalledProcessError,ValueError) as e:log('GPU_PROBE_ERROR '+repr(e))
    log(f'PACK_PROJECTION active={len(active)} target={target} pss_mb={memory:.1f} full_replay_projection_mb={projected:.1f} budget_mb={budget:.1f} progressing={progressing}')
    # ASSUMPTION: why: retain10%RAM beyond full-replay+measured eval reserve to avoid allocation OOM; drop when: observed peaks support another margin.
    if progressing and gpu_safe and projected<budget*.9:
     for _ in range(extra):launch()
    else:last_launch=time.monotonic()-150.;log('PACK_HOLD: preserve allocation headroom or wait for first progress markers')
   state=dict(time=datetime.now(timezone.utc).isoformat(),job=os.environ['SLURM_JOB_ID'],pss_mb=memory,budget_mb=budget,active={k:dict(pid=v['process'].pid,gpu=v['gpu'],steps_lower_bound=steps.get(k,0)) for k,v in active.items()},remaining=remaining,elapsed_seconds=time.monotonic()-started)
   write_atomic(root/'packed-state.json',json.dumps(state,indent=2))
   time.sleep(5)
 finally:
  for v in active.values():
   if v['process'].poll() is None:
    try:os.killpg(v['process'].pid,signal.SIGTERM)
    except ProcessLookupError:pass
   v['handle'].close()
 log(f'PACK_FINISHED failed={failed} elapsed_s={time.monotonic()-started:.1f}; allocation may release')
 return int(failed)

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--arms',nargs='+',required=True);a=p.parse_args();raise SystemExit(run(a.root,a.arms))
if __name__=='__main__':main()
