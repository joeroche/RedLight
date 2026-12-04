"""Execute measured packed arms; retain every worker log and graph checkpoint."""
import argparse,fcntl,json,os,subprocess,time
from datetime import datetime,timezone
from pathlib import Path
from streetcraft.exp_graph import edit,file_hash,node,read_graph
from streetcraft.sweep import BASE,ARMS,changed,inference
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--arms',nargs='+',required=True);a=p.parse_args()
r=a.root;revision=(r/'sweep.revision').read_text().strip();store=r/'graph';store.mkdir(exist_ok=True)
def log(message):
    message=datetime.now(timezone.utc).isoformat()+' '+message
    print(message,flush=True)
    with (r/'REMOTE_OVERNIGHT_LOG.md').open('a') as f:f.write(message+'\n')
with (r/'initialize.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 if not (store/'nodes.json').exists():
  (store/'demo_bank.npz').hardlink_to(r/'demo_bank.npz')
  with edit(store) as ns:
   node(ns,'frozen',None,'sim_commit','sim','Antigravity working snapshot a23ba92; unchanged frozen physics.',git_sha=revision,status='frozen')
   node(ns,'demo_96','frozen','demo_bank','data','96 public witness episodes',bank_hash=file_hash(store/'demo_bank.npz'),status='frozen')
   for arm in ['A_ref_s0','swap_stability_ent_floor','swap_legality_strict','B_zero_demo_s0','swap_harm_vru_sharp','swap_smooth_steer']:
    changes=ARMS.get(arm,('exploration','Reduce steering jitter',{}))[2]
    config=changed(BASE,changes|{'n_envs':4})
    if arm=='swap_smooth_steer':
     # ASSUMPTION: why: light command-rate penalty tests jitter without suppressing emergency control; drop when: matched clears/forced swerves regress.
     config['steer_rate_cost']=.02
    node(ns,arm,'demo_96','baseline_run','architecture','Wave 1 matched public sweep',config,status='ready_for_ilab',inference_hash=inference(config))
processes={};remaining=list(a.arms);last_launch=0
started=time.monotonic()
def launch():
 arm=remaining.pop(0);handle=(r/f'{arm}-{os.environ["SLURM_JOB_ID"]}.worker.log').open('w')
 env=dict(os.environ,STAGE3_REVISION=revision)
 proc=subprocess.Popen([os.sys.executable,'-m','streetcraft.train_v2','--store',str(store),'--node',arm,'--device','cuda'],stdout=handle,stderr=subprocess.STDOUT,env=env)
 processes[arm]=(proc,handle);log(f'LAUNCH job={os.environ["SLURM_JOB_ID"]} host={os.uname().nodename} packed_slot={len(processes)-1} arm={arm} pid={proc.pid}')
launch();last_launch=time.monotonic()
while processes or remaining:
 for arm,(proc,handle) in list(processes.items()):
  code=proc.poll()
  if code is not None:
   handle.close();log(f'EXIT arm={arm} code={code}');del processes[arm]
   if remaining:launch();last_launch=time.monotonic()
 # ASSUMPTION: why: observe a full three-minute single/packed footprint before expansion; drop when: measured stable footprint supports faster packing.
 if remaining and time.monotonic()-last_launch>=180:
  raw=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True)
  log('RESOURCE '+raw.strip().replace('\n','; '))
  # Only the assigned GPU index is visible through CUDA; nvidia-smi may list all GPUs.
  dev=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')[0]
  try: used,total,util=map(float,raw.splitlines()[int(dev)].split(','))
  except (ValueError,IndexError):used,total,util=map(float,raw.splitlines()[0].split(','))
  # ASSUMPTION: why: retain half of VRAM for replay-independent CUDA workspace growth; drop when: measured peaks permit tighter packing.
  if used<total*.5:launch()
  else:log('PACK HOLD: VRAM headroom not established')
  last_launch=time.monotonic()
 if int(time.monotonic()-started)%60<10:
  result=subprocess.run(['ps','-u',os.environ['USER'],'-o','pid,ppid,pcpu,rss,comm'],capture_output=True,text=True)
  with (r/f'resources-{os.environ["SLURM_JOB_ID"]}.log').open('a') as f:f.write(datetime.now(timezone.utc).isoformat()+'\n'+result.stdout)
 time.sleep(10)
log('PACK COMPLETE; allocation exits and releases GPU')
