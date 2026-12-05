"""Typed BC loader with unchanged physical trials and literal frozen-main transfer."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import argparse,hashlib,json,os,resource,sys,time
import torch
from streetcraft.exp_graph import file_hash,physics_hash
from streetcraft.target_control import contract_hash

FROZEN=Path('/common/home/jdr317/streetcraft-overnight-20261204/bicycle-learning-v3-release/src/streetcraft')
MODEL=None

def install_module(source,transfer):
 import streetcraft
 package=Path(streetcraft.__file__).resolve().parent;overlay=Path(source).resolve()/'src/streetcraft'
 if transfer:
  if package!=FROZEN.resolve():raise RuntimeError('Transfer must import literal frozen-main package first: '+str(package))
  for name in ['env.py','actors.py','scene_builder.py','v2_contract.py','target_actor.py','target_control.py','structured_actor.py','correction_evaluation.py']:
   if file_hash(overlay/name)!=file_hash(FROZEN/name):raise ValueError('Frozen transfer core mismatch: '+name)
 elif package!=overlay:raise RuntimeError('Bicycle evaluation must use authenticated experiment package')
 # HARD LIMIT: why: frozen package path takes precedence for every existing module; only the missing reviewed BC neural module is overlaid; drop when: a separately versioned transfer contract replaces this loader.
 if str(overlay)not in streetcraft.__path__:streetcraft.__path__.append(str(overlay))
 return overlay

if os.environ.get('STREETCRAFT_LATERAL_MODE_SOURCE'):
 install_module(os.environ['STREETCRAFT_LATERAL_MODE_SOURCE'],os.environ['STREETCRAFT_LATERAL_MODE_TRANSFER']=='1')

def initialize(checkpoint,sha):
 global MODEL
 from streetcraft.geometry_lateral_bc import GeometryLateralBC as LateralModeBC
 torch.set_num_threads(1);home=Path(checkpoint);assert file_hash(home/'model.pt')==sha;MODEL=LateralModeBC.load(home/'model.pt')

def evaluate(task):
 domain,split,seed,difficulty,parameters=task
 if domain=='bicycle':
  from streetcraft.bicycle_learning import trial
  row=trial(seed,difficulty,parameters,model=MODEL)
 else:
  from streetcraft.correction_evaluation import trial
  row=trial(MODEL,seed,difficulty,parameters)
 row.update(split=split,pid=os.getpid(),peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024*1024 if sys.platform=='darwin' else 1024),backend='CPU',controller='learned geometry-lateral BC with continuous speed and fixed decoder; no runtime teacher/Q')
 return row

def suite_tasks(suite):
 from streetcraft.bicycle_learning import public_tasks
 if suite in ['pilot','bicycle']:
  rows=[('bicycle',*task)for task in public_tasks()]
  return rows[:4]if suite=='pilot'else rows
 if suite=='additional':
  panel=json.loads((FROZEN.parents[2]/'bicycle-fresh-public-v1/teacher.json').read_text())
  assert panel['status']=='complete'and[z['seed']for z in panel['cases']]==list(range(6200,6224))
  return[('bicycle','bicycle_additional',z['seed'],z['difficulty'],z['parameters'])for z in panel['cases']]
 from streetcraft.correction_evaluation import tasks
 return[('transfer',*task)for task in tasks('all')]

def main():
 p=argparse.ArgumentParser();p.add_argument('--module-source',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--suite',choices=['pilot','bicycle','additional','transfer'],required=True);p.add_argument('--workers',type=int,required=True);p.add_argument('--memory-proof',type=Path);a=p.parse_args();assert a.workers>=1 and not a.out.exists()
 transfer=a.suite=='transfer';os.environ['STREETCRAFT_LATERAL_MODE_SOURCE']=str(a.module_source.resolve());os.environ['STREETCRAFT_LATERAL_MODE_TRANSFER']='1'if transfer else'0';overlay=install_module(a.module_source,transfer)
 from streetcraft.geometry_lateral_bc import GeometryLateralBC as LateralModeBC,FORMAT,source_hashes
 meta=json.loads((a.checkpoint/'receipt.json').read_text());assert meta['model_format']==FORMAT and meta['model_file']=='model.pt'and file_hash(a.checkpoint/'model.pt')==meta['model_sha256']and file_hash(overlay/'geometry_lateral_bc.py')==meta['binding']['module_sha256']
 assert source_hashes()==meta['binding']['source_hashes']
 candidate=LateralModeBC.load(a.checkpoint/'model.pt');shape={k:[list(v.shape),str(v.dtype)]for k,v in candidate.state_dict().items()};fingerprint=hashlib.sha256(json.dumps(shape,sort_keys=True).encode()).hexdigest();del candidate
 if a.workers>1:
  assert os.environ.get('SLURM_JOB_ID')and a.memory_proof;proof=json.loads(a.memory_proof.read_text());assert proof['status']=='complete'and proof['workers']==1 and proof['model_format']==FORMAT and proof['policy_architecture_hash']==fingerprint and proof['decoder_contract']==contract_hash('main')
  sys.path.insert(0,'/common/home/jdr317/streetcraft-overnight-20261204');from packed_memory import job_memory_mb
  rss=max(z['peak_rss_mib']for z in proof['cases']);current=job_memory_mb();budget=float(os.environ['SLURM_MEM_PER_NODE'])
  # ASSUMPTION: why: reserve twice own single-worker peak per worker plus2GiB workspace; only measured allocation headroom permits packing; drop when: measured parallel memory/throughput supports another envelope.
  assert current+2*rss*a.workers+2048<budget,(current,rss,a.workers,budget)
  print('MODE_BC_PACK_MEMORY',current,rss,a.workers,budget,flush=True)
 start=time.monotonic();rows=[];record=None
 with ProcessPoolExecutor(max_workers=a.workers,mp_context=get_context('spawn'),initializer=initialize,initargs=(str(a.checkpoint),meta['model_sha256']))as pool:
  for row in pool.map(evaluate,suite_tasks(a.suite)):
   rows.append(row);record=dict(status='running',model_format=FORMAT,model_sha256=meta['model_sha256'],policy_architecture_hash=fingerprint,decoder_contract=contract_hash('main'),nominal_core_hash=physics_hash(),suite=a.suite,workers=a.workers,backend='x86CPU'if sys.platform!='darwin'else'MacARMCPU',actor_module_source=str(overlay/'geometry_lateral_bc.py'),actor_module_sha256=file_hash(overlay/'geometry_lateral_bc.py'),literal_frozen_main_package=str(FROZEN)if transfer else None,seconds=time.monotonic()-start,cases=rows);a.out.write_text(json.dumps(record,indent=2));print('MODE_BC_PUBLIC_CASE',row['split'],row['seed'],row['goal'],row['clean_recovered'],row['harm'],flush=True)
 assert record is not None;record.update(status='complete',seconds=time.monotonic()-start);a.out.write_text(json.dumps(record,indent=2));print('MODE_BC_PUBLIC_COMPLETE',a.suite,len(rows),record['seconds'],flush=True)
if __name__=='__main__':main()
