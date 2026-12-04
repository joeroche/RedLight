"""CPU replay evaluation; real one-versus-four worker pilot before any packing claim."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import argparse,json,time,os,resource,sys
import numpy as np,torch
from stable_baselines3 import SAC
from streetcraft.exp_graph import file_hash,physics_hash
from streetcraft.correction_evaluation import trial, tasks
MODEL=None

def initialize(checkpoint,expected_sha):
 global MODEL
 torch.set_num_threads(1);assert file_hash(Path(checkpoint)/'model.zip')==expected_sha;MODEL=SAC.load(Path(checkpoint)/'model.zip',device='cpu')
def evaluate(task):
 split,seed,difficulty,parameters=task;result=trial(MODEL,seed,difficulty,parameters);result['split']=split;result['pid']=os.getpid();result['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024*1024 if sys.platform=='darwin' else 1024);result['backend']='CPU';return result

def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,required=True);p.add_argument('--suite',choices=['pilot','arena','main','both','robust','all'],default='both');p.add_argument('--memory-proof',type=Path);a=p.parse_args();assert a.workers>=1;meta=json.loads((a.checkpoint/'receipt.json').read_text());assert file_hash(a.checkpoint/'model.zip')==meta['model_sha256'];assert not a.out.exists()
 if a.workers>1:
  assert os.environ.get('SLURM_JOB_ID') and a.memory_proof
  proof=json.loads(a.memory_proof.read_text());assert proof['status']=='complete' and proof['workers']==1
  import hashlib
  candidate=SAC.load(a.checkpoint/'model.zip',device='cpu');shapes={k:[list(v.shape),str(v.dtype)]for k,v in candidate.policy.state_dict().items()};fingerprint=hashlib.sha256(json.dumps(shapes,sort_keys=True).encode()).hexdigest();del candidate
  assert proof['policy_architecture_hash']==fingerprint and proof['decoder_contract']==meta['internal_target_contract']
  sys.path.insert(0,'/common/home/jdr317/streetcraft-overnight-20261204');from packed_memory import job_memory_mb
  peak=max(z['peak_rss_mib']for z in proof['cases']);budget=float(os.environ['SLURM_MEM_PER_NODE']);current=job_memory_mb()
  # ASSUMPTION: why:reserve each measured singleworkerpeak twice plus2GiB workspace, under actualallocation RAM; measure parallelthroughput instead of asserting speedup; drop when: measured parallelpeak/aggregate throughput supplies a better envelope.
  assert current+2*peak*a.workers+2048<budget,(current,peak,a.workers,budget)
  print('CPU_EVAL_PACK_MEMORY',current,peak,a.workers,budget,flush=True)
  def cpu():return list(map(int,Path('/proc/stat').read_text().splitlines()[0].split()[1:9]))
  x=cpu();time.sleep(1);delta=[v-u for u,v in zip(x,cpu())]
  # ASSUMPTION: why:retain measurednode10%idle before adding evalworkers alongsideliveRL; drop when: sustainedthroughput/latencysupports another guard.
  assert delta[3]/sum(delta)>.10
 start=time.monotonic();rows=[]
 with ProcessPoolExecutor(max_workers=a.workers,mp_context=get_context('spawn'),initializer=initialize,initargs=(str(a.checkpoint),meta['model_sha256']))as pool:
  for r in pool.map(evaluate,tasks(a.suite)):
   rows.append(r);record=dict(status='running',model_sha256=meta['model_sha256'],nominal_core_hash=physics_hash(),backend='x86CPU'if sys.platform!='darwin'else'MacARMCPU',workers=a.workers,suite=a.suite,elapsed_seconds=time.monotonic()-start,cases=rows);a.out.write_text(json.dumps(record,indent=2));print('CPU_TARGET_EVAL_CASE',r['split'],r['seed'],r['goal'],r.get('clean_recovered'),r['peak_rss_mib'],flush=True)
 record.update(status='complete',elapsed_seconds=time.monotonic()-start);a.out.write_text(json.dumps(record,indent=2));print('CPU_TARGET_EVAL_COMPLETE',a.workers,record['elapsed_seconds'],flush=True)
if __name__=='__main__':main()
