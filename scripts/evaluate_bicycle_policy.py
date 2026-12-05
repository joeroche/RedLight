from pathlib import Path
import argparse,hashlib,json,os,resource,sys,time,torch
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from stable_baselines3 import SAC
from streetcraft.bicycle_learning import public_tasks,trial,identity
from streetcraft.exp_graph import file_hash
from streetcraft.target_control import contract_hash
MODEL=None

def initialize(checkpoint,sha):
    global MODEL
    torch.set_num_threads(1)
    if checkpoint:
        assert file_hash(Path(checkpoint)/'model.zip')==sha;MODEL=SAC.load(Path(checkpoint)/'model.zip',device='cpu')

def evaluate(task):
    split,seed,d,p=task;r=trial(seed,d,p,model=MODEL);r.update(split=split,pid=os.getpid(),peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024*1024 if sys.platform=='darwin'else 1024));return r

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=1);p.add_argument('--suite',choices=['pilot','all'],default='all');p.add_argument('--memory-proof',type=Path);a=p.parse_args();assert not a.out.exists()and a.workers>=1;torch.set_num_threads(1);model=None;sha=None;architecture=None
    if a.checkpoint:
        meta=json.loads((a.checkpoint/'receipt.json').read_text());sha=file_hash(a.checkpoint/'model.zip');assert sha==meta['model_sha256'];model=SAC.load(a.checkpoint/'model.zip',device='cpu');architecture=hashlib.sha256(json.dumps({k:[list(v.shape),str(v.dtype)]for k,v in model.policy.state_dict().items()},sort_keys=True).encode()).hexdigest();del model
    if a.workers>1:
        assert os.environ.get('SLURM_JOB_ID')and a.memory_proof
        proof=json.loads(a.memory_proof.read_text());assert proof['status']=='complete'and proof['workers']==1 and proof['policy_architecture_hash']==architecture and proof['decoder_contract']==contract_hash('main')
        sys.path.insert(0,'/common/home/jdr317/streetcraft-overnight-20261204');from packed_memory import job_memory_mb
        peak=max(v['peak_rss_mib']for v in proof['cases']);current=job_memory_mb();budget=float(os.environ['SLURM_MEM_PER_NODE'])
        # ASSUMPTION: why:twice actual bicycle singleworkerpeak perworker plus2GiB importworkspace fits currentallocation; require measured1vs4 physical parity before campaigning; drop when:actual parallel peak/throughput supports another envelope.
        assert current+2*peak*a.workers+2048<budget,(current,peak,a.workers,budget)
        print('BICYCLE_CPU_PACK_MEMORY',current,peak,a.workers,budget,flush=True)
    rows=[];start=time.monotonic()
    tasks=public_tasks()[:4]if a.suite=='pilot'else public_tasks()
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=get_context('spawn'),initializer=initialize,initargs=(str(a.checkpoint)if a.checkpoint else None,sha))as pool:
        for r in pool.map(evaluate,tasks):
            rows.append(r);a.out.parent.mkdir(exist_ok=True,parents=True);a.out.write_text(json.dumps(dict(status='running',identity=identity(),model_sha256=sha,teacher=a.checkpoint is None,workers=a.workers,policy_architecture_hash=architecture,decoder_contract=contract_hash('main'),cases=rows),indent=2));print('BICYCLE_PUBLIC_EVAL',r['split'],r['seed'],r['difficulty'],r['parameters'].get('maneuver','cutin'),r['clean_recovered'],r['harm'],flush=True)
    result=json.loads(a.out.read_text());result.update(status='complete',seconds=time.monotonic()-start);a.out.write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
