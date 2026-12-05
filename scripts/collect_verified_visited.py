"""Collect certified single frontier labels; never train, change policy, or use public data."""
from pathlib import Path
from datetime import datetime,timezone
from importlib.metadata import version
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import argparse,hashlib,json,os,resource,sys,time
import numpy as np,torch
from streetcraft.verified_visited import plan,typed_load,sources,collect_case,load_verified,FORMAT
from streetcraft.exp_graph import file_hash
MODEL=None

def initialize(home,sha):
    global MODEL
    torch.set_num_threads(1);MODEL,_=typed_load(Path(home),sha)
def run_case(task):
    case,home,binding=task;start=time.monotonic();row=collect_case(MODEL,case,Path(home),binding);row.update(seconds=time.monotonic()-start,peak_worker_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024*1024 if sys.platform=='darwin'else 1024));return row

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--revision',required=True);p.add_argument('--gates',type=Path,required=True);p.add_argument('--workers',type=int,default=1);p.add_argument('--pilot-only',action='store_true');p.add_argument('--pilot-proof',type=Path);a=p.parse_args()
    cases=plan();assert a.workers>=1 and not a.out.exists();gate=json.loads(a.gates.read_text());assert gate['status']=='PASS'and gate['revision']==a.revision and gate['collection_source_hashes']==sources();torch.set_num_threads(1);model,meta=typed_load(a.checkpoint,a.expected_sha);vocabulary=model.vocabulary.cpu().tolist();del model
    binding=dict(actor_sha256=a.expected_sha,actor_receipt_sha256=file_hash(a.checkpoint/'receipt.json'),actor_format=meta['model_format'],source_hashes=sources(),collector_sha256=file_hash(Path(__file__)),vocabulary=vocabulary,backend='MacARMCPU'if sys.platform=='darwin'else'x86CPU',dependencies={n:version(n)for n in['torch','numpy','mujoco','gymnasium','stable-baselines3']},teacher_actuator='Frozen NumPy decode_actions',no_actor_updates=True,public_data_used=False)
    if a.workers>1:
        assert os.environ.get('SLURM_JOB_ID')and a.pilot_proof;proof=json.loads(a.pilot_proof.read_text());assert proof['status']=='pilot_complete'and proof['binding']==binding and proof['workers']==1
        sys.path.insert(0,'/common/home/jdr317/streetcraft-overnight-20261204');from packed_memory import job_memory_mb
        rss=proof['cases'][0]['peak_worker_rss_mib'];current=job_memory_mb();budget=float(os.environ['SLURM_MEM_PER_NODE'])
        # ASSUMPTION: why: twice own measured pilotRSS per worker plus2GiB reserve protects the actual allocation; never infer linear speedup; drop when: measured packed footprint requires another envelope.
        assert current+2*rss*a.workers+2048<budget,(current,rss,a.workers,budget)
    assert not a.pilot_only or a.workers==1
    a.out.mkdir(parents=True);(a.out/'episodes').mkdir();rows=[];started=time.monotonic();selected=cases[:1]if a.pilot_only else cases
    record=dict(format=FORMAT,status='running',time=datetime.now(timezone.utc).isoformat(),binding=binding,revision=a.revision,seed_start=3100,planned_cases=len(cases),plan=cases,workers=a.workers,cases=rows,pilot_only=a.pilot_only,selected_unique_decisions_per_case_at_most=16,no_training_dataset_until_coverage_gate=True,actor_updates=0)
    (a.out/'PLAN.json').write_text(json.dumps(record,indent=2))
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=get_context('spawn'),initializer=initialize,initargs=(str(a.checkpoint),a.expected_sha))as pool:
        tasks=[(case,str(a.out/'episodes'/f'{i:03d}'),binding)for i,case in enumerate(selected)]
        for row in pool.map(run_case,tasks):
            rows.append(row);record.update(cases=rows,seconds=time.monotonic()-started);(a.out/'summary.json').write_text(json.dumps(record,indent=2));print('VERIFIED_VISITED_CASE',row['case']['seed'],row['student']['strict'],row['selected'],row['eligible'],row['seconds'],flush=True)
    record.update(status='pilot_complete'if a.pilot_only else'complete',seconds=time.monotonic()-started);(a.out/'summary.json').write_text(json.dumps(record,indent=2))
    if not a.pilot_only:
        episodes,_,coverage=load_verified(a.out,a.expected_sha);record['coverage']=coverage;record['eligible_episodes']=len(episodes);(a.out/'summary.json').write_text(json.dumps(record,indent=2))
    print('VERIFIED_VISITED_COLLECTION_FINISHED',record['status'],len(rows),record['seconds'],flush=True)
if __name__=='__main__':main()
