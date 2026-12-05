from pathlib import Path
import argparse,json,time,torch
from stable_baselines3 import SAC
from streetcraft.bicycle_learning import public_tasks,trial,identity
from streetcraft.exp_graph import file_hash

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert not a.out.exists();torch.set_num_threads(1);model=None;sha=None
    if a.checkpoint:
        meta=json.loads((a.checkpoint/'receipt.json').read_text());sha=file_hash(a.checkpoint/'model.zip');assert sha==meta['model_sha256'];model=SAC.load(a.checkpoint/'model.zip',device='cpu')
    rows=[];start=time.monotonic()
    for split,seed,d,p in public_tasks():
        r=trial(seed,d,p,model=model);r['split']=split;rows.append(r);a.out.parent.mkdir(exist_ok=True,parents=True);a.out.write_text(json.dumps(dict(status='running',identity=identity(),model_sha256=sha,teacher=model is None,cases=rows),indent=2));print('BICYCLE_PUBLIC_EVAL',split,seed,d,r['parameters'].get('maneuver','cutin'),r['clean_recovered'],r['harm'],flush=True)
    result=json.loads(a.out.read_text());result.update(status='complete',seconds=time.monotonic()-start);a.out.write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
