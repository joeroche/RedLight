from pathlib import Path
import argparse,json
from streetcraft.bicycle_learning import parameters,trial,identity

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);rows=[]
    # ASSUMPTION: why:96fresh training episodes match the original pairedarena demonstration scale with32perband; failures remain journalled but never enter clean BC labels; drop when:measured coverage/learning curves justify another sample budget.
    for i in range(96):
        seed=2200+i;d=(i+.5)/96.;m=trial(seed,d,parameters(seed,d),journal=a.out/'episodes'/f'{i:03d}.npz');rows.append(m)
        (a.out/'summary.json').write_text(json.dumps(dict(status='running',identity=identity(),cases=rows),indent=2));print('BICYCLE_TRAINING_TEACHER',i,seed,m['parameters']['maneuver'],m['clean_recovered'],m['harm'],flush=True)
    (a.out/'summary.json').write_text(json.dumps(dict(status='complete',identity=identity(),cases=rows),indent=2))
if __name__=='__main__':main()
