from pathlib import Path
import argparse,json
from streetcraft.correction_evaluation import trial
from streetcraft.arena_controller import observable_arena_targets
from streetcraft.target_control import decode_values
class Observable:
 def predict(self,obs,deterministic=True):return decode_values(obs,*observable_arena_targets(obs),'main'),None
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
for seed in range(6000,6005):
 for count in [1,2]:
  z=trial(Observable(),seed,.85,dict(ego_x=14.,ego_speed=12.,tail_gap=1.5,cross_speed=1.5,_traffic_count=count));z['oncoming_count']=count;rows.append(z);print('CORRECTIVE_TEACHER',seed,count,z['clean_recovered'],flush=True);a.out.write_text(json.dumps(dict(status='running',cases=rows),indent=2))
a.out.write_text(json.dumps(dict(status='complete',cases=rows),indent=2));assert len(rows)==10 and all(z['clean_recovered']for z in rows)
