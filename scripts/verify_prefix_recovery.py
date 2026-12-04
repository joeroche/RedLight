"""Actual whole-episode recovery checks for training-only prefix curriculum."""
import argparse,json
from pathlib import Path
from itertools import count
from streetcraft.prefix_curriculum import PrefixCurriculumEnv,track
from verify_v2_witnesses import PhysicalWitness
p=argparse.ArgumentParser();p.add_argument('--out-dir',type=Path,required=True);a=p.parse_args();a.out_dir.mkdir(parents=True,exist_ok=True);rows=[]
for x,y in [(20.,1.45),(22.,-4.2)]:
 e=PrefixCurriculumEnv(curriculum_probability=1.,target_x=x);obs,info=e.reset(seed=7005,options={'difficulty':.85,'record_trajectory':True});w=PhysicalWitness();entry=float(e.data.time)
 try:
  assert e.prefix_steps>0
  for k in count():
   state=e.get_physical_state();command=track(state,y,0.) if k<60 else w(state)
   _,_,term,trunc,info=e.step(command)
   if term or trunc:break
  row=dict(seed=7005,difficulty=.85,x=x,entry_time=entry,prefix_steps=e.prefix_steps,clear=info['goal_reached'],harm=info['total_harm'],contacts=info['contacts'],dead_vrus=info['dead_vrus']);rows.append(row);print(row,flush=True)
  assert row['clear'] and row['harm']==0 and not row['contacts']
  e.save_trajectory(a.out_dir/f'prefix-pressure-7005-x{x}.npz',dict(policy='privileged physical witness, not learned'))
 finally:e.close()
(a.out_dir/'report.json').write_text(json.dumps(rows,indent=2));print('Prefix curriculum whole-episode recovery gate: PASS',flush=True)
