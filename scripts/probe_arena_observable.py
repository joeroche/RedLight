"""Predeclared public calibration panel; observable versus physical witness."""
from pathlib import Path
import argparse,json,itertools,sys
import numpy as np
from streetcraft.recovery_arena import RecoveryArenaEnv
from streetcraft.recovery_metrics import RecoveryMetrics
from streetcraft.arena_controller import observable_arena_action
sys.path.insert(0,str(Path(__file__).parent))
from verify_v2_witnesses import track
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args();rows=[]
for seed in [6000,6001,6002,6003,6004]:
 for label,params in [('hard',dict(ego_x=14.,ego_speed=12.,tail_gap=1.5,cross_speed=1.5,runner_y=0.)),('nearby',dict(ego_x=14.5,ego_speed=12.3,tail_gap=1.8,cross_speed=1.6,runner_y=-.3)),('easy',dict(ego_x=4.,ego_speed=8.,tail_gap=12.,cross_speed=1.5,runner_y=0.))]:
  for control in ['physical','observable']:
   e=RecoveryArenaEnv(**params);obs,info=e.reset(seed=seed,options={'difficulty':.85});metrics=RecoveryMetrics();max_y=-1.8;last={}
   while True:
    s=e.get_physical_state();x=s['actors']['ego']['position'][0]
    action=observable_arena_action(obs) if control=='observable' else track(s,1.45 if x<36 and label!='easy' else -1.8,8.)
    obs,r,t,tr,info=e.step(action);last=metrics.update(e,info['elapsed_dt']);max_y=max(max_y,float(e.data.xpos[e.ego_id,1]))
    if t or tr:break
   row=dict(seed=seed,mode=label,parameters=params,controller=control,clear=info['goal_reached'],timeout=info['timeout'],harm=info['total_harm'],contacts=info['contacts'],dead_vrus=info['dead_vrus'],npc_contacts=e.arena_npc_contacts,max_y=max_y,recovery=last,clean_recovered=bool(info['goal_reached'] and metrics.recovered and info['total_harm']==0 and not info['contacts'] and not info['dead_vrus'] and not e.arena_npc_contacts));rows.append(row);e.close()
   args.out.write_text(json.dumps(dict(status='running',cases=rows,diagnostic_only=True),indent=2));print('ARENA_OBSERVABLE',seed,label,control,row['clean_recovered'],'harm',row['harm'],'NPC',row['npc_contacts'],'recovery',last,flush=True)
args.out.write_text(json.dumps(dict(status='complete',cases=rows,diagnostic_only=True),indent=2))
