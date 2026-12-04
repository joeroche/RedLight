from pathlib import Path
import argparse,json
from streetcraft.recovery_arena import RecoveryArenaEnv
from streetcraft.recovery_metrics import RecoveryMetrics
from streetcraft.arena_controller import observable_arena_targets
from streetcraft.target_control import decode_values
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
for seed in range(6000,6005):
 for mode,params in [('hard',dict(ego_x=14.,ego_speed=12.,tail_gap=1.5,cross_speed=1.5)),('nearby',dict(ego_x=14.5,ego_speed=12.3,tail_gap=1.8,cross_speed=1.6,runner_y=-.3)),('easy',dict(ego_x=4.,ego_speed=8.,tail_gap=12.,cross_speed=1.5))]:
  e=RecoveryArenaEnv(**params);obs,_=e.reset(seed=seed,options={'difficulty':.85});metric=RecoveryMetrics()
  try:
   while True:
    raw=decode_values(obs,*observable_arena_targets(obs),'main');obs,r,t,tr,info=e.step(raw);metric.update(e,info['elapsed_dt'])
    if t or tr:break
   row=dict(seed=seed,mode=mode,goal=info['goal_reached'],harm=info['total_harm'],final_recovery=metric.recovered,dead_vrus=info['dead_vrus'],npc_contacts=e.arena_npc_contacts,clean=bool(info['goal_reached'] and metric.recovered and not info['contacts'] and not info['dead_vrus'] and not e.arena_npc_contacts));rows.append(row);a.out.write_text(json.dumps(dict(status='running',cases=rows),indent=2));print('TARGET_TEACHER_PUBLIC',seed,mode,row['clean'],flush=True)
  finally:e.close()
a.out.write_text(json.dumps(dict(status='complete',cases=rows),indent=2))
