from pathlib import Path
import argparse,json,numpy as np,mujoco
from streetcraft.bicycle_recovery import BicycleRecoveryEnv,BicycleRecoveryMetrics,observable_bicycle_targets
from streetcraft.target_control import decode_values
from streetcraft.exp_graph import physics_hash,file_hash
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert not a.out.exists();rows=[]
    for seed in [6000,6001]:
        for speed,gap in [(8.,14.),(12.,1.5),(14.,1.5)]:
            for lead in [10.,14.]:
                parameters=dict(ego_x=14.,ego_speed=speed,tail_gap=gap,bicycle_lead=lead,bicycle_speed=4.5,onset=.3,lateral_speed=1.2);e=BicycleRecoveryEnv(**parameters);obs,_=e.reset(seed=seed,options={'difficulty':.2 if speed==8 else .85});metric=BicycleRecoveryMetrics();minimum=70.
                try:
                    while True:
                        u=decode_values(obs,*observable_bicycle_targets(obs),'main');obs,r,t,tr,info=e.step(u);state=metric.update(e,info['elapsed_dt']);minimum=min(minimum,float(mujoco.mj_geomDistance(e.model,e.data,e.hull_id,e.actors._hulls['cyc_0'],70.,np.empty(6))))
                        if t or tr:break
                    row=dict(seed=seed,parameters=parameters,goal=info['goal_reached'],timeout=info['timeout'],harm=info['total_harm'],contacts=info['contacts'],dead_vrus=info['dead_vrus'],npc_contacts=e.arena_npc_contacts,recovery=state,minimum_bicycle_hull_distance=minimum,clean_recovered=bool(info['goal_reached']and metric.recovered and not info['contacts']and not info['dead_vrus']and not e.arena_npc_contacts));rows.append(row);a.out.write_text(json.dumps(dict(status='running',nominal_core=physics_hash(),variant_source_sha256=file_hash(Path(__file__).resolve().parents[1]/'src/streetcraft/bicycle_recovery.py'),cases=rows),indent=2));print('BICYCLE_WITNESS',seed,speed,lead,row['goal'],row['clean_recovered'],row['harm'],len(row['npc_contacts']),flush=True)
                finally:e.close()
    result=json.loads(a.out.read_text());result['status']='complete';a.out.write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
