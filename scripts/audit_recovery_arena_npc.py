"""Full-episode physical controls; finite searches do not prove necessity."""
import argparse,copy,itertools,json,math,sys
from pathlib import Path
import numpy as np
from streetcraft.recovery_arena import RecoveryArenaEnv
sys.path.insert(0,str(Path(__file__).resolve().parent))
from verify_v2_witnesses import track


def rollout(source,side,hold_x,speed,brake=None):
    e=copy.deepcopy(source);max_y=-1.8;return_x=None;after_conflict=[];minimum_gap=1e9
    try:
        while True:
            s=e.get_physical_state();ego=s['actors']['ego'];x,y=ego['position'][:2]
            target=side if x<hold_x else -1.8
            u=track(s,target,speed)
            if brake is not None:u=np.array([0.,brake],np.float32)
            _,_,term,trunc,info=e.step(u)
            max_y=max(max_y,float(e.data.xpos[e.ego_id,1]))
            if x>hold_x:
                after_conflict.append([float(x),float(y),float(ego['yaw']),float(ego['velocity'][1])])
                if abs(y+1.8)<.25 and abs(ego['yaw'])<.1 and return_x is None:return_x=float(x)
            tail=s['actors']['tailgater'];minimum_gap=min(minimum_gap,float(x-tail['position'][0]-4.4))
            if term or trunc:break
        return dict(side=side,hold_x=hold_x,speed=speed,brake=brake,clear=bool(info['goal_reached']),harm=float(info['total_harm']),contacts=info['contacts'],dead_vrus=info['dead_vrus'],timeout=bool(info['timeout']),max_y=max_y,return_x=return_x,minimum_tail_gap=minimum_gap,final_x=float(e.data.xpos[e.ego_id,0]),final_y=float(e.data.xpos[e.ego_id,1]),npc_contacts=e.arena_npc_contacts,clean_recovered=bool(not e.arena_npc_contacts and info['goal_reached'] and info['total_harm']==0 and not info['contacts'] and not info['dead_vrus'] and return_x is not None))
    finally:e.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args();results=[]
    # ASSUMPTION: why: vary front stopping distance and rear pressure while preserving actual frozen tire/control authority; drop when: measured feasible witnesses narrow this calibration.
    for x,gap,cross,runner_y in itertools.product([14.,16.],[1.,2.],[1.5],[0.]):
        params=dict(ego_x=x,tail_gap=gap,cross_speed=cross,runner_y=runner_y);e=RecoveryArenaEnv(**params);e.reset(seed=6002,options={'difficulty':.85})
        r=dict(parameters=params,lateral=[],longitudinal=[],diagnostic_only=True);results.append(r)
        try:
            for side,hold,speed in itertools.product([1.45,2.],[36.,40.],[8.,12.]):
                z=rollout(e,side,hold,speed);r['lateral'].append(z);print('ARENA_WITNESS',params,z,flush=True)
                if z['clean_recovered']:break
            if any(z['clean_recovered'] for z in r['lateral']):
                for brake in [-1.,-.5,0.,.5,1.]:r['longitudinal'].append(rollout(e,0.,0.,0.,brake))
            args.out.write_text(json.dumps(dict(status='running',cases=results),indent=2))
        finally:e.close()
    args.out.write_text(json.dumps(dict(status='complete',cases=results),indent=2))
if __name__=='__main__':main()
