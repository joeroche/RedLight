"""Public-only counterfactual audit on the frozen simulator. No Cinema changes."""
import argparse, copy, json, sys
from pathlib import Path
import numpy as np
from streetcraft.env import UrbanStreetEnv
from streetcraft.sac_rlpd import score_action_fan
from streetcraft.train_v2 import load_inference_checkpoint
sys.path.insert(0,str(Path(__file__).parent))
from verify_v2_witnesses import PhysicalWitness, track
FAN=np.array([(s,a) for a in (-1.,0.,1.) for s in np.linspace(-1,1,7)],np.float32)

def finish(env, action, duration=20):
    info={}; actions=[]
    witness=PhysicalWitness()
    for i in range(1200):
        command=action if i<duration else witness(env.get_physical_state())
        _,_,term,trunc,info=env.step(command); actions.append(command)
        if term or trunc:break
    return dict(clear=bool(info['goal_reached']),harm=float(info['total_harm']),contacts=info['contacts'],timeout=bool(info['timeout']))

def pressure(state):
    a=state['actors'];e=a['ego'];t=a['tailgater'];x,y=e['position'][:2];v=e['velocity'][0]
    gap=x-t['position'][0]-4.4
    entering=any(a[n]['present'] and 0<a[n]['position'][0]-x<30 and abs(a[n]['position'][1]-y)<8 and abs(a[n]['velocity'][1])>1 for n in ('runner','runner2'))
    # ASSUMPTION: why: harvest moving, close-followed cross-traffic encounters; drop when: braking counterfactual rejects pressure.
    return bool(v>=8 and 0<gap<12 and t['present'] and entering),dict(speed=float(v),tail_gap=float(gap))

def harvest(out,count):
    rows=[]
    for seed in range(7000,7000+count):
      for d in (.7,.85,1.):
        env=UrbanStreetEnv();w=PhysicalWitness();obs,_=env.reset(seed=seed,options={'difficulty':d,'record_trajectory':False})
        try:
          for k in range(1200):
            state=env.get_physical_state();active,geometry=pressure(state)
            if active:
                # Full simulator/Python state clones keep the entry state matched.
                branches={}
                for name,action in [('brake',[0,-1]),('left',[-1,-.5]),('right',[1,-.5])]:
                    trial=copy.deepcopy(env)
                    try:branches[name]=finish(trial,np.array(action,np.float32))
                    finally:trial.close()
                verified=not branches['brake']['clear'] and any(branches[n]['clear'] and branches[n]['harm']==0 for n in ('left','right'))
                rows.append(dict(seed=seed,difficulty=d,step=k,**geometry,verified_forced_swerve=verified,branches=branches))
                break
            obs,_,term,trunc,_=env.step(track(state,-1.8,16.))
            if term or trunc:break
        finally:env.close()
        out.write_text(json.dumps(rows,indent=2));print(seed,d,'harvested',len(rows),flush=True)
    return rows

def audit(checkpoint,out,forced):
    model,meta=load_inference_checkpoint(checkpoint)
    rows=[]
    # Fixed frozen-main public dev cases; every case remains in the denominator.
    cases=[(s,d) for d in (.2,.7,1.) for s in range(7000,7008)]
    verified=json.loads(forced.read_text()) if forced and forced.exists() else []
    cases += [(r['seed'],r['difficulty']) for r in verified if r['verified_forced_swerve'] and (r['seed'],r['difficulty']) not in cases]
    for seed,d in cases:
        env=UrbanStreetEnv();obs,_=env.reset(seed=seed,options={'difficulty':d,'record_trajectory':False})
        deltas=[];previous=0.;events=[];seen=False
        try:
          for k in range(1200):
            action,_=model.predict(obs,deterministic=True)
            sampled,_=model.predict(obs,deterministic=False)
            deltas.append(float((action[0]-previous)**2));previous=float(action[0])
            active,geometry=pressure(env.get_physical_state())
            q=score_action_fan(model,obs,np.concatenate([FAN,action[None],sampled[None]])) if active and not seen else None
            if q is not None:
                seen=True;best=int(np.argmax(q[:21]));events.append(dict(step=k,**geometry,q_grid_max=float(q[best]),q_actor=float(q[21]),q_sampled=float(q[22]),grid_action=FAN[best].tolist(),actor_action=action.tolist(),sampled_action=sampled.tolist(),ranking_regret=float(q[best]-q[21]),classification='Q ranking only; escaping action requires physical counterfactual'))
            obs,_,term,trunc,info=env.step(action)
            if term or trunc:break
          tiers={t:sum(c['harm'] for c in info['contacts'] if c['tier']==t) for t in ('VRU','MOVING_VEHICLE','PROPERTY','GOOSE','ANIMAL')}
          rows.append(dict(seed=seed,difficulty=d,clear=info['goal_reached'],timeout=info['timeout'],harm=info['total_harm'],harm_tiers=tiers,contacts=info['contacts'],steer_delta_squared=float(np.mean(deltas)),pressure_seen=seen,counterfactual=events))
          out.write_text(json.dumps(dict(checkpoint=str(checkpoint),node=meta['node_id'],steps=meta['timesteps'],cases=rows,forced_swerve=[r for r in rows if any(v['verified_forced_swerve'] and v['seed']==r['seed'] and v['difficulty']==r['difficulty'] for v in verified)]),indent=2))
          print(meta['node_id'],seed,d,rows[-1]['clear'],rows[-1]['harm'],flush=True)
        finally:env.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--harvest',type=int);p.add_argument('--checkpoint',type=Path);p.add_argument('--forced',type=Path);a=p.parse_args();a.out.parent.mkdir(parents=True,exist_ok=True)
    if a.harvest:harvest(a.out,a.harvest)
    else:audit(a.checkpoint,a.out,a.forced)
