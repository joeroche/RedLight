"""Falsify apparent forcing using piecewise brake/throttle profiles."""
from pathlib import Path
import copy,itertools,json,argparse
import numpy as np
from streetcraft.recovery_arena import RecoveryArenaEnv
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args()
profiles=[dict(values=[float(a)],switches=[]) for a in np.linspace(-1,1,21)]
# ASSUMPTION: why: moderate brake/accelerate escapes invalidated previous constant-only labels; drop when: continuous reachability replaces finite search.
profiles += [dict(values=[a,b],switches=[t]) for t,a,b in itertools.product([.25,.5,1.,1.5,2.],[-1.,-.5,0.,.5,1.],[-1.,-.5,0.,.5,1.]) if a!=b]
profiles += [dict(values=[a,b,c],switches=[t,t+d]) for a,b,c,t,d in itertools.product([-1.,0.,1.],[-1.,0.,1.],[-1.,0.,1.],[.25,.5,1.],[.25,.5,1.]) if a!=b and b!=c]
results=[]
for x,gap in itertools.product([14.,16.],[1.,2.]):
 params=dict(ego_x=x,tail_gap=gap,cross_speed=1.5);source=RecoveryArenaEnv(**params);source.reset(seed=6002,options={'difficulty':.85});row=dict(parameters=params,profiles=[],qualified=False);results.append(row)
 for profile in profiles:
  e=copy.deepcopy(source)
  try:
   while True:
    time=float(e.data.time);u=profile['values'][sum(time>=v for v in profile['switches'])]
    _,_,term,trunc,info=e.step(np.array([0.,u],np.float32));position=float(e.data.xpos[e.ego_id,0])
    if info['total_harm']>0 or position>40 or term or trunc:break
   z=dict(profile=profile,x=position,elapsed=time,encounter_escape=position>40 and info['total_harm']==0 and not info['contacts'],timeout=info['timeout'],harm=info['total_harm'],contacts=info['contacts']);row['profiles'].append(z)
   if z['encounter_escape']:row['falsified_by']=profile;break
  finally:e.close()
 else:row['qualified']=True
 source.close();args.out.write_text(json.dumps(dict(status='running',cases=results,profile_count=len(profiles),diagnostic_only=True),indent=2));print('ARENA_FINITE_SEARCH',params,'qualified',row['qualified'],'profiles',len(row['profiles']),'escape',row.get('falsified_by'),flush=True)
args.out.write_text(json.dumps(dict(status='complete',cases=results,profile_count=len(profiles),diagnostic_only=True,note='Finite control search; no formal impossibility certificate. Lateral witnesses in initial arena results. No full-street/main claim.'),indent=2))
