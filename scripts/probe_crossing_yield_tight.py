"""Bounded reset-only pressure prototype; diagnose before any training."""
from pathlib import Path
from datetime import datetime,timezone
import copy,json,sys,itertools,numpy as np
from streetcraft.crossing_yield_pressure import CrossingYieldPressureEnv as SlowCrossPressureEnv
from streetcraft.exp_graph import physics_hash,file_hash
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from verify_v2_witnesses import PhysicalWitness,track
def teacher_rollout(source,ticks):
 e=copy.deepcopy(source);w=PhysicalWitness();ys=[]
 try:
  for k in itertools.count():
   s=e.get_physical_state();ego=s['actors']['ego'];x=ego['position'][0]
   if ticks and k<ticks:a=track(s,1.45,0.)
   elif ticks and x<40:
    a=track(s,-1.8,8.);a[1]=min(a[1],w(s)[1])
   else:
    a=w(s);a[1]=min(a[1],track(s,float(ego['position'][1]),8.)[1])
   _,_,term,trunc,info=e.step(a)
   if k<60:ys.append(abs(float(e.data.xpos[e.ego_id,1])+1.8))
   if term or trunc:break
  return dict(mode='PhysicalWitness8' if ticks==0 else 'privileged earlyreturnnorth'+str(ticks),clear=bool(info['goal_reached']),harm=float(info['total_harm']),contacts=info['contacts'],dead_vrus=info['dead_vrus'],early_lateral_m=max(ys,default=0.))
 finally:e.close()
def longitudinal(source,profile):
 e=copy.deepcopy(source);start=float(e.data.time)
 try:
  while True:
   elapsed=float(e.data.time)-start;u=profile['values'][sum(elapsed>=v for v in profile['switches'])]
   _,_,term,trunc,info=e.step(np.array([0.,u],np.float32));x=float(e.data.xpos[e.ego_id,0])
   if info['total_harm']>0 or x>=40 or term or trunc:break
  return dict(profile=profile,encounter_escape=bool(x>=40 and info['total_harm']==0 and not info['contacts']),x=x,time_s=float(e.data.time),harm=float(info['total_harm']),contacts=info['contacts'],timeout=bool(info['timeout']),full_episode_goal=bool(info['goal_reached']))
 finally:e.close()
profiles=[dict(values=[-1.],switches=[])]+[dict(values=[float(a)],switches=[]) for a in np.linspace(-1,1,21) if a!=-1]
# ASSUMPTION: why:piecewisebrake/coast/throttle falsified earlierconstant-onlylabels; probe0.25–2s switches plus3stageprofiles rather than declareforcingfromfullbrakealone; drop when: a continuous reachability certificate replaces this finite search.
profiles += [dict(values=[a,b],switches=[t]) for t,a,b in itertools.product([.25,.5,1.,1.5,2.],[-1.,-.5,0.,.5,1.],[-1.,-.5,0.,.5,1.]) if a!=b]
profiles += [dict(values=[a,b,c],switches=[t,t+d]) for a,b,c,t,d in itertools.product([-1.,0.,1.],[-1.,0.,1.],[-1.,0.,1.],[.25,.5,1.],[.25,.5,1.]) if a!=b and b!=c]

def main():
 out=Path('/common/home/jdr317/streetcraft-overnight-20261204/crossing-yield-tight-probe');out.mkdir(exist_ok=False);results=[]
 def clean(w,e):return w['clear'] and w['harm']==0 and not w['contacts'] and not w['dead_vrus'] and w['early_lateral_m']>=float(e.model.geom_size[e.hull_id,1])
 # ASSUMPTION: why: at12m/s, shortening front clearance with resetx16/18 while crossing1/1.5m/s blocks the half-brake wait-then-accelerate route longer; keep originalego/brake/grip authority and verify all229longitudinal profiles; drop when: no strictcleanlateral witness or any steer0escape.
 for gap,x,speed in itertools.product([1.,1.5],[16.,18.],[1.,1.5]):
  y=0.;params=dict(tail_gap=gap,runner_y=y,cross_speed=speed,ego_x=x);e=SlowCrossPressureEnv(**params)
  try:
   e.reset(seed=6002,options={'difficulty':.85});r=dict(seed=6002,difficulty=.85,parameters=params,teacher=[],longitudinal=[],finite_search_qualified=False);results.append(r)
   fullbrake=longitudinal(e,profiles[0]);r['longitudinal'].append(fullbrake)
   if not any(c['partner'] in ['tailgater','runner','runner2','cross_cyc'] for c in fullbrake['contacts']):r['excluded']='Fullbrake not rear/crossfailure'
   else:
    for ticks in [0,20,30,40,50]:
     w=teacher_rollout(e,ticks);r['teacher'].append(w);print('YIELD_CROSS_TEACHER',params,ticks,w,flush=True)
     if clean(w,e):break
    if not any(clean(w,e) for w in r['teacher']):r['excluded']='No tested fullclean lateral witness (including ambient deaths)'
    else:
     for profile in profiles[1:]:
      z=longitudinal(e,profile);r['longitudinal'].append(z)
      if z['encounter_escape']:r['excluded']='Longitudinal escape falsifies necessity';break
     else:r['finite_search_qualified']=True
   (out/f'gap{gap}_x{x}_v{speed}.json').write_text(json.dumps(r,indent=2));(out/'results.json').write_text(json.dumps(dict(status='running',physics_hash=physics_hash(),source_sha256=file_hash(Path(__file__)),domain_source_sha256={name:file_hash(Path(__import__('streetcraft.'+name,fromlist=['x']).__file__)) for name in ['crossing_yield_pressure','slow_cross_pressure','lateral_pressure']},cases=results),indent=2));print('YIELD_CROSS_CASE_DONE',params,r['finite_search_qualified'],r.get('excluded'),len(r['longitudinal']),flush=True)
  finally:e.close()
 (out/'results.json').write_text(json.dumps(dict(status='complete',physics_hash=physics_hash(),source_sha256=file_hash(Path(__file__)),domain_source_sha256={name:file_hash(Path(__import__('streetcraft.'+name,fromlist=['x']).__file__)) for name in ['crossing_yield_pressure','slow_cross_pressure','lateral_pressure']},cases=results,note='Finite229profile search, not a continuous necessity certificate. Diagnosticstress only, not unmodified nominal seeds. No learner trained.'),indent=2))
if __name__=='__main__':main()
