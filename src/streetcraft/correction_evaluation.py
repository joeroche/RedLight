"""Matched CPU cohort evaluations, with explicit scene overrides and lane-occupancy metrics."""
import time
import numpy as np
from streetcraft.env import UrbanStreetEnv
from streetcraft.recovery_arena import RecoveryArenaEnv
from streetcraft.arena_traffic import TrafficRecoveryArenaEnv
from streetcraft.recovery_metrics import RecoveryMetrics
from streetcraft.v2_contract import sample_quantile

def tasks(suite):
 if suite=='pilot':return [('hard',6000,.85,dict(ego_x=14.,ego_speed=12.,tail_gap=1.5,cross_speed=1.5)),('hard',6001,.85,dict(ego_x=14.,ego_speed=12.,tail_gap=1.5,cross_speed=1.5)),('val',6002,.2,None),('val',6003,.7,None)]
 rows=[]
 if suite in ('arena','both','all'):
  for seed in range(6000,6005):
   for label,p in [('hard',dict(ego_x=14.,ego_speed=12.,tail_gap=1.5,cross_speed=1.5,runner_y=0.)),('nearby',dict(ego_x=14.5,ego_speed=12.3,tail_gap=1.8,cross_speed=1.6,runner_y=-.3)),('easy',dict(ego_x=4.,ego_speed=8.,tail_gap=12.,cross_speed=1.5,runner_y=0.))]:rows.append((label,seed,.85,p))
 if suite in ('main','both','all'):
  for split,start in [('val',6000),('dev',7000)]:
   for d in [.2,.7,1.]:rows.extend((split,seed,d,None)for seed in range(start,start+8))
 if suite in ('robust','all'):
  for seed in range(6005,6013):
   q=lambda n:sample_quantile(seed,n,0)
   p=dict(ego_x=14.+2*q('robust-x'),ego_speed=11.5+q('robust-v'),tail_gap=1.+q('robust-g'),cross_speed=1.4+.2*q('robust-c'),runner_y=-.3+.6*q('robust-y'))
   for name,count,f in [('nominal',0,0),('opposing1',1,0),('opposing2',2,0),('weak',0,-1),('strong',0,1)]:rows.append((name,seed,.85,dict(p,_traffic_count=count,_calibration=f)))
 return rows

def trial(model,seed,difficulty,parameters=None):
 p=dict(parameters or {});count=p.pop('_traffic_count',0);factor=p.pop('_calibration',0);e=UrbanStreetEnv()if parameters is None else RecoveryArenaEnv(**p)if count==0 else TrafficRecoveryArenaEnv(**p,oncoming_count=count,oncoming_x=92.,oncoming_speed=12.);obs,_=e.reset(seed=seed,options={'difficulty':difficulty});metrics=RecoveryMetrics();cmd=[];wheel_deltas=[];previous=0.;prev_wheel=0.;opposing=0.;max_opposing=0.;first_return=None;started=time.monotonic()
 if factor:
  from types import MethodType
  from streetcraft.actors import CarHandles
  # HARD LIMIT: why:user authorizes10%calibration extremes; match completed40case probe exactly; drop when: requirement changes.
  grip=brake=1.+.1*factor;latency=1.-.1*factor;e.model.geom_friction[[e.model.geom(f'ego_tire{i}').id for i in range(4)],0]*=grip;ids=list(e.actors.cars['ego'].steer_acts);e.model.actuator_gainprm[ids,0]/=latency**2;e.model.actuator_biasprm[ids,1]/=latency**2;e.model.actuator_biasprm[ids,2]/=latency
  def control(car,model,data,accel_cmd,steer_angle,max_speed=22.):return CarHandles.apply_control(car,model,data,accel_cmd*brake if accel_cmd<0 else accel_cmd,steer_angle,max_speed)
  e.actors.cars['ego'].apply_control=MethodType(control,e.actors.cars['ego'])
 try:
  while True:
   u=model.predict(obs,deterministic=True)[0];cmd.append(float(u[0]-previous)**2);previous=float(u[0]);obs,r,t,tr,info=e.step(u);dt=info['elapsed_dt'];state=metrics.update(e,dt)
   # ASSUMPTION: why:full-hull intrusion over road centre measures camping independently of terminalrecovery; frozen centreline0m, not a new control constraint; drop when: measured sweptlane occupancy replaces sample-rate reporting.
   from streetcraft.actors import projected_geom_extent
   if e.data.geom_xpos[e.hull_id,1]+projected_geom_extent(e.model,e.data,e.hull_id,np.array([0.,1.,0.]))>0:opposing+=dt;max_opposing=max(max_opposing,opposing)
   else:opposing=0.
   if state['recovered']and first_return is None:first_return=info['time_s']
   car=e.actors.cars['ego'];wheel=float(np.mean([e.data.qpos[e.model.jnt_qposadr[e.model.actuator_trnid[a,0]]]for a in car.steer_acts]));wheel_deltas.append((wheel-prev_wheel)**2);prev_wheel=wheel
   if t or tr:break
  npc=getattr(e,'arena_npc_contacts',[]);all_clean=bool(info['goal_reached']and not info['contacts']and not info['dead_vrus']and not npc);return dict(seed=seed,difficulty=difficulty,goal=info['goal_reached'],timeout=info['timeout'],harm=info['total_harm'],contacts=info['contacts'],dead_vrus=info['dead_vrus'],npc_contacts=npc,all_actor_clean=all_clean,strict_final_recovered=metrics.recovered,clean_recovered=bool(all_clean and metrics.recovered),mean_command_delta_squared=float(np.mean(cmd)),mean_physical_delta_squared_rad2=float(np.mean(wheel_deltas)),max_continuous_opposing_seconds=max_opposing,first_stable_return_s=first_return,sim_seconds=info['time_s'],seconds=time.monotonic()-started,parameters=parameters)
 finally:e.close()
