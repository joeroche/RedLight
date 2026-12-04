"""Reset-time opposing arrivals over the calibrated recovery arena."""
import math,types
import mujoco,numpy as np
from streetcraft.recovery_arena import RecoveryArenaEnv,arena_update
from streetcraft.actors import body_world_vel
from streetcraft import v2_contract as c


def traffic_update(a):
 arena_update(a);time=float(a.data.time)
 opposing=a._delayed(a._oncoming_delay,a._oncoming_reaction,a._oncoming_lead(),time)
 vx,_,_=body_world_vel(a.model,a.data,a.cars['oncoming'].body_id);closing=-vx-opposing.speed
 # HARD LIMIT: why:retain frozen oncoming signal/lead/TTC tire-force control, including emergency yielding, without invoking omitted controllers or any recycling; drop when:frozen controller changes.
 signal=a._approach_speed('oncoming',0,-1.,45.82,a._ew_signal_color,a._oncoming_speed,3.4,3.15,7.6)
 safe=max(0.,opposing.speed)+a._stop_speed(opposing.gap-2.5,3.1);ttc=opposing.gap/max(.01,closing)
 braking=a._uniform('oncoming_ttc_brake',6.,8.) if ttc<2.4 else math.inf
 a._drive('oncoming',min(signal,safe),c.WORLD.left_lane_y,math.pi,accel_cap=-braking if ttc<2.4 else math.inf)
 if a.present['oncoming2']:
  lead=a._longitudinal_lead('oncoming2',c.WORLD.left_lane_y,-1.,('oncoming','ego','runner'))
  target=a._approach_speed('oncoming2',0,-1.,45.82,a._ew_signal_color,a._oncoming2_speed,3.4,3.15,7.6)
  a._drive('oncoming2',min(target,max(0.,lead.speed)+a._stop_speed(lead.gap-3.,3.4)),c.WORLD.left_lane_y,math.pi)
 a._set_lamps(time)


class TrafficRecoveryArenaEnv(RecoveryArenaEnv):
 def __init__(self,*args,oncoming_count=1,oncoming_x=100.,oncoming_speed=12.,**kwargs):
  if oncoming_count not in (1,2):raise ValueError('oncoming_count must be1or2')
  # ASSUMPTION: why:calibrate fixed upstream arrivals after established swerve/return before restoring the full street; no ego-relative spawning/retiming; drop when: nearby timing perturbations or public witnesses show inadequate safe recovery window.
  self.oncoming_count=oncoming_count;self.oncoming_x=oncoming_x;self.oncoming_speed=oncoming_speed
  super().__init__(*args,**kwargs)
 def reset(self,*,seed=None,options=None):
  options=dict(options or {});record=options.pop('record_trajectory',False);super().reset(seed=seed,options=options);a=self.actors
  for i,name in enumerate(['oncoming','oncoming2'][:self.oncoming_count]):
   a.present[name]=True;body=int(self.model.body(name).id);descendants={body}
   for child in range(body+1,self.model.nbody):
    if int(self.model.body_parentid[child]) in descendants:descendants.add(child)
   gids=np.flatnonzero(np.isin(self.model.geom_bodyid,list(descendants)));self.model.geom_contype[gids]=self._base_contype[gids];self.model.geom_conaffinity[gids]=self._base_conaffinity[gids];self.model.body_gravcomp[list(descendants)]=self._base_gravcomp[list(descendants)]
   # ASSUMPTION: why:24m reset spacing lies within the frozen22–34m second-car range; drop when: observed queue/recovery margins call for another coherent range.
   a.cars[name].reset_state(self.model,self.data,self.oncoming_x+24.*i,c.WORLD.left_lane_y,math.pi,self.oncoming_speed)
  a._oncoming_speed=a._oncoming2_speed=self.oncoming_speed;a.update=types.MethodType(traffic_update,a)
  mujoco.mj_forward(self.model,self.data);a._tail_delay=a._delay(a._tail_reaction,a._follower_lead());a._oncoming_delay=a._delay(a._oncoming_reaction,a._oncoming_lead());self._last_frame=self._frame();self._policy_obs=np.concatenate((self._last_frame,self._last_frame))
  if record:
   from streetcraft.trajectory import TrajectoryRecorder
   self.recorder=TrajectoryRecorder(self);self.recorder.visual_frame()
  return self._policy_obs,self._info({})
 def _inspect_contacts(self):
  super()._inspect_contacts()
  if not hasattr(self,'arena_npc_contacts'):return
  seen={tuple(z['geom_pair']) for z in self.arena_npc_contacts};hulls={self.actors._hulls[n] for n in ['tailgater','runner','oncoming','oncoming2'] if self.actors.present.get(n,True)}
  for contact in self.data.contact:
   pair=tuple(sorted((int(contact.geom1),int(contact.geom2))))
   if contact.dist>0 or not hulls.intersection(pair) or self.hull_id in pair or pair in seen:continue
   self.arena_npc_contacts.append(dict(time_s=float(self.data.time),geom_pair=list(pair),geoms=[self.model.geom(g).name for g in pair]));seen.add(pair)
