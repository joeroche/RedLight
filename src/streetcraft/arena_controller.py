"""Stateless geometric control from frozen visible structured observation only."""
import math
import numpy as np

def observable_arena_action(observation):
 f=np.asarray(observation,dtype=np.float32)[-388:];cs,sn=map(float,f[5:7]);yaw=math.atan2(sn,cs);omega=float(f[2])*5.
 evx,evy=map(float,f[:2]*25.);vx=cs*evx-sn*evy;vy=sn*evx+cs*evy
 slots=f[24:].reshape(26,14);conflict=False;rear_unsafe=False;ego_y=-1.8-float(f[7])*70.
 for slot in slots:
  if slot[0]<.5 or slot[1]<.5 or slot[12]<.5:continue
  dx,dy=map(float,slot[2:4]*70.);world_dx=cs*dx-sn*dy;world_dy=sn*dx+cs*dy;world_sin=float(slot[7])*cs+float(slot[6])*sn
  world_cos=float(slot[6])*cs-float(slot[7])*sn
  if world_dx<0 and world_cos>.7:
   relvx,relvy=map(float,slot[4:6]*25.);tail_v=vx+cs*relvx-sn*relvy;gap=-world_dx-2.2-float(slot[8])
   # ASSUMPTION: why:observable closing geometry plus conservative5.5m/s2 rear brake/.45s response estimates emergency-stop rear risk; no private driver parameters read; drop when: matched easy/hard witnesses support a better observable bound.
   needed=max(0.,tail_v*.45+tail_v*tail_v/11.-vx*vx/16.)
   rear_unsafe=rear_unsafe or gap<needed
  # ASSUMPTION: why:nearby transverse vehicle remains conflict until ego rear clears its hull; use observed relative pose/type only, no actor IDs,phase,latch,seed or simulator fields; drop when: generic swept-hull controller replaces this arena feasibility controller.
  if abs(world_sin)>.7 and -5.<world_dx<32. and abs(ego_y+world_dy+1.8)<5.:conflict=True
 # ASSUMPTION: why:continue an observed lane departure until crossing hull clears, even after the rear car slows; no hidden phase latch; drop when: geometric swept-corridor planner replaces this rule.
 use_escape=conflict and (rear_unsafe or ego_y>-1.4)
 dy=float(f[7])*70.+(3.25 if use_escape else 0.)
 desired_vy=float(np.clip(1.8*dy,-4.,4.));desired_yaw=float(np.clip(math.atan2(desired_vy,max(3.,vx)),-.55,.55))
 # ASSUMPTION: why:reuse tested tire-aware physical tracker's gains and8m/s target for observable-controller comparison; drop when: matched maneuver error requires another gain or target.
 steer=float(np.clip((2.8*(desired_yaw-yaw)-.25*omega-.04*vy)/.45,-1.,1.));target_speed=0. if conflict and not use_escape else 8.;accel=float(np.clip(1.5*(target_speed-vx),-8.,3.))
 return np.array([steer,accel/(8. if accel<0 else 3.)],np.float32)
