"""Worktree-only anticipatory NPC yielding for the slow-crossing pressure prototype."""
import math,types
import numpy as np
from streetcraft.slow_cross_pressure import SlowCrossPressureEnv
from streetcraft.actors import V2Actors,body_world_vel,projected_geom_extent

def anticipatory_tail_vrus(self,name,target,yaw):
    original=V2Actors._vru_speed(self,name,target,yaw)
    if name!='tailgater':return original
    car=self.cars[name];pos=self.data.xpos[car.body_id,:2];forward=np.array([math.cos(yaw),math.sin(yaw)]);left=np.array([-forward[1],forward[0]])
    velocity=np.array(body_world_vel(self.model,self.data,car.body_id)[:2]);speed=max(0.,float(velocity@forward));axis=np.r_[forward,0.]
    hull=self._hulls[name];front=projected_geom_extent(self.model,self.data,hull,axis)
    for other in (*self._vru_names.values(),):
        if other in self.dead or not self.present[other]:continue
        actor=self._free[other];delta=self.data.xpos[actor.body_id,:2]-pos;vel=np.array(body_world_vel(self.model,self.data,actor.body_id)[:2]);along=float(delta@forward);lateral=float(delta@left)
        # ASSUMPTION: why: frozen1s prediction let tailgater kill ped1 at4.338s in seed6002/.85 reset-pressure while ego cleared;2.5s matches existing frozen longitudinal-lead horizon and uses current physical velocity only; drop when: matched stress witnesses/steer0search reject this anticipation.
        future=lateral+2.5*float(vel@left)
        # HARD LIMIT: why: account for actual oriented hull support and frozen3.2/s speed-controller response; drop when: hull geometry or speed-controller gain changes.
        stop_buffer=front+projected_geom_extent(self.model,self.data,self._hulls[other],axis)+speed/3.2
        # ASSUMPTION: why: retain frozen1.3m lateral corridor and4m/s2 conservative plan, bounded by actual tail braking authority; no grip/brake-authority increase; drop when: swept-hull prediction replaces corridor/stop-speed planning.
        if 0.<along<40. and min(lateral,future)<1.3 and max(lateral,future)>-1.3:
            original=min(original,max(0.,float(vel@forward))+self._stop_speed(along-stop_buffer,min(4.,self._tail_braking)))
    return original

class CrossingYieldPressureEnv(SlowCrossPressureEnv):
    def reset(self,*,seed=None,options=None):
        result=super().reset(seed=seed,options=options)
        # This replaces only a current-state NPC speed target; ego controls, actuator limits, contacts and death remain physical and unchanged.
        self.actors._vru_speed=types.MethodType(anticipatory_tail_vrus,self.actors)
        return result
