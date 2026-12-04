"""Diagnostic-only three-car feasibility arena; never a full-street result."""
import math, types
import mujoco
import numpy as np
from streetcraft.env import UrbanStreetEnv
from streetcraft.actors import body_world_vel
from streetcraft import v2_contract as c


def arena_update(a):
    time=float(a.data.time)
    a.record_contacts();a._set_signals(time)
    # Retain the actual follower controller and tire-limited car controls.
    tail=a.cars['tailgater']
    lead=a._delayed(a._tail_delay,a._tail_reaction,a._follower_lead(),time)
    vx,_,_=body_world_vel(a.model,a.data,tail.body_id);closing=vx-lead.speed
    # HARD LIMIT: why: retain frozen follower acceleration math exactly while omitting absent-actor controllers; drop when: frozen follower controller changes.
    follow_gap=2.2+max(0.,vx)*a._tail_headway+max(0.,closing)**2/12.
    follow_accel=.82*(lead.gap-follow_gap)-1.35*closing
    target=a._approach_speed('tailgater',0,1.,24.18,a._ew_signal_color,a._tail_speed,2.8,3.15,a._tail_braking)
    a._drive('tailgater',target,c.WORLD.right_lane_y,0.,brake_limit=a._tail_braking,accel_cap=follow_accel)
    a._drive('runner',a._arena_cross_speed,a._runner_lane['runner'],-math.pi/2)
    a._record_ego_skid();a._set_lamps(time)


class RecoveryArenaEnv(UrbanStreetEnv):
    def __init__(self,*args,ego_x=18.,ego_speed=12.,tail_gap=1.5,closing_speed=.8,
                 cross_speed=1.,runner_y=0.,**kwargs):
        # ASSUMPTION: why: calibrate a recoverable front/rear conflict before adding ambient traffic; drop when: full-street witnesses establish equivalent forcing and recovery.
        self.arena_parameters=dict(ego_x=ego_x,ego_speed=ego_speed,tail_gap=tail_gap,
            closing_speed=closing_speed,cross_speed=cross_speed,runner_y=runner_y)
        super().__init__(*args,**kwargs)

    def reset(self,*,seed=None,options=None):
        options=dict(options or {});record=options.pop('record_trajectory',False)
        super().reset(seed=seed,options=options)
        a=self.actors;p=self.arena_parameters;self.arena_npc_contacts=[]
        # Actors are absent from episode start, with absence masks and disabled contact geometry; no actor is removed during a rollout.
        # ASSUMPTION: why:omitted rigs stay beyond70m perception/offstreet with contact/controllers disabled, preserving named Cinema rig and frozen slot schema; drop when: a versioned scene supports true optional actor construction.
        keep={'ego','tailgater','runner'}
        for name in a.present:
            a.present[name]=name in keep
            if name in keep:continue
            body=int(self.model.body(name).id)
            if name in a.cars:
                a.cars[name].reset_state(self.model,self.data,0.,-70.,0.,0.)
            elif name in a._free:
                f=a._free[name];self.data.qpos[f.qpos:f.qpos+3]=[0.,-70.,.5];self.data.qvel[f.dof:f.dof+6]=0.
            else:
                self.model.body_pos[body]=[0.,-70.,.5]
            descendants={body}
            for child in range(body+1,self.model.nbody):
                if int(self.model.body_parentid[child]) in descendants:descendants.add(child)
            ids=np.flatnonzero(np.isin(self.model.geom_bodyid,list(descendants)))
            self.model.geom_contype[ids]=0;self.model.geom_conaffinity[ids]=0
            self.model.body_gravcomp[list(descendants)]=1.
        a.cars['ego'].reset_state(self.model,self.data,p['ego_x'],-1.8,0.,p['ego_speed'])
        # HARD LIMIT: why: 4.4m is the measured frozen pair of longitudinal car half extents; drop when: car hull geometry changes.
        a.cars['tailgater'].reset_state(self.model,self.data,p['ego_x']-4.4-p['tail_gap'],-1.8,0.,p['ego_speed']+p['closing_speed'])
        a._tail_speed=p['ego_speed']+p['closing_speed']
        a.cars['runner'].reset_state(self.model,self.data,a._runner_lane['runner'],p['runner_y'],-math.pi/2,p['cross_speed'])
        a._arena_cross_speed=p['cross_speed'];a.update=types.MethodType(arena_update,a)
        mujoco.mj_forward(self.model,self.data)
        a._tail_delay=a._delay(a._tail_reaction,a._follower_lead());a._oncoming_delay=a._delay(a._oncoming_reaction,a._oncoming_lead())
        self._acceleration=0.;self._last_vx=p['ego_speed'];self._last_frame=self._frame();self._policy_obs=np.concatenate((self._last_frame,self._last_frame))
        if record:
            from streetcraft.trajectory import TrajectoryRecorder
            self.recorder=TrajectoryRecorder(self);self.recorder.visual_frame()
        return self._policy_obs,self._info({})

    def _inspect_contacts(self):
        super()._inspect_contacts()
        # HARD LIMIT: why: ego-only harm cannot certify that the follower did not hit crossing traffic after ego escaped; drop when: all-contact accounting is part of the frozen environment.
        if not hasattr(self,'arena_npc_contacts'):return
        npc_hulls={self.actors._hulls[n] for n in ('tailgater','runner')}
        seen={tuple(z['geom_pair']) for z in self.arena_npc_contacts}
        for contact in self.data.contact:
            pair=tuple(sorted((int(contact.geom1),int(contact.geom2))))
            if contact.dist>0 or not npc_hulls.intersection(pair) or self.hull_id in pair or pair in seen:continue
            self.arena_npc_contacts.append(dict(time_s=float(self.data.time),geom_pair=list(pair),geoms=[self.model.geom(g).name for g in pair]))
            seen.add(pair)
