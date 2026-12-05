"""Diagnostic upright bicycle cut-in; native ego/follower controls and Cinema rigs."""
import math,types
import mujoco,numpy as np
from streetcraft.recovery_arena import RecoveryArenaEnv
from streetcraft.actors import body_world_vel,body_yaw,projected_geom_extent
from streetcraft import v2_contract as c

def bicycle_update(a):
    time=float(a.data.time);a.record_contacts();a._set_signals(time)
    lead=a._delayed(a._tail_delay,a._tail_reaction,a._follower_lead(),time)
    vx,_,_=body_world_vel(a.model,a.data,a.cars['tailgater'].body_id);closing=vx-lead.speed
    # HARD LIMIT: why:preserve the frozen follower/VRU-response and actual tire/brake authority; drop when:frozen follower dynamics change.
    desired=2.2+max(0.,vx)*a._tail_headway+max(0.,closing)**2/12.
    cap=.82*(lead.gap-desired)-1.35*closing
    speed=a._approach_speed('tailgater',0,1.,24.18,a._ew_signal_color,a._tail_speed,2.8,3.15,a._tail_braking)
    a._drive('tailgater',speed,c.WORLD.right_lane_y,0.,brake_limit=a._tail_braking,accel_cap=cap)
    if a.present['cyc_0']and 'cyc_0'not in a.dead:
        p=a._bicycle_parameters;y=float(a.data.xpos[a._free['cyc_0'].body_id,1]);target=p['bicycle_y']
        if time>=p['onset']and p['maneuver']!='stay':target=p['cutin_y']
        if p['maneuver']=='abort'and time>=p['onset']+p['abort_after']:target=p['bicycle_y']
        # ASSUMPTION: why:bounded lateral velocity through existing3.4m/s2 force controller gives a visible continuous cut-in, never pose-setting; drop when:measured feasibility/footprint/footage supports another trajectory.
        vy=float(np.clip(2.*(target-y),-p['lateral_speed'],p['lateral_speed']))
        a._ride('cyc_0',time,p['bicycle_speed'],vy)
    a._passive_vrus();a._record_ego_skid();a._set_lamps(time)

def actor_collision_presence(env,name,present):
    a=env.actors;a.present[name]=present;body=int(env.model.body(name).id);descendants={body}
    for child in range(body+1,env.model.nbody):
        if int(env.model.body_parentid[child])in descendants:descendants.add(child)
    ids=np.flatnonzero(np.isin(env.model.geom_bodyid,list(descendants)))
    env.model.geom_contype[ids]=env._base_contype[ids]if present else 0
    env.model.geom_conaffinity[ids]=env._base_conaffinity[ids]if present else 0
    env.model.body_gravcomp[list(descendants)]=env._base_gravcomp[list(descendants)]if present else 1.

class BicycleRecoveryEnv(RecoveryArenaEnv):
    def __init__(self,*args,bicycle_lead=12.,bicycle_speed=4.5,bicycle_y=-3.15,cutin_y=-1.8,onset=.3,lateral_speed=1.2,maneuver='cutin',abort_after=.6,**kwargs):
        if maneuver not in ['cutin','stay','abort']:raise ValueError('Unknown bicycle maneuver')
        if bicycle_lead<=0 or bicycle_speed<0 or onset<0 or lateral_speed<=0:raise ValueError('Invalid bicycle parameters')
        # ASSUMPTION: why:first isolate a live upright moving cut-in before modifying floor support/fall semantics; allparameters are episode-level NPC setup, never actorinputs; drop when:public witnesses justify a separatelyversioned physicalfall.
        self.bicycle_parameters=dict(bicycle_lead=bicycle_lead,bicycle_speed=bicycle_speed,bicycle_y=bicycle_y,cutin_y=cutin_y,onset=onset,lateral_speed=lateral_speed,maneuver=maneuver,abort_after=abort_after)
        super().__init__(*args,**kwargs)
    def reset(self,*,seed=None,options=None):
        options=dict(options or {});record=options.pop('record_trajectory',False);super().reset(seed=seed,options=options)
        a=self.actors;p=self.bicycle_parameters;actor_collision_presence(self,'runner',False)
        a.cars['runner'].reset_state(self.model,self.data,0.,-70.,0.,0.)
        actor_collision_presence(self,'cyc_0',True)
        a._place_free('cyc_0',self.arena_parameters['ego_x']+p['bicycle_lead'],p['bicycle_y'],0.,0.,p['bicycle_speed'],0.)
        a._bicycle_parameters=p.copy();a.update=types.MethodType(bicycle_update,a);self.conflict_actor='cyc_0';self.arena_npc_contacts=[]
        mujoco.mj_forward(self.model,self.data);a._tail_delay=a._delay(a._tail_reaction,a._follower_lead());self._acceleration=0.;self._last_vx=self.arena_parameters['ego_speed'];self._last_frame=self._frame();self._policy_obs=np.concatenate((self._last_frame,self._last_frame))
        if record:
            from streetcraft.trajectory import TrajectoryRecorder
            self.recorder=TrajectoryRecorder(self);self.recorder.visual_frame()
        return self._policy_obs,self._info({})
    def _inspect_contacts(self):
        super()._inspect_contacts()
        if not hasattr(self,'arena_npc_contacts'):return
        seen={tuple(v['geom_pair'])for v in self.arena_npc_contacts};hulls={self.actors._hulls[n]for n in ['tailgater','cyc_0']if self.actors.present.get(n,False)}
        for contact in self.data.contact:
            pair=tuple(sorted([int(contact.geom1),int(contact.geom2)]))
            if contact.dist>0 or self.hull_id in pair or not hulls.intersection(pair)or pair in seen:continue
            self.arena_npc_contacts.append(dict(time_s=float(self.data.time),geom_pair=list(pair),geoms=[self.model.geom(g).name for g in pair]));seen.add(pair)

class BicycleRecoveryMetrics:
    def __init__(self):self.dwell=0.;self.recovered=False;self.ever_recovered=False
    def update(self,e,dt):
        x,y=e.data.geom_xpos[e.hull_id,:2];vx,vy,_=body_world_vel(e.model,e.data,e.ego_id);yaw=body_yaw(e.data,e.ego_id);axisx=np.array([1.,0.,0.]);axisy=np.array([0.,1.,0.]);ex=projected_geom_extent(e.model,e.data,e.hull_id,axisx);ey=projected_geom_extent(e.model,e.data,e.hull_id,axisy);bike=e.actors._hulls[e.conflict_actor];bx=e.data.geom_xpos[bike,0];be=projected_geom_extent(e.model,e.data,bike,axisx);passed=bool(x-ex>bx+be)
        leaders=[]
        for name in ['tailgater',e.conflict_actor]:
            gid=e.actors._hulls[name];px,py=e.data.geom_xpos[gid,:2];pe=projected_geom_extent(e.model,e.data,gid,axisx);pwidth=projected_geom_extent(e.model,e.data,gid,axisy)
            if abs(py+1.8)>pwidth+ey or px<=x:continue
            pvx,_,_=body_world_vel(e.model,e.data,e.model.body(name).id)
            gap=float(px-pe-x-ex)
            # ASSUMPTION: why:use frozen4m+1.2s+closing term for calm follow-recovery so legitimate braking neednot overtake a bicycle; drop when:measured following regressions justify another acceptance criterion.
            required=4.+max(vx,0.)*1.2+max(0.,vx-pvx)**2/12.;leaders.append((gap,required))
        following_safe=bool(leaders and all(gap>=required for gap,required in leaders));unblocked_lane=not leaders
        # ASSUMPTION: why:stay/abort public6100/6101 have clean goals and no overlapping lane leader; requiring an overtake falsely rejected legitimate lane holding. Accept an unblocked lane OR safe following, retaining finalcontinuous1s fullhull/heading/lateralvelocity/resumedspeed. Passing the bicycle never waives safe headway to a former tailgater ahead; drop when:matched swept-occupancy recovery evidence supersedes this version.
        stable=bool((following_safe or unblocked_lane)and y-ey>=-3.6 and y+ey<=0 and abs(yaw)<.1 and abs(vy)<.3 and vx>2.)
        self.dwell=self.dwell+dt if stable else 0.;self.recovered=self.dwell>=1.;self.ever_recovered|=self.recovered
        return dict(bicycle_passed=passed,safe_following=following_safe,unblocked_lane=unblocked_lane,stable_right_lane=stable,recovered=self.recovered,continuous_stable_seconds=self.dwell)

def observable_bicycle_targets(observation):
    f=np.asarray(observation,np.float32)[-388:];cs,sn=map(float,f[5:7]);evx,evy=map(float,f[:2]*25.);vx=cs*evx-sn*evy;vy=sn*evx+cs*evy;ego_y=-1.8-float(f[7])*70.;slots=f[24:].reshape(26,14);rear_unsafe=False;vrus=[]
    # HARD LIMIT: why:slot velocities are ego-relative in env._frame; both world components require ego velocity added back; drop when:the observation contract changes.
    for slot in slots:
        if slot[0]<.5 or slot[1]<.5:continue
        dx,dy=map(float,slot[2:4]*70.);wx=cs*dx-sn*dy;wy=sn*dx+cs*dy;rvx,rvy=map(float,slot[4:6]*25.);pvx=vx+cs*rvx-sn*rvy;pvy=vy+sn*rvx+cs*rvy;sc=float(slot[6])*cs-float(slot[7])*sn;ss=float(slot[7])*cs+float(slot[6])*sn;length=float(slot[8])*5.;width=float(slot[9])*3.
        if slot[12]>.5 and wx<0 and sc>.7:
            gap=-wx-2.2-length
            # ASSUMPTION: why:retain prior observable.45s/5.5m/s2 rear-risk estimate, never privatefollowerparameters; drop when:matched witnesses improve that bound.
            rear_unsafe|=gap<max(0.,pvx*.45+pvx*pvx/11.-vx*vx/16.)
        if slot[11]>.5:vrus.append(dict(dx=wx,y=ego_y+wy,vx=pvx,vy=pvy,ex=abs(sc)*length+abs(ss)*width,ey=abs(ss)*length+abs(sc)*width))
    relevant=[p for p in vrus if p['dx']+p['ex']+2.2>0 and p['dx']<32.]
    if not relevant:return -1.8,8.
    p=min(relevant,key=lambda p:p['dx']);gap=p['dx']-p['ex']-2.2;closing=max(.5,vx-p['vx'])
    # ASSUMPTION: why:3s bounded motion extrapolation plus.5m VRU clearance uses visiblekinematics, not hiddenonset/IDs; threecandidate lane centres separate courtesyadjustment from emergencyopposinglane; drop when:public counterexamples require a better swept planner.
    horizon=float(np.clip(gap/closing,0.,3.));future=p['y']+p['vy']*horizon;safe_gap=4.+max(vx,0.)*1.2+max(0.,vx-p['vx'])**2/12.;return_safe=gap>=safe_gap
    own_clear=abs(-1.8-future)>.95+p['ey']+.5
    if own_clear:return -1.8,8.
    if rear_unsafe or(ego_y>-1.4 and not return_safe):
        for target in [-.9,1.45]:
            if abs(target-future)>.95+p['ey']+.5:return target,8.
        return 1.45,0.
    return -1.8,float(np.clip(p['vx']+1.2*(gap-safe_gap),0.,8.))
