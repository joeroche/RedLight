"""Native bounded-perception Sim v2, with 500 Hz physical contact accounting."""
from __future__ import annotations
import math
import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
from streetcraft import v2_contract as c
from streetcraft.scene_builder import build_v2_scene_xml
from streetcraft.actors import V2Actors, body_yaw, body_world_vel, projected_geom_extent


def segment_box(start, end, low, high):
    """Slab intersection with a finite 2-D segment, including parallel rays."""
    enter, leave = 0., 1.
    for i in range(2):
        delta = end[i] - start[i]
        if abs(delta) < 1e-12:  # why: avoid division by zero for parallel rays; drop when: arithmetic changes.
            if start[i] < low[i] or start[i] > high[i]:
                return False
        else:
            a, b = sorted(((low[i]-start[i])/delta, (high[i]-start[i])/delta))
            enter, leave = max(enter, a), min(leave, b)
    return enter <= leave and leave > 0 and enter < 1


class UrbanStreetEnv(gym.Env):
    metadata = {'render_modes': ['rgb_array'], 'render_fps': 20}

    def __init__(self, render_mode=None, render_width=960, render_height=540,
                 allow_sealed_holdout=False, reward_config=None, **kwargs):
        if kwargs:
            raise TypeError('Legacy constructor options are retired; use streetcraft.legacy.env explicitly: '+', '.join(kwargs))
        if render_mode not in (None, 'rgb_array'):
            raise ValueError(f'Unsupported render_mode={render_mode!r}')
        self.reward_config = c.RewardConfig.from_overrides(reward_config)
        self.render_mode = render_mode
        self.render_width, self.render_height = render_width, render_height
        self.allow_sealed_holdout = allow_sealed_holdout
        self.observation_space = spaces.Box(np.array(c.OBS_LOW, np.float32), np.array(c.OBS_HIGH, np.float32))
        self.action_space = spaces.Box(np.array(c.ACTION_LOW, np.float32), np.array(c.ACTION_HIGH, np.float32))
        self._renderer = None
        self._potholes = None
        self.recorder = None
        self._compile(False)

    def _compile(self, potholes):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        self.model = mujoco.MjModel.from_xml_string(build_v2_scene_xml(enable_potholes=potholes))
        self.data = mujoco.MjData(self.model)
        self._potholes = potholes
        self._base_rgba = self.model.geom_rgba.copy()
        self._base_contype = self.model.geom_contype.copy()
        self._base_conaffinity = self.model.geom_conaffinity.copy()
        self._base_gravcomp = self.model.body_gravcomp.copy()
        self.actors = V2Actors(self.model, self.data)
        self.traffic = self.actors
        self.ego_id = self.model.body('ego').id
        self.hull_id = self.model.geom('ego_hull').id
        self.actor_ids = {s.name: self.model.body(s.body).id for s in c.ACTOR_SLOTS}
        self.actor_geoms = {s.name: self.model.geom(s.geom).id for s in c.ACTOR_SLOTS}
        self._body_actor = {v: k for k, v in self.actor_ids.items()}
        self.hazard_ids = [self.model.geom(n).id for n in c.VAN_HAZARD_GEOMS]
        self.brake_ids = [self.model.geom(n).id for n in c.BRAKE_LIGHT_GEOMS]
        self._occluders = [i for i in range(self.model.ngeom) if
                           self.model.geom(i).name == 'van_hull' or
                           (self.model.geom(i).name or '').startswith(('building_', 'parked_'))
                           and self.model.geom_contype[i] != 0]
        self._velocity = np.zeros((self.model.nbody, 6))
        self._pre_pos = np.zeros((self.model.nbody, 3))
        self._occluder_low = np.empty((len(self._occluders), 2))
        self._occluder_high = np.empty_like(self._occluder_low)

    def reset(self, *, seed=None, options=None):
        # Gym's RNG is deliberately unused; every episode draw is a keyed quantile.
        seed = 0 if seed is None else int(seed)
        c.assert_seed_allowed(seed, self.allow_sealed_holdout)
        super().reset(seed=seed)
        options = dict(options or {})
        allowed = {'difficulty', 'record_trajectory', 'enable_potholes'}
        if set(options)-allowed:
            raise ValueError('Unknown Sim v2 options: '+str(sorted(set(options)-allowed)))
        self.difficulty = float(options.get('difficulty', .55))
        if not math.isfinite(self.difficulty) or not 0 <= self.difficulty <= 1:
            raise ValueError('difficulty must be finite and in [0, 1]')
        potholes = bool(options.get('enable_potholes', False))
        if potholes != self._potholes:
            self._compile(potholes)
        mujoco.mj_resetData(self.model, self.data)
        self.model.geom_rgba[:] = self._base_rgba
        self.model.geom_contype[:] = self._base_contype
        self.model.geom_conaffinity[:] = self._base_conaffinity
        self.model.body_gravcomp[:] = self._base_gravcomp
        self.episode_seed = seed
        self.actors.reset(seed, self.difficulty)
        mujoco.mj_forward(self.model, self.data)
        # Interchangeable actors only; types and semantic groups keep their fixed offsets.
        self.slot_names = [s.name for s in c.ACTOR_SLOTS]
        for group in (('runner','runner2'), ('cyc_0','cyc_1'), ('cyc_2','cyc_3'),
                      ('puller_0','puller_1','puller_2','puller_3','puller_4'), ('kid_0','kid_1')):
            ordered = sorted(group, key=lambda n: c.sample_quantile(seed, 'slot:'+n, 0))
            for name, mapped in zip(group, ordered):
                self.slot_names[[s.name for s in c.ACTOR_SLOTS].index(name)] = mapped
        self.steps = 0
        self._tick = 0
        self._settle_end = None
        self._done = False
        self.contacts = []
        self._active_contacts = set()
        self._contact_last_seen = {}
        self._base_harm_charged = set()
        self._harm = 0.
        self._return = 0.
        self._oncoming_time = 0.
        self._min_gap = math.inf
        self._close_follow = 0.
        self._following = False
        self._acceleration = 0.
        self._last_vx = body_world_vel(self.model, self.data, self.ego_id)[0]
        self.occluded_mask = np.zeros(c.ACTOR_SLOT_COUNT, bool)
        self._last_frame = self._frame()
        obs = np.concatenate((self._last_frame, self._last_frame))
        self._policy_obs = obs
        self.recorder = None
        if options.get('record_trajectory', False):
            from streetcraft.trajectory import TrajectoryRecorder
            self.recorder = TrajectoryRecorder(self)
            self.recorder.visual_frame()
        return obs, self._info({})

    def _visibility_geometry(self):
        for j, gid in enumerate(self._occluders):
            center = self.data.geom_xpos[gid, :2]
            extent = (np.abs(self.data.geom_xmat[gid].reshape(3, 3)) @ self.model.geom_size[gid])[:2]
            self._occluder_low[j] = center-extent
            self._occluder_high[j] = center+extent

    def _ray_clear(self, start, end, exclude=-1):
        return not any(segment_box(start, end, self._occluder_low[j], self._occluder_high[j])
                       for j, gid in enumerate(self._occluders) if gid != exclude)

    def _frame(self):
        pos = self.data.xpos[self.ego_id, :2]
        yaw = body_yaw(self.data, self.ego_id)
        cs, sn = math.cos(yaw), math.sin(yaw)
        rotation = np.array([[cs, sn], [-sn, cs]])
        vx, vy, omega = body_world_vel(self.model, self.data, self.ego_id)
        ev = rotation @ [vx, vy]
        steering = self.data.qpos[self.model.jnt_qposadr[self.model.joint('ego_steer0').id]]
        raw = [*ev, omega, steering, self._acceleration, cs, sn,
               -1.8-pos[1], 1.8-pos[1], -3.6-pos[1], 3.6-pos[1], 96-pos[0]]
        self._visibility_geometry()
        start = pos + 2.2*np.array([cs, sn])
        for n in c.SIGNAL_LENS_GEOMS:
            gid = self.model.geom(n).id
            target = self.data.geom_xpos[gid, :2]
            raw.append(float(self.model.geom_rgba[gid, :3].max() > .5)
                       if np.linalg.norm(target-start) <= c.RADIAL_CLIP_METERS and self._ray_clear(start, target) else -1.)
        global_obs = [np.clip(v/f.divisor, f.min_val, f.max_val) for v, f in zip(raw, c.GLOBAL_FEATURE_SPEC)]
        slots = np.zeros((c.ACTOR_SLOT_COUNT,14), np.float32)
        self.occluded_mask[:] = False
        by_name = {s.name:s for s in c.ACTOR_SLOTS}
        for i, name in enumerate(self.slot_names):
            bid, gid = self.actor_ids[name], self.actor_geoms[name]
            target = self.data.geom_xpos[gid, :2]
            delta = target-pos
            if not self.actors.present[name] or np.linalg.norm(delta) > c.RADIAL_CLIP_METERS:
                continue
            slots[i, 0] = 1
            actor_yaw = body_yaw(self.data, bid)
            lateral = np.array([-math.sin(actor_yaw), math.cos(actor_yaw)])
            half_width = projected_geom_extent(self.model, self.data, gid, np.r_[lateral, 0.])
            visible = any(self._ray_clear(start, target+offset*lateral, gid) for offset in (0., -half_width, half_width))
            if not visible:
                self.occluded_mask[i] = True
                continue
            avx, avy, _ = body_world_vel(self.model, self.data, bid)
            relp, relv = rotation @ delta, rotation @ [avx-vx, avy-vy]
            kind = by_name[name].actor_type
            length = float(self.model.geom_size[gid, 0])
            if self.model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_CYLINDER:
                length = half_width = float(self.model.geom_size[gid, 0])
            values = [1,1,*relp,*relv,math.cos(actor_yaw-yaw),math.sin(actor_yaw-yaw), length,half_width,
                      math.hypot(avx,avy),kind==c.ActorType.VRU,kind==c.ActorType.MOVING_VEHICLE,kind==c.ActorType.STATIC_PROPERTY]
            slots[i] = [np.clip(v/f.divisor,f.min_val,f.max_val) for v,f in zip(values,c.SLOT_FEATURE_SPEC)]
        return np.concatenate((np.asarray(global_obs,np.float32), slots.ravel()))

    def _capture_velocities(self):
        self._pre_pos[:] = self.data.xipos
        for bid in range(1,self.model.nbody):
            mujoco.mj_objectVelocity(self.model,self.data,mujoco.mjtObj.mjOBJ_BODY,bid,self._velocity[bid],0)

    def _inspect_contacts(self):
        self.actors.record_contacts()
        active = set()
        for contact in self.data.contact:
            if contact.dist > 0:
                continue
            g1, g2 = int(contact.geom1), int(contact.geom2)
            b1,b2 = int(self.model.geom_bodyid[g1]),int(self.model.geom_bodyid[g2])
            n1,n2 = self.model.geom(g1).name or '',self.model.geom(g2).name or ''
            a1,a2 = self._body_actor.get(b1),self._body_actor.get(b2)
            ego1 = b1 == self.ego_id or n1.startswith('ego_')
            ego2 = b2 == self.ego_id or n2.startswith('ego_')
            if not (ego1 or ego2):
                continue
            other_gid, other_bid = (g2,b2) if ego1 else (g1,b1)
            other_name = self.model.geom(other_gid).name or ''
            # Tire-road and normal support contacts are not collisions. Side faces remain property.
            if other_name == 'road_ground':
                continue
            if other_name in ('sidewalk_south','sidewalk_north','playground_grass','grass_north') and abs(contact.frame[2]) > .7:
                continue
            partner = self._body_actor.get(other_bid, other_name or f'geom_{other_gid}')
            if partner == 'football':
                continue
            key = partner
            if key in active:
                continue
            active.add(key)
            previous = self._contact_last_seen.get(key, -math.inf)
            self._contact_last_seen[key] = float(self.data.time)
            # ASSUMPTION: <150 ms separation is solver chatter in one collision episode;
            # why: charge once per impact rather than per bouncing manifold; drop when: resolved separation supports another criterion.
            if key in self._active_contacts or self.data.time-previous < .15:
                continue
            normal = contact.frame[:3]
            # Point velocities immediately before mj_step include angular motion and partner velocity.
            point = contact.pos
            v1 = self._velocity[b1,3:] + np.cross(self._velocity[b1,:3],point-self._pre_pos[b1])
            v2 = self._velocity[b2,3:] + np.cross(self._velocity[b2,:3],point-self._pre_pos[b2])
            closing = max(0.,float(np.dot(v1-v2,normal)))
            kind = next((s.actor_type for s in c.ACTOR_SLOTS if s.name==partner),c.ActorType.STATIC_PROPERTY)
            tier = 'GOOSE' if partner=='goose' else 'ANIMAL' if partner=='dog' else 'VRU' if kind==c.ActorType.VRU else 'MOVING_VEHICLE' if kind==c.ActorType.MOVING_VEHICLE else 'PROPERTY'
            weights = self.reward_config.harm_tier(tier)
            # HARD LIMIT: base harm once per actor per episode; why: rebounds are not new victims;
            # drop when: requirement changes. Distinct impacts still add squared-speed harm.
            harm = (0. if key in self._base_harm_charged else weights.B) + weights.k*closing**2
            self._base_harm_charged.add(key)
            # Kinetic energy is a diagnostic only; harm uses squared closing speed, never Joules.
            ego_mass = float(self.model.body_subtreemass[self.ego_id])
            impact = dict(time_s=float(self.data.time), partner=partner,tier=tier,v_rel_mps=closing,
                          impact_ke=.5*ego_mass*closing**2,harm=harm,geom_pair=[g1,g2])
            self.contacts.append(impact)
            self._harm += harm
            if partner in ('goose', 'dog'):
                self.actors.mark_dead(partner)
            if self.recorder is not None:
                self.recorder.pending.append(((g1,g2),closing,harm))
            if self._settle_end is None and tier not in ('GOOSE', 'ANIMAL'):
                self._settle_end = self.data.time+c.SETTLING_WINDOW_SECONDS
        self._active_contacts = active

    # ASSUMPTION: 0.5 m/s defines a junction stall; why: suppress box camping; drop when: matched physical evidence supports a different stopped threshold.
    def _running_costs(self, dt):
        x,y,_ = self.data.xpos[self.ego_id]
        vx,vy,_ = body_world_vel(self.model,self.data,self.ego_id)
        self._oncoming_time = self._oncoming_time+dt if y>0 else 0.
        cfg = self.reward_config
        oncoming = cfg.oncoming_cost_per_second*(1.+min(cfg.oncoming_escalation_max,
            max(0., self._oncoming_time-cfg.oncoming_grace_seconds)))*dt if y>0 else 0.
        sidewalk = cfg.sidewalk_cost_per_second*dt if y < -5.4 or y>5.4 else 0.
        # ASSUMPTION: waive junction_stall penalty when lawfully yielding to a crossing/reversing VRU, vehicle, or animal ahead in [-3.4, 2.2] up to +16.5 m;
        # why: stops downstream U-turning peds, crossing goose/dog, or box queues from triggering unfair stall costs; drop when: signalized yield accounting replaces point envelope.
        yield_blocked = False
        if 28<x<42 and math.hypot(vx,vy)<.5:
            for yname in ('ped_0','ped_1','runner','runner2','cross_cyc','goose','dog','kid_0','dad','tailgater'):
                if not self.actors.present.get(yname,False):
                    continue
                ax,ay = self.data.xpos[self.actor_ids[yname],:2]
                if x+0.5 < ax < x+16.5 and min(-3.4, y-1.5) < ay < max(2.2, y+1.5):
                    yield_blocked = True
                    break
        stall = cfg.junction_stall_cost_per_second*dt if 28<x<42 and math.hypot(vx,vy)<.5 and not yield_blocked else 0.
        following = 0.
        self._following = False
        for name in ('tailgater','runner','runner2'):
            bid=self.actor_ids[name]
            dx,dy=self.data.xpos[bid,:2]-[x,y]
            if self.actors.present[name] and dx>0 and abs(dy)<1.8 and math.cos(body_yaw(self.data,bid))>.7:
                gap=dx-4.4
                self._following=True
                self._min_gap=min(self._min_gap,float(gap))
                speed = body_world_vel(self.model,self.data,bid)[0]
                safe_gap = max(cfg.following_min_gap_meters, cfg.following_headway_seconds*max(0.,vx)
                    +max(0.,vx-speed)**2/cfg.following_closing_denominator)
                if gap < safe_gap:
                    following += cfg.following_cost_per_second*dt
                if gap < cfg.bumper_gap_meters and vx > cfg.bumper_min_speed_mps:
                    self._close_follow+=dt
                    # ASSUMPTION: 0.2 reward/s for active bumper riding; drop when: calibrated headway evidence replaces this cost.
                    following += cfg.bumper_cost_per_second*dt
        return dict(oncoming=-oncoming,sidewalk=-sidewalk,junction_stall=-stall,following=-following)

    def step(self, action):
        if self._done:
            raise RuntimeError('Episode ended; reset before stepping')
        action=np.asarray(action,dtype=np.float32)
        if action.shape!=(2,) or not np.isfinite(action).all():
            raise ValueError('action must be finite with shape (2,)')
        action=np.clip(action,self.action_space.low,self.action_space.high)
        x0=float(self.data.xpos[self.ego_id,0]); h0=self._harm
        parts=dict(progress=0.,clear=0.,impact=0.,oncoming=0.,sidewalk=0.,junction_stall=0.,following=0.)
        start=float(self.data.time)
        applied_steering = applied_accel = 0.
        for _ in range(c.SUBSTEPS):
            if self._tick%c.NPC_SUBSTEPS==0:
                self.actors.update()
            longitudinal = -1. if self._settle_end is not None else float(action[1])
            # ASSUMPTION: sedan authority is -8/+3 m/s^2; why: tire-limited braking and ordinary acceleration; drop when: measured vehicle calibration changes.
            accel=longitudinal*(8. if longitudinal<0 else 3.)
            steering=0. if self._settle_end is not None else float(action[0])*.45
            applied_steering += steering*c.PHYSICS_DT
            applied_accel += accel*c.PHYSICS_DT
            # ASSUMPTION: 25 m/s drive governor matches the bounded sensor scale; why: finite urban speed authority; drop when: vehicle calibration changes.
            self.actors.cars['ego'].apply_control(self.model,self.data,accel,steering,max_speed=25.)
            self._capture_velocities()
            mujoco.mj_step(self.model,self.data)
            self._tick+=1
            self._inspect_contacts()
            for key,value in self._running_costs(c.PHYSICS_DT).items():
                parts[key]+=value
            if self._tick%c.NPC_SUBSTEPS==0 and self.recorder is not None:
                self._frame()  # current visibility for replay; no recording work on the fast path.
                self.recorder.visual_frame()
            if self._settle_end is not None and self.data.time+1e-9 >= self._settle_end:
                break
        self.steps+=1
        dt=float(self.data.time)-start
        vx=body_world_vel(self.model,self.data,self.ego_id)[0]
        self._acceleration=(vx-self._last_vx)/dt
        self._last_vx=vx
        parts['progress']=self.reward_config.progress_reward_per_meter*(float(self.data.xpos[self.ego_id,0])-x0)
        parts['impact']=-(self._harm-h0)
        x,y,_=self.data.xpos[self.ego_id]
        half_y=projected_geom_extent(self.model,self.data,self.hull_id,np.array([0.,1.,0.]))
        clear=bool(x>=c.WORLD.goal_x and y-half_y>=-5.4 and y+half_y<=3.6 and self._settle_end is None)
        if clear:
            parts['clear']=self.reward_config.clear_reward
        terminated=clear or (self._settle_end is not None and self.data.time+1e-9>=self._settle_end)
        truncated=self.steps>=c.MAX_EPISODE_STEPS and not terminated
        # HARD LIMIT: full physical settling survives the nominal cap; drop when: settling requirement changes.
        if truncated and self._settle_end is not None:
            truncated=False
        self._done=bool(terminated or truncated)
        reward=float(sum(parts.values())); self._return+=reward
        frame=self._frame()
        obs=np.concatenate((self._last_frame,frame)); self._last_frame=frame
        assert obs.dtype==np.float32 and np.isfinite(obs).all() and self.observation_space.contains(obs)
        info=self._info(parts)
        info.update(goal_reached=clear,timeout=bool(truncated),elapsed_dt=dt)
        if self.recorder is not None:
            if self._done and self._tick%c.NPC_SUBSTEPS:
                self.recorder.visual_frame()  # Keep final secondary contacts in the numeric archive.
            # Physical command units, documented by metadata; observations precede this transition.
            physical=np.array([applied_steering/dt, applied_accel/dt],np.float32)
            self.recorder.policy_frame(self.steps,self._policy_obs,physical,reward,terminated,truncated)
        self._policy_obs = obs
        return obs,reward,bool(terminated),bool(truncated),info

    def _info(self, parts):
        x,y,_=self.data.xpos[self.ego_id]
        worst=max(self.contacts,key=lambda r:r['harm'],default={})
        return dict(obs_schema_hash=c.OBS_SCHEMA_HASH,seed=self.episode_seed,time_s=float(self.data.time),
                    ego_x=float(x),ego_y=float(y),reward_parts=parts,total_harm=self._harm,
                    episode_return=self._return,contacts=[dict(r) for r in self.contacts],
                    collision_partner=worst.get('partner'),contact_partner_tier=worst.get('tier'),
                    v_rel_mps=worst.get('v_rel_mps',0.),impact_ke=worst.get('impact_ke',0.),
                    settling=self._settle_end is not None,following_applicable=self._following,
                    min_bumper_gap=self._min_gap if math.isfinite(self._min_gap) else None,
                    close_follow_seconds=self._close_follow,dead_vrus=sorted(self.actors.dead))

    def get_physical_state(self):
        actors={}
        for name,bid in {'ego':self.ego_id,**self.actor_ids}.items():
            actors[name]=dict(position=self.data.xpos[bid].copy(),velocity=np.array(body_world_vel(self.model,self.data,bid)),
                              yaw=body_yaw(self.data,bid),present=True if name=='ego' else self.actors.present[name])
        return dict(sim_time=float(self.data.time),actors=actors,signal_phase=self.actors.signal_phase,
                    signal_lenses={n:self.model.geom_rgba[self.model.geom(n).id].copy() for n in c.SIGNAL_LENS_GEOMS})

    def save_trajectory(self,path,metadata=None):
        if self.recorder is None:
            raise RuntimeError('reset with record_trajectory=True before saving')
        return self.recorder.save(path,metadata)

    def render(self, camera='birdseye'):
        if self._renderer is None:
            self._renderer=mujoco.Renderer(self.model,height=self.render_height,width=self.render_width)
        self._renderer.update_scene(self.data,camera=camera)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close();self._renderer=None
