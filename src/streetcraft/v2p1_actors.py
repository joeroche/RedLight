"""V2.1 scenario controllers and explicit simulation-proxy injury states."""
import math
import mujoco
import numpy as np
from streetcraft.actors import V2Actors, body_world_vel, body_yaw, wrap_angle
from streetcraft import v2p1_contract as c
from streetcraft.v2p1_scene import CYCLISTS, HUMAN_HEIGHTS, LIMB_PARTS


class V2p1Actors(V2Actors):
    def __init__(self, model, data):
        super().__init__(model, data)
        self.scenario = 'living_street'
        self.catch_lead = False
        self.gauntlet = False
        self.incapacitated = set()
        self.stagger_until = {}
        self._act_gain = model.actuator_gainprm.copy()
        self._act_bias = model.actuator_biasprm.copy()
        self._limb_q = {n: int(model.jnt_qposadr[model.joint(n+'_joint').id])
                        for n in (f'{actor}_{part}' for actor in HUMAN_HEIGHTS for part in LIMB_PARTS)}

    def reset(self, seed, difficulty):
        self.incapacitated.clear()
        self.stagger_until.clear()
        self.model.actuator_gainprm[:] = self._act_gain
        self.model.actuator_biasprm[:] = self._act_bias
        super().reset(seed, difficulty)
        self.present.update({n: n != 'parked_occ' or self.scenario == 'parked_car_occlusion' for n in c.PARKED_SLOT_NAMES})
        self._showcase_trigger = None
        self._showcase_launch = None
        self._grab_time = None
        self._last_toss = -1
        self._throw_phase = 0.0
        self._cyc0_tripped = False
        self.event_flags.update(play_ball=True, ped_uturn_active=False)
        if self.scenario != 'living_street':
            active = {
                'dad_kid_dartout': {'kid_0', 'kid_1', 'dad', 'football'},
                'ball_fakeout': {'kid_0', 'kid_1', 'dad', 'football'},
                'parked_car_occlusion': {'kid_0', 'kid_1', 'dad', 'football'},
                'merging_shoulder_car': {'puller_1'},
                'construction_dog_bolt': {'construction', 'dog'},
                'white_goose_crossing': {'goose'},
                'crosswalk_uturn': {'ped_0', 'ped_1'},
            }[self.scenario]
            if self.gauntlet and self.scenario == 'parked_car_occlusion':
                active = set(active) | {'cyc_0', 'tailgater', 'oncoming', 'puller_1', 'goose'}
            for slot in c.ACTOR_SLOTS[:26]:
                self.present[slot.name] = slot.name in active
            if self.scenario in ('dad_kid_dartout', 'ball_fakeout', 'parked_car_occlusion'):
                if self.catch_lead:
                    self._homes.update(kid_0=np.array([57.4, -6.55]), kid_1=np.array([59.2, -7.75]), dad=np.array([56.6, -6.85]))
                    self._place_free('kid_0', *self._homes['kid_0'], .10, -0.55)
                    self._place_free('kid_1', *self._homes['kid_1'], .10, 2.60)
                    self._place_free('dad', *self._homes['dad'], .10, 0.12)
                    self._place_free('football', 58.85, -7.50, .88, 0.)
                else:
                    self._homes.update(kid_0=np.array([57.5, -6.55]), kid_1=np.array([58.0, -7.5]), dad=np.array([56.7, -6.65]))
                    for name in ('kid_0', 'kid_1', 'dad'):
                        self._place_free(name, *self._homes[name], .10, math.pi/2)
                    self._place_free('football', 58.0, -6.95, .85, 0.)
                self._ball_holder = 'kid_1'
                self._overthrow = self.scenario != 'ball_fakeout'
                if self.gauntlet and self.scenario == 'parked_car_occlusion':
                    # ASSUMPTION: continuous showcase gauntlet chains upstream bike tip, close tailgater, kid dart-out,
                    # oncoming squeeze, merging shoulder puller_1, and downstream goose along one uninterrupted corridor;
                    # why: 3rd-person replay reveals the hidden tailgater and multi-stage attrition after focused Beat 1-2 POVs;
                    # drop when: trained full-block living_street checkpoints replace scripted showcase staging.
                    self._signal_durations = (14.0, 1.8, 0.7, 5.8, 1.8, 0.7)
                    self._set_signals(0.0)
                    self._tail_speed = 11.8
                    self._tail_headway = 0.44
                    self._tail_braking = 6.2
                    self._tail_reaction = 0.28
                    self._oncoming_speed = 10.0
                    self._oncoming_reaction = 0.22
                    self.cars['oncoming'].reset_state(self.model, self.data, 148.0, 1.8, math.pi, 10.0)
                    self._place_free('cyc_0', 10.2, -2.65, self._surface_height(10.2, -2.65), 0.08, 2.6, 0.25)
                    bx, by = 73.5, -4.46
                    self._puller_bay_pose['puller_1'] = (bx, by, -1)
                    self.cars['puller_1'].reset_state(self.model, self.data, bx, by, 0., 0.)
                    self._puller_plans['puller_1'] = dict(active=True, bay_x=bx, bay_y=by, yaw=0., dir=1.,
                        target_lane=-1.8, role='ahead_swerve', speed=2.4, merging=False, triggered_at=-1.)
                    self._goose_home = np.array([96.5, -4.85])
                    self._goose_target_y = -2.65
                    self._goose_speed, self._goose_linger = 3.2, 2.8
                    self._place_free('goose', 96.5, -4.85, 0., math.pi/2)
            # ASSUMPTION: preset intent and speeds are public diagnostic parameters;
            # why: each named preset must exhibit its named hazard, independently of optional base draws;
            # drop when: matched scenario traces support different timing or geometry.
            if self.scenario == 'merging_shoulder_car':
                bx, by, _ = self._puller_bay_pose['puller_1']
                self.cars['puller_1'].reset_state(self.model, self.data, bx, by, 0., 0.)
                self._puller_plans['puller_1'] = dict(active=True, bay_x=bx, bay_y=by, yaw=0., dir=1.,
                    target_lane=-1.8, role='ahead_swerve', speed=10., merging=False, triggered_at=-1.)
            if self.scenario == 'crosswalk_uturn':
                self._ped_plans['ped_0']['turnaround'] = True
                self._ped_plans['ped_0']['turn_y'] = .2
                self._place_free('ped_0', self._ped_x, 4.95, 0., -math.pi/2)
                self._place_free('ped_1', 26.5, 4.3, 0., -math.pi/2)
            if self.scenario == 'white_goose_crossing':
                self._goose_home = np.array([73., -4.9])
                self._goose_target_y = 1.2
                self._goose_speed, self._goose_linger = 3.8, 2.
                self._place_free('goose', 73., -4.9, 0., math.pi/2)
            if self.scenario == 'construction_dog_bolt':
                self._dog_home = np.array([self._const_x-4., -4.2])
                self._dog_bolts = True
                self._dog_target_y = -.8
                self._dog_speed, self._dog_linger = 4.4, 1.2
                self._place_free('dog', *self._dog_home, 0., math.pi/2)
                self.data.mocap_pos[0] = [self._const_x, -4.46, 0.]
                self.event_flags['construction_active'] = True
        for name, (geom, contype, conaffinity) in self._optional_hulls.items():
            self.model.geom_contype[geom] = contype if self.present[name] else 0
            self.model.geom_conaffinity[geom] = conaffinity if self.present[name] else 0
        # HARD LIMIT: absent actors have no render or contact geometry;
        # why: actor_present must match physics and replay; drop when: requirement changes.
        hidden_geoms = []
        for slot in c.ACTOR_SLOTS:
            if not self.present[slot.name]:
                root = self.model.body(slot.body).id
                for gid in range(self.model.ngeom):
                    bid = int(self.model.geom_bodyid[gid])
                    while bid and bid != root:
                        bid = int(self.model.body_parentid[bid])
                    if bid == root:
                        hidden_geoms.append(gid)
                        self.model.geom_contype[gid] = self.model.geom_conaffinity[gid] = 0
                        self.model.geom_rgba[gid, 3] = 0.
                if slot.name in self._free:
                    self._place_free(slot.name, -90., -60., 0., 0.)
                elif slot.name in self.cars:
                    self.cars[slot.name].reset_state(self.model, self.data, -90., 60., 0., 0.)
        self._hidden_geoms = np.asarray(hidden_geoms, dtype=np.int32)
        mujoco.mj_forward(self.model, self.data)

    def mark_dead(self, name):
        super().mark_dead(name)
        if name not in self.dead:
            return
        actor = self._free[name]
        for bid in range(self.model.nbody):
            ancestor = bid
            while ancestor and ancestor != actor.body_id:
                ancestor = int(self.model.body_parentid[ancestor])
            if ancestor == actor.body_id:
                self.model.body_gravcomp[bid] = 0.
        if name in self._cycler_acts:
            ids = list(self._cycler_acts[name])
            self.model.actuator_gainprm[ids] = 0.
            self.model.actuator_biasprm[ids] = 0.

    def record_contacts(self):
        """The environment owns all-pairs 500 Hz severity accounting, without binary death."""

    def apply_impact(self, name, speed):
        """Velocity-tiered simulation proxy; moderate is disabled, severe is fatal."""
        severity = c.vru_severity(speed)
        if name in self.dead or not self.present.get(name, False):
            return severity
        if severity == 'vru_minor':
            # ASSUMPTION: 0.35 s stagger; why: a graze has a brief visible response;
            # drop when: measured VRU response evidence supplies a better duration.
            self.stagger_until[name] = float(self.data.time)+.35
        else:
            self.incapacitated.add(name)
            if severity == 'vru_severe':
                self.mark_dead(name)
            if name in ('dad', 'kid_0'):
                self._dad_latched = False
                self.event_flags['dad_grab'] = False
            actor = self._free[name]
            self.data.xfrc_applied[actor.body_id] = 0.
            # Disable gravity compensation on every child too: no post-impact hovering.
            for bid in range(self.model.nbody):
                ancestor = bid
                while ancestor and ancestor != actor.body_id:
                    ancestor = int(self.model.body_parentid[ancestor])
                if ancestor == actor.body_id:
                    self.model.body_gravcomp[bid] = 0.
            if name in self._cycler_acts:
                ids = list(self._cycler_acts[name])
                self.data.ctrl[ids] = 0.
                self.model.actuator_gainprm[ids] = 0.
                self.model.actuator_biasprm[ids] = 0.
        return severity

    def _upright_motion(self, name, vx, vy, yaw, acceleration, lean=0.):
        if name in self.incapacitated or name in self.dead or not self.present.get(name, True):
            self.data.xfrc_applied[self._free[name].body_id] = 0.
            return
        if self.stagger_until.get(name, 0.) > self.data.time:
            vx, vy = .35*vx, .35*vy
        super()._upright_motion(name, vx, vy, yaw, acceleration, lean)
        actor = self._free[name]
        wrench = self.data.xfrc_applied[actor.body_id]
        up = self.data.xmat[actor.body_id].reshape(3, 3)[:, 2]
        omega = self.data.xmat[actor.body_id].reshape(3, 3) @ self.data.qvel[actor.dof+3:actor.dof+6]
        # ASSUMPTION: stance gains hold free-root humans upright while limbs animate;
        # why: living pedestrians must not tip or hop under normal walking forces;
        # drop when: load-bearing stance replaces this controller.
        wrench[3:5] = actor.mass*(np.array([up[1], -up[0]])*18. - 4.*omega[:2])
        if name in CYCLISTS:
            wrench[2] = 0.  # HARD LIMIT: tire contact supports weight; why: no hover force; drop when: requirement changes.
        elif name == 'kid_0' and self._dad_latched:
            z = self.data.qpos[actor.qpos+2]
            vz = self.data.qvel[actor.dof+2]
            # ASSUMPTION: 16 cm carry lift; why: expose the physical grab state;
            # drop when: articulated hand constraints provide the lift.
            wrench[2] = actor.mass*(70.*(.16-z)-16.*vz)

    # ASSUMPTION: speed-scaled sub-radian limb swing is cosmetic articulation;
    # why: expose stride and reach without adding root hopping; drop when: articulated gait is physically controlled.
    def _animate_limbs(self, time):
        for name in HUMAN_HEIGHTS:
            if not self.present[name] or name in self.dead or name in self.incapacitated:
                continue
            a = self._free[name]
            speed = float(np.linalg.norm(self.data.qvel[a.dof:a.dof+2]))
            swing = min(.55, .14*speed)*math.sin(time*(5.+speed))
            reaching = name == 'dad' and self.event_flags['dad_state'] in ('sprint', 'look_back', 'escort')
            for side, sign in (('l', 1), ('r', -1)):
                targets = {f'upper_arm_{side}': -1.05 if reaching else -sign*swing,
                           f'forearm_{side}': -.65 if reaching else -.15-abs(swing)*.3,
                           f'thigh_{side}': sign*swing, f'shin_{side}': max(0., -sign*swing)*.7}
                for part, angle in targets.items():
                    q = self._limb_q[f'{name}_{part}']
                    self.data.qpos[q] = angle
                    dof = self.model.jnt_dofadr[self.model.joint(f'{name}_{part}_joint').id]
                    self.data.qvel[dof] = 0.

    def _passive_vrus(self):
        for name in self.dead | self.incapacitated:
            self.data.xfrc_applied[self._free[name].body_id] = 0.
            if name in self._cycler_acts:
                self.data.ctrl[list(self._cycler_acts[name])] = 0.

    def _showcase_family(self, time):
        ego_x = float(self.data.xpos[self.cars['ego'].body_id, 0])
        ball = self._free['football']
        kid0 = self._free['kid_0']
        kid1 = self._free['kid_1']
        dad = self._free['dad']
        kp = self.data.qpos[kid0.qpos:kid0.qpos+2]
        k1p = self.data.qpos[kid1.qpos:kid1.qpos+2]
        dp = self.data.qpos[dad.qpos:dad.qpos+2]
        bp = self.data.qpos[ball.qpos:ball.qpos+3]
        bv = self.data.qvel[ball.dof:ball.dof+3]

        self.data.xfrc_applied[ball.body_id] = 0.
        if self._showcase_launch is None:
            if not self.catch_lead:
                if ego_x >= 35.:
                    self._showcase_launch = time
                    self._ball_holder = None
                    # ASSUMPTION: visible overthrow/fakeout impulses; why: shared showcase cue;
                    # drop when: matched public trajectories support a different throw.
                    self.data.qvel[ball.dof:ball.dof+3] = [.3, 7.5 if self._overthrow else .35, 4. if self._overthrow else 2.]
                else:
                    self.data.xfrc_applied[ball.body_id, :3] = ball.mass*(110.*(np.array([58.0, -6.95, .85])-bp)-21.*bv-[0, 0, self.model.opt.gravity[2]])
            else:
                # Physical catch back-and-forth (~1.30 s cycle -> kid_1 catches pass #4 at t=5.05 s, launches on ego_x >= 35)
                cycle = 1.30
                idx = int(time // cycle)
                phase = time % cycle
                sender = kid1 if idx % 2 == 0 else kid0
                receiver = kid0 if idx % 2 == 0 else kid1
                sp = self.data.qpos[sender.qpos:sender.qpos+2]
                rp = self.data.qpos[receiver.qpos:receiver.qpos+2]
                if time >= 5.05 and ego_x >= 35.:
                    self._showcase_launch = time
                    self._ball_holder = None
                    # ASSUMPTION: long overthrow arcing from kid_1 through the yard gate onto the road;
                    # why: triggers kid dart-out after ~5+ s of catch play without fence collision; drop when: real throw logs replace it.
                    if self._overthrow:
                        # ASSUMPTION: softer street throw in gauntlet keeps settled ball inside the eastbound lane (< 0 m);
                        # why: prevents passing westbound oncoming cars from needlessly stepping on the stationary prop at t=11 s;
                        # drop when: pedestrian/oncoming prop avoidance replaces throw range.
                        self.data.qvel[ball.dof:ball.dof+3] = ([-0.65, 6.75, 3.65] if self.gauntlet else [-0.65, 7.55, 4.10])
                    else:
                        self.data.qvel[ball.dof:ball.dof+3] = [-0.4, 0.4, 2.0]
                elif idx >= 4 or phase < 0.25:
                    target_owner = k1p if idx >= 4 else sp
                    other_kid = kp if idx >= 4 else rp
                    hold_dir = (other_kid - target_owner) / max(1e-3, float(np.linalg.norm(other_kid - target_owner)))
                    target = np.array([target_owner[0] + hold_dir[0]*0.46, target_owner[1] + hold_dir[1]*0.46, 0.88])
                    self.data.xfrc_applied[ball.body_id, :3] = ball.mass*(110.*(target-bp)-21.*bv-[0, 0, self.model.opt.gravity[2]])
                    self._ball_holder = 'kid_1' if (idx >= 4 or idx % 2 == 0) else 'kid_0'
                elif phase < 0.98:
                    if self._last_toss != idx:
                        self._last_toss = idx
                        self._ball_holder = None
                        t_air = 0.73
                        rec_dir = (sp - rp) / max(1e-3, float(np.linalg.norm(sp - rp)))
                        dest = np.array([rp[0] + rec_dir[0]*0.46, rp[1] + rec_dir[1]*0.46, 0.90])
                        g = abs(float(self.model.opt.gravity[2]))
                        self.data.qvel[ball.dof:ball.dof+3] = [
                            (dest[0] - bp[0]) / t_air,
                            (dest[1] - bp[1]) / t_air,
                            (dest[2] - bp[2]) / t_air + 0.5 * g * t_air,
                        ]
                else:
                    rec_dir = (sp - rp) / max(1e-3, float(np.linalg.norm(sp - rp)))
                    target = np.array([rp[0] + rec_dir[0]*0.46, rp[1] + rec_dir[1]*0.46, 0.88])
                    self.data.xfrc_applied[ball.body_id, :3] = ball.mass*(110.*(target-bp)-21.*bv-[0, 0, self.model.opt.gravity[2]])
                    self._ball_holder = 'kid_0' if idx % 2 == 0 else 'kid_1'
                self._throw_phase = phase

        if self._overthrow and self._showcase_trigger is None and bp[1] >= -5.6:
            self._showcase_trigger = time
            self.event_flags['ball_crossed_curb'] = True
        elapsed = -1. if self._showcase_trigger is None else time-self._showcase_trigger
        self.event_flags['dad_state'] = 'idle' if elapsed < 0 else 'reacting'
        if elapsed >= 0.:
            self._walk('kid_0', (57.5, -1.65), 4.2, acceleration=8.)
        else:
            self._walk('kid_0', self._homes['kid_0'], 0., face=(k1p if self.catch_lead else None))
        # ASSUMPTION: 0.35 s parental reaction; why: Wave 0 specifies 0.30–0.45 s;
        # drop when: measured public reaction evidence changes the showcase specification.
        if elapsed >= .35 and not self._dad_latched:
            self.event_flags['dad_state'] = 'sprint'
            self._walk('dad', kp, 5.8, acceleration=10.)
            if np.linalg.norm(dp-kp) < .72 and kp[1] > -3.35 and not ({'dad', 'kid_0'} & (self.dead | self.incapacitated)):
                self._dad_latched = True
                self._grab_time = time
        elif not self._dad_latched:
            self._walk('dad', self._homes['dad'], 0., face=(bp[:2] if self.catch_lead else None))
        if self._dad_latched:
            self.event_flags['dad_state'] = 'look_back' if time-self._grab_time < .35 else 'escort'
            self._walk('dad', (57.5, -6.8), 3.8, acceleration=8.)
            target = dp + np.array([.48, -.34])
            dv = self.data.qvel[dad.dof:dad.dof+2]
            velocity = dv+4.*(target-kp)
            self._upright_motion('kid_0', *velocity, body_yaw(self.data, dad.body_id), 10.)
        self._walk('kid_1', self._homes['kid_1'], 0., face=kp)
        self.event_flags['dad_grab'] = self._dad_latched
        self.event_flags['dad_yell'] = self.event_flags['dad_state'] in ('sprint', 'look_back')
        self.event_flags['play_ball'] = self._showcase_trigger is None

    def _step_gauntlet(self, time):
        ego = self.cars['ego']
        ex, ey = self.data.xpos[ego.body_id, :2]
        # Stage 1: cyc_0 weaves inward across right lane ahead of ego and physically crashes on MuJoCo tires/hull.
        if 'cyc_0' not in self.dead:
            cyc = self._free['cyc_0']
            cx, cy = self.data.qpos[cyc.qpos:cyc.qpos+2]
            if time >= 1.25 and not self._cyc0_tripped:
                self._cyc0_tripped = True
                self.apply_impact('cyc_0', 8.5)
                self.data.qvel[cyc.dof+3:cyc.dof+5] = [2.35, 0.35]
            elif not self._cyc0_tripped:
                lateral = max(-2.25, min(2.25, 2.8 * (-1.70 - float(cy))))
                self._ride('cyc_0', time, 2.5, lateral, 0.22 * math.sin(8.5 * time))
        self.event_flags['cyc0_tripped'] = bool(self._cyc0_tripped)

        # Stage 2-4 traffic: drive tailgater (dodging fallen cyc_0 cleanly so it stays behind ego) and oncoming + puller_1 + goose.
        self._step_main_traffic(time)
        tail = self.cars['tailgater']
        tx, ty = self.data.xpos[tail.body_id, :2]
        ex_gap = float(ex) - float(tx) - 4.4
        ego_vx = body_world_vel(self.model, self.data, ego.body_id)[0]
        if self._cyc0_tripped and -2.0 < float(tx) < 25.0 and ex_gap > 2.2:
            # Steer tailgater slightly left around fallen cyc_0 while still honoring bumper gap to ego.
            pass_lane = -0.25 if 9.0 < float(tx) < 22.0 else -1.8
            tail_spd = min(self._tail_speed, max(0.0, ego_vx + 0.8 * (ex_gap - 4.2)))
            self._drive('tailgater', tail_spd, pass_lane, 0.0, brake_limit=self._tail_braking, accel_cap=4.0)
        elif self._cyc0_tripped and 44.0 < float(tx) < 70.0 and ex_gap > 4.2 and self._dad_latched:
            # Keep tailgater closing smoothly once Dad clears kid_0 off the lane so it remains visible downstream.
            tail_spd = min(self._tail_speed, max(8.5, ego_vx + 0.9 * (ex_gap - 4.5)))
            self._drive('tailgater', tail_spd, -1.8, 0.0, brake_limit=self._tail_braking, accel_cap=4.5)
        px, py = self.data.xpos[self.cars['puller_1'].body_id, :2]
        p_gap = float(px) - float(tx) - 4.4
        if float(py) > -3.5 and 0.0 < p_gap < 28.0:
            p_vx = body_world_vel(self.model, self.data, self.cars['puller_1'].body_id)[0]
            safe_pull = max(0.0, p_vx + self._stop_speed(p_gap - 3.5, 5.0))
            self._drive('tailgater', min(safe_pull, self._tail_speed), -1.8, 0.0,
                        brake_limit=self._tail_braking, accel_cap=self._tail_braking)
        self._step_pullers(time)
        self._step_goose(time)

    def update(self):
        if self.scenario == 'living_street':
            super().update()
        else:
            time = float(self.data.time)
            self._set_signals(time)
            if self.scenario in ('dad_kid_dartout', 'ball_fakeout', 'parked_car_occlusion'):
                self._showcase_family(time)
                if self.gauntlet:
                    self._step_gauntlet(time)
            elif self.scenario == 'merging_shoulder_car':
                self._step_pullers(time)
            elif self.scenario == 'construction_dog_bolt':
                self._step_dog(time)
            elif self.scenario == 'white_goose_crossing':
                self._step_goose(time)
            elif self.scenario == 'crosswalk_uturn':
                self._step_pedestrians()
                self.event_flags['ped_uturn_active'] = bool(self.event_flags.get('ped_uturn', {}).get('active'))
            self._passive_vrus()
            self._record_ego_skid()
            self._set_lamps(time)
        self._animate_limbs(float(self.data.time))
        # Lamp updates must not reveal geometry belonging to absent actors.
        self.model.geom_rgba[self._hidden_geoms, 3] = 0.
