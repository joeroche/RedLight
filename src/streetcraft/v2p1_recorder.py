"""Opt-in 250/500 Hz numeric trajectory recorder, independent of controllers."""
from dataclasses import asdict
import json
from pathlib import Path
import mujoco
import numpy as np
from streetcraft import v2p1_contract as c
from streetcraft.trajectory import EVENT_NAMES as V2_EVENTS, DAD_STATES
from streetcraft.v2p1_scene import VRU_BODY_NAMES
from streetcraft.actors import WHEEL_RADIUS, BASE_WHEEL_DAMPING

EVENT_NAMES = V2_EVENTS + ('play_ball',)


class V2p1Recorder:
    def __init__(self, env):
        self.env = env
        self.frames = []
        self.policy = []
        self.pending_ego, self.pending_npc = [], []
        self.ego_contacts, self.npc_contacts = [], []
        self.ego_offsets, self.npc_offsets = [0], [0]
        self.limb_ids = [env.model.body(n).id for n in VRU_BODY_NAMES]
        self.tire_ids = [env.model.geom(f'ego_tire{i}').id for i in range(4)]
        self.wheel_q = [int(env.model.jnt_qposadr[env.model.joint(f'ego_wheel{i}').id]) for i in range(4)]
        self.wheel_b = [int(env.model.geom_bodyid[gid]) for gid in self.tire_ids]
        self.last_ego_count = self.last_npc_count = 0

    def visual_frame(self):
        e, model, data = self.env, self.env.model, self.env.data
        ego = e.actors.cars['ego']
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, e.ego_id, velocity, 0)
        wheel_omega = data.qvel[list(ego.wheel_dofs)].copy()
        on_ground = np.zeros(4, bool)
        for contact in data.contact:
            if contact.dist > 0.:
                continue
            pair = (int(contact.geom1), int(contact.geom2))
            for i, gid in enumerate(self.tire_ids):
                if gid in pair:
                    other = pair[1] if pair[0] == gid else pair[0]
                    name = model.geom(other).name or ''
                    on_ground[i] |= name == 'road_ground' or (name.startswith(('sidewalk', 'grass')) and abs(contact.frame[2]) > .7)
        slip = np.zeros(4)
        for i, bid in enumerate(self.wheel_b):
            v = np.zeros(6)
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, bid, v, 0)
            # Wheel spin rotates its local X/Z; derive forward from axle and world up.
            axle = data.xmat[bid].reshape(3, 3)[:, 1]
            forward = np.cross(axle, [0., 0., 1.])
            norm = np.linalg.norm(forward)
            forward = forward/norm if norm else np.array([1., 0., 0.])
            lateral = np.cross([0., 0., 1.], forward)
            slip[i] = np.hypot(np.dot(v[3:], forward)-WHEEL_RADIUS*wheel_omega[i], np.dot(v[3:], lateral))
        brake = float(np.clip(-e._physical_action[1]/8., 0., 1.))
        force_n = sum(max(0., model.dof_damping[d]-BASE_WHEEL_DAMPING)*abs(data.qvel[d])/WHEEL_RADIUS for d in ego.wheel_dofs)
        events = []
        for name in EVENT_NAMES:
            value = e.actors.event_flags.get(name, 0.)
            events.append(float(DAD_STATES.index(value)) if name == 'dad_state' else float(value))
        self.frames.append(dict(
            time_hi=float(data.time), qpos_hi=data.qpos.copy(), qvel_hi=data.qvel.copy(),
            ego_pos=data.xpos[e.ego_id].copy(), ego_quat=data.xquat[e.ego_id].copy(), ego_vel=velocity,
            ego_steer_angles=data.qpos[list(ego.steer_qpos_adrs)].copy(),
            ego_wheel_angles=data.qpos[self.wheel_q].copy(), ego_wheel_omega=wheel_omega,
            ego_wheel_contact=on_ground, ego_wheel_slip=slip,
            ego_brake_force=brake, ego_brake_force_n=force_n,
            vru_limb_poses=np.c_[data.xpos[self.limb_ids], data.xquat[self.limb_ids]],
            actor_present=[e.actors.present[s.name] for s in c.ACTOR_SLOTS],
            occluded_mask=e.occluded_mask.copy(),
            signal_lenses=[float(model.geom_rgba[model.geom(n).id, :3].max() > .5) for n in c.SIGNAL_LENS_GEOMS],
            van_hazards=model.geom_rgba[e.hazard_ids].copy(), brake_lights=model.geom_rgba[e.brake_ids].copy(),
            event_flags=events, geom_rgba=model.geom_rgba.copy()))
        self.ego_contacts.extend(self.pending_ego)
        self.npc_contacts.extend(self.pending_npc)
        self.pending_ego.clear(); self.pending_npc.clear()
        self.ego_offsets.append(len(self.ego_contacts)); self.npc_offsets.append(len(self.npc_contacts))

    def policy_frame(self, step, obs, action, physical, reward, terminated, truncated):
        self.policy.append(dict(time_20hz=float(self.env.data.time), policy_step=step,
                                observations=obs.copy(), actions=action.copy(), physical_actions=physical.copy(),
                                rewards=reward, terminated=terminated, truncated=truncated))

    def save(self, path, metadata=None):
        e = self.env
        metadata = dict(metadata or {})
        # Simulator-owned facts override caller labels; controller provenance is set before collection.
        metadata.update(controller_provenance=e.controller_provenance, scenario=e.scenario, source_digest=c.source_digest(),
                        reward_config=asdict(e.reward_config), enable_potholes=e._potholes,
                        mocap_pos=e.data.mocap_pos.tolist(), mocap_quat=e.data.mocap_quat.tolist(),
                        slot_names=e.slot_names, vru_body_names=list(VRU_BODY_NAMES),
                        min_clearance_m=e._info({})['min_clearance_m'], recovery_ticks=e._recovery_ticks,
                        ego_harm=e._harm, npc_collision_count=len(e.npc_contacts),
                        outcome='goal_reached' if e._recovery_ticks >= c.REQUIRED_RECOVERY_TICKS else 'collision' if e._settle_end is not None else 'timeout' if e._done else 'in_progress',
                        geom_contype=e.model.geom_contype.tolist(), geom_conaffinity=e.model.geom_conaffinity.tolist(),
                        policy_observation='pre-action', action_units='normalized [-1,1]',
                        physical_action_units=['steer rad', 'acceleration m/s^2'],
                        min_clearance_definition='minimum signed ego_hull to kid_0_hull distance at 500 Hz',
                        ego_vel_order='world angular xyz, world linear xyz',
                        brake_force_n_definition='estimated sum of wheel viscous braking torque / tire radius')
        arrays = dict(schema_version=np.array(c.TRAJ_SCHEMA_VERSION), obs_schema_hash=np.array(c.OBS_SCHEMA_HASH),
                      seed=np.array(e.episode_seed, np.int64), difficulty=np.array(e.difficulty, np.float64),
                      capture_hz=np.array(e.capture_hz, np.int32), metadata_json=np.array(json.dumps(metadata, sort_keys=True, allow_nan=False)),
                      vru_body_names=np.array(VRU_BODY_NAMES), actor_ids=np.array([s.name for s in c.ACTOR_SLOTS]),
                      actor_types=np.array([s.actor_type.value for s in c.ACTOR_SLOTS]),
                      event_flag_names=np.array(EVENT_NAMES), dad_state_names=np.array(DAD_STATES), slot_names=np.array(e.slot_names))
        for name in self.frames[0]:
            dtype = np.float64 if name in ('time_hi', 'qpos_hi', 'qvel_hi') else bool if name in ('actor_present', 'occluded_mask', 'ego_wheel_contact') else np.float32
            arrays[name] = np.asarray([row[name] for row in self.frames], dtype=dtype)
        shapes = dict(observations=(c.OBS_DIM,), actions=(2,), physical_actions=(2,))
        for name in c.TRAJ_20HZ_KEYS:
            dtype = bool if name in ('terminated', 'truncated') else np.int32 if name == 'policy_step' else np.float32 if name in shapes else np.float64
            arrays[name] = np.asarray([row[name] for row in self.policy], dtype=dtype).reshape((len(self.policy),)+shapes.get(name, ()))
        for prefix, rows, offsets in (('ego', self.ego_contacts, self.ego_offsets), ('npc', self.npc_contacts, self.npc_offsets)):
            arrays[prefix+'_contact_offsets'] = np.array(offsets, np.int64)
            arrays[prefix+'_contact_pairs'] = np.asarray([r['geom_pair'] for r in rows], np.int32).reshape(-1, 2)
            arrays[prefix+'_contact_v_rel'] = np.asarray([r['v_rel_mps'] for r in rows], np.float64)
            if prefix == 'ego':
                arrays['ego_contact_harm'] = np.asarray([r['harm'] for r in rows], np.float64)
                arrays['ego_contact_severity'] = np.asarray([r['severity'] for r in rows], dtype='U16')
        arrays.update(qpos=arrays['qpos_hi'], qvel=arrays['qvel_hi'], sim_time=arrays['time_hi'], actor_type=arrays['actor_types'])
        assert set(c.TRAJ_REQUIRED_KEYS).issubset(arrays)
        assert all(a.dtype.kind != 'O' for a in arrays.values())
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)
        return path
