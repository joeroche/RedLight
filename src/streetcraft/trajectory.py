"""Opt-in numeric Sim v2 archives. Replay never advances the simulation."""
from pathlib import Path
import json
from dataclasses import asdict
import numpy as np
from streetcraft import v2_contract as c

DAD_STATES = ('idle', 'reacting', 'sprint', 'look_back', 'escort', 'returned', 'dead')

EVENT_NAMES = ('horn_active', 'high_beam_active', 'skid_intensity', 'van_hazard_on',
               'dad_state', 'ball_crossed_curb', 'cyclist_telegraphing', 'goose_quack',
               'honk_mask', 'construction_active', 'dog_bark', 'dad_grab',
               'dad_yell', 'ped_uturn_active', 'npc_honk')


class TrajectoryRecorder:
    def __init__(self, env):
        self.env = env
        self.visual = []
        self.policy = []
        self.contacts = []
        self.offsets = [0]
        self.pending = []

    def visual_frame(self):
        e = self.env
        lenses = [float(e.model.geom_rgba[e.model.geom(n).id, :3].max() > .5)
                  for n in c.SIGNAL_LENS_GEOMS]
        self.visual.append((float(e.data.time), e.data.qpos.copy(), e.data.qvel.copy(),
                            e.model.geom_rgba.copy(), e.occluded_mask.copy(),
                            [float(DAD_STATES.index(e.actors.event_flags[n])) if n == 'dad_state' else float(e.actors.event_flags.get(n, 0)) for n in EVENT_NAMES],
                            [e.actors.present[s.name] for s in c.ACTOR_SLOTS], lenses,
                            e.model.geom_rgba[e.hazard_ids, :].copy(),
                            e.model.geom_rgba[e.brake_ids, :].copy()))
        self.contacts.extend(self.pending)
        self.pending.clear()
        self.offsets.append(len(self.contacts))

    def policy_frame(self, step, obs, action, reward, terminated, truncated):
        self.policy.append((float(self.env.data.time), step, obs.copy(), action.copy(),
                            reward, terminated, truncated))

    def save(self, path, metadata=None):
        """Only numeric and Unicode arrays; no object dtype or pickle payloads."""
        e = self.env
        v, p = self.visual, self.policy
        def column(rows, i, dtype, shape=()):
            return np.asarray([r[i] for r in rows], dtype=dtype).reshape((len(rows),) + shape)
        metadata = dict(metadata or {})
        metadata.update(reward_config=asdict(e.reward_config), enable_potholes=e._potholes, mocap_pos=e.data.mocap_pos.tolist(),
                        mocap_quat=e.data.mocap_quat.tolist(), geom_contype=e.model.geom_contype.tolist(),
                        geom_conaffinity=e.model.geom_conaffinity.tolist(),
                        action_units=['steering rad', 'commanded acceleration m/s^2'],
                        policy_observation='pre-action', visual_actor_order='ACTOR_SLOTS',
                        mask_order='slot_names')
        arrays = dict(schema_version=np.array(c.TRAJ_SCHEMA_VERSION),
                      obs_schema_hash=np.array(c.OBS_SCHEMA_HASH), seed=np.array(e.episode_seed),
                      difficulty=np.array(e.difficulty),
                      metadata_json=np.array(json.dumps(metadata or {}, sort_keys=True, allow_nan=False)),
                      dad_state_names=np.array(DAD_STATES), event_flag_names=np.array(EVENT_NAMES), slot_names=np.array(e.slot_names),
                      time_100hz=column(v, 0, np.float64), sim_time=column(v, 0, np.float64),
                      qpos=column(v, 1, np.float64, (e.model.nq,)),
                      qvel=column(v, 2, np.float64, (e.model.nv,)),
                      geom_rgba=column(v, 3, np.float32, (e.model.ngeom, 4)),
                      occluded_mask=column(v, 4, bool, (c.ACTOR_SLOT_COUNT,)),
                      event_flags=column(v, 5, np.float32, (len(EVENT_NAMES),)),
                      actor_present=column(v, 6, bool, (c.ACTOR_SLOT_COUNT,)),
                      actor_type=np.array([s.actor_type.value for s in c.ACTOR_SLOTS]),
                      signal_lenses=column(v, 7, np.float32, (12,)),
                      van_hazards=column(v, 8, np.float32, (4, 4)),
                      brake_lights=column(v, 9, np.float32, (len(c.BRAKE_LIGHT_GEOMS), 4)),
                      contact_offsets=np.array(self.offsets, dtype=np.int64),
                      contact_pairs=np.asarray([r[0] for r in self.contacts], dtype=np.int32).reshape(-1, 2),
                      contact_v_rel_mps=np.array([r[1] for r in self.contacts], dtype=np.float64),
                      contact_harm=np.array([r[2] for r in self.contacts], dtype=np.float64),
                      time_20hz=column(p, 0, np.float64), policy_step=column(p, 1, np.int32),
                      observations=column(p, 2, np.float32, (c.OBS_DIM,)),
                      actions=column(p, 3, np.float32, (2,)), rewards=column(p, 4, np.float64),
                      terminated=column(p, 5, bool), truncated=column(p, 6, bool))
        # Familiar aliases are references here; compressed archive remains pickle-free.
        arrays.update(obs=arrays['observations'], action=arrays['actions'], reward=arrays['rewards'])
        assert all(a.dtype.kind != 'O' for a in arrays.values())
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, allow_pickle=False, **arrays)
        return path
