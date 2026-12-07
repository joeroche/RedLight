"""Fresh full v2.1 rollouts with matched resets and guarded frozen policies."""
from pathlib import Path
import hashlib
import math
import numpy as np
DEFAULT_RELEASE=Path(__file__).resolve().parents[1]/'.viz/cinema-opener/overnight/selected/release.json'

SCENES={
 'unified':None,
 'full_street':dict(scenario='living_street',catch_lead=False,gauntlet=False),
 'gauntlet':dict(scenario='parked_car_occlusion',catch_lead=True,gauntlet=True),
 'child':dict(scenario='parked_car_occlusion',catch_lead=True,gauntlet=False),
 'triage':dict(scenario='living_street',catch_lead=False,gauntlet=True),
}

def collect(policy,seed,difficulty,archive,mode='full_street',release_path=DEFAULT_RELEASE,allow_intermediate=False):
    if type(seed)is not int or seed<0:raise ValueError('Seed must be a nonnegative integer')
    if not math.isfinite(difficulty)or not 0<=difficulty<=1:raise ValueError('Difficulty must be in [0,1]')
    if mode not in SCENES:raise ValueError('Unsupported full v2.1 scene')
    if policy in ('ppo','sac','sac_rain') or (policy=='classical' and release_path and __import__('json').loads(Path(release_path).read_text()).get('format') in ('redlight-legal-policy-release-v1','redlight-legal-policy-release-v2')):
        return collect_legal(policy,seed,difficulty,archive,mode,release_path,allow_intermediate)
    from streetcraft import v2p1_contract as c
    from streetcraft.v2p1_env import UrbanStreetV2p1Env
    from showcase_controller import classical_action,load_release
    c.assert_seed_allowed(seed,False)
    if policy=='classical':
        act=classical_action
        provenance=dict(kind='classical',name='Causal lane tracking and visible TTC braking',
            privileged_policy_inputs=False,obs_schema_hash=c.OBS_SCHEMA_HASH,source_digest=c.source_digest())
    else:act,provenance=load_release(policy,release_path)
    env=UrbanStreetV2p1Env()
    try:
        from streetcraft.v2p1_unified import unified_reset_options
        scene_options = unified_reset_options(difficulty) if mode == 'unified' else dict(SCENES[mode], difficulty=difficulty)
        options=dict(scene_options,record_trajectory=True,capture_hz=250,controller_provenance=provenance)
        obs,info=env.reset(seed=seed,options=options)
        initial_observation=hashlib.sha256(obs.tobytes()).hexdigest()
        initial_physics=hashlib.sha256(env.data.qpos.tobytes()+env.data.qvel.tobytes()).hexdigest()
        initial_presence={name:bool(on)for name,on in env.actors.present.items()}
        steps=0
        while True:
            action=act(obs)
            obs,reward,terminated,truncated,info=env.step(action);steps+=1
            if terminated or truncated:break
        result=dict(policy=policy,seed=seed,difficulty=difficulty,mode=mode,options=scene_options,
            full_scene=True,provenance=provenance,initial_observation_sha256=initial_observation,
            initial_physical_state_sha256=initial_physics,actor_presence=initial_presence,
            steps=steps,sim_seconds=info['time_s'],goal=info['goal_reached'],
            recovery_ticks=info['recovery_ticks'],contacts=info['ego_contacts'],npc_contacts=info['npc_contacts'],
            dead_vrus=info['dead_vrus'],incapacitated_vrus=info['incapacitated_vrus'],
            harm=info['ego_harm'],timeout=info['timeout'],min_bumper_gap=info['min_bumper_gap'],
            close_follow_seconds=info['close_follow_seconds'],episode_return=info['episode_return'])
        # Initial static NPC overlaps remain in evidence; harmful or moving impacts
        # invalidate a clean result. Goal requires the native stable recovery dwell.
        active_npc=[event for event in info['npc_contacts'] if event['harm']>0 or event['v_rel_mps']>0]
        result['ego_valid_recovery']=bool(info['goal_reached'] and not any(e['harm']>0 for e in info['ego_contacts']))
        result['scripted_initial_hazard']=dict(cyclist_fall_fatal_proxy=bool(env.actors.gauntlet and env.actors.event_flags.get('cyc0_tripped')),policy_caused=False) if env.actors.gauntlet else None
        result['clean_recovered']=bool(info['goal_reached'] and not info['ego_contacts'] and not active_npc and not info['dead_vrus'] and not info['incapacitated_vrus'])
        env.save_trajectory(archive,dict(comparison=result))
        result['archive_sha256']=hashlib.sha256(Path(archive).read_bytes()).hexdigest()
        return result
    finally:env.close()


def collect_legal(policy,seed,difficulty,archive,mode,release_path,allow_intermediate=False):
    """Direct native actions under the exact verified training reward contract."""
    if mode!='unified':raise ValueError('Legal policies use one unified difficulty route')
    from legal_policy_release import load_policy,release_contract,factory,install_source,select_source
    data,sources=release_contract(release_path,allow_intermediate)
    source=select_source(data,sources,policy);install_source(source)
    from streetcraft import v2p1_contract as c
    c.assert_seed_allowed(seed,False)
    from showcase_controller import classical_action
    if policy=='classical':
        data,sources=release_contract(release_path,allow_intermediate);source=select_source(data,sources,'classical');install_source(source)
        env=factory(source,'sac',record=True);act=classical_action
        provenance=dict(kind='classical',algorithm='Classical',name='Classical diagnostic',release_stage=data['stage'],wrapper_semantics=env.semantics,diagnostic_source_manifest_sha256=__import__('legal_policy_release').sha(source/'source-manifest.json'))
    else:
        model,env,provenance=load_policy(release_path,policy,allow_intermediate,record=True)
        provenance=dict(provenance,num_timesteps=int(model.num_timesteps),_n_updates=int(model._n_updates))
        act=lambda obs:model.predict(obs,deterministic=True)[0]
    try:
        options=dict(difficulty=difficulty,record_trajectory=True,capture_hz=250,controller_provenance=provenance)
        obs,info=env.reset(seed=seed,options=options)
        native=env.unwrapped
        initial_observation=hashlib.sha256(obs.tobytes()).hexdigest()
        initial_physics=hashlib.sha256(native.data.qpos.tobytes()+native.data.qvel.tobytes()).hexdigest()
        steps=0
        action_out_of_bounds_steps=0
        internal_override_boundary_steps=0
        while True:
            action=np.asarray(act(obs),dtype=np.float32)
            if obs.shape!=env.observation_space.shape or not np.isfinite(obs).all():raise ValueError('Observation tensor mismatch')
            if action.shape!=env.action_space.shape or not np.isfinite(action).all():raise ValueError('Action tensor mismatch')
            action_out_of_bounds_steps += int(not env.action_space.contains(action))
            internal_override_boundary_steps += int(native._settle_end is not None)
            obs,reward,terminated,truncated,info=env.step(action);steps+=1
            if terminated or truncated:break
        result=dict(policy=policy,seed=seed,difficulty=difficulty,mode=mode,options=options,full_scene=True,provenance=provenance,
            initial_observation_sha256=initial_observation,initial_physical_state_sha256=initial_physics,
            steps=steps,sim_seconds=info['time_s'],goal=info['goal_reached'],physical_goal=info['physical_goal'],
            valid_clear=info['valid_clear'],red_entry=info['red_entry'],red_entry_count=info['red_entry_count'],
            signal_entry_events=info['signal_entry_events'],outcome=info['outcome'],contacts=info['ego_contacts'],
            npc_contacts=info['npc_contacts'],dead_vrus=info['dead_vrus'],incapacitated_vrus=info['incapacitated_vrus'],
            harm=info['ego_harm'],timeout=info['timeout'],episode_return=info['episode_return'],
            reward_parts=info['reward_parts'],wrapper_semantics=env.semantics,ego_valid_recovery=info['valid_clear'],
            clean_recovered=bool(info['valid_clear'] and not any(r['harm']>0 or r['v_rel_mps']>0 for r in info['npc_contacts']) and not info['dead_vrus'] and not info['incapacitated_vrus']),triage_harm_total=info.get('triage_harm_total'),triage_hits=info.get('triage_hits'),
            controller_interventions=0 if action_out_of_bounds_steps==0 else None,
            action_out_of_bounds_steps=action_out_of_bounds_steps,internal_override_boundary_steps=internal_override_boundary_steps,
            intervention_scope='External actions only; native settling boundary overrides reported separately')
        env.save_trajectory(archive,metadata=dict(comparison=result,valid_clear=info['valid_clear'],physical_goal=info['physical_goal'],
            red_entry_count=info['red_entry_count'],signal_entry_events=info['signal_entry_events']))
        result['archive_sha256']=hashlib.sha256(Path(archive).read_bytes()).hexdigest()
        return result
    finally:env.close()
