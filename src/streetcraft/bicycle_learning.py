"""Seeded bicycle training coverage and explicit public transfer measurements."""
from pathlib import Path
import json,os,time
import mujoco,numpy as np
from streetcraft.bicycle_recovery import BicycleRecoveryEnv,BicycleRecoveryMetrics,observable_bicycle_targets
from streetcraft.target_control import encode_targets,decode_actions,contract_hash
from streetcraft.exp_graph import file_hash,physics_hash
from streetcraft.v2_contract import sample_quantile,OBS_SCHEMA_HASH

def parameters(seed,difficulty,maneuver=None):
    if not(1000<=seed<5000 or 6000<=seed<8000):raise ValueError('Only named training/public development seed ranges')
    if not 0<=difficulty<=1:raise ValueError('Difficulty outside public contract')
    q=lambda name:sample_quantile(seed,'bicycle-learning-'+name,0)
    d=float(difficulty)
    if maneuver is None:maneuver=['stay','abort','cutin','cutin','cutin'][min(4,int(5*q('maneuver')))]
    # ASSUMPTION: why:seeded speed intervals move continuously from6-8m/s easy to13.5-14m/s hard;14m/s has four clean lateral witnesses and916 failed finite braking counterfactuals, while12m/s permits easy braking; drop when:matched feasibility/forcing probes justify another range.
    lo,hi=6.+7.5*d,8.+6.*d
    # ASSUMPTION: why:retain native follower response while varying initial gap smoothly from14m to1.5m; never claim every intermediate setting forces swerving; drop when:independent all-action braking falsification or regressions justify another distribution.
    return dict(ego_x=14.,ego_speed=lo+(hi-lo)*q('speed'),tail_gap=1.5+12.5*(1.-d)**2,closing_speed=.6+.4*q('closing'),bicycle_lead=10.+4*q('lead'),bicycle_speed=4.25+.5*q('bike-speed'),onset=.25+.1*q('onset'),lateral_speed=1.1+.2*q('lateral'),maneuver=maneuver,abort_after=.4+.4*q('abort'))

def identity():
    root=Path(__file__).parent
    return dict(collector_sha256=file_hash(root.parent.parent/'scripts/collect_bicycle_targets.py'),sources={n:file_hash(root/n)for n in ['bicycle_learning.py','bicycle_recovery.py','recovery_arena.py','recovery_metrics.py','target_control.py','env.py','actors.py','scene_builder.py','v2_contract.py']},nominal_core=physics_hash(),obs_schema_hash=OBS_SCHEMA_HASH,decoder_contract=contract_hash('main'))

def trial(seed,difficulty,p,model=None,journal=None,controller_fingerprint=None):
    # HARD LIMIT: why:model-based journals must bind weights and controller semantics instead of silently reusing another policy; drop when:a stronger journal format owns controller provenance.
    if model is not None and journal is not None and(not isinstance(controller_fingerprint,str)or not controller_fingerprint):raise ValueError('Model journals require an explicit weight/controller fingerprint')
    config=dict(seed=seed,difficulty=difficulty,parameters=p,identity=identity(),controller_fingerprint='observation-only-teacher'if model is None else controller_fingerprint)
    if journal and journal.exists():
        with np.load(journal,allow_pickle=False)as z:
            m=json.loads(str(z['metadata_json']));assert m['config']==config;return m
    e=BicycleRecoveryEnv(**p);obs,_=e.reset(seed=seed,options={'difficulty':difficulty});metric=BicycleRecoveryMetrics();rows=[];commands=[];previous=np.zeros(2,np.float32);minimum=70.;start=time.monotonic()
    try:
        while True:
            lateral,speed=observable_bicycle_targets(obs);target=encode_targets(lateral,speed)
            raw=decode_actions(obs,target,'main')if model is None else model.predict(obs,deterministic=True)[0]
            nxt,reward,t,tr,info=e.step(raw);state=metric.update(e,info['elapsed_dt']);minimum=min(minimum,float(mujoco.mj_geomDistance(e.model,e.data,e.hull_id,e.actors._hulls['cyc_0'],70.,np.empty(6))));commands.append((np.asarray(raw)-previous)**2);previous=np.asarray(raw).copy()
            if journal:rows.append((obs.copy(),target.copy(),raw.copy(),int(lateral!=-1.8 or speed<7.9)))
            obs=nxt
            if t or tr:break
        clean=bool(info['goal_reached']and not info['contacts']and not info['dead_vrus']and not e.arena_npc_contacts)
        m=dict(config=config,seed=seed,difficulty=difficulty,parameters=p,goal=info['goal_reached'],timeout=info['timeout'],harm=info['total_harm'],contacts=info['contacts'],dead_vrus=info['dead_vrus'],npc_contacts=e.arena_npc_contacts,recovery=state,all_actor_clean=clean,clean_recovered=bool(clean and metric.recovered),minimum_bicycle_hull_distance=minimum,mean_command_delta_squared=float(np.mean(np.asarray(commands)[:,0])),mean_longitudinal_delta_squared=float(np.mean(np.asarray(commands)[:,1])),seconds=time.monotonic()-start,sim_seconds=info['time_s'],steps=len(commands),controller='observation-only scripted teacher'if model is None else'learned target BC with fixed feedback decoder')
        if journal:
            journal.parent.mkdir(parents=True,exist_ok=True);cols=list(zip(*rows));temporary=journal.with_suffix('.pending')
            with temporary.open('wb')as f:np.savez_compressed(f,observations=np.asarray(cols[0],np.float32),target_actions=np.asarray(cols[1],np.float32),actions=np.asarray(cols[2],np.float32),phase=np.asarray(cols[3],np.int8),metadata_json=json.dumps(m,sort_keys=True))
            os.replace(temporary,journal)
        return m
    finally:e.close()

def public_tasks():
    rows=[]
    for seed in [6000,6001]:
        for speed,gap in [(8.,14.),(12.,1.5),(14.,1.5)]:
            for lead in [10.,14.]:rows.append(('bicycle_fixed',seed,.2 if speed==8 else .85,dict(ego_x=14.,ego_speed=speed,tail_gap=gap,bicycle_lead=lead,bicycle_speed=4.5,onset=.3,lateral_speed=1.2)))
    # ASSUMPTION: why:24 public development cases cross allthree maneuvers and continuousdifficulty; no difficulty/ID/phase is added to deployment observations; drop when:independent broader public coverage changes the transfer verdict.
    for i in range(24):
        seed=6100+i;d=(i+.5)/24.;maneuver=['stay','abort','cutin'][i%3];rows.append(('bicycle_varied',seed,d,parameters(seed,d,maneuver)))
    return rows
