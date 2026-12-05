"""Teacher-certified frontier labels from pure learned-policy training rollouts."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os
import numpy as np
import torch
from streetcraft.bicycle_recovery import BicycleRecoveryEnv,BicycleRecoveryMetrics,observable_bicycle_targets
from streetcraft.bicycle_learning import parameters,identity
from streetcraft.frontier_state import signature,integration
from streetcraft.target_control import encode_targets,decode_actions,contract_hash
from streetcraft.v2_contract import sample_quantile,OBS_SCHEMA_HASH
from streetcraft.exp_graph import file_hash,physics_hash

FORMAT='verified-visited-frontier-v1'
def plan(seed_start=3100,cases=24):
    # HARD LIMIT: why: corrective data must remain in TRAIN namespace, never public or sealed; drop when: a separately authorized evaluation-only protocol is declared.
    if cases<=0 or not all(1000<=seed_start+i<5000 for i in range(cases)):raise ValueError('All corrective seeds must be TRAIN1000–4999')
    out=[]
    for i in range(cases):
        band=i%3;count=(i//3+band)%3;maneuver=['stay','abort','cutin'][count];seed=seed_start+i;d=(band+sample_quantile(seed,'bicycle-dagger-difficulty',0))/3.
        out.append(dict(seed=seed,difficulty=d,band=band,count=count,parameters=parameters(seed,d,maneuver)))
    return out

def decision_indices(length,limit=16):
    if length<0 or limit<=0:raise ValueError('Invalid temporal selection')
    # ASSUMPTION: why: at most16 unique evenly spaced decisions including endpoints cover a24-case pilot at bounded counterfactual cost; no failure/risk/teacher-disagreement selection; drop when: measured coverage justifies a separately declared collection.
    return np.unique(np.linspace(0,length-1,min(length,limit),dtype=np.int64))if length else np.empty(0,np.int64)

def closed(env):return bool(env.contacts or env.actors.dead or env.arena_npc_contacts)
def outcome(env,metric,info):
    return dict(goal=bool(info['goal_reached']),timeout=bool(info['timeout']),harm=float(info['total_harm']),contacts=info['contacts'],dead_vrus=info['dead_vrus'],npc_contacts=env.arena_npc_contacts,sim_seconds=float(info['time_s']),strict=bool(info['goal_reached']and metric.recovered and not closed(env)),recovery=dict(recovered=bool(metric.recovered),dwell=float(metric.dwell)))
def eligible(value):
    return bool(value['strict']and value['goal']and not value['timeout']and value['harm']==0.and not value['contacts']and not value['dead_vrus']and not value['npc_contacts'])
def check_label(vocabulary,label):
    if not np.isfinite(label).all()or label.shape!=(2,):raise ValueError('Invalid corrective target')
    bits=np.asarray(vocabulary,np.float32).view(np.uint32);matches=bits==np.asarray(label,np.float32)[:1].view(np.uint32)[0]
    if matches.sum()!=1:raise ValueError('Corrective lateral target absent from EXACT donor vocabulary')

def replay_frontier(case,prefix,expected):
    env=BicycleRecoveryEnv(**case['parameters']);obs,_=env.reset(seed=case['seed'],options={'difficulty':case['difficulty']});metric=BicycleRecoveryMetrics()
    try:
        for raw in prefix:
            obs,_,t,tr,info=env.step(raw);metric.update(env,info['elapsed_dt'])
            if t or tr:raise RuntimeError('VERIFIED_FRONTIER_PREFIX_TERMINATED')
        _,digest=signature(env,metric,obs)
        if digest!=expected:raise RuntimeError('VERIFIED_FRONTIER_FULL_STATE_MISMATCH')
        return env,metric,obs,digest
    except BaseException:env.close();raise

def teacher_branch(case,prefix,expected):
    env,metric,obs,digest=replay_frontier(case,prefix,expected);actions=[];trace=hashlib.sha256()
    try:
        while True:
            target=encode_targets(*observable_bicycle_targets(obs));raw=decode_actions(obs,target,'main');actions.append(raw.copy());obs,_,t,tr,info=env.step(raw);metric.update(env,info['elapsed_dt']);trace.update(integration(env).tobytes());trace.update(obs.tobytes());trace.update(raw.tobytes())
            if t or tr:break
        value=outcome(env,metric,info);_,final=signature(env,metric,obs);value.update(frontier_state_sha256=digest,final_state_sha256=final,continuation_trace_sha256=trace.hexdigest(),teacher_steps=len(actions),eligible=eligible(value));return value,np.asarray(actions,np.float32)
    finally:env.close()

def sources():
    here=Path(__file__).parent
    names=['verified_visited.py','frontier_state.py','geometry_lateral_bc.py','lateral_mode_bc.py','causal_kinematics.py','bicycle_recovery.py','bicycle_learning.py','target_control.py','v2_contract.py','env.py','actors.py','scene_builder.py','recovery_metrics.py']
    return {name:file_hash(here/name)for name in names}

def typed_load(home,sha):
    from streetcraft.geometry_lateral_bc import GeometryLateralBC,FORMAT as geometry_format
    from streetcraft.lateral_mode_bc import LateralModeBC,FORMAT as classifier_format
    home=Path(home);meta=json.loads((home/'receipt.json').read_text());assert file_hash(home/'model.pt')==sha==meta['model_sha256']
    if meta['model_format']==geometry_format:model=GeometryLateralBC.load(home/'model.pt')
    elif meta['model_format']==classifier_format:model=LateralModeBC.load(home/'model.pt')
    else:raise ValueError('Unsupported frozen donor type')
    assert meta['physics_hash']==physics_hash()and meta['obs_schema_hash']==OBS_SCHEMA_HASH and meta['internal_target_contract']==contract_hash('main')
    return model,meta

def atomic_npz(path,**arrays):
    path=Path(path);assert not path.exists();pending=path.with_suffix('.pending')
    with pending.open('xb')as f:np.savez_compressed(f,**arrays)
    os.replace(pending,path)

def collect_case(model,case,home,binding):
    home=Path(home);home.mkdir(exist_ok=False);env=BicycleRecoveryEnv(**case['parameters']);obs,_=env.reset(seed=case['seed'],options={'difficulty':case['difficulty']});metric=BicycleRecoveryMetrics();actions=[];frontiers=[]
    try:
        while True:
            if not closed(env):
                y,speed=observable_bicycle_targets(obs);target=encode_targets(y,speed);check_label(model.vocabulary.cpu().numpy(),target);_,state_hash=signature(env,metric,obs)
                with torch.no_grad():student=model.target_actions(torch.as_tensor(obs[None],dtype=torch.float32),True).cpu().numpy()[0]
                # HARD LIMIT: why: retain the existing bicycle binary sampling rule, not the old four-category DAgger rule; phase is sampling metadata only; drop when: a separately versioned sampling contract replaces it.
                frontiers.append(dict(step=len(actions),observation=obs.copy(),target=target,student_target=student,phase=int(y!=-1.8 or speed<7.9),state_sha256=state_hash,time_s=float(env.data.time)))
            raw=model.predict(obs,deterministic=True)[0];actions.append(raw.copy());obs,_,t,tr,info=env.step(raw);metric.update(env,info['elapsed_dt'])
            if t or tr:break
        student_outcome=outcome(env,metric,info)
    finally:env.close()
    selected=decision_indices(len(frontiers));accepted=[];proofs=[]
    for j,index in enumerate(selected):
        f=frontiers[index];prefix=actions[:f['step']];value,teacher_actions=teacher_branch(case,prefix,f['state_sha256']);check_label(model.vocabulary.cpu().numpy(),f['target'])
        # HARD LIMIT: why: first selected branch of every case is independently repeated; all selected frontiers already require exact full-state replay; drop when: a stronger deterministic-branch proof replaces this check.
        if j==0:
            repeat,repeat_actions=teacher_branch(case,prefix,f['state_sha256'])
            if repeat!=value or not np.array_equal(teacher_actions,repeat_actions):raise RuntimeError('VERIFIED_FRONTIER_TEACHER_REPEAT_MISMATCH')
        proof=dict(step=f['step'],time_s=f['time_s'],phase=f['phase'],frontier_observation_sha256=hashlib.sha256(f['observation'].tobytes()).hexdigest(),teacher_target=f['target'].tolist(),student_target=f['student_target'].tolist(),target_disagreement=not np.array_equal(f['target'].view(np.uint32),f['student_target'].view(np.uint32)),positive_prefix=f['step']>0,teacher=value,first_branch_repeat_exact=j==0)
        proof_path=home/f'proof_{j:03d}.npz';atomic_npz(proof_path,teacher_actions=teacher_actions,metadata_json=json.dumps(proof,sort_keys=True));proof.update(proof_file=proof_path.name,proof_file_sha256=file_hash(proof_path));proofs.append(proof)
        if value['eligible']:accepted.append((f,proof))
    x=np.asarray([f['observation']for f,_ in accepted],np.float32).reshape(-1,776);y=np.asarray([f['target']for f,_ in accepted],np.float32).reshape(-1,2);phase=np.asarray([f['phase']for f,_ in accepted],np.int8)
    meta=dict(format=FORMAT,case=case,binding=binding,student=student_outcome,prefix_decisions=len(frontiers),selected=len(selected),eligible=len(accepted),proofs=proofs,admitted_steps=[f['step']for f,_ in accepted],no_teacher_intervention=True,eligibility='Single frontier labels ONLY when full observable-teacher continuation strictly clears with0harm/no timeout/no ego orNPCcontacts/deaths; teacher success filter is selective, not universal physical feasibility.',binary_phase='lateral!=-1.8 or speed<7.9',teacher_actuator='Frozen NumPy decode_actions; targets are supervision, not raw-command bit-equality to learned Torch/SB3 predict.',first_branch_repeated_exact=bool(len(selected)),empty_episode_explicitly_excluded=not len(x))
    atomic_npz(home/'pairs.npz',observations=x,target_actions=y,phase=phase,actor_requests=np.asarray(actions,np.float32),metadata_json=json.dumps(meta,sort_keys=True));return dict(case=case,pairs_sha256=file_hash(home/'pairs.npz'),selected=len(selected),eligible=len(accepted),student=student_outcome,proofs=proofs,empty_episode_explicitly_excluded=not len(x))

def load_verified(root,expected_donor):
    root=Path(root);record=json.loads((root/'summary.json').read_text());assert record['format']==FORMAT and record['status']=='complete'and record['binding']['actor_sha256']==expected_donor and record['binding']['source_hashes']==sources();episodes=[];coverage={};positive=0
    assert len(record['cases'])==len(record['plan'])and record['plan']==plan(record['seed_start'],record['planned_cases'])
    for i,row in enumerate(record['cases']):
        case=row['case'];assert case==record['plan'][i];assert 1000<=case['seed']<5000 and case['count']in[0,1,2]and case['band']in[0,1,2];path=root/'episodes'/f'{i:03d}'/'pairs.npz';assert file_hash(path)==row['pairs_sha256']
        with np.load(path,allow_pickle=False)as z:
            meta=json.loads(str(z['metadata_json']));assert meta['case']==case and meta['binding']==record['binding']and meta['proofs']==row['proofs']and len(z['observations'])==row['eligible'];xx=z['observations'].copy();yy=z['target_actions'].copy();phase=z['phase'].copy()
            assert np.isfinite(xx).all()and np.isfinite(yy).all()
            assert xx.dtype==yy.dtype==np.float32 and xx.shape==(len(yy),776)and yy.shape==(len(xx),2)and phase.dtype==np.int8 and np.isin(phase,[0,1]).all()
            expected=np.asarray([encode_targets(*observable_bicycle_targets(o))for o in xx],np.float32).reshape(-1,2);assert np.array_equal(yy.view(np.uint32),expected.view(np.uint32))
            for target in yy:check_label(record['binding']['vocabulary'],target)
            for proof in row['proofs']:
                assert proof['teacher']['eligible']==eligible(proof['teacher'])
                assert proof['proof_file'].startswith('proof_')and '/'not in proof['proof_file']and file_hash(path.parent/proof['proof_file'])==proof['proof_file_sha256']
            admitted=[p for p in row['proofs']if p['teacher']['eligible']];assert len(admitted)==len(xx)and all(eligible(p['teacher'])for p in admitted)
            for index,p in enumerate(admitted):assert hashlib.sha256(xx[index].tobytes()).hexdigest()==p['frontier_observation_sha256']and np.array_equal(yy[index].view(np.uint32),np.asarray(p['teacher_target'],np.float32).view(np.uint32))
            positive+=sum(p['positive_prefix']and p['target_disagreement']for p in admitted)
            if len(xx):episodes.append(dict(x=xx,y=yy,phase=phase,count=case['count'],band=case['band']));coverage[(case['count'],case['band'])]=coverage.get((case['count'],case['band']),0)+len(xx)
            else:assert row['empty_episode_explicitly_excluded']
    return episodes,record,dict(occupied_cells=sorted([list(k)for k in coverage]),eligible_by_cell={str(k):v for k,v in coverage.items()},positive_prefix_teacher_student_disagreements=positive,all9cells_nonempty=len(coverage)==9,fit_coverage_pass=len(coverage)==9 and positive>0)
