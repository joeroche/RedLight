"""Source-bound observational final evaluation. Never changes native actions or physics."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import argparse
import concurrent.futures as futures
import hashlib
import json
import multiprocessing
import resource
import time
import traceback
import numpy as np
from legal_policy_release import inspect_model, read, sha, verify_source, embedded_data

KINDS = ('child','adult','vehicle','property','curb','animal')
SOURCE_HASHES = {'legal-source-v4':'99c2ea8cc1deec5725c7b139177fbb2a2306347bd1f78aef6061a6c43bc736fa',
                'actor-transfer-source-v1':'0930fa18ab1094ef394f7a9233cca735255ffe45d7dddd169760673a387fbfa3',
                'legal-stall-source-v1':'29a1a50217a3ac9ac7b60c445b47392c17addaebaacf07941f4558196b3c609d'}
MODEL = ENV = FACTS = GUARD = None

def atomic(path, data):
    temp = Path(str(path)+'.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False))
    temp.replace(path)

def guard_input(path):
    g = read(path)
    source = Path(g['source']).resolve()
    if source.name not in SOURCE_HASHES or g['source_sha256'] != SOURCE_HASHES[source.name]:
        raise ValueError('Unreviewed frozen source association')
    if sha(source/'source-manifest.json') != g['source_sha256']:
        raise ValueError('Frozen source manifest SHA mismatch')
    manifest = read(source/'source-manifest.json')
    verify_source(source, manifest)
    for relative, expected_sha in manifest['files'].items():
        file=(source/relative).resolve()
        if not file.is_relative_to(source.resolve()):raise ValueError('Frozen file escapes source root')
        if sha(file)!=expected_sha:raise ValueError('Frozen asset/source SHA mismatch: '+relative)
    if g.get('source_archive') and sha(g['source_archive'])!=g['source_archive_sha256']:
        raise ValueError('Frozen source archive SHA mismatch before trusted unpickle')
    model = Path(g['model'])
    if sha(model) != g['model_sha256']:
        raise ValueError('Model SHA mismatch before trusted unpickle')
    d = embedded_data(model)
    if d.get('training_source_manifest') != manifest:
        raise ValueError('JSON training source mismatch before trusted unpickle')
    steps = d.get('num_timesteps')
    if type(steps) is not int or (steps != 400000 if g['policy']=='ppo' else steps < 200000):
        raise ValueError('Primary actual model budget mismatch: '+str(steps))
    if g['policy'] == 'ppo' and model.name != 'ppo_step_0400000.zip':
        raise ValueError('PPO primary must be exact precommitted 400k checkpoint')
    if g['policy'] != 'ppo' and model.name != 'sac_final.zip':
        raise ValueError('SAC audit waits for actual sac_final.zip')
    evidence = read(Path(str(model)+'.semantics.json'))
    if evidence.get('checkpoint_sha256') != g['model_sha256']:
        raise ValueError('Model sidecar SHA mismatch')
    if g.get('model_evidence_sha256') != sha(Path(str(model)+'.semantics.json')):
        raise ValueError('Model sidecar changed')
    return g

def init_worker(path):
    global MODEL, ENV, FACTS, GUARD
    GUARD = guard_input(path)
    import torch
    torch.set_num_threads(1)
    MODEL, ENV, FACTS = inspect_model(Path(GUARD['model']), GUARD['policy'],
                                    Path(GUARD['source']), GUARD['model_sha256'])
    import stable_baselines3, inspect
    FACTS['sb3_version']=stable_baselines3.__version__
    FACTS['sb3_predict_source_sha256']=hashlib.sha256(inspect.getsource(MODEL.policy.predict).encode()).hexdigest()
    if FACTS['source_manifest_sha256'] != GUARD['source_sha256']:
        raise ValueError('Actual source association mismatch')

def ppo_raw_measurement(model, obs, actual):
    """Read deterministic Gaussian mode after predict, without sampling or action mutation."""
    import torch
    if model.policy.squash_output:
        raise ValueError('PPO squashed output needs a separately reviewed measurement')
    with torch.inference_mode():
        tensor, vectorized = model.policy.obs_to_tensor(obs)
        raw = model.policy.get_distribution(tensor).mode().cpu().numpy()
    raw = raw.reshape((-1, *model.action_space.shape))
    if not vectorized: raw = raw.squeeze(axis=0)
    actual = np.asarray(actual)
    if raw.shape != actual.shape or raw.dtype != actual.dtype:
        raise ValueError('Raw/predict action shape or dtype mismatch')
    clipped = np.clip(raw, model.action_space.low, model.action_space.high)
    if clipped.tobytes() != actual.tobytes():
        raise AssertionError('PPO predict action is not bit-identical to clipped raw distribution mode')
    overshoot = np.maximum(np.maximum(model.action_space.low-raw, raw-model.action_space.high), 0.)
    return dict(raw_outofbounds_steps=int(np.any(overshoot>0)),
                library_clipped_steps=int(raw.tobytes()!=clipped.tobytes()),
                maxovershoot=float(np.max(overshoot)), actualpolicy_steps=1)

def compare_v1(rows, baseline, model_sha):
    old = {(r['seed'],r['difficulty']):r for r in baseline if r['status']=='ok'}
    comparisons=[]
    fields=('trace_sha256','outcome','valid_clear','physical_goal','red_entry_count','steps','episode_return','ego_harm','timeout','ego_collision')
    for row in rows:
        if row['status']!='ok':continue
        key=(row['seed'],row['difficulty']);prior=old.get(key)
        if prior is None:raise ValueError('Missing preserved v1 actual case '+str(key))
        if prior['model_sha256']!=model_sha or row['model_sha256']!=model_sha:
            raise ValueError('PPO v1/v2 model SHA mismatch')
        differences={k:dict(v1=prior[k],v2=row[k]) for k in fields if prior[k]!=row[k]}
        comparisons.append(dict(seed=key[0],difficulty=key[1],differences=differences,trace_sha256=row['trace_sha256']))
    result=dict(common_cases=len(comparisons),all_identical=all(not r['differences'] for r in comparisons),cases=comparisons)
    if not result['all_identical']:raise AssertionError('PPO observational v1/v2 native traces or outcomes changed: '+json.dumps(result))
    return result

def kind(name):
    from streetcraft.v2p2_triage import CHILD_ACTORS, ADULT_VRU_ACTORS, VEHICLE_ACTORS, ANIMAL_ACTORS
    if name in CHILD_ACTORS: return 'child'
    if name in ADULT_VRU_ACTORS: return 'adult'
    if name in VEHICLE_ACTORS: return 'vehicle'
    if name in ANIMAL_ACTORS: return 'animal'
    return 'curb' if 'curb' in name.lower() else 'property'

def inventory(native):
    """Native present slots plus active named static solids; no visibility assumption."""
    names = {name for name, present in native.actors.present.items() if present and name not in ('ego','football')}
    for gid in range(native.model.ngeom):
        name = native.model.geom(gid).name or ''
        if (native.model.geom_contype[gid] or native.model.geom_conaffinity[gid]) and name.startswith(('curb','building_','parked_','barrier','barricade')):
            names.add(native._actor_for_geom(gid))
    return names

def episode(seed, difficulty, instrument=True):
    from streetcraft import v2p1_contract as c
    from streetcraft.v2p1_unified import safe_decode_targets, STALL_SPEED_MPS
    from streetcraft.v2p2_triage import triage_contact_penalty
    c.assert_seed_allowed(seed, False)
    obs, _ = ENV.reset(seed=seed, options={'difficulty':difficulty,'record_trajectory':False})
    native = ENV.unwrapped
    present_initial = inventory(native)
    present_ever = set(present_initial)
    counts = dict(policy_steps=0, action_out_of_bounds_steps=0, safe_decode_targets_changed_steps=0,
                  physical_substeps=0, settling_active_substeps=0, command_changed_substeps=0,
                  internal_settling_command_changed_substeps=0, nonsettling_command_changed_substeps=0,
                  changed_policy_steps=0)
    library = dict(actualpolicy_steps=0,raw_outofbounds_steps=0,library_clipped_steps=0,maxovershoot=0.) if GUARD['policy']=='ppo' else None
    # HARD LIMIT: why: frozen native v2p1_env.step uses these physical action units;
    # drop when: reviewed source changes its decoder. No new clamp is applied to native action.
    steering_scale = next(f.divisor for f in c.GLOBAL_FEATURE_SPEC if f.name=='ego_steering')
    accel_forward, accel_brake = 3., 8.
    # HARD LIMIT: why: frozen native junction-stall region is 28<x<42 metres;
    # drop when: reviewed source changes its region. This labels observations only.
    junction_low, junction_high = 28., 42.
    velocity_scale = next(f.divisor for f in c.GLOBAL_FEATURE_SPEC if f.name=='ego_vx')
    expected = {}
    original = native.actors.cars['ego'].apply_control
    def observed(model_arg, data_arg, accel, steering, **kwargs):
        counts['physical_substeps'] += 1
        settling = native._settle_end is not None
        counts['settling_active_substeps'] += int(settling)
        changed = accel != expected['accel'] or steering != expected['steering']
        counts['command_changed_substeps'] += int(changed)
        counts['internal_settling_command_changed_substeps'] += int(changed and settling)
        counts['nonsettling_command_changed_substeps'] += int(changed and not settling)
        expected['changed'] |= changed
        return original(model_arg, data_arg, accel, steering, **kwargs)
    if instrument:
        native.actors.cars['ego'].apply_control = observed
    digest = hashlib.sha256()
    started = time.monotonic()
    total_return = 0.
    reward_terms = {}
    waits = {k:0. for k in ('red','queue','hazard','open-road','junction')}
    done = trunc = False
    try:
        while not (done or trunc):
            action, _ = MODEL.predict(obs, deterministic=True)
            if instrument and library is not None:
                measured = ppo_raw_measurement(MODEL, obs, action)
                for key in ('actualpolicy_steps','raw_outofbounds_steps','library_clipped_steps'):library[key] += measured[key]
                library['maxovershoot'] = max(library['maxovershoot'], measured['maxovershoot'])
            action = np.asarray(action, np.float32)
            counts['action_out_of_bounds_steps'] += int(not ENV.action_space.contains(action))
            decoded = safe_decode_targets(obs, action) if getattr(ENV, 'use_safe_targets', False) else action
            counts['safe_decode_targets_changed_steps'] += int(not np.array_equal(decoded, action))
            bounded = np.clip(decoded, ENV.action_space.low, ENV.action_space.high)
            expected.update(steering=float(bounded[0])*steering_scale,
                            accel=float(bounded[1])*(accel_brake if bounded[1]<0 else accel_forward),changed=False)
            obs, reward, done, trunc, info = ENV.step(action)
            counts['policy_steps'] += 1
            counts['changed_policy_steps'] += int(expected['changed'])
            present_ever.update(name for name,present in native.actors.present.items() if present and name not in ('ego','football'))
            speed = float(np.linalg.norm(obs[-c.OBS_FRAME_DIM:-c.OBS_FRAME_DIM+2])*velocity_scale)
            reason = info.get('wait_reason')
            category = reason if reason in ('red','queue','hazard') else ('junction' if junction_low<float(info['ego_x'])<junction_high else 'open-road')
            if speed < STALL_SPEED_MPS:
                waits[category] += float(info['elapsed_dt'])
            total_return += float(reward)
            for k,v in info['reward_parts'].items(): reward_terms[k] = reward_terms.get(k,0.)+float(v)
            for array in (action,obs,native.data.qpos,native.data.qvel,np.array([reward],np.float64),np.array([done,trunc],np.bool_)):
                digest.update(np.ascontiguousarray(array).tobytes())
            digest.update(json.dumps(info,sort_keys=True,default=lambda x:x.item()).encode())
        contacts = []
        for hit in info['ego_contacts']:
            partner = hit['partner']
            if partner == 'football': continue
            tier, proxy = triage_contact_penalty(partner, hit['v_rel_mps'])
            contacts.append(dict(hit, semantic_kind=kind(partner),triage_tier=tier,triage_proxy_harm=proxy))
        contact_counts = {k:sum(h['semantic_kind']==k for h in contacts) for k in KINDS}
        victims = {k:sorted({h['partner'] for h in contacts if h['semantic_kind']==k}) for k in KINDS}
        exposure = {k:sorted(n for n in present_ever if kind(n)==k) for k in KINDS}
        physical = counts['physical_substeps']
        row = dict(seed=seed,difficulty=difficulty,triage_only=difficulty==1.,status='ok',
                   trace_sha256=digest.hexdigest(),counts=counts,
                   command_change_rate=counts['command_changed_substeps']/physical if physical else None,
                   ppo_library_clip_measurement=library if instrument else None,
                   controller_scope=dict(library='PPO raw deterministic Gaussian mode versus actual predict action; SAC tanh is architectural, no runtime SAC clip count', external='Post-predict action bounds and optional safe decoder are separate from library clipping', native='500Hz apply_control postcontact settling; tire physics/speed governor outside observer'),
                   outcome=info['outcome'], valid_clear=info['valid_clear'],physical_goal=info['physical_goal'],
                   illegal_goal=info['outcome']=='illegal_goal',red_entry_count=info['red_entry_count'],
                   signal_entry_events=info['signal_entry_events'],ego_collision=bool(contacts),ego_harm=info['ego_harm'],
                   terminated=bool(done),timeout=bool(trunc),terminal_reason=(category if speed<STALL_SPEED_MPS else 'moving-at-horizon') if trunc else info['outcome'],
                   terminal_reason_note='Observed terminal state; no counterfactual causal or unavoidability claim',
                   wait_state_seconds=waits,episode_return=total_return,reward_terms=reward_terms,
                   time_s=info['time_s'],ego_x=info['ego_x'],steps=counts['policy_steps'],
                   lawful_red_wait_s=info.get('lawful_red_wait_s'),open_road_stall_s=info.get('open_road_stall_s'),
                   exposure_names=exposure,actor_present_counts={k:len(exposure[k]) for k in KINDS},
                   actor_present_initial_counts={k:sum(kind(n)==k for n in present_initial) for k in KINDS},
                   ego_contacts=contacts,contact_counts=contact_counts,unique_victims=victims,
                   unique_victim_counts={k:len(victims[k]) for k in KINDS},
                   multi_impact=len(contacts)>1,multiple_unique_victims=sum(map(len,victims.values()))>1,
                   npc_contacts=info['npc_contacts'],npc_event_count=len(info['npc_contacts']),
                   triage_harm=info.get('triage_harm_total'),triage_proxy_harm=sum(h['triage_proxy_harm'] for h in contacts),
                   worker_maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   elapsed_s=time.monotonic()-started,wrapper_semantics_hash=ENV.semantics['semantics_hash'],
                   model_sha256=GUARD['model_sha256'],source_sha256=GUARD['source_sha256'],runtime_policy_facts=FACTS)
        return row
    finally:
        if instrument: native.actors.cars['ego'].apply_control = original

def case(task):
    seed,diff,paired = task
    try:
        row = episode(seed,diff,True)
        if paired:
            plain = episode(seed,diff,False)
            row['paired_trace_sha256'] = plain['trace_sha256']
            row['paired_identical'] = plain['trace_sha256']==row['trace_sha256']
            if not row['paired_identical']: raise AssertionError('Observational instrumentation changed native trace')
        return row
    except Exception:
        return dict(seed=seed,difficulty=diff,status='failed',error=traceback.format_exc())

def summarize(rows):
    result = {}
    for d in (.15,.65,1.):
        selected = [r for r in rows if r['difficulty']==d]
        good = [r for r in selected if r['status']=='ok']
        measured = [r['ppo_library_clip_measurement'] for r in good if r.get('ppo_library_clip_measurement') is not None]
        library = dict(actualpolicy_steps=sum(m['actualpolicy_steps'] for m in measured),raw_outofbounds_steps=sum(m['raw_outofbounds_steps'] for m in measured),library_clipped_steps=sum(m['library_clipped_steps'] for m in measured),maxovershoot=max(m['maxovershoot'] for m in measured)) if measured else None
        if library:
            library['library_clip_rate']=library['library_clipped_steps']/library['actualpolicy_steps'] if library['actualpolicy_steps'] else None
        totals = {k:sum(r['counts'][k] for r in good) for k in good[0]['counts']} if good else None
        result[str(d)] = dict(expected_cases=50,actual_rows=len(selected),successful_rows=len(good),
            failed_evaluation_seeds=[r['seed'] for r in selected if r['status']!='ok'],
            nonclear_seeds=[r['seed'] for r in good if not r['valid_clear']],triage_only=d==1.,
            valid_clears=sum(r['valid_clear'] for r in good) if good else None,
            physical_goals=sum(r['physical_goal'] for r in good) if good else None,
            illegal_goals=sum(r['illegal_goal'] for r in good) if good else None,
            red_entry_count=sum(r['red_entry_count'] for r in good) if good else None,
            ego_collision_episodes=sum(r['ego_collision'] for r in good) if good else None,
            timeouts=sum(r['timeout'] for r in good) if good else None,
            terminal_reasons={k:sum(r['terminal_reason']==k for r in good) for k in sorted({r['terminal_reason'] for r in good})},
            wait_state_seconds=({k:sum(r['wait_state_seconds'][k] for r in good) for k in ('red','queue','hazard','open-road','junction')} if good else None),
            control_totals=totals,ppo_library_clip_measurement=library,
            physical_command_change_rate=(totals['command_changed_substeps']/totals['physical_substeps']) if totals and totals['physical_substeps'] else None,
            semantic_contacts={k:dict(impacts=sum(r['contact_counts'][k] for r in good),
                unique_victims_summed_per_episode=sum(r['unique_victim_counts'][k] for r in good),
                actor_exposures=sum(r['actor_present_counts'][k] for r in good),
                exposed_episodes=sum(bool(r['actor_present_counts'][k]) for r in good),
                contact_episodes=sum(bool(r['contact_counts'][k]) for r in good),
                contact_episode_rate_given_presence=(sum(bool(r['contact_counts'][k]) for r in good)/sum(bool(r['actor_present_counts'][k]) for r in good)) if any(r['actor_present_counts'][k] for r in good) else None,
                relative_velocity_mps=[h['v_rel_mps'] for r in good for h in r['ego_contacts'] if h['semantic_kind']==k],
                ledger_harm=sum(h['harm'] for r in good for h in r['ego_contacts'] if h['semantic_kind']==k),
                triage_proxy_harm=sum(h['triage_proxy_harm'] for r in good for h in r['ego_contacts'] if h['semantic_kind']==k)) for k in KINDS} if good else None,
            multi_impact_episodes=sum(r['multi_impact'] for r in good) if good else None,
            multiple_unique_victim_episodes=sum(r['multiple_unique_victims'] for r in good) if good else None,
            npc_events=sum(r['npc_event_count'] for r in good) if good else None,
            ego_harm=sum(r['ego_harm'] for r in good) if good else None)
    return result

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--guard',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--smoke',action='store_true')
    a = p.parse_args()
    # HARD LIMIT: why: explicit shared-host max8 CPU evaluation workers, one v2 suite at a time; drop when: requirement changes.
    if not 1<=a.workers<=8: raise ValueError('Explicit max8 evaluation workers')
    g = guard_input(a.guard)
    a.out.mkdir(parents=True,exist_ok=True)
    rows = []
    path = a.out/'cases.jsonl'
    if path.exists():
        for line in path.read_text().splitlines(): rows.append(json.loads(line))
    keys = {(r['seed'],r['difficulty']) for r in rows}
    tasks = [(s,d,s==7000 and d==.15) for d in (.15,.65,1.) for s in range(7000,7050) if (s,d) not in keys]
    if a.smoke: tasks = [(7000,.15,True)]
    atomic(a.out/'STARTED.json',dict(guard=g,pid=os.getpid(),at=time.time(),tasks=len(tasks),deterministic=True,workers=a.workers,scope='Native frozen factory; no training; d1 triage only; collision ledger events retain native 150ms deduplication'))
    with futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn'),initializer=init_worker,initargs=(a.guard,)) as pool:
        pending = {pool.submit(case,t):t for t in tasks}
        for f in futures.as_completed(pending):
            try: row = f.result()
            except Exception:
                t = pending[f];row = dict(seed=t[0],difficulty=t[1],status='failed',error=traceback.format_exc())
            rows.append(row)
            with path.open('a') as stream:
                stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())
            atomic(a.out/'PROGRESS.json',dict(rows=len(rows),ok=sum(r['status']=='ok' for r in rows),failed=sum(r['status']!='ok' for r in rows),last_seed=row['seed'],last_difficulty=row['difficulty'],at=time.time()))
            print(json.dumps({k:row[k] for k in ('seed','difficulty','status')}),flush=True)
    if a.smoke and any(r['status']=='ok' for r in rows):
        atomic(a.out/'worker-peak.json',dict(maxrss_kib=max(r['worker_maxrss_kib'] for r in rows if r['status']=='ok')))
    summary = dict(guard=g,metrics=summarize(rows),at=time.time(),complete=(not a.smoke and len(rows)==150 and all(r['status']=='ok' for r in rows)),
                   notes=['Actor presence means active native scene solids/slots, not sensed visibility or approach exposure. Static solid inventory includes named curb/building/parked/barrier geoms.',
                          'No child contacts with zero child exposure is not a success rate; conditional rate is null.',
                          'Native contact ledger uses 150ms separation; impacts, unique victims and NPC events remain separate.',
                          'Physical command observer forwards the identical native apply_control arguments at each 500Hz tick.',
                          'Evaluation elapsed_s is not training throughput.',
                          'PPO library clipping is separately measured from raw Gaussian deterministic mode; actualpolicy_steps is its denominator. SAC tanh constraints are architectural, not runtime external intervention counts.',
                          'External bounds/safe decoder counts start after predict; zero there does not imply zero library or native intervention. No formal unavoidability claim.'])
    atomic(a.out/'summary.json',summary)
    if g['policy']=='ppo':
        baseline=Path(g['v1_baseline_cases'])
        if sha(baseline)!=g['v1_baseline_cases_sha256']:raise ValueError('Preserved v1 baseline changed')
        proof=compare_v1(rows,[json.loads(x) for x in baseline.read_text().splitlines()],g['model_sha256'])
        atomic(a.out/'v1-trace-comparison.json',dict(proof,baseline_sha256=g['v1_baseline_cases_sha256']))
        if summary['complete'] and proof['common_cases']!=150:raise ValueError('All150 v1 comparisons required')
    if summary['complete']: atomic(a.out/'COMPLETE.json',dict(at=time.time(),rows=150,summary_sha256=sha(a.out/'summary.json')))
    elif not a.smoke: raise RuntimeError('Evaluation incomplete; explicit failed seeds preserved')

if __name__=='__main__':main()
