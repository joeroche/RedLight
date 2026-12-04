"""Guarded corrective sampling; frozen actor observations and raw action semantics stay intact."""
from pathlib import Path
import hashlib,json,os
import numpy as np
from streetcraft.recovery_arena import RecoveryArenaEnv
from streetcraft.arena_traffic import TrafficRecoveryArenaEnv
from streetcraft.arena_controller import observable_arena_targets
from streetcraft.target_control import encode_targets,contract_hash
from streetcraft.v2_contract import OBS_SCHEMA_HASH
from streetcraft.exp_graph import file_hash,physics_hash

def source_identity():
 root=Path(__file__).parent
 return {n:file_hash(root/n)for n in ['traffic_correction.py','arena_controller.py','target_control.py','recovery_arena.py','arena_traffic.py','recovery_metrics.py']}
def digest(config):return hashlib.sha256(json.dumps(config,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def traffic_count(index,arm):
 if arm not in ('no_traffic','traffic'):raise ValueError('Unknown corrective arm')
 # ASSUMPTION: why:Latin-cycle marginals give8episodes/count and8/difficulty per24, with crossed rather than perfectly confounded coverage; drop when: measured transfer calls for another coverage distribution.
 return (index//3+index%3)%3 if arm=='traffic'else 0

def build_mask(bank,collection,out,expected_sha):
 if out.exists():raise FileExistsError(out)
 assert file_hash(bank)==expected_sha
 episodes=json.loads(collection.read_text())
 with np.load(bank,allow_pickle=False)as z:
  assert str(z['physics_hash'])==physics_hash()and str(z['obs_schema_hash'])==OBS_SCHEMA_HASH and str(z['decoder_contract'])==contract_hash('main')
  assert len(episodes)==len(z['episode_lengths'])==len(z['bc_eligible']);sources=json.loads(str(z['source_hashes_json']));eligible=[]
  for i,m in enumerate(episodes):
   assert m['index']==i and m['sources']==sources and m['seed']==z['seeds'][i]and m['steps']==z['episode_lengths'][i]and m['bc_eligible']==bool(z['bc_eligible'][i])
   clean=bool(m['bc_eligible']and not m['dead_vrus']and not(m['npc_contacts']or[]));assert clean==m['all_actor_clean'];eligible.append(clean)
  record=dict(bank_sha256=expected_sha,collection_sha256=file_hash(collection),nominal_core_hash=physics_hash(),obs_schema_hash=OBS_SCHEMA_HASH,decoder_contract=contract_hash('main'),original_source_hashes=sources,bc_eligible=eligible,main_npc_car_contacts_caveat='Frozen main journals do not record NPC-only car contacts; main anchors certify zero ego impact and no ambient deaths, not complete all-pair safety.',old_eligible=int(np.sum(z['bc_eligible'])),new_eligible=sum(eligible),excluded_episode_indices=[i for i,m in enumerate(episodes)if m['bc_eligible']and not eligible[i]],excluded_transitions=sum(m['steps']for i,m in enumerate(episodes)if m['bc_eligible']and not eligible[i]),domains=[dict(domain=d,old=sum(bool(m['bc_eligible'])for m in episodes if m['domain']==d),new=sum(eligible[i]for i,m in enumerate(episodes)if m['domain']==d))for d in [0,1]])
 out.write_text(json.dumps(record,indent=2));return record

def load_anchors(bank,mask,expected_sha):
 assert file_hash(bank)==expected_sha;proof=json.loads(mask.read_text());assert proof['bank_sha256']==expected_sha and proof['nominal_core_hash']==physics_hash()and proof['obs_schema_hash']==OBS_SCHEMA_HASH and proof['decoder_contract']==contract_hash('main')
 with np.load(bank,allow_pickle=False)as z:
  assert str(z['physics_hash'])==physics_hash()and str(z['obs_schema_hash'])==OBS_SCHEMA_HASH and str(z['decoder_contract'])==contract_hash('main');assert json.loads(str(z['source_hashes_json']))==proof['original_source_hashes'];eligible=np.asarray(proof['bc_eligible'],bool);lengths=z['episode_lengths'].copy();domains=z['domains'].copy();difficulties=z['difficulties'].copy();assert eligible.shape==lengths.shape and int(eligible.sum())==proof['new_eligible']
  data=dict(observations=z['observations'].copy(),targets=z['target_actions'].copy());starts=np.r_[0,np.cumsum(lengths[:-1])];groups={}
  for i in np.flatnonzero(eligible):groups.setdefault((int(domains[i]),min(2,int(3*difficulties[i]))),[]).append((int(starts[i]),int(lengths[i])))
  assert {k[0]for k in groups}=={0,1};return data,groups,proof

def sample_anchors(groups,domain,n,rng):
 keys=[k for k in groups if k[0]==domain];rows=[]
 for _ in range(n):
  g=groups[keys[rng.integers(len(keys))]];start,length=g[rng.integers(len(g))];rows.append(start+rng.integers(length))
 return np.asarray(rows,np.int64)

def collect(model,seed,parameters,difficulty,count,path,initial_sha):
 config=dict(seed=seed,parameters=parameters,difficulty=difficulty,oncoming_count=count,oncoming_x=92.,oncoming_speed=12.,initial_sha=initial_sha,obs_schema_hash=OBS_SCHEMA_HASH,nominal_core_hash=physics_hash(),decoder_contract=contract_hash('main'),sources=source_identity());identity=digest(config)
 if path.exists():
  with np.load(path,allow_pickle=False)as z:
   meta=json.loads(str(z['metadata_json']));assert meta['collection_identity']==identity and meta['config']==config;return z['observations'].copy(),z['target_actions'].copy(),z['phase'].copy(),meta
 e=RecoveryArenaEnv(**parameters)if count==0 else TrafficRecoveryArenaEnv(**parameters,oncoming_count=count,oncoming_x=92.,oncoming_speed=12.);obs,_=e.reset(seed=seed,options={'difficulty':difficulty});xs=[];ys=[];phases=[];times=[];closed_reason=None
 try:
  while True:
   if closed_reason is None:
    if e.contacts:closed_reason='ego_contact'
    elif e.arena_npc_contacts:closed_reason='npc_contact'
    elif e.actors.dead:closed_reason='ambient_death'
   if closed_reason is None:
    y,v=observable_arena_targets(obs);xs.append(obs.copy());ys.append(encode_targets(y,v));times.append(float(e.data.time))
    # ASSUMPTION: why:balance observable encounter decisions against subsequent lane-hold/recovery instead of letting long tails dominate corrective updates; this label is sampling metadata only; drop when: measured phase errors support finer sampling.
    phases.append(int(y!=-1.8 or v==0.))
   action=model.predict(obs,deterministic=True)[0];obs,r,t,tr,info=e.step(action)
   if t or tr:break
  if closed_reason is None:
   if e.contacts:closed_reason='ego_contact'
   elif e.arena_npc_contacts:closed_reason='npc_contact'
   elif e.actors.dead:closed_reason='ambient_death'
  meta=dict(collection_identity=identity,config=config,pairs=len(xs),last_label_time=times[-1]if times else None,closed_reason=closed_reason,goal=info['goal_reached'],timeout=info['timeout'],harm=info['total_harm'],contacts=info['contacts'],dead_vrus=info['dead_vrus'],npc_contacts=e.arena_npc_contacts,executed='learner raw normalized requests only; no expert intervention');tmp=path.with_suffix('.tmp');x=np.asarray(xs,np.float32);y=np.asarray(ys,np.float32);phase=np.asarray(phases,np.int8)
  with tmp.open('wb')as f:np.savez_compressed(f,observations=x,target_actions=y,phase=phase,label_times=np.asarray(times),metadata_json=json.dumps(meta,sort_keys=True))
  os.replace(tmp,path);return x,y,phase,meta
 finally:e.close()

def sample_corrections(episodes,n,rng):
 groups={}
 for j,e in enumerate(episodes):
  if len(e['x']):groups.setdefault((e['count'],e['band']),[]).append(j)
 if not groups:raise ValueError('No eligible corrective prefix')
 keys=list(groups);xx=[];yy=[]
 for _ in range(n):
  group=groups[keys[rng.integers(len(keys))]];episode=episodes[group[rng.integers(len(group))]];phases=np.unique(episode['phase']);phase=phases[rng.integers(len(phases))];ids=np.flatnonzero(episode['phase']==phase);i=ids[rng.integers(len(ids))];xx.append(episode['x'][i]);yy.append(episode['y'][i])
 return np.asarray(xx,np.float32),np.asarray(yy,np.float32)
