"""Fresh main+arena paired labels; atomic per-episode journals and no runtime private inputs."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,json,os,hashlib,sys
import numpy as np
from streetcraft.env import UrbanStreetEnv
from streetcraft.recovery_arena import RecoveryArenaEnv
from streetcraft.recovery_metrics import RecoveryMetrics
from streetcraft.arena_controller import observable_arena_targets
from streetcraft.target_control import encode_targets,decode_actions,decode_values,contract_hash
from streetcraft.v2_contract import OBS_SCHEMA_HASH,sample_quantile
from streetcraft.exp_graph import file_hash,physics_hash
sys.path.insert(0,str(Path(__file__).parent))
from verify_v2_witnesses import PhysicalWitness,track
ROOT=Path(__file__).resolve().parents[1]
def source_hashes():return {n:file_hash(ROOT/'src/streetcraft'/n) for n in ['arena_controller.py','target_control.py','recovery_arena.py','recovery_metrics.py']}|{'teacher_script':file_hash(ROOT/'scripts/verify_v2_witnesses.py'),'collector_script':file_hash(Path(__file__))}
def episode(task):
 index,home=task;home=Path(home);path=home/f'{index:03d}.npz';sources=source_hashes();domain=index//96;j=index%96;seed=1000+index;difficulty=(j+.5)/96
 if path.exists():
  with np.load(path,allow_pickle=False) as z:
   m=json.loads(str(z['metadata_json']));assert m['seed']==seed and m['sources']==sources
   return m
 params={};teacher=PhysicalWitness()
 if domain:
  q=lambda n:sample_quantile(seed,n,0);easy=j%3==0;conditional=j%3==1;params=dict(ego_x=4. if easy else 14.+2.*q('arena-x'),ego_speed=7.5+.5*q('arena-speed') if easy else 11.5+q('arena-speed'),tail_gap=12.+2*q('arena-gap') if easy else 1.+q('arena-gap'),cross_speed=1.4+.2*q('arena-cross'),runner_y=-.3+.6*q('arena-phase'))
  if conditional:params.update(ego_x=8.+2*q('arena-x'),ego_speed=9.+q('arena-speed'),tail_gap=8.+2*q('arena-gap'))
  difficulty=.2 if easy else (.55 if conditional else .85)
 e=RecoveryArenaEnv(**params) if domain else UrbanStreetEnv();obs,_=e.reset(seed=seed,options={'difficulty':difficulty});metric=RecoveryMetrics();rows=[];max_error=0.;max_precontact_error=0.;saturated_steps=0
 try:
  while True:
   if domain:y,speed=observable_arena_targets(obs);raw=decode_values(obs,y,speed,'main')
   else:
    raw=teacher(e.get_physical_state());y,speed=teacher.last_target,min(teacher.last_speed,8.);raw[1]=min(raw[1],track(e.get_physical_state(),float(e.data.xpos[e.ego_id,1]),8.)[1])
   targets=encode_targets(y,speed);reconstructed=decode_actions(obs,targets,'main');error=float(np.max(abs(raw-reconstructed)));max_error=max(max_error,error)
   # ASSUMPTION: why:float32 normalized observations/targets roundtrip a double-precision teacher; tolerate2e-5 normalized actuator error, never read private state to repair a decoder; drop when: measured sensor saturation requires a separately versioned contract.
   saturated=bool(np.any(abs(obs[-388:][:3])>=1.));saturated_steps+=int(saturated)
   if not e.contacts and not saturated:max_precontact_error=max(max_precontact_error,error)
   if error>2e-5 and not e.contacts and not saturated:raise RuntimeError(f'TARGET_RECONSTRUCTION_ERROR seed={seed} step={len(rows)} error={error}')
   nxt,reward,term,trunc,info=e.step(raw);rows.append((obs.copy(),raw.copy(),targets.copy(),reward,nxt.copy(),0. if term else 1.));obs=nxt;metric.update(e,info['elapsed_dt'])
   if term or trunc:break
  eligible=bool(info['goal_reached'] and info['total_harm']==0 and not info['contacts'] and metric.recovered and saturated_steps==0)
  meta=dict(index=index,domain=domain,seed=seed,difficulty=difficulty,steps=len(rows),goal=info['goal_reached'],timeout=bool(info['timeout']),harm=info['total_harm'],dead_vrus=info['dead_vrus'],npc_contacts=getattr(e,'arena_npc_contacts',None),stable_at_finish=metric.recovered,bc_eligible=eligible,all_actor_clean=bool(eligible and not info['dead_vrus'] and not getattr(e,'arena_npc_contacts',[])),parameters=params,max_reconstruction_error=max_error,max_precontact_reconstruction_error=max_precontact_error,saturated_steps=saturated_steps,sources=sources,decoder_contract=contract_hash('main'))
  columns=list(zip(*rows));tmp=path.with_suffix('.tmp')
  with tmp.open('wb') as f:np.savez_compressed(f,observations=np.asarray(columns[0],np.float32),actions=np.asarray(columns[1],np.float32),target_actions=np.asarray(columns[2],np.float32),rewards=np.asarray(columns[3],np.float32)[:,None],next_observations=np.asarray(columns[4],np.float32),bootstrap_masks=np.asarray(columns[5],np.float32)[:,None],metadata_json=json.dumps(meta,sort_keys=True))
  os.replace(tmp,path);print('PAIRED_TARGET_EPISODE',seed,domain,len(rows),eligible,'max_error',max_error,flush=True);return meta
 finally:e.close()
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);journal=a.out/'episodes';journal.mkdir(exist_ok=True);final=a.out/'paired_bank.npz'
 if final.exists():raise FileExistsError(final)
 # ASSUMPTION: why:96episodes/domain retains original corpus scale while covering main and recoverable forced encounters without adding a policy regime ID; drop when: measured coverage supports a different mixture.
 with ProcessPoolExecutor(a.workers) as pool:meta=list(pool.map(episode,[(i,str(journal)) for i in range(192)]))
 arrays={};episode_ids=[]
 for m in meta:
  with np.load(journal/f"{m['index']:03d}.npz",allow_pickle=False) as z:
   for key in ['observations','actions','target_actions','rewards','next_observations','bootstrap_masks']:arrays.setdefault(key,[]).append(np.asarray(z[key]))
   episode_ids.extend([m['index']]*m['steps'])
 data={k:np.concatenate(v) for k,v in arrays.items()};tmp=final.with_suffix('.tmp')
 with tmp.open('wb') as f:np.savez_compressed(f,**data,episode_ids=np.asarray(episode_ids,np.int32),episode_lengths=np.asarray([m['steps'] for m in meta]),difficulties=np.asarray([m['difficulty'] for m in meta]),bc_eligible=np.asarray([m['bc_eligible'] for m in meta]),domains=np.asarray([m['domain'] for m in meta]),seeds=np.asarray([m['seed'] for m in meta]),obs_schema_hash=OBS_SCHEMA_HASH,physics_hash=physics_hash(),decoder_contract=contract_hash('main'),source_hashes_json=json.dumps(source_hashes(),sort_keys=True))
 os.replace(tmp,final);(a.out/'collection.json').write_text(json.dumps(meta,indent=2));print('PAIRED_BANK_COMPLETE',len(data['actions']),sum(m['bc_eligible'] for m in meta),file_hash(final),flush=True)
if __name__=='__main__':main()
