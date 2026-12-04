"""Correct an observable target selector on its own drifted arena visits; no teacher execution."""
from pathlib import Path
import argparse,json,os,time
import numpy as np,torch
from stable_baselines3 import SAC
from streetcraft.recovery_arena import RecoveryArenaEnv
from streetcraft.arena_controller import observable_arena_targets
from streetcraft.target_control import encode_targets,contract_hash
from streetcraft.target_actor import assert_zero_entropy
from streetcraft.exp_graph import file_hash,physics_hash
from streetcraft.v2_contract import OBS_SCHEMA_HASH,sample_quantile
from train_arena_actor import panel,trial

def params(seed,i):
 q=lambda n:sample_quantile(seed,n,0);mode=i%3
 if mode==0:return dict(ego_x=4.+q('dagger-x'),ego_speed=7.5+q('dagger-v'),tail_gap=12.+2*q('dagger-g'),cross_speed=1.4+.2*q('dagger-c'),runner_y=-.3+.6*q('dagger-y')),.2
 if mode==1:return dict(ego_x=8.+2*q('dagger-x'),ego_speed=9.+q('dagger-v'),tail_gap=8.+2*q('dagger-g'),cross_speed=1.4+.2*q('dagger-c'),runner_y=-.3+.6*q('dagger-y')),.55
 return dict(ego_x=14.+2*q('dagger-x'),ego_speed=11.5+q('dagger-v'),tail_gap=1.+q('dagger-g'),cross_speed=1.4+.2*q('dagger-c'),runner_y=-.3+.6*q('dagger-y')),.85

def collect(model,seed,i,path,initial_sha):
 if path.exists():
  with np.load(path,allow_pickle=False)as z:
   m=json.loads(str(z['metadata_json']));assert m['seed']==seed and m['initial_sha']==initial_sha;return z['observations'].copy(),z['target_actions'].copy(),m
 parameters,d=params(seed,i);e=RecoveryArenaEnv(**parameters);obs,_=e.reset(seed=seed,options={'difficulty':d});xs=[];ys=[]
 try:
  while True:
   # Privileged state, roles, seed, and difficulty never enter this label function or the deployed actor.
   if not e.contacts:
    y,v=observable_arena_targets(obs);xs.append(obs.copy());ys.append(encode_targets(y,v))
   raw=model.predict(obs,deterministic=True)[0];obs,r,t,tr,info=e.step(raw)
   if t or tr:break
  m=dict(seed=seed,initial_sha=initial_sha,parameters=parameters,difficulty=d,pairs=len(xs),goal=info['goal_reached'],harm=info['total_harm'],dead_vrus=info['dead_vrus'],npc_contacts=e.arena_npc_contacts,executed='learner raw normalized Gymrequests only; no expert intervention',labels='observable arena teacher target decisions on precontact visited states')
  x=np.asarray(xs,np.float32);y=np.asarray(ys,np.float32);tmp=path.with_suffix('.tmp')
  with tmp.open('wb')as f:np.savez_compressed(f,observations=x,target_actions=y,metadata_json=json.dumps(m,sort_keys=True))
  os.replace(tmp,path);print('ARENA_DAGGER_EPISODE',json.dumps(m),flush=True);return x,y,m
 finally:e.close()

def main():
 p=argparse.ArgumentParser();p.add_argument('--initial',type=Path,required=True);p.add_argument('--bank',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--revision',required=True);p.add_argument('--device',default='cuda');a=p.parse_args();a.out.mkdir(exist_ok=False,parents=True);torch.set_num_threads(1)
 initial=json.loads((a.initial/'receipt.json').read_text());assert initial['name']=='target_selector' and initial['critic_trained'] is False and file_hash(a.initial/'model.zip')==initial['model_sha256'];assert initial['internal_target_contract']==contract_hash('main');assert initial['physics_hash']==physics_hash();assert initial['obs_schema_hash']==OBS_SCHEMA_HASH
 model=SAC.load(a.initial/'model.zip',device=a.device);assert_zero_entropy(model)
 with np.load(a.bank,allow_pickle=False)as z:
  assert str(z['decoder_contract'])==contract_hash('main');x=torch.as_tensor(z['observations'],device=a.device);y=torch.as_tensor(z['target_actions'],device=a.device);ids=np.asarray(z['episode_ids']);eligible=np.asarray(z['bc_eligible']);domains=np.asarray(z['domains'])
 groups={d:np.flatnonzero(eligible[ids]&(domains[ids]==d))for d in [0,1]};assert all(len(v)>0 for v in groups.values());optimizer=torch.optim.Adam(model.actor.parameters(),lr=1e-4);rng=np.random.default_rng(0);cx=[];cy=[];receipts=[]
 # ASSUMPTION: why:two24episode rounds test drift correction with equal8easy/conditional/hard encounters and no per-seed evaluation tuning; drop when: measured closedloop improvement justifies a longer corrective campaign.
 for rnd in [1,2]:
  home=a.out/f'round{rnd}';home.mkdir();journal=home/'episodes';journal.mkdir();episodes=[];start=time.monotonic();round_initial_sha=file_hash(a.initial/'model.zip') if rnd==1 else receipts[-1]['model_sha256']
  for i in range(24):
   xx,yy,m=collect(model,2000+24*(rnd-1)+i,i,journal/f'{i:03d}.npz',round_initial_sha);cx.append(xx);cy.append(yy);episodes.append(m)
  corrections_x=torch.as_tensor(np.concatenate(cx),device=a.device);corrections_y=torch.as_tensor(np.concatenate(cy),device=a.device)
  # ASSUMPTION: why:128corrective/64main/64arena anchors preserve fullstreet behavior and oldclean recovery while emphasizing learner drift;5000updates/LR1e-4 match prior short DAgger probes; drop when: measured forgetting/underfitting supports another mixture.
  for k in range(5000):
   anchors=np.r_[rng.choice(groups[0],64),rng.choice(groups[1],64)];correct=rng.integers(0,len(corrections_x),size=128);xx=torch.cat((x[anchors],corrections_x[correct]));yy=torch.cat((y[anchors],corrections_y[correct]));pred=model.actor.target_actions(xx,True);loss=(pred-yy).square().mean();optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.actor.parameters(),1.);optimizer.step()
   if(k+1)%1000==0:print('ARENA_DAGGER_FIT',rnd,k+1,float(loss.item()),flush=True)
  model.save(home/'model');loaded=SAC.load(home/'model.zip',device='cpu');probe=x[:64].detach().cpu().numpy();np.testing.assert_allclose(model.predict(probe,deterministic=True)[0],loaded.predict(probe,deterministic=True)[0],atol=2e-5,rtol=0);del loaded
  r=dict(round=rnd,revision=a.revision,initial_model_sha256=initial['model_sha256'],model_sha256=file_hash(home/'model.zip'),bank_sha256=file_hash(a.bank),nominal_core_hash=physics_hash(),obs_schema_hash=OBS_SCHEMA_HASH,target_contract=contract_hash('main'),online_rl_transitions=0,critic_trained=False,episodes=episodes,corrective_pairs=len(corrections_x),arena=panel(model),frozen_main={});(home/'receipt.json').write_text(json.dumps(r,indent=2))
  for split,start_seed in [('val',6000),('dev',7000)]:
   r['frozen_main'][split]=[trial(model,seed,d)for d in [.2,.7,1.]for seed in range(start_seed,start_seed+8)];(home/'receipt.json').write_text(json.dumps(r,indent=2));print('ARENA_DAGGER_MAIN',rnd,split,sum(v['goal']for v in r['frozen_main'][split]),flush=True)
  r['elapsed_seconds']=time.monotonic()-start;receipts.append(r);(a.out/'receipts.json').write_text(json.dumps(receipts,indent=2));print('ARENA_DAGGER_ROUND_DONE',rnd,sum(v['clean_recovered']for v in r['arena']),flush=True)
 print('ARENA_DAGGER_COMPLETE',flush=True)
if __name__=='__main__':main()
