"""Small learnability test: observed-geometry labels, actual learned SAC actor, no runtime teacher."""
from pathlib import Path
import argparse,json,time,hashlib
import numpy as np
import torch
from stable_baselines3 import SAC
from streetcraft.recovery_arena import RecoveryArenaEnv
from streetcraft.recovery_metrics import RecoveryMetrics
from streetcraft.arena_controller import observable_arena_action
from streetcraft.structured_actor import StructuredSACPolicy
from streetcraft.env import UrbanStreetEnv
from streetcraft.v2_contract import sample_quantile,OBS_SCHEMA_HASH
from streetcraft.exp_graph import physics_hash,file_hash


def trial(model,seed,difficulty,parameters=None):
 e=UrbanStreetEnv() if parameters is None else RecoveryArenaEnv(**parameters)
 try:
  obs,_=e.reset(seed=seed,options={'difficulty':difficulty});metrics=None if parameters is None else RecoveryMetrics();smooth=[];previous=0.;started=time.monotonic()
  while True:
   action=model.predict(obs,deterministic=True)[0];smooth.append(float(action[0]-previous)**2);previous=float(action[0]);obs,r,t,tr,info=e.step(action)
   if metrics is not None:metrics.update(e,info['elapsed_dt'])
   if t or tr:break
  return dict(seed=seed,difficulty=difficulty,goal=info['goal_reached'],timeout=info['timeout'],harm=info['total_harm'],contacts=info['contacts'],dead_vrus=info['dead_vrus'],smoothness=float(np.mean(smooth)),seconds=time.monotonic()-started,**({} if metrics is None else dict(recovered=metrics.recovered,npc_contacts=e.arena_npc_contacts,clean_recovered=bool(info['goal_reached'] and metrics.recovered and not info['contacts'] and not info['dead_vrus'] and not e.arena_npc_contacts))))
 finally:e.close()


def panel(model):
 rows=[]
 for seed in range(6000,6005):
  for label,parameters in [('hard',dict(ego_x=14.,ego_speed=12.,tail_gap=1.5,cross_speed=1.5,runner_y=0.)),('nearby',dict(ego_x=14.5,ego_speed=12.3,tail_gap=1.8,cross_speed=1.6,runner_y=-.3)),('easy',dict(ego_x=4.,ego_speed=8.,tail_gap=12.,cross_speed=1.5,runner_y=0.))]:
   row=trial(model,seed,.85,parameters);row['mode']=label;rows.append(row);print('LEARNED_ARENA_EVAL',seed,label,row['clean_recovered'],flush=True)
 return rows


def collect(root):
 path=root/'demonstrations.npz'
 if path.exists():return np.load(path,allow_pickle=False)
 obs_all=[];act_all=[];episode_all=[];episodes=[]
 # ASSUMPTION: why:96public training episodes match existing bank scale, with balanced easy/conditional/hard and held-out public arena panel; drop when: measured coverage/learning needs another budget.
 for i,seed in enumerate(range(1000,1096)):
  q=lambda name:sample_quantile(seed,name,0)
  easy=i%3==0;conditional=i%3==1;params=dict(ego_x=4. if easy else 14.+2.*q('arena-x'),ego_speed=7.5+.5*q('arena-speed') if easy else 11.5+q('arena-speed'),tail_gap=12.+2*q('arena-gap') if easy else 1.+q('arena-gap'),cross_speed=1.4+.2*q('arena-cross'),runner_y=-.3+.6*q('arena-phase'))
  if conditional:params.update(ego_x=8.+2*q('arena-x'),ego_speed=9.+q('arena-speed'),tail_gap=8.+2*q('arena-gap'))
  e=RecoveryArenaEnv(**params);o,_=e.reset(seed=seed,options={'difficulty':.2 if easy else (.55 if conditional else .85)});xs=[];ys=[];metric=RecoveryMetrics()
  try:
   while True:
    a=observable_arena_action(o);xs.append(o.copy());ys.append(a.copy());o,r,t,tr,info=e.step(a);metric.update(e,info['elapsed_dt'])
    if t or tr:break
   clean=bool(info['goal_reached'] and metric.recovered and not info['contacts'] and not info['dead_vrus'] and not e.arena_npc_contacts)
   episodes.append(dict(seed=seed,parameters=params,clean=clean,steps=len(xs),harm=info['total_harm'],contacts=info['contacts'],npc_contacts=e.arena_npc_contacts))
   if clean:obs_all.extend(xs);act_all.extend(ys);episode_all.extend([i]*len(xs))
   (root/'collection.json').write_text(json.dumps(episodes,indent=2));print('ARENA_DEMONSTRATION',seed,clean,len(xs),flush=True)
  finally:e.close()
 if not obs_all:raise RuntimeError('NO_CLEAN_ARENA_DEMONSTRATIONS')
 np.savez_compressed(path,observations=np.asarray(obs_all,np.float32),actions=np.asarray(act_all,np.float32),episode_ids=np.asarray(episode_all,np.int32),obs_schema_hash=OBS_SCHEMA_HASH,physics_hash=physics_hash())
 return np.load(path,allow_pickle=False)


def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--device',default='cuda');p.add_argument('--updates',type=int,default=10000);p.add_argument('--collect-only',action='store_true');a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);torch.set_num_threads(1)
 bank=collect(a.out)
 if a.collect_only:return
 x=torch.as_tensor(bank['observations'],device=a.device);y=torch.as_tensor(bank['actions'],device=a.device);receipts=[]
 for canonical in [False,True]:
  name='canonical' if canonical else 'raw';out=a.out/name;out.mkdir(exist_ok=False);env=RecoveryArenaEnv();model=SAC(StructuredSACPolicy,env,policy_kwargs=dict(canonical_groups=canonical,residual_control=False),buffer_size=64,seed=0,device=a.device);optimizer=torch.optim.Adam(model.actor.parameters(),lr=3e-4);rng=np.random.default_rng(0)
  start=time.monotonic()
  # ASSUMPTION: why:equal observed action MSE and matched256sample minibatches isolate group canonicalization; no runtime geometric control prior; drop when: measured action/recovery errors justify one sharper ablation.
  # ASSUMPTION: why:clip aggregate BC gradients at1 to limit isolated saturated-action updates; drop when: matched unclipped fit improves closed-loop recovery.
  for k in range(a.updates):
   ids=torch.as_tensor(rng.integers(0,len(x),size=256),device=a.device);pred=model.actor(x[ids],deterministic=True);loss=(pred-y[ids]).square().mean();optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.actor.parameters(),1.);optimizer.step()
   if (k+1)%1000==0:print('ARENA_BC',name,k+1,float(loss.item()),'updates/s',(k+1)/(time.monotonic()-start),flush=True)
  model.actor.log_std.weight.data.zero_();model.actor.log_std.bias.data.fill_(-2.);model.save(out/'model');sha=file_hash(out/'model.zip');reloaded=SAC.load(out/'model.zip',device='cpu');probe=bank['observations'][0];np.testing.assert_allclose(model.predict(probe,deterministic=True)[0],reloaded.predict(probe,deterministic=True)[0],rtol=1e-5,atol=1e-6)
  result=dict(name=name,model_sha256=sha,updates=a.updates,canonical=canonical,residual_control=False,physics_hash=physics_hash(),obs_schema_hash=OBS_SCHEMA_HASH,domain_source_sha256={n:file_hash(Path(__file__).resolve().parents[1]/'src/streetcraft'/n) for n in ['recovery_arena.py','recovery_metrics.py','arena_controller.py','structured_actor.py']},arena=panel(model));(out/'receipt.json').write_text(json.dumps(result,indent=2))
  # Match original frozen main public val/dev, no arena reset or privileged runtime inputs.
  result['frozen_main']={}
  for split,start_seed in [('val',6000),('dev',7000)]:
   result['frozen_main'][split]=[trial(model,seed,d) for d in [.2,.7,1.] for seed in range(start_seed,start_seed+8)];(out/'receipt.json').write_text(json.dumps(result,indent=2));print('ARENA_MAIN_TRANSFER',name,split,sum(z['goal'] for z in result['frozen_main'][split]),flush=True)
  receipts.append(result);(a.out/'receipts.json').write_text(json.dumps(receipts,indent=2));env.close();del model,reloaded,x,y;torch.cuda.empty_cache();x=torch.as_tensor(bank['observations'],device=a.device);y=torch.as_tensor(bank['actions'],device=a.device)
if __name__=='__main__':main()
