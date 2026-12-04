"""Initialize the real SAC actor/critics from frozen demonstrations; no online data."""
import argparse,json,time
from pathlib import Path
from dataclasses import asdict
import numpy as np
import torch
from streetcraft.sac_rlpd import StratifiedDemoBank,LayerNormSACPolicy,MixedReplayBuffer
from streetcraft.train_ppo import CachedTimedSAC
from streetcraft.train_v2 import checkpoint,evaluate
from streetcraft.sweep import BASE,inference
from streetcraft.exp_graph import file_hash
from streetcraft.v2_contract import OBS_SCHEMA_HASH,RewardConfig
from streetcraft.vector_env import make_v2_vec

def corpus(path,bank,gamma):
 with np.load(path,allow_pickle=False) as z:
  lengths=z['episode_lengths'];ends=np.cumsum(lengths)-1;starts=np.r_[0,ends[:-1]+1]
  clear=z['features'][ends,1].astype(bool);dirty=np.zeros(len(ends),bool)
  if len(z['impacts']):dirty[np.searchsorted(ends,z['impacts'][:,0].astype(int))]=True
  terminal=bank.bootstrap_masks[ends,0]==0
  clean=clear&~dirty
  actor_groups=[];critic_groups=[];returns=np.zeros(len(bank.actions),np.float32)
  for lo in (0,32,64):
   actor_groups.append(np.array([(starts[i],lengths[i]) for i in range(lo,lo+32) if clean[i]],np.int64).reshape(-1,2))
   critic_groups.append(np.array([(starts[i],lengths[i]) for i in range(lo,lo+32) if terminal[i]],np.int64).reshape(-1,2))
  for i in np.flatnonzero(terminal):
   value=0.
   for k in range(int(ends[i]),int(starts[i])-1,-1):value=float(bank.rewards[k,0])+gamma*value;returns[k]=value
  receipt=dict(clean_actor_episodes=int(clean.sum()),terminal_mc_episodes=int(terminal.sum()),excluded_mc_timeouts=int((~terminal).sum()),actor_per_band=[len(g) for g in actor_groups],critic_per_band=[len(g) for g in critic_groups],actor_seeds=z['seeds'][clean].tolist())
 return actor_groups,critic_groups,returns,receipt

def sample(groups,rng,size):
 groups=[g for g in groups if len(g)]
 if not groups:raise ValueError('No eligible demonstration episodes')
 # ASSUMPTION: why: equal band/episode sampling avoids long stopped traces dominating imitation; drop when: matched validation favors another sampler.
 result=[]
 for i,g in enumerate(groups):
  quota=size//len(groups)+(i<size%len(groups));pairs=g[rng.randint(len(g),size=quota)]
  result.append(pairs[:,0]+rng.randint(pairs[:,1]))
 return np.concatenate(result)

def main():
 p=argparse.ArgumentParser();p.add_argument('--bank',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--revision',required=True);p.add_argument('--actor-steps',type=int,default=5000);p.add_argument('--critic-steps',type=int,default=5000);p.add_argument('--device',default='cuda');a=p.parse_args()
 torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=False)
 cfg=BASE|dict(n_envs=1,buffer_size=1,demo_batch_size=0,ent_coef_min=.005,prior_actor_steps=a.actor_steps,prior_critic_steps=a.critic_steps)
 env=make_v2_vec(cfg['reward_config'],cases=[(6000,.2)])
 model=CachedTimedSAC(LayerNormSACPolicy,env,buffer_size=1,replay_buffer_class=MixedReplayBuffer,replay_buffer_kwargs={'demo_batch_size':0},seed=0,device=a.device,ent_coef='auto_0.02',ent_coef_min=.005,gamma=cfg['gamma'])
 bank=StratifiedDemoBank.load(a.bank,cfg['reward_config']);ag,cg,returns,receipt=corpus(a.bank,bank,cfg['gamma']);rng=np.random.RandomState(0);started=time.monotonic()
 try:
  for kind,steps in [('actor',a.actor_steps),('critic',a.critic_steps)]:
   for step in range(steps):
    idx=sample(ag if kind=='actor' else cg,rng,256)
    obs=torch.as_tensor(bank.observations[idx],device=model.device);actions=torch.as_tensor(bank.actions[idx],device=model.device)
    if kind=='actor':
     features=model.actor.extract_features(obs,model.actor.features_extractor);mean=torch.tanh(model.actor.mu(model.actor.latent_pi(features)))
     loss=torch.nn.functional.mse_loss(mean,actions);opt=model.actor.optimizer
    else:
     target=torch.as_tensor(returns[idx,None],device=model.device);loss=sum(torch.nn.functional.mse_loss(q,target) for q in model.critic(obs,actions));opt=model.critic.optimizer
    opt.zero_grad();loss.backward();opt.step()
    if (step+1)%500==0:print(kind,step+1,'loss',float(loss.detach().cpu()),flush=True)
  model.critic_target.load_state_dict(model.critic.state_dict())
  # ASSUMPTION: why: modest initial noise preserves a cloned lane controller while SAC tunes exploration; drop when: matched online evidence rejects it.
  with torch.no_grad():model.actor.log_std.weight.zero_();model.actor.log_std.bias.fill_(-2.)
  receipt.update(actor_updates=a.actor_steps,critic_mc_updates=a.critic_steps,online_transitions=0,elapsed_pretrain_seconds=time.monotonic()-started,pretraining_source_sha256=file_hash(Path(__file__)))
  meta=dict(node_id='BC_MC_prior_s0',git_sha=a.revision,obs_schema_hash=OBS_SCHEMA_HASH,bank_hash=file_hash(a.bank),inference_hash=inference(cfg),config=cfg,timesteps=0,updates=0,pretraining=receipt,critic_status='Monte Carlo demonstration return initialization; not online SAC calibrated',evaluation_status='pending')
  raw=checkpoint(model,a.out,'0online_BC_MC',meta)
  (a.out/'pretraining.json').write_text(json.dumps(receipt,indent=2));print('PRIOR_WEIGHTS_READY',raw,receipt,flush=True)
  metrics={split:evaluate(model,cfg,split) for split in ('val','dev')}
  (a.out/'evaluation.json').write_text(json.dumps(metrics,indent=2));print('PRIOR_EVALUATED',{s:{b:v['clears'] for b,v in rows.items()} for s,rows in metrics.items()},flush=True)
 finally:env.close()
if __name__=='__main__':main()
