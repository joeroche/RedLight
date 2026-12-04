"""Initialize the real SAC actor/critics from frozen demonstrations; no online data."""
import argparse,json,time
from pathlib import Path
from dataclasses import asdict
import numpy as np
import torch
from streetcraft.sac_rlpd import StratifiedDemoBank,LayerNormSACPolicy,MixedReplayBuffer
from streetcraft.train_ppo import CachedTimedSAC
from streetcraft.train_v2 import checkpoint,evaluate,load_inference_checkpoint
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
 p=argparse.ArgumentParser();p.add_argument('--bank',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--revision',required=True);p.add_argument('--actor-steps',type=int,default=5000);p.add_argument('--critic-steps',type=int,default=5000);p.add_argument('--actor-initializer',type=Path);p.add_argument('--reuse-actor-evaluation',type=Path);p.add_argument('--gamma',type=float,default=BASE['gamma']);p.add_argument('--clear-reward',type=float,default=BASE['reward_config']['clear_reward']);p.add_argument('--device',default='cuda');a=p.parse_args()
 if not 0<a.gamma<1 or not np.isfinite(a.clear_reward) or a.clear_reward<=0:raise ValueError('Invalid discount/clear reward')
 torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=False)
 cfg=BASE|dict(gamma=a.gamma,reward_config=BASE['reward_config']|dict(clear_reward=a.clear_reward),initial_entropy=.02,n_envs=1,buffer_size=1,demo_batch_size=0,ent_coef_min=.005,prior_actor_steps=a.actor_steps,prior_critic_steps=a.critic_steps)
 env=make_v2_vec(cfg['reward_config'],cases=[(6000,.2)])
 model=CachedTimedSAC(LayerNormSACPolicy,env,buffer_size=1,replay_buffer_class=MixedReplayBuffer,replay_buffer_kwargs={'demo_batch_size':0},seed=0,device=a.device,ent_coef='auto_0.02',ent_coef_min=.005,gamma=cfg['gamma'])
 actor_reference=None;actor_provenance=None
 if a.actor_initializer:
  actor_reference,reference_meta=load_inference_checkpoint(a.actor_initializer,device=a.device)
  if actor_reference.policy.__class__ is not model.policy.__class__:raise ValueError('Actor initializer architecture mismatch')
  model.actor.load_state_dict(actor_reference.actor.state_dict())
  actor_provenance=dict(model_sha256=reference_meta['model_sha256'],metadata_sha256=file_hash(a.actor_initializer/'metadata.json'),new_actor_updates=a.actor_steps,mode='actor-only import; fresh critics trained on current reward/discount')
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
  if not all(torch.isfinite(v).all().item() for v in model.policy.parameters()):raise ValueError('Non-finite offline prior parameters')
  receipt.update(actor_initializer=actor_provenance,actor_updates=a.actor_steps,critic_mc_updates=a.critic_steps,online_transitions=0,elapsed_pretrain_seconds=time.monotonic()-started,pretraining_source_sha256=file_hash(Path(__file__)))
  meta=dict(node_id='BC_MC_prior_s0',git_sha=a.revision,obs_schema_hash=OBS_SCHEMA_HASH,bank_hash=file_hash(a.bank),inference_hash=inference(cfg),config=cfg,timesteps=0,updates=0,pretraining=receipt,critic_status='Monte Carlo demonstration return initialization; not online SAC calibrated',evaluation_status='pending')
  raw=checkpoint(model,a.out,'0online_BC_MC',meta)
  (a.out/'pretraining.json').write_text(json.dumps(receipt,indent=2));print('PRIOR_WEIGHTS_READY',raw,receipt,flush=True)
  reuse=False
  if a.reuse_actor_evaluation and actor_reference is not None:
   # Canonical evaluation uses default costs, so changed clear reward may also reuse identical physical actor outcomes from the verified default-cost reference.
   from dataclasses import asdict
   from streetcraft.v2_contract import RewardConfig
   reuse=all(torch.equal(v,actor_reference.actor.state_dict()[k]) for k,v in model.actor.state_dict().items()) and reference_meta['config']['reward_config']==asdict(RewardConfig())
   reuse=reuse and reference_meta['config']['eval_seeds_per_band']==cfg['eval_seeds_per_band']
  if reuse:
   if a.reuse_actor_evaluation.resolve().parent!=a.actor_initializer.resolve().parent:raise ValueError('Reference evaluation must belong to the actor initializer run')
   import hashlib
   digest=hashlib.sha256()
   for name,value in sorted(model.actor.state_dict().items()):digest.update(name.encode());digest.update(value.detach().cpu().numpy().tobytes())
   actor_digest=digest.hexdigest()
   metrics=json.loads(a.reuse_actor_evaluation.read_text())
   for split,start in [('val',6000),('dev',7000)]:
    assert set(metrics[split])=={'0.2','0.7','1.0'}
    for values in metrics[split].values():assert [r['seed'] for r in values['per_seed']]==list(range(start,start+cfg['eval_seeds_per_band']))
   proof=dict(actor_state_sha256=actor_digest,mode='Reused prior measured public outcomes after exact actor-state/architecture identity verification; not a fresh rollout',reference_checkpoint=str(a.actor_initializer),reference_model_sha256=reference_meta['model_sha256'],reference_evaluation_sha256=file_hash(a.reuse_actor_evaluation),reference_evaluation=str(a.reuse_actor_evaluation),canonical_reward_config=asdict(RewardConfig()))
   (a.out/'evaluation_identity_proof.json').write_text(json.dumps(proof,indent=2));print('EVALUATION_REUSED_EXACT_ACTOR_IDENTITY',proof,flush=True)
  else:metrics={split:evaluate(model,cfg,split) for split in ('val','dev')}
  (a.out/'evaluation.json').write_text(json.dumps(metrics,indent=2));checkpoint(model,a.out,'0online_BC_MC_evaluated',meta|dict(evaluation_status='complete',evaluation_protocol=('exact actor identity reuse' if reuse else 'fresh canonical nominal rollout'),eval_metrics=metrics),weights_path=raw/'model.zip');print('PRIOR_EVALUATED',{s:{b:v['clears'] for b,v in rows.items()} for s,rows in metrics.items()},flush=True)
 finally:env.close()
if __name__=='__main__':main()
