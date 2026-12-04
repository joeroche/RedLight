"""Matched corrected-teacher raw versus internal-target BC; both policies output raw Gym actions."""
from pathlib import Path
import argparse,json,time
import numpy as np,torch
from stable_baselines3 import SAC
from streetcraft.env import UrbanStreetEnv
from streetcraft.recovery_arena import RecoveryArenaEnv
from streetcraft.structured_actor import StructuredSACPolicy
from streetcraft.target_actor import TargetSACPolicy,assert_zero_entropy
from streetcraft.target_control import contract_hash
from streetcraft.exp_graph import file_hash,physics_hash
from streetcraft.v2_contract import OBS_SCHEMA_HASH
from train_arena_actor import panel,trial

def main():
 p=argparse.ArgumentParser();p.add_argument('--bank',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--revision',required=True);p.add_argument('--device',default='cuda');p.add_argument('--updates',type=int,default=10000);a=p.parse_args();a.out.mkdir(exist_ok=False,parents=True);torch.set_num_threads(1)
 with np.load(a.bank,allow_pickle=False) as z:
  assert str(z['decoder_contract'])==contract_hash('main') and str(z['obs_schema_hash'])==OBS_SCHEMA_HASH
  x=torch.as_tensor(z['observations'],device=a.device);raw=torch.as_tensor(z['actions'],device=a.device);targets=torch.as_tensor(z['target_actions'],device=a.device);ids=np.array(z['episode_ids']);eligible=np.array(z['bc_eligible']);domains=np.array(z['domains']);lengths=np.array(z['episode_lengths'])
 indices={d:np.flatnonzero(eligible[ids]&(domains[ids]==d)) for d in [0,1]};assert all(len(v)>0 for v in indices.values());receipts=[]
 for name,policy in [('raw_control',StructuredSACPolicy),('target_selector',TargetSACPolicy)]:
  out=a.out/name;out.mkdir();env=RecoveryArenaEnv();kwargs=dict(canonical_groups=True,residual_control=False)
  if name=='target_selector':kwargs['decoder_contract']='main'
  model=SAC(policy,env,policy_kwargs=kwargs,buffer_size=64,ent_coef=0.,seed=0,device=a.device);assert_zero_entropy(model);optimizer=torch.optim.Adam(model.actor.parameters(),lr=3e-4);rng=np.random.default_rng(0);started=time.monotonic()
  # ASSUMPTION: why:equal-domain128+128 batches retain fullstreet andforcedmaneuver coverage; matched seed,indices,256wide network/10k updates isolate this representation+feedback prior; drop when: measured distribution/phase errors support another sampler.
  for k in range(a.updates):
   choice=np.r_[rng.choice(indices[0],128),rng.choice(indices[1],128)];batch=torch.as_tensor(choice,device=a.device)
   prediction=model.actor.target_actions(x[batch],True) if name=='target_selector' else model.actor(x[batch],deterministic=True);labels=targets[batch] if name=='target_selector' else raw[batch];loss=(prediction-labels).square().mean();optimizer.zero_grad();loss.backward()
   # ASSUMPTION: why:clip aggregateBC gradient at1 for bothmatchedfits, matching prior arena fitting; drop when: measured unclipped fitting improves closedloop outcomes.
   torch.nn.utils.clip_grad_norm_(model.actor.parameters(),1.);optimizer.step()
   if (k+1)%1000==0:print('PAIRED_BC',name,k+1,float(loss.item()),'updates/s',(k+1)/(time.monotonic()-started),flush=True)
  model.actor.log_std.weight.data.zero_();model.actor.log_std.bias.data.fill_(-2.);model.save(out/'model');loaded=SAC.load(out/'model.zip',device='cpu');probe=x[:64].detach().cpu().numpy();np.testing.assert_allclose(model.predict(probe,deterministic=True)[0],loaded.predict(probe,deterministic=True)[0],atol=2e-5,rtol=0)
  result=dict(name=name,git_sha=a.revision,model_sha256=file_hash(out/'model.zip'),bank_sha256=file_hash(a.bank),obs_schema_hash=OBS_SCHEMA_HASH,physics_hash=physics_hash(),internal_target_contract=contract_hash('main') if name=='target_selector' else None,external_action_units='normalized raw steer/throttle',entropy_coefficient=0.,bc_updates=a.updates,online_transitions=0,critic_trained=False,canonical_groups=True,source_module_sha256={n:file_hash(Path(__file__).resolve().parents[1]/'src/streetcraft'/n) for n in ['target_control.py','target_actor.py','arena_controller.py','recovery_arena.py','recovery_metrics.py']},arena=panel(model));(out/'receipt.json').write_text(json.dumps(result,indent=2));print('PAIRED_ARENA_RESULT',name,sum(v['clean_recovered'] for v in result['arena']),flush=True)
  result['frozen_main']={}
  for split,start in [('val',6000),('dev',7000)]:
   result['frozen_main'][split]=[trial(model,seed,d) for d in [.2,.7,1.] for seed in range(start,start+8)];(out/'receipt.json').write_text(json.dumps(result,indent=2));print('PAIRED_MAIN_RESULT',name,split,sum(v['goal'] for v in result['frozen_main'][split]),flush=True)
  receipts.append(result);(a.out/'receipts.json').write_text(json.dumps(receipts,indent=2));env.close();del model,loaded;torch.cuda.empty_cache()
if __name__=='__main__':main()
