"""Matched corrected-anchor no-traffic/traffic DAgger; two5000-update rounds, no onlineRL."""
from pathlib import Path
import argparse,json,subprocess,sys,time,os
import numpy as np,torch
from stable_baselines3 import SAC
from streetcraft.traffic_correction import collect,traffic_count,load_anchors,sample_anchors,sample_corrections,source_identity
from streetcraft.target_actor import assert_zero_entropy
from streetcraft.target_control import contract_hash
from streetcraft.exp_graph import file_hash,physics_hash
from streetcraft.v2_contract import OBS_SCHEMA_HASH
from dagger_arena_targets import params

def main():
 p=argparse.ArgumentParser();p.add_argument('--arm',choices=['no_traffic','traffic'],required=True);p.add_argument('--initial',type=Path,required=True);p.add_argument('--bank',type=Path,required=True);p.add_argument('--mask',type=Path,required=True);p.add_argument('--expected-bank-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--revision',required=True);p.add_argument('--memory-proof',type=Path,required=True);p.add_argument('--eval-workers',type=int,default=4);a=p.parse_args();assert not a.out.exists();torch.set_num_threads(1);initial=json.loads((a.initial/'receipt.json').read_text());assert file_hash(a.initial/'model.zip')==initial['model_sha256'];assert initial['physics_hash']==physics_hash()and initial['obs_schema_hash']==OBS_SCHEMA_HASH and initial['internal_target_contract']==contract_hash('main');anchors,groups,mask=load_anchors(a.bank,a.mask,a.expected_bank_sha);a.out.mkdir(parents=True);model=SAC.load(a.initial/'model.zip',device='cuda');assert_zero_entropy(model);optimizer=torch.optim.Adam(model.actor.parameters(),lr=1e-4);rng=np.random.default_rng(0);x=torch.as_tensor(anchors['observations'],device=model.device);y=torch.as_tensor(anchors['targets'],device=model.device);episodes=[];receipts=[]
 for rnd in [1,2]:
  home=a.out/f'round{rnd}';home.mkdir();journal=home/'episodes';journal.mkdir();start=time.monotonic();current_sha=initial['model_sha256']if rnd==1 else receipts[-1]['model_sha256'];round_rows=[]
  for i in range(24):
   seed=2000+24*(rnd-1)+i;parameters,difficulty=params(seed,i);count=traffic_count(i,a.arm);xx,yy,phase,meta=collect(model,seed,parameters,difficulty,count,journal/f'{i:03d}.npz',current_sha);episodes.append(dict(x=xx,y=yy,phase=phase,count=count,band=i%3));round_rows.append(meta);print('CORRECTIVE_EPISODE',a.arm,rnd,i,count,meta['pairs'],meta['closed_reason'],flush=True)
  # ASSUMPTION: why:matched5000updates/round,50%phase/episode/count-balanced correction and25%percleananchor domain preserve baselinewhiletargetingcontextdrift; drop when: measured forgetting/underfit supports another sampler.
  for k in range(5000):
   ids=np.r_[sample_anchors(groups,0,64,rng),sample_anchors(groups,1,64,rng)];xx,yy=sample_corrections(episodes,128,rng);bx=torch.cat((x[ids],torch.as_tensor(xx,device=model.device)));by=torch.cat((y[ids],torch.as_tensor(yy,device=model.device)));pred=model.actor.target_actions(bx,True);loss=(pred-by).square().mean();optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.actor.parameters(),1.);optimizer.step()
   if(k+1)%1000==0:print('CORRECTIVE_UPDATE',a.arm,rnd,k+1,float(loss.item()),flush=True)
  model.save(home/'pending_model.zip');os.replace(home/'pending_model.zip',home/'model.zip');loaded=SAC.load(home/'model.zip',device='cpu');probe=np.r_[anchors['observations'][:64],np.concatenate([z['x']for z in episodes if len(z['x'])])[-128:]];gpu=model.predict(probe,deterministic=True)[0];cpu=loaded.predict(probe,deterministic=True)[0];difference=float(np.max(abs(gpu-cpu)));np.testing.assert_allclose(gpu,cpu,atol=2e-5,rtol=0);del loaded
  r=dict(arm=a.arm,round=rnd,git_sha=a.revision,model_sha256=file_hash(home/'model.zip'),initial_model_sha256=initial['model_sha256'],physics_hash=physics_hash(),obs_schema_hash=OBS_SCHEMA_HASH,internal_target_contract=contract_hash('main'),bank_sha256=a.expected_bank_sha,anchor_mask_sha256=file_hash(a.mask),corrected_anchor_summary=mask['domains'],collection_sources=source_identity(),bc_updates_this_round=5000,bc_updates_total=5000*rnd,online_rl_transitions=0,critic_trained=False,cpu_reload_max_action_difference=difference,collection_episodes=round_rows);(home/'receipt.json').write_text(json.dumps(r,indent=2))
  command=[sys.executable,'scripts/evaluate_corrective_parallel.py','--checkpoint',str(home),'--out',str(home/'evaluation.json'),'--workers',str(a.eval_workers),'--suite','all','--memory-proof',str(a.memory_proof)]
  with(home/'evaluation.log').open('x')as f:subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=True)
  r['evaluation']=json.loads((home/'evaluation.json').read_text());r['elapsed_seconds']=time.monotonic()-start;(home/'receipt.json').write_text(json.dumps(r,indent=2));receipts.append(r);(a.out/'receipts.json').write_text(json.dumps(receipts,indent=2));print('CORRECTIVE_ROUND_DONE',a.arm,rnd,flush=True)
 print('CORRECTIVE_CAMPAIGN_COMPLETE',a.arm,flush=True)
if __name__=='__main__':main()
