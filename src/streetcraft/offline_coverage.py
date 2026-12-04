"""Matched extra-fitting versus additional public-training demonstration coverage."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from streetcraft.sac_rlpd import StratifiedDemoBank
from streetcraft.exp_graph import file_hash
from streetcraft.train_v2 import load_inference_checkpoint, checkpoint, evaluate, evaluation_lease
from streetcraft.v2_contract import OBS_SCHEMA_HASH
from streetcraft.sweep import inference


def corpus(paths, gamma):
    observations=[];actions=[];returns=[];ag=[[],[],[]];cg=[[],[],[]];seen=set();offset=0;receipts=[]
    for path in paths:
        bank=StratifiedDemoBank.load(path)
        with np.load(path,allow_pickle=False) as z:
            seeds=set(map(int,z['seeds']))
            if seen&seeds:raise ValueError('Overlapping training demonstration seeds')
            seen|=seeds
            lengths=z['episode_lengths'];ends=np.cumsum(lengths)-1;starts=np.r_[0,ends[:-1]+1]
            terminal=bank.bootstrap_masks[ends,0]==0
            clean=z['features'][ends,1].astype(bool)&terminal
            if len(z['impacts']):clean[np.searchsorted(ends,z['impacts'][:,0].astype(int))]=False
            values=np.zeros(len(bank.actions),np.float32)
            for i in np.flatnonzero(terminal):
                value=0.
                for k in range(int(ends[i]),int(starts[i])-1,-1):
                    value=float(bank.rewards[k,0])+gamma*value;values[k]=value
            for band in range(3):
                for i in range(band*32,(band+1)*32):
                    pair=(offset+int(starts[i]),int(lengths[i]))
                    if clean[i]:ag[band].append(pair)
                    if terminal[i]:cg[band].append(pair)
            observations.append(bank.observations);actions.append(bank.actions);returns.append(values)
            receipts.append(dict(path=str(path),sha256=file_hash(path),episodes=96,clean_actor_episodes=int(clean.sum()),terminal_mc_episodes=int(terminal.sum()),excluded_mc_timeouts=int((~terminal).sum()),seeds=sorted(seeds)))
            offset+=len(bank.actions)
        del bank
    return (np.concatenate(observations),np.concatenate(actions),np.concatenate(returns),
            [np.asarray(g,np.int64).reshape(-1,2) for g in ag],
            [np.asarray(g,np.int64).reshape(-1,2) for g in cg],receipts)


def sample(groups,rng,size=256):
    groups=[g for g in groups if len(g)]
    if not groups:raise ValueError('No eligible training episodes')
    rows=[]
    # ASSUMPTION: why: equal band/episode quotas match the original96-demo sampler; drop when: measured validation supports another sampling measure.
    for i,g in enumerate(groups):
        n=size//len(groups)+(i<size%len(groups));pairs=g[rng.randint(len(g),size=n)]
        rows.append(pairs[:,0]+rng.randint(pairs[:,1]))
    return np.concatenate(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--banks',type=Path,nargs='+',required=True);p.add_argument('--prior',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--revision',required=True)
    # ASSUMPTION: why:5000extra actor/MC updates match the first prior budget and separate more fitting from more coverage; drop when: loss/validation curves justify another matched budget.
    p.add_argument('--actor-steps',type=int,default=5000);p.add_argument('--critic-steps',type=int,default=5000)
    p.add_argument('--lease-store',type=Path,required=True);p.add_argument('--device',default='cuda')
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=False)
    model,parent=load_inference_checkpoint(a.prior,a.device);cfg=dict(parent['config'])
    obs,actions,returns,ag,cg,data=corpus(a.banks,cfg['gamma']);rng=np.random.RandomState(0);started=time.monotonic()
    for kind,steps in [('actor',a.actor_steps),('critic',a.critic_steps)]:
        for step in range(steps):
            idx=sample(ag if kind=='actor' else cg,rng);x=torch.as_tensor(obs[idx],device=model.device);target=torch.as_tensor(actions[idx],device=model.device)
            if kind=='actor':
                actor=model.actor;features=actor.extract_features(x,actor.features_extractor)
                mean=torch.tanh(actor.mu(actor.latent_pi(features)));loss=torch.nn.functional.mse_loss(mean,target);opt=actor.optimizer
            else:
                y=torch.as_tensor(returns[idx,None],device=model.device);loss=sum(torch.nn.functional.mse_loss(q,y) for q in model.critic(x,target));opt=model.critic.optimizer
            opt.zero_grad();loss.backward();opt.step()
            if (step+1)%500==0:print('COVERAGE_FIT',kind,step+1,'loss',float(loss.detach().cpu()),flush=True)
    model.critic_target.load_state_dict(model.critic.state_dict())
    if not all(torch.isfinite(v).all().item() for v in model.policy.parameters()):raise ValueError('Non-finite offline parameters')
    receipt=dict(parent_checkpoint=str(a.prior),parent_model_sha256=parent['model_sha256'],data=data,
        clean_actor_episodes=sum(len(g) for g in ag),terminal_mc_episodes=sum(len(g) for g in cg),
        extra_actor_updates=a.actor_steps,extra_critic_mc_updates=a.critic_steps,online_transitions=0,
        elapsed_seconds=time.monotonic()-started,source_sha256=file_hash(Path(__file__)))
    cfg.update(eval_workers=4,parallel_evaluation=True,offline_coverage_banks=len(data),offline_extra_actor_updates=a.actor_steps,offline_extra_critic_updates=a.critic_steps)
    meta=dict(node_id=a.out.name,git_sha=a.revision,obs_schema_hash=OBS_SCHEMA_HASH,bank_hash=file_hash(a.banks[0]),
        inference_hash=inference(cfg),config=cfg,timesteps=0,updates=0,pretraining=receipt,
        critic_status='Extra MC demonstration fitting, not online-SAC calibration',evaluation_status='pending')
    raw=checkpoint(model,a.out,'0online_data',meta);(a.out/'pretraining.json').write_text(json.dumps(receipt,indent=2))
    print('COVERAGE_PRIOR_READY',raw,receipt,flush=True)
    with evaluation_lease(a.lease_store,2):metrics={s:evaluate(model,cfg,s) for s in ['val','dev']}
    (a.out/'evaluation.json').write_text(json.dumps(metrics,indent=2))
    final=checkpoint(model,a.out,'0online_data_evaluated',meta|dict(evaluation_status='complete',eval_metrics=metrics),weights_path=raw/'model.zip')
    checked,_=load_inference_checkpoint(final,'cpu')
    # ASSUMPTION: why:1e-5 permits float32 CPU/CUDA inference roundoff while detecting an incorrect reload; drop when: a tighter backend-stable bound is verified.
    np.testing.assert_allclose(model.predict(obs[:256],deterministic=True)[0],checked.predict(obs[:256],deterministic=True)[0],atol=1e-5,rtol=0)
    print('COVERAGE_PRIOR_COMPLETE',final,{s:{b:v['clears'] for b,v in m.items()} for s,m in metrics.items()},flush=True)


if __name__=='__main__':main()
