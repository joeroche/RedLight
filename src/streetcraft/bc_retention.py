"""Add demonstration mean-action gradients to the existing SAC actor update."""
import numpy as np
import torch

def clean_groups(path):
    with np.load(path,allow_pickle=False) as z:
        lengths=z['episode_lengths'];ends=np.cumsum(lengths)-1;starts=np.r_[0,ends[:-1]+1]
        clean=z['features'][ends,1].astype(bool)
        if len(z['impacts']):clean[np.searchsorted(ends,z['impacts'][:,0].astype(int))]=False
        return [np.array([(starts[i],lengths[i]) for i in range(lo,lo+32) if clean[i]],np.int64).reshape(-1,2) for lo in (0,32,64)]

def clean_groups_many(paths):
    groups=[[],[],[]];offset=0
    for path in paths:
        for band,table in enumerate(clean_groups(path)):
            shifted=table.copy();shifted[:,0]+=offset;groups[band].append(shifted)
        with np.load(path,allow_pickle=False) as z:offset+=int(z['episode_lengths'].sum())
    return [np.concatenate(g) if g else np.empty((0,2),np.int64) for g in groups]

class BCRetention:
    """An optimizer pre-hook combines gradients before one ordinary Adam step.

    The owner keeps this object outside model.save data; inference needs no bank.
    Optimizer state_dict excludes hooks, so a loaded inference model stays plain SAC.
    """
    def __init__(self,model,bank,groups,weight,seed):
        if not np.isfinite(weight) or weight<=0:raise ValueError('BC weight must be finite and positive')
        self.model,self.bank,self.groups,self.weight=model,bank,[g for g in groups if len(g)],weight
        if not self.groups:raise ValueError('No clean demonstration episodes for retention')
        self.rng=np.random.RandomState(seed);self.updates=0;self.last_mse=None
        model.bc_retention_stats=dict(updates=0,last_mse=None,weight=weight)
        self.handle=model.actor.optimizer.register_step_pre_hook(self.add_gradients)
    def add_gradients(self,*_):
        idx=[]
        # ASSUMPTION: why: equal band/episode quotas keep long stopped traces from dominating; drop when: matched validation favors another sampler.
        for i,g in enumerate(self.groups):
            n=self.model.batch_size//len(self.groups)+(i<self.model.batch_size%len(self.groups))
            pairs=g[self.rng.randint(len(g),size=n)]
            idx.append(pairs[:,0]+self.rng.randint(pairs[:,1]))
        idx=np.concatenate(idx)
        obs=torch.as_tensor(self.bank.observations[idx],device=self.model.device)
        target=torch.as_tensor(self.bank.actions[idx],device=self.model.device)
        actor=self.model.actor;features=actor.extract_features(obs,actor.features_extractor)
        mean=torch.tanh(actor.mu(actor.latent_pi(features)))
        loss=torch.nn.functional.mse_loss(mean,target)
        (self.weight*loss).backward()
        self.updates+=1;self.last_mse=float(loss.detach().cpu())
        self.model.bc_retention_stats.update(updates=self.updates,last_mse=self.last_mse)
    def close(self):self.handle.remove()
