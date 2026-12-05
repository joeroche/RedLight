"""Deterministic BC with a training-derived lateral vocabulary and continuous speed."""
from copy import deepcopy
from pathlib import Path
import os
import gymnasium as gym
import numpy as np
import torch
from torch import nn
from streetcraft.structured_actor import GroupFeatures
from streetcraft.target_control import decode_torch, contract_hash
from streetcraft.v2_contract import OBS_DIM, OBS_SCHEMA_HASH
from streetcraft.exp_graph import file_hash

FORMAT = 'lateral-mode-bc-v1'

class LateralModeBC(nn.Module):
    def __init__(self, vocabulary, hidden_sizes=(256,256), canonical_groups=True):
        super().__init__()
        v=torch.as_tensor(vocabulary,dtype=torch.float32)
        if v.ndim!=1 or len(v)<2 or not torch.isfinite(v).all() or not ((v>=-1)&(v<=1)).all() or not (v[1:]>v[:-1]).all():
            raise ValueError('Vocabulary must be finite, strictly sorted float32 target values')
        if not hidden_sizes or any(type(n)is not int or n<=0 for n in hidden_sizes):raise ValueError('Invalid trunk sizes')
        self.config=dict(vocabulary=v.tolist(),hidden_sizes=list(hidden_sizes),canonical_groups=bool(canonical_groups))
        self.register_buffer('vocabulary',v.clone())
        self.features=GroupFeatures(gym.spaces.Box(-np.inf,np.inf,(OBS_DIM,),dtype=np.float32),enabled=canonical_groups)
        layers=[];size=OBS_DIM
        for n in hidden_sizes:layers.extend([nn.Linear(size,n),nn.ReLU()]);size=n
        self.trunk=nn.Sequential(*layers)
        self.lateral_logits=nn.Linear(size,len(v))
        # Retain the original two-row projection so the unchanged speed computation has the identical GEMM shape. Row0 is unused, never a second lateral controller.
        self.continuous_projection=nn.Linear(size,2)
    @property
    def device(self):return self.vocabulary.device
    def branches(self,obs):
        if obs.ndim!=2 or obs.shape[1]!=OBS_DIM:raise ValueError('Expected a batch of frozen776 observations')
        latent=self.trunk(self.features(obs))
        return self.lateral_logits(latent),torch.tanh(self.continuous_projection(latent)[:,1])
    def target_actions(self,obs,deterministic=True):
        if not deterministic:raise ValueError('LateralModeBC supports deterministic BC inference only')
        logits,speed=self.branches(obs)
        return torch.stack((self.vocabulary[logits.argmax(-1)],speed),-1)
    def forward(self,obs):return decode_torch(obs,self.target_actions(obs),'main')
    def predict(self,observation,state=None,episode_start=None,deterministic=True):
        if not deterministic:raise ValueError('LateralModeBC supports deterministic BC inference only')
        x=np.asarray(observation,dtype=np.float32);single=x.ndim==1
        if single:x=x[None,:]
        if x.ndim!=2 or x.shape[1]!=OBS_DIM or not np.isfinite(x).all():raise ValueError('Invalid frozen observation')
        with torch.no_grad():out=self(torch.as_tensor(x,device=self.device)).cpu().numpy()
        # HARD LIMIT: why: SB3 BasePolicy.predict unscales float32 actions even for the frozen[-1,1]Box; its rounding is part of the reference actuator interface; drop when: a versioned common prediction contract replaces both implementations.
        low=np.full(2,-1.,np.float32);high=np.full(2,1.,np.float32)
        out=low+(0.5*(out+1.0)*(high-low))
        return (out[0]if single else out),None
    def action_log_prob(self,*args,**kwargs):raise RuntimeError('Discrete BC has no SAC action density or pathwise lateral gradient')
    def learn(self,*args,**kwargs):raise RuntimeError('Discrete BC is not an online SAC learner')
    def classes(self,targets):
        # HARD LIMIT: why: authenticated float32 training labels must match the frozen vocabulary bit for bit; no rounding, nearest-label snapping or public-derived classes; drop when: a separately versioned label contract replaces this one.
        values=targets[:,0].contiguous().view(torch.int32)
        matches=values[:,None]==self.vocabulary.contiguous().view(torch.int32)[None,:]
        if not (matches.sum(1)==1).all():raise ValueError('Training label absent from exact frozen vocabulary')
        return matches.long().argmax(1)
    def save(self,path,provenance):
        path=Path(path);pending=path.with_suffix(path.suffix+'.pending')
        torch.save(dict(format=FORMAT,config=self.config,state_dict=self.state_dict(),obs_schema_hash=OBS_SCHEMA_HASH,decoder_contract=contract_hash('main'),module_sha256=file_hash(Path(__file__)),provenance=provenance),pending)
        os.replace(pending,path)
    @classmethod
    def load(cls,path,device='cpu'):
        p=torch.load(path,map_location='cpu',weights_only=True)
        if p['format']!=FORMAT or p['obs_schema_hash']!=OBS_SCHEMA_HASH or p['decoder_contract']!=contract_hash('main') or p['module_sha256']!=file_hash(Path(__file__)):raise ValueError('BC checkpoint source/schema/decoder mismatch')
        devices=list(range(torch.cuda.device_count()))if torch.cuda.is_initialized()else[]
        with torch.random.fork_rng(devices=devices):model=cls(**p['config']).to(device)
        model.load_state_dict(p['state_dict'],strict=True)
        if model.config['vocabulary']!=model.vocabulary.cpu().tolist():raise ValueError('Vocabulary configuration/state mismatch')
        return model

def migrate(initial,vocabulary,device='cpu',head_seed=101):
    from streetcraft.target_actor import assert_zero_entropy
    assert_zero_entropy(initial)
    actor=initial.actor
    if initial.action_space.shape!=(2,) or not np.array_equal(initial.action_space.low,np.full(2,-1.,np.float32)) or not np.array_equal(initial.action_space.high,np.full(2,1.,np.float32)) or not initial.policy.squash_output:raise ValueError('Unexpected frozen SB3 action scaling contract')
    if actor.residual_control or actor.decoder_contract!='main' or not isinstance(actor.features_extractor,GroupFeatures):raise ValueError('Unexpected original actor contract')
    sequence=list(actor.latent_pi.children())
    if len(sequence)%2 or any(not isinstance(m,nn.Linear if i%2==0 else nn.ReLU)for i,m in enumerate(sequence)):raise ValueError('Only authenticated Linear/ReLU trunk supported')
    hidden=[m.out_features for m in sequence if isinstance(m,nn.Linear)]
    devices=list(range(torch.cuda.device_count()))if torch.cuda.is_initialized()else[]
    with torch.random.fork_rng(devices=devices):model=LateralModeBC(vocabulary,hidden,actor.features_extractor.enabled).to(device)
    model.trunk.load_state_dict(actor.latent_pi.state_dict(),strict=True)
    model.continuous_projection.load_state_dict(actor.mu.state_dict(),strict=True)
    for key,value in actor.latent_pi.state_dict().items():assert torch.equal(value.to(device),model.trunk.state_dict()[key])
    for key,value in actor.mu.state_dict().items():assert torch.equal(value.to(device),model.continuous_projection.state_dict()[key])
    # ASSUMPTION: why: one isolated seed101 initializes the new classification head without changing any training RNG stream; drop when: a separately declared initialization replication is needed.
    generator=torch.Generator(device='cpu');generator.manual_seed(head_seed)
    with torch.no_grad():
        bound=1/np.sqrt(hidden[-1])
        for parameter in model.lateral_logits.parameters():parameter.copy_(torch.empty(parameter.shape,device='cpu').uniform_(-bound,bound,generator=generator).to(device))
    return model,dict(shared_trunk_and_speed_projection_tensors_bitexact=True,head_seed=head_seed,initial_whole_actions_not_equal=True,unused_original_projection_row0=True,predict_uses_original_SB3_float32_unscale_contract=True,discarded=['Gaussian log_std','critic','targetcritic','oldoptimizers'],critic_trained=False)

def eligible_vocabulary(episodes,anchor,groups):
    # HARD LIMIT: why: load_anchors returns the WHOLE bank; only group-covered eligible rows belong in the vocabulary; drop when: loader returns a separately authenticated eligible-only bank.
    values=[e['y'][:,0]for e in episodes]
    for entries in groups.values():
        for start,length in entries:values.append(anchor['targets'][start:start+length,0])
    vocabulary=np.unique(np.concatenate(values)).astype(np.float32)
    if not np.isfinite(vocabulary).all():raise ValueError('Nonfinite training vocabulary')
    return vocabulary
