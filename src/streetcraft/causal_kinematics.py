"""Engineered observable kinematics and a learned, initially zero actor correction."""
from copy import deepcopy
import math
import gymnasium as gym
import numpy as np
import torch
from torch import nn
from stable_baselines3 import SAC
from streetcraft.target_actor import TargetActor, TargetSACPolicy, assert_zero_entropy
from streetcraft.v2_contract import OBS_DIM, OBS_FRAME_DIM, ACTOR_SLOT_COUNT

SCHEMA = 'visible-hull-gap-world-kinematics24-v1'
FEATURE_DIM = 24
MASK_INDICES = (6,15)
FEATURE_NAMES = ('ego_vx','ego_vy','ego_y','ego_cos','ego_sin','ego_yawrate') + tuple(
    group+'_'+name for group in ['front_vru','rear_vehicle']
    for name in ['present','dx_world','y_world','vx_world','vy_world','heading_cos','heading_sin','extent_x','extent_y'])

def _pick(eligible, gap, slots):
    """Exact observable lexicographic minimum; no slot-ID tie break."""
    remaining=eligible.clone()
    for key in [gap,*slots.unbind(-1)]:
        best=torch.where(remaining,key,torch.full_like(key,float('inf'))).min(dim=1).values
        remaining=remaining & (key==best[:,None])
    return remaining.any(dim=1),remaining.to(torch.int64).argmax(dim=1)

def observable_features(obs):
    if obs.ndim!=2 or obs.shape[1]!=OBS_DIM:raise ValueError('Expected frozen stacked observation batch')
    f=obs[:,-OBS_FRAME_DIM:];s=f[:,24:].reshape(-1,ACTOR_SLOT_COUNT,14)
    # HARD LIMIT: why: frozen env._frame divisors25m/s,70m,5rad/s and slot half-extents5/3m; ego hull half-length2.2m is scene_builder geometry; drop when: observation or physical geometry contract changes.
    cs,sn=f[:,5],f[:,6];vx=25*(cs*f[:,0]-sn*f[:,1]);vy=25*(sn*f[:,0]+cs*f[:,1]);ego_y=-1.8-70*f[:,7]
    ego=torch.stack((vx,vy,ego_y,cs,sn,5*f[:,2]),dim=1)
    dx,dy=70*s[:,:,2],70*s[:,:,3];rx,ry=25*s[:,:,4],25*s[:,:,5]
    wx=cs[:,None]*dx-sn[:,None]*dy;wy=sn[:,None]*dx+cs[:,None]*dy
    avx=vx[:,None]+cs[:,None]*rx-sn[:,None]*ry
    avy=vy[:,None]+sn[:,None]*rx+cs[:,None]*ry
    hc=cs[:,None]*s[:,:,6]-sn[:,None]*s[:,:,7];hs=sn[:,None]*s[:,:,6]+cs[:,None]*s[:,:,7]
    length,width=5*s[:,:,8],3*s[:,:,9]
    body_extent=s[:,:,6].abs()*length+s[:,:,7].abs()*width
    world_extent_x=hc.abs()*length+hs.abs()*width
    world_extent_y=hs.abs()*length+hc.abs()*width
    fields=torch.stack((wx,ego_y[:,None]+wy,avx,avy,hc,hs,world_extent_x,world_extent_y),dim=2)
    # HARD LIMIT: why: present/visible/type flags are binary fields of the frozen schema, not learned risk thresholds; drop when: flag encoding changes.
    visible=(s[:,:,0]>.5)&(s[:,:,1]>.5)
    # Signed hull gap along ego's physical forward axis. Overlapping hulls remain eligible even after their centres cross zero. No lane/range/risk/action filter.
    choices=[(visible&(s[:,:,11]>.5)&(dx+body_extent+2.2>=0),dx-body_extent-2.2),
             (visible&(s[:,:,12]>.5)&(dx-body_extent-2.2<=0),-dx-body_extent-2.2)]
    blocks=[]
    for eligible,gap in choices:
        present,index=_pick(eligible,gap,s)
        selected=fields.gather(1,index[:,None,None].expand(-1,1,8)).squeeze(1)
        mask=present.to(obs.dtype)
        selected=torch.where(present[:,None],selected,torch.zeros_like(selected))
        blocks.append(torch.cat((mask[:,None],selected),dim=1))
    return torch.cat((ego,*blocks),dim=1)

def valid_feature_mask(features):
    valid=torch.ones_like(features,dtype=torch.bool)
    valid[:,7:15]=features[:,6:7].bool();valid[:,16:24]=features[:,15:16].bool()
    return valid

def normalize_features(features,center,scale):
    normalized=(features-center)/scale
    # HARD LIMIT: why: explicit presence stays binary and absent blocks stay zero AFTER centering, preventing synthetic missing-actor coordinates; drop when: feature schema changes.
    normalized[:,6]=features[:,6];normalized[:,15]=features[:,15]
    normalized[:,7:15]=torch.where(features[:,6:7].bool(),normalized[:,7:15],torch.zeros_like(normalized[:,7:15]))
    normalized[:,16:24]=torch.where(features[:,15:16].bool(),normalized[:,16:24],torch.zeros_like(normalized[:,16:24]))
    return normalized

class KinematicsActor(TargetActor):
    # ASSUMPTION: why: one64-unit correction branch tests physical coordinate conditioning at small cost; drop when: matched fitting/closed-loop evidence warrants another architecture.
    def __init__(self,*args,kinematics_hidden=64,kinematics_schema=SCHEMA,**kwargs):
        if kinematics_schema!=SCHEMA or kinematics_hidden<=0:raise ValueError('Unknown kinematics architecture')
        self.kinematics_hidden,self.kinematics_schema=kinematics_hidden,kinematics_schema
        super().__init__(*args,**kwargs)
        self.register_buffer('kinematics_center',torch.zeros(FEATURE_DIM))
        self.register_buffer('kinematics_scale',torch.ones(FEATURE_DIM))
        self.kinematics_head=nn.Sequential(nn.Linear(FEATURE_DIM,kinematics_hidden),nn.ReLU(),nn.Linear(kinematics_hidden,2))
        nn.init.zeros_(self.kinematics_head[-1].weight);nn.init.zeros_(self.kinematics_head[-1].bias)
    def set_statistics(self,center,scale):
        center=torch.as_tensor(center,dtype=self.kinematics_center.dtype,device=self.device)
        scale=torch.as_tensor(scale,dtype=self.kinematics_scale.dtype,device=self.device)
        if center.shape!=(FEATURE_DIM,)or scale.shape!=(FEATURE_DIM,)or not torch.isfinite(center).all()or not torch.isfinite(scale).all()or not(scale>0).all():raise ValueError('Invalid frozen kinematics statistics')
        if any(center[i]!=0 or scale[i]!=1 for i in MASK_INDICES):raise ValueError('Presence flags cannot be normalized')
        self.kinematics_center.copy_(center);self.kinematics_scale.copy_(scale)
    def get_action_dist_params(self,obs):
        mean,log_std,kwargs=super().get_action_dist_params(obs)
        features=normalize_features(observable_features(obs),self.kinematics_center,self.kinematics_scale)
        return mean+self.kinematics_head(features),log_std,kwargs
    def _get_constructor_parameters(self):
        return super()._get_constructor_parameters()|dict(kinematics_hidden=self.kinematics_hidden,kinematics_schema=self.kinematics_schema)

class KinematicsSACPolicy(TargetSACPolicy):
    def __init__(self,*args,kinematics_hidden=64,kinematics_schema=SCHEMA,**kwargs):
        self.kinematics_hidden,self.kinematics_schema=kinematics_hidden,kinematics_schema
        super().__init__(*args,**kwargs)
    def make_actor(self,features_extractor=None):
        kwargs=self._update_features_extractor(self.actor_kwargs,features_extractor)
        return KinematicsActor(**kwargs,residual_control=False,decoder_contract=self.decoder_contract,
                               kinematics_hidden=self.kinematics_hidden,kinematics_schema=self.kinematics_schema).to(self.device)
    def _get_constructor_parameters(self):
        return super()._get_constructor_parameters()|dict(kinematics_hidden=self.kinematics_hidden,kinematics_schema=self.kinematics_schema)

class SpacesOnly(gym.Env):
    """Offline container spaces; an accidental physical rollout must fail visibly."""
    def __init__(self,observation_space,action_space):self.observation_space=deepcopy(observation_space);self.action_space=deepcopy(action_space)
    def reset(self,*args,**kwargs):raise RuntimeError('Offline spaces-only container cannot reset')
    def step(self,*args,**kwargs):raise RuntimeError('Offline spaces-only container cannot step')

def migrate(initial,device='cpu',hidden=64,head_seed=101):
    assert_zero_entropy(initial)
    policy_kwargs=deepcopy(initial.policy_kwargs)
    policy_kwargs.update(kinematics_hidden=hidden,kinematics_schema=SCHEMA)
    devices=list(range(torch.cuda.device_count()))if torch.cuda.is_initialized()else[]
    with torch.random.fork_rng(devices=devices):
        # TEMP: why: BC never samples replay or calls SAC.learn; one unused container slot avoids allocating an online replay, and reset/step fail. This is not an online-training replay budget; drop when: a separately configured online handoff is implemented.
        model=SAC(KinematicsSACPolicy,SpacesOnly(initial.observation_space,initial.action_space),
                  policy_kwargs=policy_kwargs,learning_rate=initial.learning_rate,buffer_size=1,
                  ent_coef=0.,target_entropy=-float(initial.action_space.shape[0]),device=device,seed=None,verbose=0)
    old=initial.policy.state_dict();new=model.policy.state_dict()
    extra={'actor.kinematics_center','actor.kinematics_scale','actor.kinematics_head.0.weight','actor.kinematics_head.0.bias','actor.kinematics_head.2.weight','actor.kinematics_head.2.bias'}
    if not set(old).issubset(new)or set(new)-set(old)!=extra:raise ValueError('Migration tensor-key contract changed')
    for key,tensor in old.items():
        if tensor.shape!=new[key].shape or tensor.dtype!=new[key].dtype:raise ValueError('Migration tensor shape/dtype mismatch: '+key)
        new[key]=tensor.to(new[key].device).clone()
    model.policy.load_state_dict(new,strict=True)
    # Local CPU generator isolates the new hidden initialization from all training RNG streams. Final head remains exactly zero.
    generator=torch.Generator(device='cpu');generator.manual_seed(head_seed)
    with torch.no_grad():
        first=model.actor.kinematics_head[0];bound=1/math.sqrt(FEATURE_DIM)
        for parameter in [first.weight,first.bias]:
            values=torch.empty(parameter.shape,dtype=parameter.dtype,device='cpu').uniform_(-bound,bound,generator=generator)
            parameter.copy_(values.to(parameter.device))
    for key,tensor in old.items():assert torch.equal(tensor.to(model.policy.state_dict()[key].device),model.policy.state_dict()[key]),key
    ids=[id(p)for group in model.actor.optimizer.param_groups for p in group['params']]
    assert len(ids)==len(set(ids))and set(ids)=={id(p)for p in model.actor.parameters()}
    assert_zero_entropy(model)
    return model,dict(common_policy_tensors_exact=True,new_keys=sorted(extra),head_seed=head_seed,
                      hidden=hidden,feature_schema=SCHEMA,constructor_torch_RNG_isolated=True,
                      old_optimizer_not_migrated=True,offline_replay_placeholder=1,critic_trained=False)
