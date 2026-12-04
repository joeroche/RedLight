"""Observation-only group canonicalization and optional fully-overridable control prior."""
import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.sac.policies import Actor
from streetcraft.sac_rlpd import LayerNormSACPolicy
from streetcraft.v2_contract import ACTOR_SLOTS,OBS_DIM,OBS_FRAME_DIM

_NAMES=[s.name for s in ACTOR_SLOTS]
GROUPS=tuple(tuple(_NAMES.index(n) for n in g) for g in [('runner','runner2'),('cyc_0','cyc_1'),('cyc_2','cyc_3'),('puller_0','puller_1','puller_2','puller_3','puller_4'),('kid_0','kid_1')])

def canonicalize(obs):
    """Sort whole two-frame records lexicographically; retain every field and track correspondence."""
    frames=obs.reshape(-1,2,OBS_FRAME_DIM);slots=frames[:,:,24:].reshape(-1,2,len(ACTOR_SLOTS),14);out=slots.clone()
    for group in GROUPS:
        ids=torch.as_tensor(group,device=obs.device);v=slots[:,:,ids,:]
        direction=obs.new_tensor([-1.,-1.]+[1.]*12)
        keys=torch.cat((v[:,1]*direction,v[:,0]),dim=-1)
        # Exact lexicographic ranks avoid weighted floating-point keys and their arbitrary tie thresholds.
        left=keys[:,:,None,:];right=keys[:,None,:,:];different=left!=right;first=different.to(torch.int8).argmax(dim=-1,keepdim=True)
        lv=left.expand_as(different).gather(-1,first).squeeze(-1);rv=right.expand_as(different).gather(-1,first).squeeze(-1)
        less=(lv<rv)&different.any(dim=-1);ranks=less.sum(dim=1);order=torch.argsort(ranks,dim=1,stable=True)
        # Full-record ties are identical in both frames, so their stable input order cannot change output values.
        out[:,:,ids,:]=v.gather(2,order[:,None,:,None].expand(-1,2,-1,14))
    return torch.cat((frames[:,:,:24],out.flatten(2)),dim=-1).reshape(-1,OBS_DIM)

class GroupFeatures(BaseFeaturesExtractor):
    def __init__(self,observation_space,enabled=False):super().__init__(observation_space,OBS_DIM);self.enabled=enabled
    def forward(self,obs):return canonicalize(obs) if self.enabled else obs

def control_prior_logits(obs):
    x=obs[:,-OBS_FRAME_DIM:];cs,sn=x[:,5],x[:,6]
    # HARD LIMIT: why:frozen observation divisors and physical command scales; drop when:the raw776schema/action contract changes.
    vx=25*(cs*x[:,0]-sn*x[:,1]);vy=25*(sn*x[:,0]+cs*x[:,1]);yaw=torch.atan2(sn,cs);omega=5*x[:,2]
    # ASSUMPTION: why:reuse the already physically witnessed track() feedback gains as a prior, not a control constraint; drop when: matched no-prior actors outperform it.
    desired_vy=torch.clamp(1.8*(70*x[:,7]),-4.,4.);desired_yaw=torch.clamp(torch.atan2(desired_vy,torch.clamp(vx,min=3.)),-.55,.55)
    steer=torch.clamp((2.8*(desired_yaw-yaw)-.25*omega-.04*vy)/.45,-1.,1.)
    # ASSUMPTION: why:8m/s was validation-selected for teacher quality; this is merely the zero-residual initialization, every output action remains representable; drop when: matched transfer rejects this prior.
    accel=torch.clamp(1.5*(8.-vx),-8.,3.);longitudinal=accel/torch.where(accel<0,8.,3.)
    # ASSUMPTION: why:0.8 leaves initial tanh-gradient room instead of saturation; unbounded learned logits preserve full[-1,1]authority; drop when: matched no-prior comparison or gradient data support another initialization.
    return torch.atanh(.8*torch.stack((steer,longitudinal),dim=-1))

class StructuredActor(Actor):
    def __init__(self,*args,residual_control=False,**kwargs):
        self.residual_control=residual_control;super().__init__(*args,**kwargs)
        # ASSUMPTION: why:zero learned residual gives an interpretable matched initialization in all four factorial arms; drop when: measured cold random initialization is a better control.
        nn.init.zeros_(self.mu.weight);nn.init.zeros_(self.mu.bias)
    def get_action_dist_params(self,obs):
        mean,log_std,kwargs=super().get_action_dist_params(obs)
        return mean+control_prior_logits(obs) if self.residual_control else mean,log_std,kwargs
    def _get_constructor_parameters(self):return super()._get_constructor_parameters()|dict(residual_control=self.residual_control)

class StructuredSACPolicy(LayerNormSACPolicy):
    def __init__(self,*args,canonical_groups=False,residual_control=False,**kwargs):
        self.canonical_groups,self.residual_control=canonical_groups,residual_control
        kwargs.update(features_extractor_class=GroupFeatures,features_extractor_kwargs=dict(enabled=canonical_groups));super().__init__(*args,**kwargs)
    def make_actor(self,features_extractor=None):
        kwargs=self._update_features_extractor(self.actor_kwargs,features_extractor)
        return StructuredActor(**kwargs,residual_control=self.residual_control).to(self.device)
    def _get_constructor_parameters(self):return super()._get_constructor_parameters()|dict(canonical_groups=self.canonical_groups,residual_control=self.residual_control)
