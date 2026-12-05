"""Discrete lateral BC plus a zero-initialized frozen-observation geometry branch."""
from pathlib import Path
import os
import numpy as np
import torch
from torch import nn
from streetcraft.lateral_mode_bc import LateralModeBC
from streetcraft.causal_kinematics import observable_features,normalize_features,FEATURE_DIM,MASK_INDICES,SCHEMA
from streetcraft.exp_graph import file_hash
from streetcraft.target_control import contract_hash
from streetcraft.v2_contract import OBS_SCHEMA_HASH

FORMAT='geometry-lateral-bc-v1'
def source_hashes():
    here=Path(__file__).parent
    return {name:file_hash(here/name)for name in ['geometry_lateral_bc.py','lateral_mode_bc.py','causal_kinematics.py']}

class GeometryLateralBC(LateralModeBC):
    # ASSUMPTION: why: reuse the previously measured64-unit observable-geometry branch, with6logitoutputs instead of continuous targets; drop when: paired native closed-loop results reject this one architecture.
    def __init__(self,vocabulary,hidden_sizes=(256,256),canonical_groups=True,geometry_hidden=64,geometry_schema=SCHEMA):
        if geometry_schema!=SCHEMA or type(geometry_hidden)is not int or geometry_hidden<=0:raise ValueError('Invalid geometry architecture')
        super().__init__(vocabulary,hidden_sizes,canonical_groups)
        self.config.update(geometry_hidden=geometry_hidden,geometry_schema=geometry_schema)
        self.register_buffer('geometry_center',torch.zeros(FEATURE_DIM))
        self.register_buffer('geometry_scale',torch.ones(FEATURE_DIM))
        self.geometry_head=nn.Sequential(nn.Linear(FEATURE_DIM,geometry_hidden),nn.ReLU(),nn.Linear(geometry_hidden,len(self.vocabulary)))
        nn.init.zeros_(self.geometry_head[-1].weight);nn.init.zeros_(self.geometry_head[-1].bias)
    def set_statistics(self,center,scale):
        center=torch.as_tensor(center,device=self.device,dtype=torch.float32);scale=torch.as_tensor(scale,device=self.device,dtype=torch.float32)
        if center.shape!=(FEATURE_DIM,)or scale.shape!=(FEATURE_DIM,)or not torch.isfinite(center).all()or not torch.isfinite(scale).all()or not(scale>0).all():raise ValueError('Invalid geometry statistics')
        if any(center[i]!=0 or scale[i]!=1 for i in MASK_INDICES):raise ValueError('Presence masks cannot be normalized')
        self.geometry_center.copy_(center);self.geometry_scale.copy_(scale)
    def branches(self,obs):
        logits,speed=super().branches(obs)
        features=normalize_features(observable_features(obs),self.geometry_center,self.geometry_scale)
        return logits+self.geometry_head(features),speed
    def save(self,path,provenance):
        path=Path(path);pending=path.with_suffix(path.suffix+'.pending')
        torch.save(dict(format=FORMAT,config=self.config,state_dict=self.state_dict(),obs_schema_hash=OBS_SCHEMA_HASH,decoder_contract=contract_hash('main'),source_hashes=source_hashes(),provenance=provenance),pending);os.replace(pending,path)
    @classmethod
    def load(cls,path,device='cpu'):
        p=torch.load(path,map_location='cpu',weights_only=True)
        if p['format']!=FORMAT or p['obs_schema_hash']!=OBS_SCHEMA_HASH or p['decoder_contract']!=contract_hash('main')or p['source_hashes']!=source_hashes():raise ValueError('Geometry BC checkpoint source/schema/decoder mismatch')
        devices=list(range(torch.cuda.device_count()))if torch.cuda.is_initialized()else[]
        with torch.random.fork_rng(devices=devices):model=cls(**p['config']).to(device)
        model.load_state_dict(p['state_dict'],strict=True)
        if model.config['vocabulary']!=model.vocabulary.cpu().tolist():raise ValueError('Vocabulary state/config mismatch')
        model.set_statistics(model.geometry_center,model.geometry_scale)
        return model

def migrate(base,center,scale,head_seed=202):
    if type(base)is not LateralModeBC:raise ValueError('Expected exact reviewed classifier type')
    devices=list(range(torch.cuda.device_count()))if torch.cuda.is_initialized()else[]
    with torch.random.fork_rng(devices=devices):model=GeometryLateralBC(**base.config).to(base.device)
    old=base.state_dict();new=model.state_dict();extra={'geometry_center','geometry_scale','geometry_head.0.weight','geometry_head.0.bias','geometry_head.2.weight','geometry_head.2.bias'}
    if not set(old).issubset(new)or set(new)-set(old)!=extra:raise ValueError('Geometry migration keys changed')
    for key,value in old.items():
        if value.shape!=new[key].shape or value.dtype!=new[key].dtype:raise ValueError('Geometry migration tensor mismatch '+key)
        new[key]=value.clone()
    model.load_state_dict(new,strict=True);model.set_statistics(center,scale)
    # ASSUMPTION: why: isolatedCPU202 initializes only the new hidden layer without consuming any fitting RNG; drop when: a separately declared initialization replication is needed.
    generator=torch.Generator(device='cpu');generator.manual_seed(head_seed)
    with torch.no_grad():
        bound=1/np.sqrt(FEATURE_DIM)
        for parameter in model.geometry_head[0].parameters():parameter.copy_(torch.empty(parameter.shape,device='cpu').uniform_(-bound,bound,generator=generator).to(base.device))
    return model,dict(initial_classifier_outputs_expected_bitexact=True,extra_keys=sorted(extra),head_seed=head_seed,base_tensors_bitexact=all(torch.equal(value,model.state_dict()[key])for key,value in old.items()),joint_gradient_clipping_changes_are_architecture_treatment=True)
