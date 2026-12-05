"""Restore actual typed BC weights, custom Adam and explicit framework/sampler RNG."""
from copy import deepcopy
from pathlib import Path
import json
import numpy as np,torch
from streetcraft.verified_visited import typed_load
from streetcraft.exp_graph import file_hash

def same(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor)and torch.equal(a,b)
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray)and np.array_equal(a,b)
    if isinstance(a,dict):return isinstance(b,dict)and set(a)==set(b)and all(same(a[k],b[k])for k in a)
    if isinstance(a,(tuple,list)):return isinstance(b,(tuple,list))and len(a)==len(b)and all(same(x,y)for x,y in zip(a,b))
    return a==b

def restore(home,expected_model,expected_numpy,device):
    home=Path(home);model,meta=typed_load(home,expected_model)
    if file_hash(home/'numpy-rng.json')!=expected_numpy:raise ValueError('Donor NumPy RNG artifact mismatch')
    if file_hash(home/'optimizer-rng.pt')!=meta['optimizer_rng_sha256']:raise ValueError('Donor actual optimizer/RNG artifact mismatch')
    # HARD LIMIT: why: this is a continuation of the recorded custom BC Adam, never a SAC optimizer or fresh Adam; drop when: a separately declared optimizer-reset experiment is authorized.
    state=torch.load(home/'optimizer-rng.pt',map_location='cpu',weights_only=False)
    if state['updates']!=meta['bc_updates']:raise ValueError('Donor optimizer update count mismatch')
    model=model.to(device);optimizer=torch.optim.Adam(model.parameters(),lr=1e-4);optimizer.load_state_dict(state['optimizer'])
    members=[id(p)for g in optimizer.param_groups for p in g['params']]
    if len(members)!=len(set(members))or set(members)!={id(p)for p in model.parameters()}:raise ValueError('BC optimizer parameter membership changed')
    if not optimizer.state or any(int(v['step'])!=state['updates']for v in optimizer.state.values()):raise ValueError('BC Adam steps disagree with donor')
    # HARD LIMIT: why: actual parent trainers construct Adam(model.parameters()) in this exact unchanged neural architecture; group ordering is part of the artifact contract; drop when: a versioned parameter-name optimizer map replaces this contract.
    if len(optimizer.param_groups)!=1 or members!=[id(p)for p in model.parameters()]:raise ValueError('BC optimizer parameter order mismatch')
    saved=json.loads((home/'numpy-rng.json').read_text());rng=np.random.default_rng();rng.bit_generator.state=saved['bicycle'];anchors=np.random.default_rng();anchors.bit_generator.state=saved['anchors']
    # ASSUMPTION: why: independent new-data seed4 preserves existing bicycle0/anchor1 streams and calibrator2/3; restore it on every subsequent continuation; drop when: a separately declared sampler replication is needed.
    new_rng=np.random.default_rng(4)
    if 'new' in saved:new_rng.bit_generator.state=saved['new']
    if device.startswith('cuda'):
        if len(state['cuda_rng'])!=torch.cuda.device_count():raise ValueError('CUDA RNG device count changed')
        torch.cuda.set_rng_state_all(state['cuda_rng'])
    torch.set_rng_state(state['torch_rng'])
    return model,optimizer,rng,anchors,new_rng,meta

def capture(model,optimizer,rng,anchors,new_rng,updates):
    return dict(model=deepcopy(model.state_dict()),optimizer=deepcopy(optimizer.state_dict()),torch_rng=torch.get_rng_state().clone(),cuda_rng=[s.clone()for s in torch.cuda.get_rng_state_all()]if torch.cuda.is_initialized()else[],numpy_rng=dict(bicycle=deepcopy(rng.bit_generator.state),anchors=deepcopy(anchors.bit_generator.state),new=deepcopy(new_rng.bit_generator.state)),updates=updates)

def save_actual_state(home,optimizer,rng,anchors,new_rng,updates):
    home=Path(home)
    torch.save(dict(optimizer=optimizer.state_dict(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()if torch.cuda.is_initialized()else[],updates=updates),home/'optimizer-rng.pt')
    (home/'numpy-rng.json').write_text(json.dumps(dict(bicycle=rng.bit_generator.state,anchors=anchors.bit_generator.state,new=new_rng.bit_generator.state)))
