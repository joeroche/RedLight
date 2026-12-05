"""Explicit optimizer-reset experiment, separate from actual-Adam continuation."""
from pathlib import Path
import json
import numpy as np
import torch
from streetcraft import bc_resume
from streetcraft.verified_visited import typed_load
from streetcraft.exp_graph import file_hash

CONTRACT = 'geometry-fresh-adam-donor-retention-v1'

def restore(home, expected_model, expected_numpy, device):
    home = Path(home)
    metadata = json.loads((home/'receipt.json').read_text())
    if metadata.get('optimizer_contract') != CONTRACT:
        model, discarded, rng, anchors, new_rng, metadata = bc_resume.restore(home, expected_model, expected_numpy, device)
        del discarded
        before = torch.get_rng_state().clone()
        # ASSUMPTION: why: isolate a declared fresh-Adam intervention at the previously tested 1e-5 rate; drop when: this matched experiment is adjudicated.
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
        assert not optimizer.state and torch.equal(before, torch.get_rng_state())
        metadata = dict(metadata, optimizer_steps=0)
        return model, optimizer, rng, anchors, new_rng, metadata
    model, metadata = typed_load(home, expected_model)
    if file_hash(home/'numpy-rng.json') != expected_numpy or file_hash(home/'optimizer-rng.pt') != metadata['optimizer_rng_sha256']:
        raise ValueError('Fresh Adam artifact hash mismatch')
    state = torch.load(home/'optimizer-rng.pt', map_location='cpu', weights_only=False)
    if state['contract'] != CONTRACT or state['updates'] != metadata['bc_updates'] or state['optimizer_steps'] != metadata['optimizer_steps']:
        raise ValueError('Fresh Adam update contract mismatch')
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
    optimizer.load_state_dict(state['optimizer'])
    if state['parameter_names'] != [name for name, _ in model.named_parameters()]:
        raise ValueError('Fresh Adam named parameter order mismatch')
    members = [id(p) for g in optimizer.param_groups for p in g['params']]
    if members != [id(p) for p in model.parameters()] or any(g['lr'] != 1e-5 for g in optimizer.param_groups):
        raise ValueError('Fresh Adam membership/rate mismatch')
    if len(optimizer.state) != len(members) or any(int(v['step']) != state['optimizer_steps'] for v in optimizer.state.values()):
        raise ValueError('Fresh Adam steps mismatch')
    saved = json.loads((home/'numpy-rng.json').read_text())
    streams = []
    for key in ['bicycle', 'anchors', 'new']:
        rng = np.random.default_rng()
        rng.bit_generator.state = saved[key]
        streams.append(rng)
    if device.startswith('cuda'):
        if len(state['cuda_rng']) != torch.cuda.device_count():
            raise ValueError('Fresh Adam CUDA count mismatch')
        torch.cuda.set_rng_state_all(state['cuda_rng'])
    torch.set_rng_state(state['torch_rng'])
    return model, optimizer, *streams, metadata

def save_actual_state(home, model, optimizer, rng, anchors, new_rng, updates, optimizer_steps):
    home = Path(home)
    torch.save(dict(contract=CONTRACT, parameter_names=[n for n, _ in model.named_parameters()], optimizer=optimizer.state_dict(), torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [], updates=updates, optimizer_steps=optimizer_steps), home/'optimizer-rng.pt')
    (home/'numpy-rng.json').write_text(json.dumps(dict(bicycle=rng.bit_generator.state, anchors=anchors.bit_generator.state, new=new_rng.bit_generator.state)))

def objective(model, donor, observations, targets, mode, coefficient):
    logits, speed = model.branches(observations)
    if mode == 'fresh_teacher':
        ce = torch.nn.functional.cross_entropy(logits, model.classes(targets))
        mse = (speed-targets[:, 1]).square().mean()
        return .5*(coefficient*ce+mse), dict(ce=ce, speed_mse=mse)
    if mode not in ['fixedpoint', 'retention']:
        raise ValueError('Unknown fresh Adam objective')
    with torch.no_grad():
        old_logits, old_speed = donor.branches(observations)
    keep = torch.ones(len(observations), dtype=torch.bool, device=observations.device)
    if mode == 'retention':
        # HARD LIMIT: why: sampler places exactly64 certified TRAIN pairs after64 old bicycle pairs; drop when: batch layout is explicitly versioned.
        keep[64:128] = False
    logit_retention = (logits[keep]-old_logits[keep]).square().mean()
    speed_retention = (speed[keep]-old_speed[keep]).square().mean()
    # ASSUMPTION: why: one uncalibrated MSE retention objective reuses the frozen lateral coefficient; changes objective units as a declared bundle, not an isolated causal claim; drop when: complete matched driving rejects this single test.
    loss = .5*(coefficient*logit_retention+speed_retention)*keep.float().mean()
    if mode == 'retention':
        ce = torch.nn.functional.cross_entropy(logits[~keep], model.classes(targets[~keep]))
        mse = (speed[~keep]-targets[~keep, 1]).square().mean()
        loss = loss+.5*(coefficient*ce+mse)*(~keep).float().mean()
    return loss, dict(logit_retention=logit_retention, speed_retention=speed_retention)
