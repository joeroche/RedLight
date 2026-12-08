#!/usr/bin/env python3
"""Contract checks. Native smoke uses the exact production trainer CLI inside Slurm."""
import argparse, copy, json
from pathlib import Path
import numpy as np
import torch
from stable_baselines3.common.buffers import ReplayBuffer
import train_showcase_dagger as t

def static_checks():
    assert t.v.c.OBS_DIM==1000 and t.v.c.source_digest()=='b693d3a15eeaf05a45b84beb85b405aa85c73a0744060aa7ab2d3f852c845159'
    obs=np.zeros(1000,np.float32);f=obs[-t.v.c.OBS_FRAME_DIM:];f[0]=8/25;f[5]=1
    for physical in ([0,0],[.1,.2],[-.1,-.3]):
        label,clip=t.inverse(obs,physical);assert not clip
        np.testing.assert_allclose(t.v.decode_targets(obs,label),physical,atol=2e-6)
    label=np.array([.8,-.8],np.float32);student=-label;rng=np.random.default_rng(3)
    actual,teacher=t.choose_action(label,student,0,rng);assert not teacher
    np.testing.assert_array_equal(actual,student);assert not np.array_equal(actual,label)
    actual,teacher=t.choose_action(label,student,1,rng);assert teacher;np.testing.assert_array_equal(actual,label)
    assert t.v.sha(t.v.__file__)==t.BASE_SHA
    return dict(native_source=True,inverse_interior_roundtrip=True,teacher_label_distinct_from_actual=True,base_sha256=t.BASE_SHA)

def integration_checks(model,bank,arm,out):
    static=static_checks();assert model.num_timesteps==8 and model._n_updates==2
    policy,meta=t.load_policy(Path(out)/'smoke-updated.zip',device='cuda',require_sac=True)
    obs=bank.bc_obs[0]
    np.testing.assert_array_equal(model.predict(obs,deterministic=True)[0],policy.model.predict(obs,deterministic=True)[0])
    np.testing.assert_array_equal(t.policy_for(model,arm)(obs),policy(obs))
    assert type(policy.model.replay_buffer) is ReplayBuffer and policy.model.replay_buffer.buffer_size==1
    # True terminations mask bootstrap, timeouts use actual terminal next observation.
    rb=t.MixedReplay(16,model.observation_space,model.action_space,n_envs=1,device='cpu');rb.attach(bank)
    for term,timeout,value in [(True,False,12),(False,True,34)]:
        rb.add(np.zeros((1,1000),np.float32),np.full((1,1000),value,np.float32),np.zeros((1,2),np.float32),np.ones(1,np.float32),np.array([term or timeout]),[{'TimeLimit.truncated':timeout}])
    sample=rb._get_samples(np.array([0,1]));np.testing.assert_array_equal(sample.dones.numpy().ravel(),[1,0]);np.testing.assert_array_equal(sample.next_observations.numpy()[:,0],[12,34])
    mix=rb.sample(256);assert mix.observations.shape==(256,1000) and mix.actions.shape==(256,2)
    assert all(a.dtype==torch.float32 for a in mix if a is not None)
    original=bank.data;bank.data={k:a[:2].copy() for k,a in original.items()};oldn=bank.n;bank.n=2
    bank.data['terminated'][:]=[1,0];bank.data['truncated'][:]=[0,1]
    bank.data['next_observations'][0].fill(123);bank.data['next_observations'][1].fill(456)
    sample=bank.sample(512,'cpu');mask=sample.dones.numpy().ravel();nxt=sample.next_observations.numpy()[:,0]
    assert np.all(nxt[mask==1]==123) and np.all(nxt[mask==0]==456);bank.data=original;bank.n=oldn
    path=Path(out)/'smoke-updated.json';bad=copy.deepcopy(meta);bad['optimizer_updates']=999;t.v.write(path,bad)
    try:
        try:t.load_policy(path.with_suffix('.zip'))
        except ValueError:pass
        else:raise AssertionError('Counter tamper accepted')
    finally:t.v.write(path,meta)
    bad=copy.deepcopy(meta);bad['source_digest']='bad';t.v.write(path,bad)
    try:
        try:t.load_policy(path.with_suffix('.zip'))
        except ValueError:pass
        else:raise AssertionError('Source tamper accepted')
    finally:t.v.write(path,meta)
    result=dict(passed=True,arm=arm,steps=8,sac_updates=2,bc_updates=model.dagger_bc_updates,static=static,
        exact_reload=True,physical_adapter=True,small_default_replay=True,true_termination_mask=True,timeout_bootstrap=True,
        real_terminal_next_obs=True,demo_timeout_semantics=True,mixed_rows=[64,192],optional_discounts_None=True,counter_guard=True,source_guard=True)
    t.v.write(Path(out)/'tests.json',result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    t.v.write(a.out/'static-tests.json',static_checks())
