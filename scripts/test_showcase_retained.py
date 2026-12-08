#!/usr/bin/env python3
"""GPU-only integration assertions called by the same retained trainer CLI."""
import copy
from pathlib import Path
import numpy as np
import torch
from stable_baselines3.common.buffers import ReplayBuffer
import train_showcase_retained as t

def integration_checks(model,bank,arm,out):
    assert model.num_timesteps==8 and model._n_updates==1
    assert model.anchor_optimizer_updates==1 and model.anchor_rows_sampled==256
    assert model.replay_buffer.demo_rows_sampled==64 and model.replay_buffer.online_rows_sampled==192
    assert model.dagger_bc_updates==8000
    assert model.critic_optimizer_updates==model.entropy_optimizer_updates==1
    p,m=t.load_policy(Path(out)/'latest.zip',device='cuda',require_sac=True)
    initial,_=t.load_policy(Path(out)/'initialBC.zip',device='cuda',require_sac=False)
    assert any(not torch.equal(a,b) for a,b in zip(model.actor.parameters(),initial.model.actor.parameters()))
    assert any(not torch.equal(a,b) for a,b in zip(model.critic.parameters(),initial.model.critic.parameters()))
    assert not torch.equal(model.log_ent_coef,initial.model.log_ent_coef)
    obs=bank.bc_obs[0]
    np.testing.assert_array_equal(model.predict(obs,deterministic=True)[0],p.model.predict(obs,deterministic=True)[0])
    np.testing.assert_array_equal(t.d.policy_for(model,arm)(obs),p(obs))
    assert type(p.model.replay_buffer) is ReplayBuffer and p.model.replay_buffer.buffer_size==1
    rb=model.replay_buffer
    assert rb.pos==4
    records=model.env.smoke_terminal_records
    assert len(records)==4
    for row,rank,terminal in records:
        np.testing.assert_array_equal(rb.next_observations[row,rank],terminal)
    # Real native observations pass through SubprocVecEnv auto-reset and SAC._store_transition.
    # Ending flags alone are forced at two steps, only in this smoke fixture.
    np.testing.assert_array_equal(rb.dones[[1,3]],np.ones((2,2),np.float32))
    np.testing.assert_array_equal(rb.timeouts[[1,3]],np.array([[0,1],[0,1]],np.float32))
    sampled=rb._get_samples(np.array([1,3]))
    assert np.isfinite(sampled.next_observations.cpu().numpy()).all()
    # Every stored terminal next observation differs from the next automatic reset observation.
    assert np.any(rb.next_observations[1,0]!=rb.observations[2,0])
    assert np.any(rb.next_observations[1,1]!=rb.observations[2,1])
    mix=rb.sample(256)
    assert mix.observations.shape==(256,1000) and mix.actions.shape==(256,2)
    assert all(x.dtype==torch.float32 for x in mix if x is not None)
    if hasattr(mix,'discounts'):assert mix.discounts is None
    # Restore original exact training counters after this separate test sample.
    rb.demo_rows_sampled-=64;rb.online_rows_sampled-=192
    for key,value in [('optimizer_updates',999),('anchor_optimizer_updates',999),('source_digest','bad'),('parent_bc_checkpoint_sha256','bad')]:
        bad=copy.deepcopy(m);bad[key]=value
        path=Path(out)/'latest.json';t.v.write(path,bad)
        try:
            try:t.load_policy(path.with_suffix('.zip'))
            except ValueError:pass
            else:raise AssertionError('Tamper accepted '+key)
        finally:t.v.write(path,m)
    try:t.load_policy(Path(out)/'initialBC.zip',require_sac=True)
    except ValueError:pass
    else:raise AssertionError('BC-only mislabeled SAC')
    t.v.write(Path(out)/'tests.json',dict(passed=True,arm=arm,online_steps=8,sac_iterations=1,
        anchor_optimizer_steps=1,anchor_draws=256,critic_demo_draws=64,critic_online_draws=192,
        actual_actor_critic_entropy_weights_changed=True,exact_standard_inference_reload=True,physical_adapter_equal=True,optional_discounts_None=True,
        native_vector_store_test='native transitions with test-only2-step forced terminal/timeout endings',
        terminal_next_obs_preserved=True,counter_source_parent_guards=True,initial_BC_rejects_RL=True,
        scope='integration only; no task-performance or generalization evidence'))
