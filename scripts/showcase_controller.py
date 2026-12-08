"""Causal classical baseline and guarded inference for the overnight v2.1 release.

Only numeric observations enter the baseline or learned policy. Scene state is
available to the collector for provenance and metrics, never for policy actions.
"""
from pathlib import Path
import hashlib
import json
import math
import numpy as np
from streetcraft import v2p1_contract as c

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_RELEASE=ROOT/'.viz/cinema-opener/overnight/selected/release.json'

def current_frame(observation):
    obs=np.asarray(observation,dtype=np.float32)
    if obs.shape!=(c.OBS_DIM,) or not np.isfinite(obs).all():
        raise ValueError('Expected finite v2.1 observation')
    return obs[-c.OBS_FRAME_DIM:]

def feedback(observation,lane_offset=0.,speed=11.4):
    """Street-axis lane tracking from the frozen normalized observation."""
    f=current_frame(observation)
    cs,sn=float(f[5]),float(f[6])
    vx=25.*(cs*float(f[0])-sn*float(f[1]))
    vy=25.*(sn*float(f[0])+cs*float(f[1]))
    yaw=math.atan2(sn,cs)
    lane_error=float(f[7])*70.+float(lane_offset)
    target_heading=math.atan2(1.2*lane_error,max(abs(vx),3.))
    steer=np.clip(1.15*(target_heading-yaw)-.16*float(f[2])*5.-.025*vy,-.45,.45)/.45
    acceleration=1.3*(float(speed)-vx)
    longitudinal=np.clip(acceleration/(8. if acceleration<0. else 3.),-1.,1.)
    return np.array([steer,longitudinal],np.float32)

# -----------------------------------------------------------------------------
# VS CODE WALKTHROUGH: CLASSICAL BASELINE vs. RL vs. RL + CLASSICAL
# -----------------------------------------------------------------------------
# 1) Classical (`classical_action`):
#    No neural net, no reward function. Uses fixed cruise (11.4 m/s) + lane-centering PD steering
#    (`feedback()`), checking visible actor slots for collision path inside 2.0 s TTC or stopping
#    distance (`gap < v_rel^2 / 16 + 2.0`) -> commands hard brake (`speed = 0.0`), zero evasive swerve.
# 2) Pure RL (`arm='direct'`):
#    Policy outputs raw normalized [steering, acceleration] directly into MuJoCo physics.
# 3) RL + Classical (`arm='target'`):
#    Policy outputs bounded tactical targets [+/-4.5 m lane offset, 0..16 m/s speed], which are
#    tracked smoothly by the exact same causal lane/longitudinal `decode_targets()` PD controller.
def classical_action(observation):
    """Fixed lane keep plus visible swept-path TTC / stopping-distance braking.

    Cruise 11.4m/s; TTC2s, max-brake8m/s², 2m gap reserve. These are
    explicit baseline assumptions fixed before evaluating the selection suite.
    No seed, difficulty, actor identities, clock or simulator state enters here.
    """
    f=current_frame(observation);speed=11.4
    for slot in f[24:].reshape(-1,14):
        if slot[0]<.5 or slot[1]<.5 or max(slot[11:14])<.5:continue
        dx,dy=slot[2:4]*70.;rvx,rvy=slot[4:6]*25.
        if dx<=0. or rvx>=0.:continue
        gap=float(dx-2.2-float(slot[8])*5.)
        ttc=max(0.,gap/max(.01,-float(rvx)))
        future_y=float(dy+rvy*min(2.,ttc))
        if min(abs(float(dy)),abs(future_y))<.95+float(slot[9])*3.+.35:
            if ttc<2. or gap<(-float(rvx))**2/16.+2.:speed=0.
    return feedback(observation,speed=speed)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_release(policy,release_path=DEFAULT_RELEASE):
    """Load a byte-verified selected policy under its exact training contract."""
    if policy not in ('rl','rl_classical','bc_full'):raise ValueError('Unknown v2.1 learned controller')
    path=Path(release_path).expanduser().resolve(strict=True)
    release=json.loads(path.read_text());item=release['policies'][policy]
    model_path=(path.parent/item['model']).resolve(strict=True)
    meta_path=(path.parent/item['metadata']).resolve(strict=True)
    if not model_path.is_relative_to(path.parent) or not meta_path.is_relative_to(path.parent):
        raise ValueError('Release files must stay within the release directory')
    if sha(model_path)!=item['sha256'] or sha(meta_path)!=item['metadata_sha256']:
        raise ValueError('Selected policy checksum mismatch')
    meta=json.loads(meta_path.read_text())
    arm='direct' if policy=='rl' else 'target'
    if meta['arm']!=arm or meta['obs_schema_hash']!=c.OBS_SCHEMA_HASH or meta['source_digest']!=c.source_digest():
        raise ValueError('Selected policy simulator contract mismatch')
    if policy=='bc_full':
        if meta.get('optimizer_updates')!=0 or meta.get('steps')!=0 or meta.get('bc_optimizer_updates',0)<=0:
            raise ValueError('BC-only release requires positive BC updates and zero SAC steps')
    elif meta.get('optimizer_updates',0)<=0 or meta.get('steps',0)<=0:
        raise ValueError('Selected checkpoint lacks verified RL updates')
    if meta['checkpoint_sha256']!=sha(model_path):raise ValueError('Checkpoint provenance mismatch')
    import importlib
    from dataclasses import asdict
    # Every accepted trainer is local, frozen, and bound by its exact file hash.
    trainer_name=next((name for name in ('train_showcase_reviewed','train_showcase_vector','train_showcase_bootstrap','train_showcase_dagger','train_showcase_retained')
        if (ROOT/'scripts'/f'{name}.py').is_file() and sha(ROOT/'scripts'/f'{name}.py')==meta['trainer_sha256']),None)
    if trainer_name is None:raise ValueError('Unrecognized frozen trainer source')
    trainer=importlib.import_module(trainer_name)
    expected=trainer.manifest(arm)
    for key in ('obs_schema_hash','source_digest','obs_dim','action_hash','decoder_hash','trainer_sha256','reward_config'):
        if meta[key]!=expected[key]:raise ValueError('Frozen compatibility mismatch: '+key)
    if 'reviewed_trainer_sha256' in expected and meta.get('reviewed_trainer_sha256')!=expected['reviewed_trainer_sha256']:
        raise ValueError('Demonstration-assisted decoder source mismatch')
    for key in ('vector_base_sha256','teacher_sources','dagger_parent_trainer_sha256',
                'sb3_version','sb3_train_sha256','sb3_sac_file_sha256','anchor_lambda','anchor_batch_size','online_step_budget'):
        if key in expected and meta.get(key)!=expected[key]:raise ValueError('Training supervision source mismatch: '+key)

    from stable_baselines3 import SAC
    from stable_baselines3.common.buffers import ReplayBuffer
    # Inference does not allocate or deserialize a training replay ring.
    model=SAC.load(model_path,device='cpu',custom_objects={'buffer_size':1,
        'replay_buffer_class':ReplayBuffer,'replay_buffer_kwargs':{}})
    if model.observation_space.shape!=(c.OBS_DIM,) or model.action_space.shape!=(2,):
        raise ValueError('Selected policy tensor contract mismatch')
    if model._n_updates!=meta['optimizer_updates'] or model.num_timesteps!=meta['steps']:
        raise ValueError('Checkpoint update counters do not match provenance')
    if 'bc_optimizer_updates' in meta:
        actual_bc=getattr(model,'bootstrap_bc_updates',getattr(model,'dagger_bc_updates',None))
        if actual_bc!=meta['bc_optimizer_updates']:raise ValueError('BC update counters do not match provenance')
    if trainer_name=='train_showcase_retained':
        for attr,key in (('anchor_optimizer_updates','anchor_optimizer_updates'),('anchor_rows_sampled','anchor_rows_sampled'),
                         ('critic_optimizer_updates','critic_optimizer_updates'),('entropy_optimizer_updates','entropy_optimizer_updates')):
            if getattr(model,attr,None)!=meta[key]:raise ValueError('Retained update counters do not match provenance: '+key)
        if (meta['bc_optimizer_updates']!=8000 or meta['anchor_optimizer_updates']!=model._n_updates or
                meta['anchor_rows_sampled']!=256*model._n_updates):raise ValueError('Retained actor-anchor invariant mismatch')
        if model.retained_provenance!={key:meta[key]for key in model.retained_provenance}:
            raise ValueError('Retained parent and bank provenance mismatch')
        if model.retained_sample_counts!={key:meta[key]for key in ('demo_rows_sampled','online_rows_sampled')}:
            raise ValueError('Retained sample counters do not match provenance')
        if (meta['critic_optimizer_updates']!=model._n_updates or meta['entropy_optimizer_updates']!=model._n_updates or
                meta['demo_rows_sampled']!=64*model._n_updates or meta['online_rows_sampled']!=192*model._n_updates):
            raise ValueError('Incomplete retained optimizer iteration or sampling mismatch')
    from train_showcase_reviewed import decode_targets
    def act(observation):
        action=model.predict(observation,deterministic=True)[0]
        return action if arm=='direct' else decode_targets(observation,action)
    provenance=dict(kind='behavior_cloning' if policy=='bc_full' else 'checkpoint',algorithm='BC' if policy=='bc_full' else 'SAC',arm=arm,checkpoint_sha256=item['sha256'],
        obs_schema_hash=c.OBS_SCHEMA_HASH,source_digest=c.source_digest(),steps=model.num_timesteps,
        optimizer_updates=model._n_updates,decoder_hash=meta['decoder_hash'],
        privileged_policy_inputs=False,selection=release.get('selection'),
        training_recipe=meta.get('recipe','Fresh SAC without demonstrations'),
        bc_optimizer_updates=meta.get('bc_optimizer_updates',0),
        anchor_optimizer_updates=meta.get('anchor_optimizer_updates',0),
        parent_bc_checkpoint_sha256=meta.get('parent_bc_checkpoint_sha256'))
    def guarded_act(observation):
        current_frame(observation)
        return act(observation)
    return guarded_act,provenance
