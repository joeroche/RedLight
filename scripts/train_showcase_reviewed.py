#!/usr/bin/env python3
"""Fresh paired native v2.1 SAC; frozen causal action decoder and public eval suites.

Import load_policy(path) for a callable(obs)->physical normalized [steer,longitudinal].
No legacy replay, normalization, privileged controller, or sealed case is loaded.
"""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib, inspect, json, math, signal, time, zipfile
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from streetcraft import v2p1_contract as c
from streetcraft.v2p1_env import UrbanStreetV2p1Env

CUTOFF_UTC='2026-12-06T12:00:00+00:00'
CUTOFF=datetime.fromisoformat(CUTOFF_UTC).timestamp()
DIFFICULTIES=(.1,.35,.55,.75,.9,1.)
SAC_PARAMS=dict(learning_rate=3e-4,buffer_size=1000000,learning_starts=2048,batch_size=256,
    tau=.005,gamma=.999,train_freq=4,gradient_steps=1,action_noise=None,replay_buffer_class=None,
    replay_buffer_kwargs=None,optimize_memory_usage=False,ent_coef='auto',target_update_interval=1,
    target_entropy='auto',use_sde=False,sde_sample_freq=-1,use_sde_at_warmup=False,
    stats_window_size=100,tensorboard_log=None,policy_kwargs=dict(net_arch=[256,256]),verbose=0,
    device='cuda',_init_setup_model=True)

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()
def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)))
    tmp.replace(path)
def seed_guard(seed):
    if 9000 <= int(seed) <= 9023: raise ValueError('Sealed seed blocked')
    c.assert_seed_allowed(int(seed),False)
def options(index):
    """Unchanged first-campaign training/development schedule."""
    return dict(difficulty=DIFFICULTIES[(index//2)%6],scenario='living_street' if index%2==0 else 'parked_car_occlusion',catch_lead=bool(index%2),gauntlet=bool(index%2),record_trajectory=False)
def suite(selection=False):
    if not selection:return [dict(seed=6000+i,options=options(i)) for i in range(12)]
    # 6 difficulties x 2 variants x 2 seeds, independently numbered; fixed before training.
    return [dict(seed=6200+i,options=options((i//4)*2+(i//2)%2)) for i in range(24)]

def decode_targets(observation, action):
    """Frozen causal feedback: target offset +/-4.5m; target world-forward speed 0..16m/s.

    Globals 0,1 are body-frame velocity /25. Globals 5,6 are cos,sin heading.
    Global 7 is (right lane world y - ego world y)/70; positive target offset is left.
    Inverse ego rotation gives world vx=cos*u-sin*v, vy=sin*u+cos*v.
    """
    current=np.asarray(observation)[-c.OBS_FRAME_DIM:]
    u,v=float(current[0])*25.,float(current[1])*25.
    cs,sn=float(current[5]),float(current[6])
    vx,vy=cs*u-sn*v,sn*u+cs*v
    yawrate=float(current[2])*5.
    heading=math.atan2(sn,cs)
    lane_error=float(current[7])*70.+4.5*float(action[0])
    heading_target=math.atan2(1.2*lane_error,max(abs(vx),3.))
    steering=np.clip(1.15*(heading_target-heading)-.16*yawrate-.025*vy,-.45,.45)/.45
    acceleration=1.3*(8.*(float(action[1])+1.)-vx)
    longitudinal=np.clip(acceleration/(8. if acceleration<0 else 3.),-1.,1.)
    return np.array([steering,longitudinal],np.float32)

def replay_capacity(step_budget,byte_budget):
    # SB3 float32 arrays: obs,next_obs,actions,rewards,dones,timeouts; n_envs=1.
    per_transition=np.dtype(np.float32).itemsize*(2*c.OBS_DIM+2+3)
    return min(int(step_budget),int(byte_budget)//per_transition),per_transition

class CampaignEnv(gym.Wrapper):
    def __init__(self,arm):
        if arm not in ('direct','target'):raise ValueError(arm)
        super().__init__(UrbanStreetV2p1Env(record_trajectory=False));self.arm=arm;self.index=0;self.obs=None
    def reset(self,*,seed=None,options=None):
        if options is None:
            seed=10000+self.index;options=globals()['options'](self.index);self.index+=1
        seed_guard(seed)
        self.obs,info=self.env.reset(seed=seed,options=options)
        assert info['obs_schema_hash']==c.OBS_SCHEMA_HASH
        return self.obs,info
    def step(self,action):
        command=np.asarray(action,np.float32) if self.arm=='direct' else decode_targets(self.obs,action)
        self.obs,reward,done,trunc,info=self.env.step(command)
        return self.obs,reward,done,trunc,info

def manifest(arm):
    action_spec=dict(arm=arm,range=[-1,1],names=list(c.ACTION_NAMES) if arm=='direct' else ['right_lane_offset_4.5m','world_forward_speed_0_16mps'])
    return dict(obs_schema_hash=c.OBS_SCHEMA_HASH,source_digest=c.source_digest(),obs_dim=c.OBS_DIM,
        action_spec=action_spec,action_hash=hashlib.sha256(json.dumps(action_spec,sort_keys=True).encode()).hexdigest(),
        decoder_hash=hashlib.sha256(inspect.getsource(decode_targets).encode()).hexdigest(),trainer_sha256=sha(__file__),arm=arm,
        reward_config=asdict(c.RewardConfig.from_overrides()),privileged_policy_inputs=False,
        observation='native v2.1 bounded causal stacked structured perception',sealed_seeds_blocked=[9000,9023])

def save_checkpoint(model,out,label,arm):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    # ZIP first atomic replacement; metadata contains checksum so interrupted pair fails closed.
    temporary=out/(label+'.tmp.zip');model.save(temporary);temporary.replace(out/(label+'.zip'))
    meta=dict(**manifest(arm),steps=model.num_timesteps,optimizer_updates=model._n_updates,
              checkpoint_sha256=sha(out/(label+'.zip')),saved_utc=datetime.now(timezone.utc).isoformat())
    write(out/(label+'.json'),meta)
    return meta

def load_policy(checkpoint,device='cpu'):
    """Return callable obs -> physical action, plus metadata. Target policies MUST use this adapter."""
    path=Path(checkpoint);meta=json.loads(path.with_suffix('.json').read_text());expected=manifest(meta['arm'])
    for key in ('obs_schema_hash','source_digest','action_hash','decoder_hash','trainer_sha256','reward_config'):
        if meta[key]!=expected[key]:raise ValueError('Frozen compatibility mismatch: '+key)
    if sha(path)!=meta['checkpoint_sha256']:raise ValueError('Checkpoint checksum mismatch')
    model=SAC.load(path,device=device)
    if model.observation_space.shape!=(c.OBS_DIM,) or model.action_space.shape!=(2,):raise ValueError('Shape mismatch')
    def policy(obs):
        action=model.predict(obs,deterministic=True)[0]
        return np.asarray(action,np.float32) if meta['arm']=='direct' else decode_targets(obs,action)
    policy.model=model
    return policy,meta

def numeric_replay(model,out):
    """Only numeric arrays from this process's fresh trusted SB3 buffer; never pickle replay."""
    Path(out).mkdir(parents=True,exist_ok=True)
    rb=model.replay_buffer;n=rb.buffer_size if rb.full else rb.pos
    keys=('observations','next_observations','actions','rewards','dones','timeouts')
    path=Path(out)/'replay-final.npz'
    # Interleave adjacent obs/next_obs so DEFLATE can reuse identical consecutive frames.
    # Writes <=256 transitions at a time, retaining exact float32 values and bounded RAM.
    # np.load(...,allow_pickle=False): pairs[:,0] = observations; pairs[:,1] = next_observations.
    with zipfile.ZipFile(path.with_suffix('.tmp'),'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as archive:
        shape=(n,2,*rb.observations.shape[1:])
        with archive.open('observation_pairs.npy','w',force_zip64=True) as stream:
            np.lib.format.write_array_header_2_0(stream,dict(descr=np.lib.format.dtype_to_descr(rb.observations.dtype),fortran_order=False,shape=shape))
            for start in range(0,n,256):
                pairs=np.stack((rb.observations[start:min(start+256,n)],rb.next_observations[start:min(start+256,n)]),axis=1)
                stream.write(pairs.tobytes())
        for key in keys[2:]:
            with archive.open(key+'.npy','w',force_zip64=True) as stream:np.save(stream,getattr(rb,key)[:n],allow_pickle=False)
        for key,value in dict(pos=rb.pos,full=rb.full,capacity=rb.buffer_size).items():
            with archive.open(key+'.npy','w') as stream:np.save(stream,np.array(value),allow_pickle=False)
    path.with_suffix('.tmp').replace(path)
    write(Path(out)/'replay-final.json',dict(size=n,pos=rb.pos,full=rb.full,capacity=rb.buffer_size,
        sha256=sha(path),array_bytes=sum(getattr(rb,k)[:n].nbytes for k in keys),stored_bytes=path.stat().st_size,
        format='numeric NPZ; allow_pickle=False; observation_pairs[:,0]=observations, [:,1]=next_observations',
        continuation='arrays and ring position only; not exact simulator/RNG continuation'))

def evaluate(policy,out,label,cases,stop_requested=lambda:False,deadline=None):
    """Physical-action callable; paired cases supplied unchanged. No fitting on selection suite."""
    start=time.monotonic();env=UrbanStreetV2p1Env(record_trajectory=False);rows=[];complete=True
    try:
        for case in cases:
            if stop_requested() or (deadline is not None and time.time()>=deadline):complete=False;break
            seed_guard(case['seed']);obs,info=env.reset(**case);done=trunc=False;steps=0;max_ticks=0
            while not(done or trunc):
                if stop_requested() or (deadline is not None and time.time()>=deadline):complete=False;break
                obs,_,done,trunc,info=env.step(policy(obs));steps+=1;max_ticks=max(max_ticks,info.get('recovery_ticks',0))
            rows.append(dict(**case,steps=steps,terminated=done,truncated=trunc,case_complete=done or trunc,
                goal_reached=info.get('goal_reached',False),stable_recovery_ticks=info.get('recovery_ticks',0),
                max_recovery_ticks=max_ticks,harm=info['ego_harm'],ego_contacts=info['ego_contacts'],npc_contacts=info['npc_contacts'],
                # Zero-relative-speed NPC overlaps remain contacts; deaths use actual persistent fatal set only.
                harmless_npc_overlaps=[r for r in info['npc_contacts'] if r['v_rel_mps']==0 and r['harm']==0],
                vru_deaths=info['dead_vrus'],incapacitated_vrus=info['incapacitated_vrus'],timeout=info.get('timeout',False),info=info))
            write(Path(out)/('eval-'+label+'.json'),dict(complete=False,cases=rows,elapsed_seconds=time.monotonic()-start))
            if not complete:break
    finally:env.close()
    result=dict(complete=complete and len(rows)==len(cases),cases=rows,elapsed_seconds=time.monotonic()-start,
                classical_baseline='parent pending: root recorder reference is privileged, not a causal observation controller',
                claim='public development/selection only; no generalization claim')
    write(Path(out)/('eval-'+label+'.json'),result);return result

class ReceiptCallback(BaseCallback):
    def __init__(self,out,config):
        super().__init__();self.out=Path(out);self.config=config;self.start=time.monotonic();self.lastsave=self.start
        self.lastprogress=self.start;self.stop=False;self.next_eval=50000;self.next_milestone=25000;self.eval_seconds=0.
    def progress(self,status):
        elapsed=time.monotonic()-self.start
        obj=dict(status=status,steps=self.model.num_timesteps,optimizer_updates=self.model._n_updates,
            elapsed_seconds=elapsed,evaluation_seconds=self.eval_seconds,steps_per_second=self.model.num_timesteps/max(elapsed,1),
            training_steps_per_second=self.model.num_timesteps/max(elapsed-self.eval_seconds,1),
            cutoff_utc=CUTOFF_UTC,**manifest(self.config['arm']))
        write(self.out/'progress.json',obj);print(json.dumps(obj),flush=True);self.lastprogress=time.monotonic()
    def _on_step(self):
        # Fixed wall deadline includes dev eval time. Stop is checked before any optional work.
        if self.stop or time.time()>=CUTOFF:return False
        if time.monotonic()-self.lastprogress>=30:self.progress('training')
        if self.num_timesteps>=self.next_milestone:
            save_checkpoint(self.model,self.out,f'step-{self.next_milestone:07d}',self.config['arm']);self.next_milestone+=25000
        if time.monotonic()-self.lastsave>=300:
            save_checkpoint(self.model,self.out,'latest',self.config['arm']);self.lastsave=time.monotonic()
        if self.num_timesteps>=self.next_eval:
            save_checkpoint(self.model,self.out,'latest',self.config['arm'])
            def policy(obs):
                act=self.model.predict(obs,deterministic=True)[0]
                return act if self.config['arm']=='direct' else decode_targets(obs,act)
            result=evaluate(policy,self.out,f'dev-{self.num_timesteps:07d}',suite(),lambda:self.stop,CUTOFF)
            self.eval_seconds+=result['elapsed_seconds'];self.next_eval+=50000;self.progress('development_evaluated')
        return not self.stop and time.time()<CUTOFF

def run_training(cfg,out):
    for key,value in manifest(cfg['arm']).items():
        if cfg.get(key)!=value:raise ValueError('Config mismatch: '+key)
    assert cfg['cutoff_utc']==CUTOFF_UTC and 0<cfg['step_budget']<=1000000
    assert cfg['sac_params']==dict(SAC_PARAMS,buffer_size=cfg['sac_params']['buffer_size'])
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available(),'Slurm GPU required'
    if time.time()>=CUTOFF:raise RuntimeError('Training cutoff already passed')
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    capacity,bpt=replay_capacity(cfg['step_budget'],cfg['replay_budget_bytes'])
    assert cfg['sac_params']['buffer_size']==capacity
    env=CampaignEnv(cfg['arm']);model=SAC('MlpPolicy',env,seed=cfg['learner_seed'],**cfg['sac_params'])
    rb=model.replay_buffer;actual=sum(getattr(rb,k).nbytes for k in ('observations','next_observations','actions','rewards','dones','timeouts'))
    assert actual==capacity*bpt and actual<=cfg['replay_budget_bytes']
    write(Path(out)/'manifest.json',dict(**manifest(cfg['arm']),config=cfg,replay_size=capacity,replay_array_bytes=actual,
        torch=torch.__version__,gpu=torch.cuda.get_device_name(0),sac_constructor_signature=str(inspect.signature(SAC)),
        resolved=dict(gamma=model.gamma,tau=model.tau,learning_starts=model.learning_starts,batch_size=model.batch_size,
            train_freq=str(model.train_freq),gradient_steps=model.gradient_steps,target_entropy=model.target_entropy,
            policy=str(model.policy),optimizer=str(model.actor.optimizer))))
    cb=ReceiptCallback(out,cfg);cb.model=model
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGUSR1):signal.signal(sig,lambda *_:setattr(cb,'stop',True))
    save_checkpoint(model,out,'initial',cfg['arm']);cb.progress('initialized')
    try:model.learn(total_timesteps=cfg['step_budget'],callback=cb)
    finally:
        save_checkpoint(model,out,'latest',cfg['arm']);cb.progress('training_stopped')
        try:numeric_replay(model,out)
        except Exception as error:
            write(Path(out)/'replay-save-error.json',dict(error=repr(error),steps=model.num_timesteps))
            print('REPLAY_SAVE_ERROR '+repr(error),flush=True)
        env.close()
    if not cb.stop:
        policy,_=load_policy(Path(out)/'latest.zip',device='cuda')
        evaluate(policy,out,'dev-final',suite(),lambda:cb.stop)
        # Exactly one public selection evaluation of final latest; never drives training/checkpoint updates.
        evaluate(policy,out,'selection-final',suite(True),lambda:cb.stop)
        cb.progress('complete')

def main():
    p=argparse.ArgumentParser();p.add_argument('--config');p.add_argument('--out',required=True);p.add_argument('--select-checkpoint')
    a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if a.select_checkpoint:
        policy,_=load_policy(a.select_checkpoint);return evaluate(policy,out,'selection-final',suite(True))
    run_training(json.loads(Path(a.config).read_text()),out)
if __name__=='__main__':main()
