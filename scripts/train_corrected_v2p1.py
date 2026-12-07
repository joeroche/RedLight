#!/usr/bin/env python3
"""Fresh guarded training on an immutable corrected source tree; no legacy replay."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse, hashlib, json, platform, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np
import torch
from stable_baselines3 import PPO,SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv
from streetcraft import v2p1_contract as c
from streetcraft.v2p1_unified import UnifiedDifficultyV2p1Env, assert_reward_bound, unified_reset_options
from streetcraft.v2p2_triage import TriageRainV2p2Env
from benchmark_ppo_sac_v2p1 import evaluate_checkpoint

def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,payload):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(payload,indent=2)); tmp.replace(path)
class MaxDifficultyRainV2p2Env(TriageRainV2p2Env):
    """Trainer-only reset sampler: max difficulty; native controls/observations unchanged."""
    def reset(self, *, seed=None, options=None):
        if options is None:
            if seed is None:
                seed=10000+self.rank+self.n_envs*self.episode_index
                self.episode_index+=1
            options=unified_reset_options(1.0,record_trajectory=self.env.record_trajectory)
        return super().reset(seed=seed,options=options)

def factory(kind, rank=0, n=1, record=False):
    return (MaxDifficultyRainV2p2Env(rank=rank,n_envs=n,rain=True,record_trajectory=record) if kind=='triage' else UnifiedDifficultyV2p1Env(rank=rank,n_envs=n,record_trajectory=record))
def validate_model(model,env):
    assert_reward_bound(env)
    env.assert_compatible(getattr(model,'wrapper_semantics',None))
    current=ROOT/'source-manifest.json'
    if current.exists() and getattr(model,'training_source_manifest',None)!=json.loads(current.read_text()):
        raise ValueError('Training source manifest mismatch; fresh training required')
def load_guarded(path,kind,validation_env,**kwargs):
    model=(PPO if kind=='PPO' else SAC).load(path,**kwargs)
    validate_model(model,validation_env)
    return model
def load_replay_guarded(model,path,env):
    side=json.loads(Path(str(path)+'.semantics.json').read_text())
    env.assert_compatible(side.get('wrapper_semantics'))
    if side.get('source_manifest') != getattr(model,'training_source_manifest',None):
        raise ValueError('Replay source manifest mismatch; fresh replay required')
    validate_model(model,env); model.load_replay_buffer(path)

def collect(path,algo,kind,out,manifest,seed=6001,diff=.15,samples=1):
    env=factory(kind,record=True)
    model=load_guarded(path,algo,env,device='cpu')
    sha=digest(path)
    try:
        for sample in range(samples):
            torch.manual_seed(314159+sample)
            target=out/f'{path.stem}_s{seed}_d{diff:.2f}_{sample}.npz'
            if target.exists(): continue
            provenance=dict(kind='checkpoint',algorithm=algo,arm='direct',steps=int(model.num_timesteps),optimizer_updates=int(model._n_updates),optimizer_updates_note='SB3 _n_updates counter',checkpoint_sha256=sha,actual_transitions=int(model.num_timesteps),source_manifest=manifest,wrapper_semantics=env.semantics)
            obs,_=env.reset(seed=seed,options=dict(difficulty=diff,record_trajectory=True,controller_provenance=provenance))
            done=trunc=False
            while not(done or trunc):
                action,_=model.predict(obs,deterministic=sample==0)
                if np.asarray(obs).shape != env.observation_space.shape or not np.isfinite(obs).all(): raise ValueError('Observation tensor mismatch')
                if np.asarray(action).shape != env.action_space.shape or not np.isfinite(action).all(): raise ValueError('Action tensor mismatch')
                obs,_,done,trunc,info=env.step(action)
            env.save_trajectory(target,metadata=dict(provenance,goal_reached=bool(info.get('goal_reached')),valid_clear=info.get('valid_clear'),physical_goal=info.get('physical_goal'),outcome=info.get('outcome'),illegal_goal=info.get('outcome')=='illegal_goal',red_entry=info.get('red_entry'),red_entry_count=info.get('red_entry_count'),signal_entry_events=info.get('signal_entry_events'),ego_harm=info.get('ego_harm'),triage_harm_total=info.get('triage_harm_total'),terminated=bool(done),truncated=bool(trunc)))
            write(str(target)+'.provenance.json',dict(provenance,trajectory_sha256=digest(target),valid_clear=info.get('valid_clear'),physical_goal=info.get('physical_goal'),outcome=info.get('outcome'),red_entry_count=info.get('red_entry_count'),signal_entry_events=info.get('signal_entry_events')))
    finally: env.close()

class Persist(BaseCallback):
    def __init__(self,out,algo,milestones,semantics,manifest,start):
        super().__init__(); self.out=out; self.algo=algo; self.milestones=milestones; self.semantics=semantics; self.manifest=manifest; self.start=start; self.saved=[]
    def save(self,label):
        path=self.out/f'{self.algo.lower()}_{label}.zip'
        self.model.wrapper_semantics=self.semantics
        self.model.training_source_manifest=self.manifest
        tmp=path.with_name(path.stem+'.writing.zip'); self.model.save(tmp); tmp.replace(path)
        row=dict(optimizer_updates=int(self.model._n_updates),optimizer_updates_note='SB3 _n_updates counter',checkpoint=path.name,checkpoint_sha256=digest(path),actual_transitions=int(self.num_timesteps),elapsed_s=time.monotonic()-self.start,wrapper_semantics=self.semantics,source_manifest=self.manifest)
        write(str(path)+'.semantics.json',row)
        self.saved.append(row); write(self.out/'progress.json',dict(row,transitions_per_s=self.num_timesteps/row['elapsed_s']))
        print(json.dumps(row),flush=True)
        if label != 'final':
            kind='triage' if 'rain' in self.semantics['config'] else 'unified'
            # Separate process preserves the learner's NumPy/Torch RNG stream.
            subprocess.run([sys.executable,str(Path(__file__).resolve()),'--out',str(self.out),'--algorithm',self.algo,'--environment',kind,'--steps','0','--collect-only',str(path)],check=True)
    def _on_step(self):
        for step in list(self.milestones):
            if self.num_timesteps>=step:
                self.save(f'step_{step:07d}'); self.milestones.remove(step)
        return True

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,required=True); p.add_argument('--algorithm',choices=['PPO','SAC'],required=True); p.add_argument('--environment',choices=['unified','triage'],required=True); p.add_argument('--steps',type=int,required=True); p.add_argument('--n-envs',type=int,default=4); p.add_argument('--eval-workers',type=int,default=4); p.add_argument('--resume-corrected',action='store_true'); p.add_argument('--collect-only',type=Path); p.add_argument('--only-postprocess',action='store_true'); p.add_argument('--smoke',action='store_true'); args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True); torch.set_num_threads(1)
    manifest=json.loads((ROOT/'source-manifest.json').read_text())
    for name,sha in manifest['files'].items():
        if digest(ROOT/name)!=sha: raise ValueError('Frozen source mismatch: '+name)
    env=factory(args.environment); semantics=env.semantics
    reward_config=vars(env.unwrapped.reward_config).copy()
    env.close()
    if args.collect_only:
        out=args.out/'trajectories';out.mkdir(exist_ok=True)
        collect(args.collect_only,args.algorithm,args.environment,out,manifest,diff=1. if args.environment=='triage' else .15,samples=5)
        write(args.out/'CINEMA_PROGRESS.json',dict(checkpoint_sha256=digest(args.collect_only),trajectories=[str(x) for x in out.glob('*.npz')],source_manifest=manifest))
        return
    # TEMP: why: 50k replay is ~400 MiB for paired 1000-float observations, fitting shared 32 GiB alongside historical jobs; drop when: a larger measured allocation supports replay ablation.
    config=dict(training_difficulty=('fixed1.0' if args.environment=='triage' else 'six matched quantiles'),algorithm=args.algorithm,environment=args.environment,steps=args.steps,n_envs=args.n_envs,seed=314159,learning_rate=3e-4,gamma=.999,buffer_size=50000,learning_starts=2048,batch_size=256,tau=.005,train_freq=4,gradient_steps=1,net_arch=[256,256],fresh=True,replay_reused=False,base_reward_config=reward_config,ppo_config=dict(n_steps=1024,batch_size=256,n_epochs=10,gae_lambda=.95,clip_range=.2),wrapper_semantics=semantics,source_manifest=manifest,python=sys.version,platform=platform.platform(),torch=torch.__version__)
    if not args.only_postprocess:
        if (args.out/'config.json').exists() and not args.resume_corrected: raise ValueError('Fresh run output exists; refuse accidental overwrite/resume')
        if not (args.out/'config.json').exists(): write(args.out/'config.json',config)
        vec=SubprocVecEnv([lambda r=r:factory(args.environment,r,args.n_envs) for r in range(args.n_envs)],start_method='fork')
        common=dict(learning_rate=3e-4,gamma=.999,policy_kwargs=dict(net_arch=[256,256]),verbose=0,device='cpu' if args.algorithm=='PPO' else ('cuda' if torch.cuda.is_available() else 'cpu'),seed=314159)
        model=(PPO('MlpPolicy',vec,n_steps=1024,batch_size=256,n_epochs=10,gae_lambda=.95,clip_range=.2,**common) if args.algorithm=='PPO' else SAC('MlpPolicy',vec,buffer_size=50000,learning_starts=2048,batch_size=256,tau=.005,train_freq=4,gradient_steps=1,**common))
        model.wrapper_semantics=semantics; model.training_source_manifest=manifest
        start_steps=0
        if args.resume_corrected:
            candidates=sorted(args.out.glob(f'{args.algorithm.lower()}_step_*.zip'))
            if (args.out/f'{args.algorithm.lower()}_final.zip').exists(): candidates=[args.out/f'{args.algorithm.lower()}_final.zip']
            if candidates:
                probe=factory(args.environment)
                model=load_guarded(candidates[-1],args.algorithm,probe,env=vec,device=common['device'])
                probe.close(); start_steps=int(model.num_timesteps)
                write(args.out/f'warm-restart-{time.time_ns()}.json',dict(checkpoint=str(candidates[-1]),checkpoint_sha256=digest(candidates[-1]),actual_transitions=start_steps,replay_restored=False,environment_rng_restored=False,partial_rollout_restored=False,note='Corrected-source warm restart only; no legacy weights or replay'))
        start=time.monotonic(); steps=[s for s in (25000,50000,100000,150000,200000,300000,400000) if start_steps<s<=args.steps]
        cb=Persist(args.out,args.algorithm,steps,semantics,manifest,start)
        cb.model=model
        cb.num_timesteps=int(model.num_timesteps)
        try:
            if start_steps<args.steps: model.learn(total_timesteps=args.steps-start_steps,callback=cb,progress_bar=False,reset_num_timesteps=start_steps==0)
            cb.save('final')
            write(args.out/'training-complete.json',dict(actual_transitions=int(model.num_timesteps),start_steps=start_steps,elapsed_s=time.monotonic()-start,transitions_per_s=(model.num_timesteps-start_steps)/(time.monotonic()-start),replay_saved=False))
            # Replay is intentionally ephemeral; no restart claim. Guards above reject missing/mismatched replay metadata.
        finally: vec.close()
    out=args.out/'trajectories'; out.mkdir(exist_ok=True)
    for path in sorted(args.out.glob('*_step_*.zip')):
        collect(path,args.algorithm,args.environment,out,manifest,diff=1. if args.environment=='triage' else .15,samples=5)
    path=args.out/f'{args.algorithm.lower()}_final.zip'
    collect(path,args.algorithm,args.environment,out,manifest,diff=1. if args.environment=='triage' else .15,samples=5)
    if not args.smoke:
        start=time.monotonic()
        eval_dir=args.out/'evaluations'/str(time.time_ns());eval_dir.mkdir(parents=True)
        metrics=evaluate_checkpoint(path,args.algorithm,workers=args.eval_workers,environment=args.environment,rows_path=eval_dir/'cases.jsonl',extreme=True,require_semantics=True)
        write(args.out/'summary.json',dict(checkpoint_sha256=digest(path),source_manifest=manifest,wrapper_semantics=semantics,metrics=metrics,cases_path=str(eval_dir/'cases.jsonl'),elapsed_s=time.monotonic()-start))
    write(args.out/'CINEMA_READY.json',dict(trajectories=[str(x) for x in out.glob('*.npz')],source_manifest=manifest,checkpoint_sha256=digest(path),eval_complete=(args.out/'summary.json').exists()))
if __name__=='__main__': main()
