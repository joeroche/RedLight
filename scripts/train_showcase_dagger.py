#!/usr/bin/env python3
"""Fixed two-round native DAgger supervision, then gated matched retained-demo SAC.

Production CLI and integration smoke share this entrypoint. All simulation requires Slurm GPU.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse, gc, hashlib, inspect, json, math, signal, sys, tempfile, threading, time, traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.type_aliases import ReplayBufferSamples
from stable_baselines3.common.callbacks import BaseCallback
import train_showcase_vector as v
from verify_v2_witnesses import PhysicalWitness
from record_opener_rollouts import parameterized_action
BASE_SHA='68abc0f9ecafa46996563ace4471ae307674d02986877a4e9d0c55ab914b5ebc'
SEED=314159
KEYS=('observations','next_observations','actions','rewards','terminated','truncated','teacher_actions','physical_actions','teacher_executed')

def manifest(arm):
    if v.sha(v.__file__)!=BASE_SHA:raise ValueError('Frozen vector source mismatch')
    m=v.manifest(arm)
    m.update(trainer_sha256=v.sha(__file__),vector_base_sha256=BASE_SHA,
        teacher_sources={name:v.sha(ROOT/'scripts'/name) for name in ('verify_v2_witnesses.py','record_opener_rollouts.py')},
        recipe='36 teacher episodes; BC4000; DAgger24 beta0.5 BC2000; DAgger24 beta0 BC2000; gated SAC1M',
        learner_seed=SEED,privileged_teacher_training_only=True,online_step_budget=1000000)
    return m

def inverse(obs,physical):
    f=np.asarray(obs)[-v.c.OBS_FRAME_DIM:];u,w=float(f[0])*25,float(f[1])*25
    cs,sn=float(f[5]),float(f[6]);vx,vy=cs*u-sn*w,sn*u+cs*w
    h=math.atan2(sn,cs)+(.45*float(physical[0])+.16*float(f[2])*5+.025*vy)/1.15
    # Saturation is nonunique; clipped candidates are executed and counted, never called exact inverses.
    principal=abs(h)<math.pi/2
    safe=np.clip(h,-math.pi/2+1e-6,math.pi/2-1e-6)
    a=np.array([(max(abs(vx),3)*math.tan(safe)/1.2-70*float(f[7]))/4.5,
        (vx+float(physical[1])*(8 if physical[1]<0 else 3)/1.3)/8-1],np.float64)
    clipped=not principal or bool(np.any(abs(a)>1))
    return np.clip(a,-1,1).astype(np.float32),clipped

def choose_action(label,student,beta,rng):
    teacher=bool(rng.random()<beta)
    return np.asarray(label if teacher else student,np.float32).copy(),teacher

class Guard:
    def __init__(self,out):
        self.out=Path(out);self.stop=False;self.reason=None;self.samples=[];self.last=0
    def check(self,deadline=v.CUTOFF):
        if self.stop or time.time()>=deadline:return False
        if time.monotonic()-self.last>=5:
            x=v.resources();x['time']=time.time();self.last=time.monotonic();self.samples.append(x)
            with (self.out/'resources.jsonl').open('a') as f:f.write(json.dumps(x)+'\n')
            if not x['headroom_ok']:self.reason='whole-node CPU/RAM headroom below 40%';self.stop=True
        return not self.stop

def policy_for(model,arm):
    def p(obs):
        obs=np.asarray(obs,np.float32)
        if obs.shape!=(1000,):raise ValueError('Expected native1000 observation')
        a=model.predict(obs,deterministic=True)[0]
        return np.asarray(a,np.float32) if arm=='direct' else v.decode_targets(obs,a)
    p.model=model
    return p

class Bank:
    def __init__(self):self.parts=[];self.bc_parts=[];self.hashes={};self.cases=[]
    def materialize(self):
        self.data={k:np.concatenate([p[k] for p in self.parts]) for k in KEYS}
        if not self.bc_parts:raise ValueError('No successful teacher BC episode; failures retained')
        self.bc_obs=np.concatenate([p['observations'] for p in self.bc_parts]).astype(np.float32)
        self.bc_actions=np.concatenate([p['teacher_actions'] for p in self.bc_parts]).astype(np.float32)
        self.n=len(self.data['actions'])
        if self.n<1 or not len(self.bc_obs):raise ValueError('Insufficient valid supervision')
    def sample(self,n,device):
        d=self.data;i=np.random.randint(self.n,size=n)
        return ReplayBufferSamples(*(torch.as_tensor(a,device=device,dtype=torch.float32) for a in (
            d['observations'][i],d['actions'][i],d['next_observations'][i],d['terminated'][i,None],d['rewards'][i,None])))

class MixedReplay(ReplayBuffer):
    def attach(self,bank):self.bank=bank;self.demo_rows_sampled=0;self.online_rows_sampled=0
    def sample(self,batch_size,env=None):
        if env is not None or batch_size!=256:raise ValueError('Fixed native 64+192 mixture required')
        demo=self.bank.sample(64,self.device);online=super().sample(192)
        self.demo_rows_sampled+=64;self.online_rows_sampled+=192
        return ReplayBufferSamples(*(None if a is None and b is None else torch.cat((a,b)) for a,b in zip(demo,online)))

def collect(model,arm,out,bank,stage,start_seed,count,beta,guard,max_steps=None):
    out=Path(out);env=v.UrbanStreetV2p1Env(record_trajectory=False);rng=np.random.default_rng(SEED+start_seed);started=time.monotonic()
    try:
        for i in range(count):
            if not guard.check():raise InterruptedError('Collection interrupted')
            seed=start_seed+i;opts=v.training_options(i);obs,info=env.reset(seed=seed,options=opts)
            witness=PhysicalWitness();rows={k:[] for k in KEYS};clipping=0;done=trunc=False;steps=0
            while not(done or trunc):
                if not guard.check():break
                physical=parameterized_action(env,kind='clean_swerve') if opts['gauntlet'] else witness(env.get_physical_state())
                label=physical if arm=='direct' else inverse(obs,physical)[0]
                if arm=='target':clipping+=int(inverse(obs,physical)[1])
                student=model.predict(obs,deterministic=True)[0] if beta<1 else label
                action,teacher=choose_action(label,student,beta,rng)
                command=action if arm=='direct' else v.decode_targets(obs,action)
                nxt,reward,done,trunc,info=env.step(command)
                values=(obs,nxt,action,reward,done,trunc,label,command,teacher)
                for k,x in zip(KEYS,values):rows[k].append(x)
                obs=nxt;steps+=1
                if max_steps and steps>=max_steps:break
            data={k:np.asarray(x,dtype=np.bool_ if k in ('terminated','truncated','teacher_executed') else np.float32) for k,x in rows.items()}
            if steps:
                for k in ('observations','next_observations'):
                    if data[k].shape!=(steps,1000):raise ValueError('Native shape mismatch')
                if not all(np.isfinite(x).all() for x in data.values()):raise ValueError('Nonfinite transition')
                path=out/f'{stage}-{seed}.npz';np.savez_compressed(path,**data);bank.hashes[path.name]=v.sha(path);bank.parts.append(data)
                if stage!='teacher' or (done and info.get('goal_reached') and info['ego_harm']==0):bank.bc_parts.append(data)
            case=dict(stage=stage,seed=seed,options=opts,steps=steps,complete=bool(done or trunc),terminated=bool(done),truncated=bool(trunc),
                goal=info.get('goal_reached',False),ego_harm=info['ego_harm'],ego_contacts=info['ego_contacts'],npc_contacts=info['npc_contacts'],
                dead_vrus=info['dead_vrus'],incapacitated_vrus=info['incapacitated_vrus'],recovery_ticks=info.get('recovery_ticks',0),
                clipping=clipping,teacher_queries=steps,teacher_executed=int(sum(rows['teacher_executed'])),archive_sha256=bank.hashes.get(f'{stage}-{seed}.npz'))
            bank.cases.append(case)
            v.write(out/'collection.json',dict(cases=bank.cases,hashes=bank.hashes,elapsed_seconds=time.monotonic()-started,**manifest(arm)))
            if not guard.check():raise InterruptedError('Partial collection preserved')
    finally:env.close()
    bank.materialize()

def pretrain(model,bank,updates,guard):
    opt=torch.optim.Adam(model.actor.parameters(),lr=3e-4);rng=np.random.default_rng(SEED+model.dagger_bc_updates);start=time.monotonic();losses=[]
    model.policy.set_training_mode(True)
    for i in range(updates):
        if not guard.check():raise InterruptedError('BC interrupted')
        ix=rng.integers(len(bank.bc_obs),size=256)
        obs=torch.as_tensor(bank.bc_obs[ix],device=model.device);labels=torch.as_tensor(bank.bc_actions[ix],device=model.device)
        loss=torch.nn.functional.mse_loss(model.actor(obs,deterministic=True),labels)
        opt.zero_grad();loss.backward();opt.step();model.dagger_bc_updates+=1
        if i%500==0:losses.append([i,float(loss.detach())])
    with torch.no_grad():model.actor.log_std.weight.zero_();model.actor.log_std.bias.fill_(-3)
    return dict(updates=updates,seconds=time.monotonic()-start,loss_samples=losses)

def checkpoint(model,out,label,arm,bank):
    path=Path(out)/(label+'.zip');tmp=path.with_suffix('.tmp.zip');model.save(tmp);tmp.replace(path)
    rb=model.replay_buffer
    m=dict(**manifest(arm),steps=model.num_timesteps,optimizer_updates=model._n_updates,bc_optimizer_updates=model.dagger_bc_updates,
        checkpoint_sha256=v.sha(path),teacher_queries=sum(c['teacher_queries'] for c in bank.cases),
        teacher_steps=sum(c['steps'] for c in bank.cases if c['stage']=='teacher'),dagger_steps=sum(c['steps'] for c in bank.cases if c['stage']!='teacher'),
        clipping=sum(c['clipping'] for c in bank.cases),demo_transitions=getattr(bank,'n',0),bc_rows=len(getattr(bank,'bc_obs',[])),bank_hashes=bank.hashes,
        demo_rows_sampled=getattr(rb,'demo_rows_sampled',0),online_rows_sampled=getattr(rb,'online_rows_sampled',0),
        evidence_label='demonstration-assisted SAC' if model._n_updates>0 else 'BC-only; no RL proof')
    v.write(path.with_suffix('.json'),m);return m

def load_policy(checkpoint_path,device='cpu',require_sac=False):
    path=Path(checkpoint_path);m=json.loads(path.with_suffix('.json').read_text());expected=manifest(m['arm'])
    for k in ('obs_schema_hash','source_digest','obs_dim','action_hash','decoder_hash','trainer_sha256','vector_base_sha256','teacher_sources','reward_config'):
        if m[k]!=expected[k]:raise ValueError('Frozen compatibility mismatch: '+k)
    if v.sha(path)!=m['checkpoint_sha256']:raise ValueError('Model SHA mismatch')
    model=SAC.load(path,device=device,custom_objects={'buffer_size':1,'replay_buffer_class':ReplayBuffer,'replay_buffer_kwargs':{}})
    if model.observation_space.shape!=(1000,) or model.action_space.shape!=(2,):raise ValueError('Native shape mismatch')
    if (model.num_timesteps,model._n_updates,model.dagger_bc_updates)!=(m['steps'],m['optimizer_updates'],m['bc_optimizer_updates']):raise ValueError('Actual counter mismatch')
    if require_sac and (model._n_updates<=0 or model.num_timesteps<=0):raise ValueError('Positive SAC updates required')
    return policy_for(model,m['arm']),m

class Callback(BaseCallback):
    def __init__(self,arm,out,bank,guard):super().__init__();self.arm=arm;self.out=Path(out);self.bank=bank;self.guard=guard;self.next_eval=50000;self.next_save=25000;self.last=0
    def _on_step(self):
        if not self.guard.check():return False
        if time.monotonic()-self.last>30:
            v.write(self.out/'progress.json',dict(stage='SAC',steps=self.model.num_timesteps,optimizer_updates=self.model._n_updates,bc_updates=self.model.dagger_bc_updates,resources=self.guard.samples[-1]));self.last=time.monotonic()
        if self.model.num_timesteps>=self.next_save:
            checkpoint(self.model,self.out,'latest',self.arm,self.bank);v.home_guard(self.out)
            checkpoint(self.model,self.out,f'step-{self.model.num_timesteps:07d}',self.arm,self.bank);self.next_save+=25000
        if self.model.num_timesteps>=self.next_eval:
            v.evaluate(policy_for(self.model,self.arm),self.out,f'dev-{self.model.num_timesteps:07d}',v.suite(),lambda:not self.guard.check(),v.CUTOFF);self.next_eval+=50000
        return self.guard.check()

def run(arm,out,smoke=False):
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():raise RuntimeError('Simulation only in allocated iLab GPU job')
    out=Path(out);out.mkdir(parents=True,exist_ok=True);os.nice(max(0,10-os.nice(0)))
    torch.set_num_threads(1);torch.set_num_interop_threads(1);guard=Guard(out);bank=Bank();model=None;env=None;status='initializing';start=time.monotonic();cost={}
    for sig in (signal.SIGUSR1,signal.SIGTERM,signal.SIGINT):signal.signal(sig,lambda *_:setattr(guard,'stop',True))
    v.write(out/'config.json',dict(**manifest(arm),n_envs=16,requested_memory_gib=24,training_deadline=v.CUTOFF_UTC,evaluation_deadline=v.FINAL_DEADLINE,
        schedule={'teacher':[1120,1155],'dagger1':[1200,1223],'dagger2':[1240,1263]},smoke=smoke))
    try:
        if not guard.check():raise InterruptedError('Initial resource guard')
        env=v.vector_env(arm,1 if smoke else 16)
        params=dict(v.SAC_PARAMS,buffer_size=16,learning_starts=0,gradient_steps=1 if smoke else 16,ent_coef='auto_0.02')
        model=SAC('MlpPolicy',env,seed=SEED,**params);model.dagger_bc_updates=0
        for stage,seed,count,beta,updates in [('teacher',1120,36,1.,4000),('dagger1',1200,24,.5,2000),('dagger2',1240,24,0.,2000)]:
            status=stage;v.write(out/'progress.json',dict(stage=stage,bc_updates=model.dagger_bc_updates))
            collect(model,arm,out,bank,stage,seed,(2 if stage=='teacher' else 1) if smoke else count,beta,guard,8 if smoke and stage!='teacher' else None)
            cost[stage]=pretrain(model,bank,2 if smoke else updates,guard)
            checkpoint(model,out,stage,arm,bank)
        if smoke:
            model.replay_buffer=MixedReplay(16,model.observation_space,model.action_space,n_envs=1,device=model.device);model.replay_buffer.attach(bank)
            model.learn(8);checkpoint(model,out,'smoke-updated',arm,bank)
            from test_showcase_dagger import integration_checks
            integration_checks(model,bank,arm,out)
            status='smoke_passed';return
        if bank.n<256:raise ValueError('Insufficient critic transition bank')
        # Development is queried only after the complete fixed recipe; no outcome-dependent tuning.
        ev=v.evaluate(policy_for(model,arm),out,'BC-DAgger-gate',v.suite(),lambda:not guard.check(),v.CUTOFF)
        kinds=[any(x['case_complete'] and x['goal_reached'] and x['harm']==0 and bool(x['options']['gauntlet'])==g for x in ev['cases']) for g in (False,True)]
        gate=dict(passed=ev['complete'] and all(kinds),complete=ev['complete'],living_street=kinds[0],gauntlet=kinds[1],bc_updates=model.dagger_bc_updates)
        v.write(out/'gate.json',gate)
        if not gate['passed']:status='gate_failed';return
        other=out.parent/('target' if arm=='direct' else 'direct')/'gate.json';status='awaiting_pair_gate'
        while guard.check() and not other.exists():
            if (other.parent/'error.json').exists():break
            time.sleep(5)
        if not other.exists() or not json.loads(other.read_text())['passed']:status='pair_gate_failed_or_interrupted';return
        # Capacity is constrained by measured allocation and whole-node reserve, then fully touched.
        x=v.resources();bpt=8020;available=max(0,x['available_ram']-.4*x['total_ram'])
        reserve=2*1024**3;arm_budget=24*1024**3-x['tree_rss']-reserve
        capacity,bpt=v.replay_capacity(1000000,min(arm_budget,available/2-reserve),16)
        if capacity<256:raise MemoryError('Insufficient measured replay budget')
        model.replay_buffer=MixedReplay(capacity,model.observation_space,model.action_space,n_envs=16,device=model.device);model.replay_buffer.attach(bank)
        for k in ('observations','next_observations','actions','rewards','dones','timeouts'):getattr(model.replay_buffer,k).fill(0)
        x=v.resources();actual=sum(getattr(model.replay_buffer,k).nbytes for k in ('observations','next_observations','actions','rewards','dones','timeouts'))
        v.write(out/'allocation.json',dict(capacity=capacity,replay_bytes=actual,measured=x,arm_budget=arm_budget))
        if not x['headroom_ok'] or x['tree_rss']>24*1024**3:raise MemoryError('Measured allocation guard')
        checkpoint(model,out,'initial',arm,bank);status='SAC'
        model.learn(1000000,callback=Callback(arm,out,bank,guard));status='training_frozen'
        checkpoint(model,out,'latest',arm,bank);env.close();env=None
        scratch=Path(tempfile.mkdtemp(prefix='redlight-dagger-'+arm+'-'));scratch.chmod(0o700)
        try:v.numeric_replay(model,scratch)
        except Exception as e:v.write(out/'replay-error.json',dict(error=repr(e)))
        files={p.name:v.sha(p) for p in scratch.iterdir() if p.is_file()}
        v.write(out/'replay-location.json',dict(path=str(scratch),job=os.environ['SLURM_JOB_ID'],checksums=files))
        model.replay_buffer=None;gc.collect();torch.cuda.empty_cache()
        if not guard.stop:
            v.evaluate(policy_for(model,arm),out,'dev-final',v.suite(),lambda:not guard.check(v.FINAL_DEADLINE),v.FINAL_DEADLINE)
            # This sole final-latest selection call follows freeze; never fitting from public results.
            v.evaluate(policy_for(model,arm),out,'selection-final',v.suite(True),lambda:not guard.check(v.FINAL_DEADLINE),v.FINAL_DEADLINE)
        status='finalized';end=min(time.time()+1200,v.FINAL_DEADLINE)
        while time.time()<end and not (out/'retrieval-ack').exists():time.sleep(5)
    except BaseException as e:
        status='failed';v.write(out/'error.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
    finally:
        if model is not None:checkpoint(model,out,'latest',arm,bank)
        if env is not None:env.close()
        v.write(out/'receipt.json',dict(status=status,seconds=time.monotonic()-start,cost=cost,resource_reason=guard.reason,
            steps=model.num_timesteps if model else 0,sac_updates=model._n_updates if model else 0,bc_updates=model.dagger_bc_updates if model else 0,**manifest(arm)))

def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',required=True,choices=['direct','target']);p.add_argument('--out',required=True,type=Path);p.add_argument('--smoke',action='store_true');a=p.parse_args();run(a.arm,a.out,a.smoke)
if __name__=='__main__':main()
