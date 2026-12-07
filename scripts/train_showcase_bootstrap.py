#!/usr/bin/env python3
"""Native paired demonstration-assisted CPU SAC. Never a scripted-policy RL claim."""
import os
for _k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k]='1'
import argparse, inspect, json, re, signal, subprocess, threading, time, traceback, sys
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.type_aliases import ReplayBufferSamples
from stable_baselines3.common.callbacks import BaseCallback
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import train_showcase_reviewed as r

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_OUT=ROOT/'.viz/cinema-opener/overnight/local-bootstrap'
TEACHERS=ROOT/'.viz/cinema-opener/overnight/local-teacher-probe'
ARMS=('direct','target')
BUDGET=250000
BC_UPDATES=2000

def manifest(arm):
    m=r.manifest(arm)
    m.update(trainer_sha256=r.sha(__file__),reviewed_trainer_sha256=r.sha(r.__file__),
             recipe='privileged-demo BC followed by retained-demo native SAC',bc_updates_requested=BC_UPDATES,
             online_step_budget=BUDGET,learner_seed=314159,device='cpu')
    return m

def validate_manifest(meta):
    expected=manifest(meta['arm'])
    for key in ('obs_schema_hash','source_digest','obs_dim','action_hash','decoder_hash','trainer_sha256',
                'reviewed_trainer_sha256','reward_config'):
        if meta[key]!=expected[key]:raise ValueError('Frozen compatibility mismatch: '+key)

class DemoBank:
    def __init__(self,arm,path=TEACHERS):
        receipt=json.loads((path/'receipt.json').read_text())
        if receipt['obs_schema_hash']!=r.c.OBS_SCHEMA_HASH or receipt['source_digest']!=r.c.source_digest():
            raise ValueError('Teacher source/schema mismatch')
        rows=[];bc=[];self.hashes={};self.cases=[]
        for case in receipt['cases']:
            if case['arm']!=arm:continue
            file=path/f"{arm}-{case['seed']}.npz"
            if r.sha(file)!=case['archive_sha256']:raise ValueError('Teacher checksum mismatch')
            self.hashes[file.name]=r.sha(file)
            with np.load(file,allow_pickle=False) as z:data={k:z[k].copy() for k in z.files}
            n=len(data['actions'])
            for key,shape in [('observations',(n,1000)),('next_observations',(n,1000)),('actions',(n,2)),
                              ('rewards',(n,)),('terminated',(n,)),('truncated',(n,))]:
                if data[key].shape!=shape or not np.isfinite(data[key]).all():raise ValueError('Invalid demo '+key)
            if max(abs(data['actions']).max(),0)>1.000001:raise ValueError('Unbounded demo action')
            if data['terminated'].dtype!=np.bool_ or data['truncated'].dtype!=np.bool_:raise ValueError('Ending dtype')
            if not (data['terminated'][-1] or data['truncated'][-1]):raise ValueError('Incomplete teacher episode')
            rows.append(data);self.cases.append(case)
            if case['goal'] and case['ego_harm']==0:bc.append(data)
        if len(rows)!=6 or not bc:raise ValueError('Expected six teacher episodes and successful BC data')
        self.data={k:np.concatenate([d[k] for d in rows]).astype(np.float32) for k in rows[0]}
        self.bc_obs=np.concatenate([d['observations'] for d in bc]).astype(np.float32)
        self.bc_actions=np.concatenate([d['actions'] for d in bc]).astype(np.float32)
        self.bc_hashes={f"{arm}-{case['seed']}.npz":case['archive_sha256'] for case in self.cases if case['goal'] and case['ego_harm']==0}
        self.n=len(self.data['actions'])
        if self.n<256:raise ValueError('Insufficient critic rows')
    def sample(self,n,device):
        idx=np.random.randint(self.n,size=n);d=self.data
        arrays=(d['observations'][idx],d['actions'][idx],d['next_observations'][idx],
                d['terminated'][idx,None],d['rewards'][idx,None])
        return ReplayBufferSamples(*(torch.as_tensor(x,device=device,dtype=torch.float32) for x in arrays))

class RetainedReplayBuffer(ReplayBuffer):
    """Attached after construction; bank is never serialized in SAC constructor kwargs."""
    def __init__(self,*args,bank,**kwargs):
        super().__init__(*args,**kwargs);self.bank=bank;self.demo_rows_sampled=0;self.online_rows_sampled=0
    def sample(self,batch_size,env=None):
        if env is not None:raise ValueError('Normalization prohibited')
        if batch_size!=256:raise ValueError('Retained SAC requires batch 256')
        online=super().sample(192);demo=self.bank.sample(64,self.device)
        self.demo_rows_sampled+=64;self.online_rows_sampled+=192
        return ReplayBufferSamples(*(None if a is None and b is None else torch.cat((a,b),dim=0) for a,b in zip(demo,online)))

def resource_sample():
    pressure=subprocess.check_output(['memory_pressure','-Q'],text=True)
    percent=int(re.search(r'free percentage:\s*(\d+)%',pressure).group(1))
    top=subprocess.check_output(['top','-l','1','-n','0'],text=True)
    idle=float(re.search(r'([\d.]+)% idle',top).group(1))
    rss=int(subprocess.check_output(['ps','-o','rss=','-p',str(os.getpid())],text=True).strip())*1024
    total=int(subprocess.check_output(['sysctl','-n','hw.memsize'],text=True).strip())
    return dict(time=time.time(),memory_free_percent=percent,cpu_system_percent=100-idle,rss_bytes=rss,
                physical_bytes=total,memory_pressure_q=pressure.strip())

class ResourceGuard:
    def __init__(self,out,sampler=resource_sample):
        self.out=Path(out);self.sampler=sampler;self.reason=None;self.stop=threading.Event();self.samples=[]
        self.latest=None;self.lock=threading.Lock();self.peak_rss=0;self.min_free=100;self.peak_cpu=0
    def check(self):
        try:
            x=self.sampler()
            with self.lock:
                self.latest=x;self.peak_rss=max(self.peak_rss,x['rss_bytes']);self.min_free=min(self.min_free,x['memory_free_percent'])
                self.peak_cpu=max(self.peak_cpu,x['cpu_system_percent']);self.samples.append(x)
            with (self.out/'resources.jsonl').open('a') as f:f.write(json.dumps(x)+'\n')
            if x['memory_free_percent']<40:self.reason='memory headroom below 40%'
            if x['cpu_system_percent']>60:self.reason='system CPU use above 60%'
            if self.reason:self.stop.set()
        except Exception as e:self.reason='resource measurement failed: '+repr(e);self.stop.set()
        return not self.stop.is_set()
    def start(self):
        self.check()
        def monitor():
            while not self.stop.wait(5):self.check()
        threading.Thread(target=monitor,daemon=True,name='resource-monitor').start()
    def allowed(self):return not self.stop.is_set() and time.time()<r.CUTOFF
    def summary(self):return dict(reason=self.reason,peak_rss_bytes=self.peak_rss,min_free_percent=self.min_free,
                                  peak_system_cpu_percent=self.peak_cpu,latest=self.latest)

class GuardCallback(BaseCallback):
    def __init__(self,guard):super().__init__();self.guard=guard
    def _on_step(self):return self.guard.allowed()

def params(capacity=1):
    return dict(r.SAC_PARAMS,buffer_size=capacity,learning_starts=0,ent_coef='auto_0.02',device='cpu')

def checkpoint(model,out,label,arm,bank,bc_updates):
    out=Path(out)/arm;out.mkdir(parents=True,exist_ok=True)
    path=out/(label+'.zip');tmp=out/(label+'.tmp.zip')
    model.bootstrap_bc_updates=int(bc_updates)
    model.save(tmp);tmp.replace(path)
    rb=model.replay_buffer
    meta=dict(**manifest(arm),steps=model.num_timesteps,optimizer_updates=model._n_updates,
              bc_optimizer_updates=bc_updates,actor_optimizer_updates=bc_updates+model._n_updates,
              critic_optimizer_updates=model._n_updates,entropy_optimizer_updates=model._n_updates,
              checkpoint_sha256=r.sha(path),bc_training_demo_hashes=bank.bc_hashes,critic_demo_hashes=bank.hashes,
              demo_transitions=bank.n,bc_rows=len(bank.bc_obs),
              demo_rows_sampled=getattr(rb,'demo_rows_sampled',0),online_rows_sampled=getattr(rb,'online_rows_sampled',0),
              evidence_label='BCpretrain' if model._n_updates==0 else 'demonstration-assisted SAC',
              saved_utc=r.datetime.now(r.timezone.utc).isoformat())
    r.write(path.with_suffix('.json'),meta);return meta

def load_policy(path,device='cpu'):
    path=Path(path);meta=json.loads(path.with_suffix('.json').read_text());validate_manifest(meta)
    if r.sha(path)!=meta['checkpoint_sha256']:raise ValueError('Checkpoint checksum mismatch')
    model=SAC.load(path,device=device,custom_objects={'buffer_size':1,'replay_buffer_class':ReplayBuffer,'replay_buffer_kwargs':{}})
    if model.observation_space.shape!=(1000,) or model.action_space.shape!=(2,):raise ValueError('Native shape mismatch')
    if (model.num_timesteps!=meta['steps'] or model._n_updates!=meta['optimizer_updates'] or
        getattr(model,'bootstrap_bc_updates',None)!=meta['bc_optimizer_updates']):
        raise ValueError('Checkpoint optimizer/step counter mismatch')
    def policy(obs):
        obs=np.asarray(obs,np.float32)
        if obs.shape!=(1000,):raise ValueError('Expected native 1000 observation')
        a=model.predict(obs,deterministic=True)[0]
        return np.asarray(a,np.float32) if meta['arm']=='direct' else r.decode_targets(obs,a)
    policy.model=model;return policy,meta

def pretrain(model,bank,guard,updates=BC_UPDATES):
    optimizer=torch.optim.Adam(model.actor.parameters(),lr=3e-4);rng=np.random.default_rng(314159)
    losses=[];start=time.monotonic();count=0
    model.policy.set_training_mode(True)
    for i in range(updates):
        if not guard.allowed():break
        ix=rng.integers(len(bank.bc_obs),size=256)
        obs=torch.as_tensor(bank.bc_obs[ix],dtype=torch.float32)
        actions=torch.as_tensor(bank.bc_actions[ix],dtype=torch.float32)
        loss=torch.nn.functional.mse_loss(model.actor(obs,deterministic=True),actions)
        optimizer.zero_grad();loss.backward();optimizer.step();count+=1
        if i%100==0:losses.append([i,float(loss.detach())])
    with torch.no_grad():model.actor.log_std.weight.zero_();model.actor.log_std.bias.fill_(-3.)
    return dict(updates=count,seconds=time.monotonic()-start,loss_samples=losses,optimizer='separate Adam lr=3e-4 MSE; SAC actor optimizer fresh')

def allocation(before,after,models,banks,out):
    # Reserve observed import/optimizer RSS growth plus two model archive copies, batch working tensors,
    # and the largest measured available-memory fall during warmup. Both replay arrays are fully touched.
    bpt=4*(2*1000+5)
    archive_bytes=sum((Path(out)/arm/'BCpretrain.zip').stat().st_size for arm in ARMS)
    growth=max(0,after['rss_bytes']-before['rss_bytes'])
    free_fall=max(0,(before['memory_free_percent']-after['memory_free_percent']))/100*after['physical_bytes']
    batch_reserve=2*256*bpt
    reserve=int(growth+2*archive_bytes+batch_reserve+free_fall)
    available=int((after['memory_free_percent']/100-.40)*after['physical_bytes'])
    capacity=min(BUDGET,(available-reserve)//(2*bpt))
    result=dict(total_online_allocation_bytes=max(0,capacity)*2*bpt,per_arm_capacity=capacity,
                bytes_per_transition=bpt,available_above_40_percent_bytes=available,forecast_reserve_bytes=reserve,
                measured_optimizer_rss_growth_bytes=growth,measured_free_fall_bytes=free_fall,
                measured_two_archive_bytes=archive_bytes,batch_reserve_bytes=batch_reserve,before=before,after=after,
                formula='min(250000, floor((available_above_40pct - measured_forecast_reserve)/(2*8020)))')
    r.write(Path(out)/'allocation.json',result)
    if capacity<256:raise RuntimeError('Insufficient measured replay headroom')
    for arm,model in models.items():
        model.replay_buffer=RetainedReplayBuffer(capacity,model.observation_space,model.action_space,
                                                 device='cpu',n_envs=1,bank=banks[arm])
        # Force physical allocation now so lazy zero pages cannot conceal the eventual resident cost.
        for key in ('observations','next_observations','actions','rewards','dones','timeouts'):
            getattr(model.replay_buffer,key).fill(0)
    return result

def run(out,smoke=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if os.nice(0)<10:os.nice(10-os.nice(0))
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    guard=ResourceGuard(out);guard.start()
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGUSR1):
        def handler(signum,frame):guard.reason='signal '+str(signum);guard.stop.set()
        signal.signal(sig,handler)
    models={};banks={};bc={};cost={};status='initializing';started=time.monotonic();lastsave=time.monotonic()
    config=dict(pid=os.getpid(),nice=os.nice(0),threads=1,step_budget_per_arm=BUDGET,chunk_steps=256,
                bc_updates_per_arm=BC_UPDATES,development=r.suite(),selection=r.suite(True),
                training_cutoff_utc=r.CUTOFF_UTC,evaluation_cutoff_utc='2026-12-06T12:25:00+00:00',
                selection_cutoff_utc='2026-12-06T12:30:00+00:00',sac_params=params(),smoke=smoke,
                selection_rule='one final latest per arm, only after completed long training or wall cutoff; no ranking on selection',
                teacher_receipt_sha256=r.sha(TEACHERS/'receipt.json'))
    r.write(out/'config.json',config)
    def progress():
        data=dict(status=status,pid=os.getpid(),elapsed_seconds=time.monotonic()-started,resources=guard.summary(),costs=cost,
                  arms={a:dict(online_steps=m.num_timesteps,sac_updates=m._n_updates,bc_updates=bc.get(a,0)) for a,m in models.items()})
        r.write(out/'progress.json',data);print(json.dumps(data),flush=True)
    try:
        before=resource_sample()
        for arm in ARMS:
            if not guard.allowed():return
            banks[arm]=DemoBank(arm)
            start=time.monotonic();models[arm]=SAC('MlpPolicy',r.CampaignEnv(arm),seed=314159,**params())
            cost[arm]=dict(teacher_wall_seconds=sum(x['wall_seconds'] for x in banks[arm].cases),
                           teacher_steps=sum(x['steps'] for x in banks[arm].cases),model_init_seconds=time.monotonic()-start)
        for arm in ARMS:
            status='BCpretrain-'+arm;progress()
            result=pretrain(models[arm],banks[arm],guard,2 if smoke else BC_UPDATES)
            bc[arm]=result['updates'];cost[arm]['bc']=result
            checkpoint(models[arm],out,'BCpretrain',arm,banks[arm],bc[arm]);progress()
        if not guard.allowed():return
        if smoke:
            for arm in ARMS:
                model=models[arm];model.replay_buffer=RetainedReplayBuffer(16,model.observation_space,model.action_space,device='cpu',n_envs=1,bank=banks[arm])
                model.learn(8,callback=GuardCallback(guard));checkpoint(model,out,'smoke-updated',arm,banks[arm],bc[arm])
                if model._n_updates<2:raise RuntimeError('Smoke failed to perform 2 SAC updates')
            status='smoke_complete';return
        # Both actors are frozen before either development evaluation. No fitting on these cases.
        gate={}
        for arm in ARMS:
            status='BC-development-'+arm;progress()
            policy,meta=load_policy(out/arm/'BCpretrain.zip')
            ev=r.evaluate(policy,out/arm,'BCpretrain-dev',r.suite(),lambda:not guard.allowed(),r.CUTOFF)
            del policy
            cost[arm]['bc_development_seconds']=ev['elapsed_seconds']
            ok={kind:any(x['case_complete'] and x['goal_reached'] and x['harm']==0 and
                         bool(x['options']['gauntlet'])==kind for x in ev['cases']) for kind in (False,True)}
            gate[arm]=dict(passed=ev['complete'] and all(ok.values()),living_street=ok[False],gauntlet=ok[True],
                           complete=ev['complete'],cases=ev['cases'])
            r.write(out/'BC-gate.json',gate)
        if not all(x['passed'] for x in gate.values()):status='BC_gate_failed';return
        allocation(before,resource_sample(),models,banks,out)
        guard.check()
        if not guard.allowed():return
        status='paired_SAC_training';progress();next_milestone={a:25000 for a in ARMS};next_eval=50000
        while min(m.num_timesteps for m in models.values())<BUDGET and guard.allowed():
            for arm in ARMS:
                if not guard.allowed():break
                m=models[arm];n=min(256,BUDGET-m.num_timesteps)
                if n<=0:continue
                start=time.monotonic();m.learn(n,reset_num_timesteps=False,callback=GuardCallback(guard),log_interval=None)
                cost[arm]['sac_wall_seconds']=cost[arm].get('sac_wall_seconds',0)+time.monotonic()-start
                while m.num_timesteps>=next_milestone[arm]:
                    checkpoint(m,out,f"step-{next_milestone[arm]:07d}",arm,banks[arm],bc[arm]);next_milestone[arm]+=25000
            if time.monotonic()-lastsave>=300:
                for arm,m in models.items():checkpoint(m,out,'latest',arm,banks[arm],bc[arm])
                lastsave=time.monotonic()
            if min(m.num_timesteps for m in models.values())>=next_eval:
                for arm,m in models.items():
                    checkpoint(m,out,'latest',arm,banks[arm],bc[arm])
                    policy=lambda obs,m=m,arm=arm: m.predict(obs,deterministic=True)[0] if arm=='direct' else r.decode_targets(obs,m.predict(obs,deterministic=True)[0])
                    start=time.monotonic();r.evaluate(policy,out/arm,f'dev-{next_eval:07d}',r.suite(),lambda:not guard.allowed(),r.CUTOFF)
                    cost[arm]['development_seconds']=cost[arm].get('development_seconds',0)+time.monotonic()-start
                next_eval+=50000
            progress()
        status='training_budget_complete' if all(m.num_timesteps==BUDGET for m in models.values()) else 'training_interrupted'
        for arm,m in models.items():checkpoint(m,out,'latest',arm,banks[arm],bc[arm])
        # Resource/signal interruption forbids further expensive work. Deadline freeze permits bounded final evaluation.
        if not guard.stop.is_set():
            eval_deadline=r.datetime.fromisoformat(config['evaluation_cutoff_utc']).timestamp()
            selection_deadline=r.datetime.fromisoformat(config['selection_cutoff_utc']).timestamp()
            for arm in ARMS:
                policy,meta=load_policy(out/arm/'latest.zip')
                r.evaluate(policy,out/arm,'dev-final',r.suite(),lambda:guard.stop.is_set(),eval_deadline)
                del policy
            for arm in ARMS:
                policy,meta=load_policy(out/arm/'latest.zip')
                r.evaluate(policy,out/arm,'selection-final',r.suite(True),lambda:guard.stop.is_set(),selection_deadline)
                del policy
    except Exception as e:
        status='error';r.write(out/'error.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
    finally:
        for arm,m in models.items():
            checkpoint(m,out,'latest',arm,banks[arm],bc.get(arm,0));m.get_env().close()
        if guard.reason:status='resource_or_signal_interrupted'
        progress();guard.stop.set()

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=DEFAULT_OUT);p.add_argument('--smoke',action='store_true');a=p.parse_args();run(a.out,a.smoke)
if __name__=='__main__':main()
