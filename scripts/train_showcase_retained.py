#!/usr/bin/env python3
"""Separate fixed-lambda retained-DAgger SAC continuation. Slurm GPU execution only."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import argparse, gc, hashlib, inspect, json, signal, sys, tempfile, time, traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import torch
import torch as th
from torch.nn import functional as F
import stable_baselines3
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.utils import polyak_update
from stable_baselines3.common.vec_env import VecEnvWrapper, SubprocVecEnv
import train_showcase_dagger as d
v=d.v
DAGGER_SHA='c13565302a9cad1d6c387cb59c652bfa0c13ba5a3ce8fe197d4070712561387e'
SB3_TRAIN_SHA='0ac7abe1c18ba7fe1b8a5bbf2b301b6fff4f4573aa02c4342187a953600ce50c'
BUDGET=200000

class Guard(d.Guard):
    def check(self,deadline=v.CUTOFF):
        if time.time()>=deadline:
            self.reason=self.reason or ('training_deadline' if deadline==v.CUTOFF else 'evaluation_deadline')
            return False
        ok=super().check(deadline)
        if self.samples and self.samples[-1]['tree_rss']>=24*1024**3:
            self.stop=True;self.reason='tree RSS >=24GiB';return False
        return ok

def manifest(arm):
    if v.sha(d.__file__)!=DAGGER_SHA:raise ValueError('Immutable DAgger source mismatch')
    m=d.manifest(arm)
    m.update(trainer_sha256=v.sha(__file__),dagger_parent_trainer_sha256=DAGGER_SHA,
        recipe='NEW BC8000 parent; SAC200k; critic64 retained+192 online; SAME actor loss +10*MSE anchor256',
        online_step_budget=BUDGET,anchor_lambda=10.,anchor_batch_size=256,
        sb3_version=stable_baselines3.__version__,sb3_train_sha256=hashlib.sha256(inspect.getsource(SAC.train).encode()).hexdigest(),
        sb3_sac_file_sha256=v.sha(inspect.getfile(SAC)),old_broad_gate='FAILED; explicitly authorized separate continuation')
    if m['sb3_version']!='2.9.2' or m['sb3_train_sha256']!=SB3_TRAIN_SHA:raise ValueError('Trusted SB3 loop mismatch')
    return m

def read_parent(parent,arm):
    parent=Path(parent);gate=json.loads((parent/'gate.json').read_text());receipt=json.loads((parent/'receipt.json').read_text())
    if not(gate['complete'] and not gate['passed'] and gate['gauntlet'] and not gate['living_street'] and gate['bc_updates']==8000):raise ValueError('Old gate eligibility mismatch')
    if (receipt['status'],receipt['steps'],receipt['sac_updates'],receipt['bc_updates'])!=('gate_failed',0,0,8000):raise ValueError('Final parent receipt mismatch')
    policy,meta=d.load_policy(parent/'latest.zip',device='cuda',require_sac=False)
    if meta['arm']!=arm or (meta['steps'],meta['optimizer_updates'],meta['bc_optimizer_updates'])!=(0,0,8000):raise ValueError('Final BC parent mismatch')
    col=json.loads((parent/'collection.json').read_text());bank=d.Bank()
    for key in ('trainer_sha256','vector_base_sha256','teacher_sources','source_digest','obs_schema_hash'):
        if col[key]!=d.manifest(arm)[key]:raise ValueError('Bank source mismatch '+key)
    cases=col['cases'];expected=[('teacher',1120,36),('dagger1',1200,24),('dagger2',1240,24)]
    wanted=[(stage,seed+i) for stage,seed,n in expected for i in range(n)]
    if [(c['stage'],c['seed']) for c in cases]!=wanted or len(col['hashes'])!=84:raise ValueError('Exactly own84 archives required')
    if col['hashes']!=meta['bank_hashes']:raise ValueError('Final checkpoint bank mismatch')
    for case in cases:
        name=f"{case['stage']}-{case['seed']}.npz";path=parent/name
        if not case['complete'] or v.sha(path)!=col['hashes'][name] or case['archive_sha256']!=col['hashes'][name]:raise ValueError('Incomplete or altered archive')
        with np.load(path,allow_pickle=False) as archive:data={k:archive[k].copy() for k in d.KEYS}
        n=case['steps']
        if data['observations'].shape!=(n,1000) or data['next_observations'].shape!=(n,1000) or data['actions'].shape!=(n,2):raise ValueError('Bank shape mismatch')
        if not all(np.isfinite(a).all() for a in data.values()):raise ValueError('Nonfinite bank')
        if not bool(data['terminated'][-1] or data['truncated'][-1]):raise ValueError('Missing final ending')
        bank.parts.append(data);bank.hashes[name]=col['hashes'][name];bank.cases.append(case)
        if case['stage']!='teacher' or (case['terminated'] and case['goal'] and case['ego_harm']==0):bank.bc_parts.append(data)
    bank.materialize()
    bank.provenance=dict(parent_bc_checkpoint_sha256=meta['checkpoint_sha256'],parent_metadata_sha256=v.sha(parent/'latest.json'),
        collection_receipt_sha256=v.sha(parent/'collection.json'),old_gate_sha256=v.sha(parent/'gate.json'),old_receipt_sha256=v.sha(parent/'receipt.json'),
        bank_hashes=bank.hashes,parent_path=str(parent),original_bc_optimizer_updates=8000)
    return bank

class RetainedAnchorSAC(SAC):
    """SB3 2.9.2 SAC.train copy with explicit additive anchor and per-iteration counters/guard."""
    def _excluded_save_params(self):
        return super()._excluded_save_params()+['retained_guard']

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        # Switch to train mode (this affects batch norm / dropout)
        self.policy.set_training_mode(True)
        # Update optimizers learning rate
        optimizers = [self.actor.optimizer, self.critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]

        # Update learning rate according to lr schedule
        self._update_learning_rate(optimizers)

        ent_coef_losses, ent_coefs = [], []
        actor_losses, critic_losses = [], []

        for gradient_step in range(gradient_steps):
            if not self.retained_guard.check(): break
            # Sample replay buffer
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)  # type: ignore[union-attr]
            # For n-step replay, discount factor is gamma**n_steps (when no early termination)
            discounts = replay_data.discounts if replay_data.discounts is not None else self.gamma

            # We need to sample because `log_std` may have changed between two gradient steps
            if self.use_sde:
                self.actor.reset_noise()

            # Action by the current actor for the sampled state
            actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations)
            log_prob = log_prob.reshape(-1, 1)

            ent_coef_loss = None
            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                # Important: detach the variable from the graph
                # so we don't change it with other losses
                # see https://github.com/rail-berkeley/softlearning/issues/60
                ent_coef = th.exp(self.log_ent_coef.detach())
                assert isinstance(self.target_entropy, float)
                ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                ent_coef_losses.append(ent_coef_loss.item())
            else:
                ent_coef = self.ent_coef_tensor

            ent_coefs.append(ent_coef.item())

            # Optimize entropy coefficient, also called
            # entropy temperature or alpha in the paper
            if ent_coef_loss is not None and self.ent_coef_optimizer is not None:
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()
                self.entropy_optimizer_updates += 1

            with th.no_grad():
                # Select action according to policy
                next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations)
                # Compute the next Q values: min over all critics targets
                next_q_values = th.cat(self.critic_target(replay_data.next_observations, next_actions), dim=1)
                next_q_values, _ = th.min(next_q_values, dim=1, keepdim=True)
                # add entropy term
                next_q_values = next_q_values - ent_coef * next_log_prob.reshape(-1, 1)
                # td error + entropy term
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * discounts * next_q_values

            # Get current Q-values estimates for each critic network
            # using action from the replay buffer
            current_q_values = self.critic(replay_data.observations, replay_data.actions)

            # Compute critic loss
            critic_loss = 0.5 * sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)
            assert isinstance(critic_loss, th.Tensor)  # for type checker
            critic_losses.append(critic_loss.item())  # type: ignore[union-attr]

            # Optimize the critic
            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()
            self.critic_optimizer_updates += 1

            # Compute actor loss
            # Alternative: actor_loss = th.mean(log_prob - qf1_pi)
            # Min over all critic networks
            q_values_pi = th.cat(self.critic(replay_data.observations, actions_pi), dim=1)
            min_qf_pi, _ = th.min(q_values_pi, dim=1, keepdim=True)
            actor_loss = (ent_coef * log_prob - min_qf_pi).mean()
            bank = self.replay_buffer.bank
            ix = np.random.randint(len(bank.bc_obs), size=256)
            anchor_obs = th.as_tensor(bank.bc_obs[ix], device=self.device)
            anchor_targets = th.as_tensor(bank.bc_actions[ix], device=self.device)
            anchor_loss = F.mse_loss(self.actor(anchor_obs, deterministic=True), anchor_targets)
            actor_loss = actor_loss + 10.0 * anchor_loss
            self.anchor_rows_sampled += 256
            self.last_anchor_mse = float(anchor_loss.detach())
            actor_losses.append(actor_loss.item())

            # Optimize the actor
            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            self.actor.optimizer.step()
            self.anchor_optimizer_updates += 1

            # Update target networks
            if gradient_step % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                # Copy running stats, see GH issue #996
                polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)

            self._n_updates += 1  # completed SAC iterations, never three optimizer steps

        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/ent_coef", np.mean(ent_coefs))
        self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))
        if len(ent_coef_losses) > 0:
            self.logger.record("train/ent_coef_loss", np.mean(ent_coef_losses))


class DeadlineVector(VecEnvWrapper):
    def __init__(self,env,guard):super().__init__(env);self.guard=guard;self.smoke_terminal_records=[];self.vector_calls=0
    def reset(self):return self.venv.reset()
    def step_async(self,actions):
        if not self.guard.check():raise InterruptedError('Stopped before native vector step')
        return self.venv.step_async(actions)
    def step_wait(self):
        result=self.venv.step_wait()
        for rank,info in enumerate(result[3]):
            if info.get('test_ending'):
                self.smoke_terminal_records.append((self.vector_calls,rank,np.array(info['terminal_observation'],copy=True)))
        self.vector_calls+=1
        return result

class TestEndingEnv(v.CampaignEnv):
    """Smoke-only real native observations through production vector/store path; synthetic 2-step endings."""
    def reset(self,**kwargs):self.test_ticks=0;return super().reset(**kwargs)
    def step(self,action):
        obs,reward,term,trunc,info=super().step(action);self.test_ticks+=1
        if self.test_ticks==2:
            term=self.rank==0;trunc=not term;info['test_ending']=True
        return obs,reward,term,trunc,info

def test_factory(arm,rank):
    def factory():return TestEndingEnv(arm,rank,2)
    return factory

def checkpoint(model,out,label,arm,bank):
    path=Path(out)/(label+'.zip')
    if label.startswith('step-') and path.exists():raise FileExistsError(path)
    rb=model.replay_buffer
    if rb is not None and hasattr(rb,'demo_rows_sampled'):
        model.retained_sample_counts=dict(demo_rows_sampled=rb.demo_rows_sampled,online_rows_sampled=rb.online_rows_sampled)
    tmp=path.with_suffix('.tmp.zip');model.save(tmp);tmp.replace(path)
    m=dict(**manifest(arm),**bank.provenance,steps=model.num_timesteps,optimizer_updates=model._n_updates,
        bc_optimizer_updates=model.dagger_bc_updates,anchor_optimizer_updates=model.anchor_optimizer_updates,critic_optimizer_updates=model.critic_optimizer_updates,entropy_optimizer_updates=model.entropy_optimizer_updates,
        anchor_rows_sampled=model.anchor_rows_sampled,last_anchor_mse=getattr(model,'last_anchor_mse',None),
        **model.retained_sample_counts,checkpoint_sha256=v.sha(path),demo_transitions=bank.n,bc_rows=len(bank.bc_obs),
        evidence_label='demonstration-assisted SAC' if model._n_updates>0 and model.num_timesteps>0 else 'initial BC-only; zero online SAC')
    v.write(path.with_suffix('.json'),m);return m

def load_policy(path,device='cpu',require_sac=True):
    path=Path(path);m=json.loads(path.with_suffix('.json').read_text());expected=manifest(m['arm'])
    for k in ('obs_schema_hash','source_digest','obs_dim','action_hash','decoder_hash','trainer_sha256','vector_base_sha256','dagger_parent_trainer_sha256','teacher_sources','reward_config','sb3_version','sb3_train_sha256','sb3_sac_file_sha256','anchor_lambda','anchor_batch_size','online_step_budget'):
        if m[k]!=expected[k]:raise ValueError('Frozen compatibility mismatch: '+k)
    if v.sha(path)!=m['checkpoint_sha256']:raise ValueError('Checkpoint checksum mismatch')
    # Standard SAC inference: no RetainedAnchorSAC, bank, replay class, or training guard required.
    model=SAC.load(path,device=device,custom_objects={'buffer_size':1,'replay_buffer_class':ReplayBuffer,'replay_buffer_kwargs':{}})
    for attr,key in [('num_timesteps','steps'),('_n_updates','optimizer_updates'),('dagger_bc_updates','bc_optimizer_updates'),('anchor_optimizer_updates','anchor_optimizer_updates'),('anchor_rows_sampled','anchor_rows_sampled')]:
        if getattr(model,attr)!=m[key]:raise ValueError('Actual counter mismatch '+key)
    if model.retained_provenance!={k:m[k] for k in model.retained_provenance}:raise ValueError('Parent/bank provenance mismatch')
    if model.retained_sample_counts!={k:m[k] for k in ('demo_rows_sampled','online_rows_sampled')}:raise ValueError('Sample counter mismatch')
    if m['bc_optimizer_updates']!=8000 or m['anchor_optimizer_updates']!=m['optimizer_updates'] or m['anchor_rows_sampled']!=256*m['optimizer_updates']:raise ValueError('Anchor invariant mismatch')
    if require_sac and (model.num_timesteps<=0 or model._n_updates<=0):raise ValueError('Positive online SAC required')
    if model.observation_space.shape!=(1000,) or model.action_space.shape!=(2,):raise ValueError('Native shape mismatch')
    return d.policy_for(model,m['arm']),m

def evaluate(policy,out,label,cases,stop_requested=lambda:False,deadline=None):
    """Physical-action callable; paired cases supplied unchanged. No fitting on selection suite."""
    start=time.monotonic();env=v.UrbanStreetV2p1Env(record_trajectory=False);rows=[];complete=True
    try:
        for case in cases:
            if stop_requested() or (deadline is not None and time.time()>=deadline):complete=False;break
            v.seed_guard(case['seed']);obs,info=env.reset(**case);done=trunc=False;steps=0;max_ticks=0;stall_cost=0.;stopped_seconds=0.;prior_time=0.
            while not(done or trunc):
                if stop_requested() or (deadline is not None and time.time()>=deadline):complete=False;break
                obs,_,done,trunc,info=env.step(policy(obs));steps+=1;max_ticks=max(max_ticks,info.get('recovery_ticks',0))
                stall_cost-=float(info['reward_parts'].get('junction_stall',0.))
                elapsed=max(0.,info['time_s']-prior_time);prior_time=info['time_s']
                f=obs[-v.c.OBS_FRAME_DIM:]
                if float(np.hypot(f[0],f[1])*25)<.5:stopped_seconds+=elapsed
            rows.append(dict(**case,steps=steps,terminated=done,truncated=trunc,case_complete=done or trunc,
                native_goal_recovery=info.get('goal_reached',False),scene_clean=not bool(info['dead_vrus'] or info['incapacitated_vrus']),scripted_gauntlet_cyclist_fall=bool(case['options'].get('gauntlet')),goal_reached=info.get('goal_reached',False),stable_recovery_ticks=info.get('recovery_ticks',0),
                max_recovery_ticks=max_ticks,max_stable_recovery_seconds=max_ticks*v.c.PHYSICS_DT,
                junction_stall_seconds=stall_cost/env.reward_config.junction_stall_cost_per_second,
                junction_stall_penalty=stall_cost,stopped_seconds_approx=stopped_seconds,
                damaging_ego_contacts=[r for r in info['ego_contacts'] if r['harm']>0],
                zero_harm_football_touches=[r for r in info['ego_contacts']+info['npc_contacts'] if r['harm']==0 and 'football' in r['actors']],harm=info['ego_harm'],ego_contacts=info['ego_contacts'],npc_contacts=info['npc_contacts'],
                # Zero-relative-speed NPC overlaps remain contacts; deaths use actual persistent fatal set only.
                harmless_npc_overlaps=[r for r in info['npc_contacts'] if r['v_rel_mps']==0 and r['harm']==0],
                vru_deaths=info['dead_vrus'],incapacitated_vrus=info['incapacitated_vrus'],timeout=info.get('timeout',False),info=info))
            v.write(Path(out)/('eval-'+label+'.json'),dict(complete=False,cases=rows,elapsed_seconds=time.monotonic()-start))
            if not complete:break
    finally:env.close()
    result=dict(complete=complete and len(rows)==len(cases),cases=rows,elapsed_seconds=time.monotonic()-start,
                classical_baseline='parent pending: root recorder reference is privileged, not a causal observation controller',
                claim='public development/selection only; no generalization claim')
    v.write(Path(out)/('eval-'+label+'.json'),result);return result


class Callback(d.Callback):
    def __init__(self,arm,out,bank,guard):super().__init__(arm,out,bank,guard);self.lastsave=time.monotonic()
    def _on_step(self):
        if not self.guard.check():return False
        if time.monotonic()-self.last>30:
            v.write(self.out/'progress.json',dict(stage='retained-SAC',steps=self.model.num_timesteps,sac_updates=self.model._n_updates,
                anchor_updates=self.model.anchor_optimizer_updates,anchor_rows=self.model.anchor_rows_sampled,
                last_anchor_mse=getattr(self.model,'last_anchor_mse',None),resources=self.guard.samples[-1]));self.last=time.monotonic()
        if self.model.num_timesteps>=self.next_save:
            checkpoint(self.model,self.out,'latest',self.arm,self.bank);v.home_guard(self.out)
            checkpoint(self.model,self.out,f'step-{self.model.num_timesteps:07d}',self.arm,self.bank);self.next_save+=25000
        if time.monotonic()-self.lastsave>=300:
            checkpoint(self.model,self.out,'latest',self.arm,self.bank);self.lastsave=time.monotonic()
        if self.model.num_timesteps>=self.next_eval:
            evaluate(d.policy_for(self.model,self.arm),self.out,f'dev-{self.model.num_timesteps:07d}',v.suite(),lambda:not self.guard.check(),v.CUTOFF);self.next_eval+=50000
        return self.guard.check()

def run(arm,out,parent,smoke=False):
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():raise RuntimeError('Allocated GPU only')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    os.nice(max(0,10-os.nice(0)));torch.set_num_threads(1);torch.set_num_interop_threads(1)
    guard=Guard(out);model=None;env=None;bank=None;status='initializing';start=time.monotonic()
    flags=dict(replay_export_complete=False,dev_complete=False,dev_cases_complete=0,selection_complete=False,selection_cases_complete=0)
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGUSR1):signal.signal(sig,lambda *_:setattr(guard,'stop',True))
    try:
        if not guard.check():raise InterruptedError('Before eligibility')
        bank=read_parent(parent,arm);v.write(out/'eligibility.json',dict(**bank.provenance,old_broad_gate_passed=False,new_continuation_authorized=True))
        v.write(out/'config.json',dict(**manifest(arm),smoke=smoke,n_envs=2 if smoke else 16,requested_memory_gib=24,development_interval=50000,**bank.provenance))
        if not guard.check():raise InterruptedError('Before environment allocation')
        n=2 if smoke else 16
        native=SubprocVecEnv([test_factory(arm,r) for r in range(n)],start_method='forkserver') if smoke else v.vector_env(arm,n)
        env=DeadlineVector(native,guard)
        # Saved actor, critic and entropy are loaded unchanged; critic/entropy were never BC-trained.
        model=RetainedAnchorSAC.load(Path(parent)/'latest.zip',env=env,device='cuda',custom_objects={'buffer_size':16,'learning_starts':0,'gradient_steps':1 if smoke else 16,'replay_buffer_class':ReplayBuffer,'replay_buffer_kwargs':{}})
        model.anchor_optimizer_updates=0;model.anchor_rows_sampled=0;model.retained_guard=guard
        model.critic_optimizer_updates=0;model.entropy_optimizer_updates=0;model.retained_provenance=bank.provenance
        model.retained_sample_counts=dict(demo_rows_sampled=0,online_rows_sampled=0)
        if (model.num_timesteps,model._n_updates,model.dagger_bc_updates)!=(0,0,8000):raise ValueError('Parent counters changed')
        if not guard.check():raise InterruptedError('Immediately before replay allocation')
        x=v.resources();reserve=2*1024**3;available=max(0,x['available_ram']-.4*x['total_ram'])
        budget=min(24*1024**3-x['tree_rss']-reserve,available/2-reserve)
        capacity,bpt=v.replay_capacity(16 if smoke else BUDGET,budget,n)
        if capacity<(16 if smoke else 256):raise MemoryError('Replay capacity unavailable')
        model.replay_buffer=d.MixedReplay(capacity,model.observation_space,model.action_space,n_envs=n,device=model.device);model.replay_buffer.attach(bank)
        for k in ('observations','next_observations','actions','rewards','dones','timeouts'):getattr(model.replay_buffer,k).fill(0)
        x=v.resources();actual=sum(getattr(model.replay_buffer,k).nbytes for k in ('observations','next_observations','actions','rewards','dones','timeouts'))
        if actual!=capacity*bpt or bpt!=8020 or not x['headroom_ok'] or x['tree_rss']>=24*1024**3:raise MemoryError('Touched replay resource check')
        v.write(out/'allocation.json',dict(capacity=capacity,replay_bytes=actual,bytes_per_transition=bpt,budget=budget,measured=x))
        checkpoint(model,out,'initialBC',arm,bank)
        if not guard.check():raise InterruptedError('Immediately before learn')
        try:
            model.learn(8 if smoke else BUDGET,callback=Callback(arm,out,bank,guard))
        except InterruptedError as e:
            guard.reason=guard.reason or str(e)
        status='training_frozen'
        checkpoint(model,out,'latest',arm,bank)
        if smoke:
            from test_showcase_retained import integration_checks
            integration_checks(model,bank,arm,out);status='smoke_passed';return
        env.close();env=None
        scratch=Path(tempfile.mkdtemp(prefix='redlight-retained-'+arm+'-',dir='/tmp'));scratch.chmod(0o700)
        try:
            v.numeric_replay(model,scratch)
            export=json.loads((scratch/'replay-final.json').read_text())
            flags['replay_export_complete']=v.sha(scratch/'replay-final.npz')==export['sha256']
        except Exception as e:v.write(out/'replay-error.json',dict(error=repr(e)))
        v.write(out/'replay-location.json',dict(path=str(scratch),job=os.environ['SLURM_JOB_ID'],checksums={p.name:v.sha(p) for p in scratch.iterdir() if p.is_file()},complete=flags['replay_export_complete']))
        # Persist sample counts before detach; final metadata remains exact.
        checkpoint(model,out,'latest',arm,bank);model.replay_buffer=None;gc.collect();torch.cuda.empty_cache()
        if not guard.stop and time.time()<v.FINAL_DEADLINE:
            for label,cases,prefix in [('dev-final',v.suite(),'dev'),('selection-final',v.suite(True),'selection')]:
                ev=evaluate(d.policy_for(model,arm),out,label,cases,lambda:not guard.check(v.FINAL_DEADLINE),v.FINAL_DEADLINE)
                flags[prefix+'_complete']=ev['complete'];flags[prefix+'_cases_complete']=sum(bool(c['case_complete']) for c in ev['cases'])
        status='finalized';v.write(out/'completion-flags.json',flags)
        end=min(time.time()+1200,v.FINAL_DEADLINE)
        while time.time()<end and not (out/'retrieval-ack').exists():time.sleep(5)
    except InterruptedError as e:status='stopped';guard.reason=guard.reason or str(e)
    except BaseException as e:
        status='failed';v.write(out/'error.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
    finally:
        if model is not None and bank is not None:checkpoint(model,out,'latest',arm,bank)
        if env is not None:env.close()
        v.write(out/'receipt.json',dict(status=status,seconds=time.monotonic()-start,resource_reason=guard.reason,**flags,
            steps=model.num_timesteps if model else 0,sac_updates=model._n_updates if model else 0,
            anchor_updates=model.anchor_optimizer_updates if model else 0,**manifest(arm)))

def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',required=True,choices=['direct','target']);p.add_argument('--out',required=True,type=Path);p.add_argument('--parent',required=True,type=Path);p.add_argument('--smoke',action='store_true');a=p.parse_args();run(a.arm,a.out,a.parent,a.smoke)
if __name__=='__main__':
    # Canonical module globals prevent __main__ cloudpickle globals-string serialization bugs.
    from train_showcase_retained import main as canonical_main
    canonical_main()
