"""Meaningful serialization/replay guards and evaluator coverage, no policy quality claim."""
import json,sys,tempfile
from pathlib import Path
import numpy as np
import train_corrected_v2p1 as t
import benchmark_ppo_sac_v2p1 as b
from streetcraft import v2p1_contract as c

def main():
    env=t.factory('unified')
    with tempfile.TemporaryDirectory() as tmp:
        for cls in (t.PPO,t.SAC):
            kwargs=dict(n_steps=8,batch_size=8) if cls is t.PPO else dict(buffer_size=8,learning_starts=8)
            model=cls('MlpPolicy',env,policy_kwargs=dict(net_arch=[8]),device='cpu',**kwargs)
            model.wrapper_semantics=env.semantics
            current=t.ROOT/'source-manifest.json'
            if current.exists():model.training_source_manifest=json.loads(current.read_text())
            path=Path(tmp)/(cls.__name__+'.zip');model.save(path)
            loaded=t.load_guarded(path,cls.__name__,env,device='cpu')
            assert loaded.wrapper_semantics==env.semantics
            loaded.wrapper_semantics={}
            try:t.validate_model(loaded,env)
            except ValueError as e: assert str(e)=='Wrapper semantics mismatch; fresh training/replay required'
            else:raise AssertionError('mismatched checkpoint accepted')
            del loaded.wrapper_semantics
            try:t.validate_model(loaded,env)
            except ValueError:pass
            else:raise AssertionError('legacy checkpoint accepted')
            if cls is t.SAC:
                replay=Path(tmp)/'replay.pkl';model.save_replay_buffer(replay)
                t.write(str(replay)+'.semantics.json',dict(wrapper_semantics=env.semantics,source_manifest=getattr(model,'training_source_manifest',None)))
                t.load_replay_guarded(model,replay,env)
                t.write(str(replay)+'.semantics.json',{})
                try:t.load_replay_guarded(model,replay,env)
                except ValueError:pass
                else:raise AssertionError('bad replay accepted')
    env.close()
    class Model:
        def predict(self,obs,deterministic):return np.zeros(2,np.float32),None
    class Env:
        semantics={'semantics_hash':'fixture'};use_safe_targets=False;_settle_end=None
        def __init__(self,reason,x):self.unwrapped=self;self.reason=reason;self.x=x
        def reset(self,**kwargs):return np.zeros(c.OBS_FRAME_DIM*2),{}
        def step(self,action):
            return np.zeros(c.OBS_FRAME_DIM*2),0.,False,True,dict(ego_harm=1,ego_contacts=[dict(partner='dog',v_rel_mps=2),dict(partner='dog',v_rel_mps=3)],wait_reason=self.reason,ego_x=self.x)
    b._WORKER_MODEL=Model()
    for reason,x,expected in [('red',20,'red'),('queue',35,'queue'),('hazard',40,'hazard'),(None,35,'junction'),(None,70,'open-road')]:
        b._WORKER_ENV=Env(reason,x);row=b._eval_one_case((.65,7000))
        assert row['contact_counts']['animal']==2,row
        assert row['multi_impact']==1 and row['timeout_cause']==expected and row['safety_interventions']==0
    print(json.dumps(dict(serialized_algorithms=['PPO','SAC'],bad_checkpoint_rejected=True,bad_replay_rejected=True,animal_contacts=2,timeout_categories=5)))
if __name__=='__main__':main()
