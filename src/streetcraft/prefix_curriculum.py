"""Training-only lawful state prefill; dynamics, hazards, and nominal eval stay frozen."""
import math
import numpy as np
from streetcraft.env import UrbanStreetEnv
from streetcraft.v2_contract import sample_quantile

def track(state, target_y, target_speed):
    ego=state['actors']['ego']; y=ego['position'][1];vx,vy,omega=ego['velocity']
    # ASSUMPTION: bounded heading feedback preserves tire grip; drop when: measured path tracking requires another controller.
    desired_vy=np.clip(1.8*(target_y-y),-4.0,4.0)
    # ASSUMPTION: 0.55 rad heading limit and 2.8 yaw feedback; why: low-speed steering must complete lateral clearance before reaching a stopped rider; drop when: measured tracking calls for another controller.
    desired_yaw=np.clip(math.atan2(desired_vy,max(3.,vx)),-.55,.55)
    steer=np.clip((2.8*(desired_yaw-ego['yaw'])-.25*omega-.04*vy)/.45,-1,1)
    accel=np.clip(1.5*(target_speed-vx),-8,3)
    # ASSUMPTION: apply full emergency brake when commanding a stop below 2.5 m/s;
    # why: prevents low-speed creep into crosswalks without provoking rear-ends from tight tailgaters at cruise speed; drop when: tracker gain increases.
    if target_speed <= 0.05 and 0.15 < vx < 2.5:
        return np.array([steer, -1.0], np.float32)
    return np.array([steer,accel/(8 if accel<0 else 3)],np.float32)


class PrefixCurriculumEnv(UrbanStreetEnv):
    def __init__(self,*args,curriculum_probability=.5,target_x=None,**kwargs):
        self.curriculum_probability=curriculum_probability;self.target_x=target_x
        super().__init__(*args,**kwargs)
    def reset(self,*,seed=None,options=None):
        obs,info=super().reset(seed=seed,options=options)
        self.prefix_steps=0;self.prefix_return=0.;self.prefix_attempt_steps=0;self.prefix_failed=False
        # ASSUMPTION: why: mix nominal starts with pressured states from the public lawful-prefix audit; drop when: fixed nominal/pressure validation favors another mixture.
        if sample_quantile(self.episode_seed,'prefix-curriculum',0)<self.curriculum_probability:
            # ASSUMPTION: why:20-24m and9m/s reproduce the measured close-tail/crossing window without changing any actor state; drop when: pressure audits reject coverage or recoverability.
            target=self.target_x if self.target_x is not None else 20.+4.*sample_quantile(self.episode_seed,'prefix-target',0)
            while float(self.data.xpos[self.ego_id,0])<target:
                obs,reward,term,trunc,info=super().step(track(self.get_physical_state(),-1.8,9.))
                self.prefix_steps+=1;self.prefix_attempt_steps+=1;self.prefix_return+=reward
                if term or trunc:
                    # Restart the same nominal case if lawful prefill cannot reach the target. No failed terminal state enters SAC.
                    obs,info=super().reset(seed=self.episode_seed,options=options);self.prefix_steps=0;self.prefix_return=0.;self.prefix_failed=True;break
        return obs,info|dict(prefix_steps=self.prefix_steps,prefix_return=self.prefix_return,prefix_attempt_steps=self.prefix_attempt_steps,prefix_failed=self.prefix_failed)
    def step(self,action):
        obs,reward,term,trunc,info=super().step(action)
        return obs,reward,term,trunc,info|dict(prefix_steps=self.prefix_steps,prefix_return=self.prefix_return,prefix_attempt_steps=self.prefix_attempt_steps,prefix_failed=self.prefix_failed)
    def save_trajectory(self,path,metadata=None):
        return super().save_trajectory(path,dict(metadata or {},prefix_steps=self.prefix_steps,prefix_return=self.prefix_return,prefix_policy='scripted lawful9m/s prefill; learned control starts after prefill'))
