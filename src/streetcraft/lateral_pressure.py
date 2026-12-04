"""Training-only mixed lateral-pressure resets; strict swerving necessity is unproven."""
import math
import mujoco
import numpy as np
from streetcraft.env import UrbanStreetEnv
from streetcraft.v2_contract import sample_quantile
class LateralPressureEnv(UrbanStreetEnv):
 def __init__(self,*args,stress_x=14.,speed_low=11.,speed_span=2.,gap_low=1.8,gap_span=1.,pressure_probability=.5,**kwargs):
  # ASSUMPTION: why: mix50%nominal with50%fast/tight reset states to retain whole-episode transfer; drop when: matched nominal/pressure validation supports another mixture.
  if not 0<=pressure_probability<=1:
   raise ValueError('Pressure probability must lie in[0,1]')
  self.pressure_probability=pressure_probability
  self.pressure_parameters=(stress_x,speed_low,speed_span,gap_low,gap_span)
  super().__init__(*args,**kwargs)
 def reset(self,*,seed=None,options=None):
  options=dict(options or {});record=options.pop('record_trajectory',False)
  super().reset(seed=seed,options=options)
  a=self.actors;seed=self.episode_seed
  self.pressure_active=sample_quantile(seed,'lateral-pressure-mix',0)<self.pressure_probability
  if not self.pressure_active:
   if record:
    from streetcraft.trajectory import TrajectoryRecorder
    self.recorder=TrajectoryRecorder(self);self.recorder.visual_frame()
   return self._policy_obs,self._info({})
  # ASSUMPTION: why: physically test a late 12 m/s entry at14m (x16 left insufficient stopping room before the cyclist corridor) with 1.8-2.8 m rear gap; drop when: matched frozen-main lateral-recovery transfer regresses.
  # ASSUMPTION: why: search only reset-time geometry for recoverable lateral-pressure encounters; no uniqueness claim; drop when: counterfactuals disprove pressure or clean recovery.
  x,base,span,low,width=self.pressure_parameters
  speed=base+span*sample_quantile(seed,'stress-speed',0);gap=low+width*sample_quantile(seed,'stress-gap',0)
  a.cars['ego'].reset_state(self.model,self.data,x,-1.8,0.,speed)
  a.cars['tailgater'].reset_state(self.model,self.data,x-4.4-gap,-1.8,0.,speed+.8)
  # ASSUMPTION: why: synchronize crossing to the fast ego approach without mid-episode teleportation; drop when: measured stress witness cannot evade it.
  lane=a._runner_lane['runner'];eta=(lane-x)/speed;v=.6*a._runner_speed['runner']
  y=-1.8+v*eta+.5*3.*eta**2
  a._runner_dir['runner']=-1.
  a.cars['runner'].reset_state(self.model,self.data,lane,y,-math.pi/2,v)
  mujoco.mj_forward(self.model,self.data)
  a._tail_delay=a._delay(a._tail_reaction,a._follower_lead())
  self._last_vx=speed;self._last_frame=self._frame();obs=np.concatenate((self._last_frame,self._last_frame));self._policy_obs=obs
  if record:
   from streetcraft.trajectory import TrajectoryRecorder
   self.recorder=TrajectoryRecorder(self);self.recorder.visual_frame()
  return obs,self._info({})

 def step(self,action):
  obs,reward,term,trunc,info=super().step(action)
  return obs,reward,term,trunc,info|dict(training_lateral_pressure=self.pressure_active)
