"""Reset-only slow crossing / close follower diagnostic; no necessity claim before physical search."""
import math,mujoco,numpy as np
from streetcraft.lateral_pressure import LateralPressureEnv
class SlowCrossPressureEnv(LateralPressureEnv):
 def __init__(self,*args,tail_gap=1.,runner_y=0.,cross_speed=2.,ego_x=14.,**kwargs):
  # ASSUMPTION: why: a slowly crossing hull occupies ego lane longer while a close follower makes stopping hazardous; all vehicle/control physics stay frozen and all outcomes remain action-dependent; drop when: clean lateral witness fails or steer0counterfactual escapes.
  self.runner_y,self.cross_speed=runner_y,cross_speed
  super().__init__(*args,pressure_probability=1.,stress_x=ego_x,speed_low=12.,speed_span=0.,gap_low=tail_gap,gap_span=0.,**kwargs)
 def reset(self,*,seed=None,options=None):
  options=dict(options or {});record=options.pop('record_trajectory',False);super().reset(seed=seed,options=options);a=self.actors
  # The inherited frozen runner policy adds1.5m/s once it commits a red violation; compensate at reset to target the requested current2m/s crossing speed, never rewrite mid-episode state.
  surge=1.5 if a.signal_phase!='NS_GREEN' else 0.
  a._runner_speed['runner']=max(0.,self.cross_speed-surge);a._runner_dir['runner']=-1.
  a.cars['runner'].reset_state(self.model,self.data,a._runner_lane['runner'],self.runner_y,-math.pi/2,self.cross_speed)
  mujoco.mj_forward(self.model,self.data);self._last_frame=self._frame();self._policy_obs=np.concatenate((self._last_frame,self._last_frame))
  if record:
   from streetcraft.trajectory import TrajectoryRecorder
   self.recorder=TrajectoryRecorder(self);self.recorder.visual_frame()
  return self._policy_obs,self._info({})
