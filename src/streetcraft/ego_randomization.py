"""Seeded training-only ego calibration variation; frozen Cinema remains unchanged."""
from types import MethodType
import numpy as np
from streetcraft.env import UrbanStreetEnv
from streetcraft.actors import CarHandles
from streetcraft.v2_contract import sample_quantile
class RandomizedEgoEnv(UrbanStreetEnv):
    def _compile(self,potholes):
        super()._compile(potholes)
        self._nominal_friction=self.model.geom_friction.copy()
        self._nominal_gain=self.model.actuator_gainprm.copy()
        self._nominal_bias=self.model.actuator_biasprm.copy()
    def reset(self,*,seed=None,options=None):
        self.model.geom_friction[:]=self._nominal_friction
        self.model.actuator_gainprm[:]=self._nominal_gain
        self.model.actuator_biasprm[:]=self._nominal_bias
        obs,info=super().reset(seed=seed,options=options)
        seed=self.episode_seed
        # HARD LIMIT: why: user authorizes symmetric +/-10% calibration variation; drop when: requirement changes.
        self.ego_dynamics={k:.9+.2*sample_quantile(seed,'ego-calibration:'+k,0) for k in ('grip','brake','steering_time')}
        wheels=[self.model.geom(f'ego_tire{i}').id for i in range(4)]
        self.model.geom_friction[wheels,0]*=self.ego_dynamics['grip']
        ids=list(self.actors.cars['ego'].steer_acts);scale=self.ego_dynamics['steering_time']
        self.model.actuator_gainprm[ids,0]/=scale**2
        self.model.actuator_biasprm[ids,1]/=scale**2
        self.model.actuator_biasprm[ids,2]/=scale
        factor=self.ego_dynamics['brake']
        def calibrated(car,model,data,accel_cmd,steer_angle,max_speed=22.):
            return CarHandles.apply_control(car,model,data,accel_cmd*factor if accel_cmd<0 else accel_cmd,steer_angle,max_speed)
        self.actors.cars['ego'].apply_control=MethodType(calibrated,self.actors.cars['ego'])
        return obs,info|{'ego_dynamics':dict(self.ego_dynamics)}
    def save_trajectory(self,path,metadata=None):
        return super().save_trajectory(path,dict(metadata or {},ego_dynamics=self.ego_dynamics))
