import json,tempfile,unittest
from pathlib import Path
import numpy as np
from streetcraft.bicycle_recovery import observable_bicycle_targets
from streetcraft.bicycle_learning import trial,identity
from streetcraft.v2_contract import ACTOR_SLOTS

def observed_world(ego_vy,yaw):
    cs,sn=np.cos(yaw),np.sin(yaw);r=np.array([[cs,sn],[-sn,cs]]);f=np.zeros(388,np.float32);f[:2]=(r@np.array([8.,ego_vy]))/25;f[5:7]=[cs,sn];f[11]=1.;slots=f[24:].reshape(26,14)
    for name,dx,dy,vx,vy,half_l,half_w,vru,vehicle in [('cyc_0',10.,-1.3,4.5,0.,.85,.25,1.,0.),('tailgater',-5.9,0.,9.,0.,2.2,.95,0.,1.)]:
        i=next(i for i,s in enumerate(ACTOR_SLOTS)if s.name==name);position=r@np.array([dx,dy]);velocity=r@np.array([vx-8.,vy-ego_vy]);slots[i]=[1.,1.,position[0]/70,position[1]/70,velocity[0]/25,velocity[1]/25,cs,-sn,half_l/5,half_w/3,np.hypot(vx,vy)/25,vru,vehicle,0.]
    return np.r_[f,f]
class TeacherWorldVelocityTests(unittest.TestCase):
    def test_world_bicycle_motion_does_not_change_with_ego_lateral_translation(self):
        for yaw in [0.,.35,-.35]:
            for vy in [-1.,0.,1.]:self.assertEqual(observable_bicycle_targets(observed_world(vy,yaw)),(-.9,8.))
    def test_model_journal_cache_requires_and_checks_controller_identity(self):
        class NeverRun:
            def predict(self,*args,**kwargs):raise AssertionError('Cache test must not simulate')
        config=dict(seed=2200,difficulty=.5,parameters={},identity=identity(),controller_fingerprint='weights-and-controller-A')
        meta=dict(config=config)
        with tempfile.TemporaryDirectory()as temp:
            path=Path(temp)/'record.npz'
            with path.open('wb')as f:np.savez_compressed(f,metadata_json=json.dumps(meta))
            with self.assertRaises(ValueError):trial(2200,.5,{},model=NeverRun(),journal=path)
            with self.assertRaises(AssertionError):trial(2200,.5,{},model=NeverRun(),journal=path,controller_fingerprint='weights-and-controller-B')
            self.assertEqual(trial(2200,.5,{},model=NeverRun(),journal=path,controller_fingerprint='weights-and-controller-A'),meta)
if __name__=='__main__':unittest.main()
