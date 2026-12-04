"""Stronger diagnostic acceptance; never silently redefine historical clears."""
import numpy as np
from streetcraft.actors import body_world_vel,body_yaw,projected_geom_extent
class RecoveryMetrics:
 def __init__(self):self.dwell=0.;self.recovered=False;self.ever_recovered=False;self.first_recovery_x=None
 def update(self,e,dt):
  x,y=e.data.geom_xpos[e.hull_id,:2];vx,vy,_=body_world_vel(e.model,e.data,e.ego_id);yaw=body_yaw(e.data,e.ego_id)
  ex=projected_geom_extent(e.model,e.data,e.hull_id,np.array([1.,0.,0.]));ey=projected_geom_extent(e.model,e.data,e.hull_id,np.array([0.,1.,0.]))
  gid=e.actors._hulls['runner'];rx=e.data.geom_xpos[gid,0];re=projected_geom_extent(e.model,e.data,gid,np.array([1.,0.,0.]))
  passed=bool(x-ex>rx+re)
  # ASSUMPTION: why:one continuous second with full hull in travel lane,heading<.1rad,lateral speed<.3m/s and resumed>2m/s makes recovery visible/stable rather than one-frame center return; drop when: matched raw rollouts establish better acceptance thresholds.
  stable=bool(passed and y-ey>=-3.6 and y+ey<=0 and abs(yaw)<.1 and abs(vy)<.3 and vx>2.)
  self.dwell=self.dwell+dt if stable else 0.
  if self.dwell>=1. and not self.ever_recovered:self.ever_recovered=True;self.first_recovery_x=float(x)
  # ASSUMPTION: why:finish must retain a full final second of recovery, not an earlier latched return followed by departure; drop when: a different predeclared recovery criterion is validated.
  self.recovered=self.dwell>=1.
  return dict(conflict_passed=passed,stable_right_lane=stable,recovered=self.recovered,ever_recovered=self.ever_recovered,first_recovery_x=self.first_recovery_x)
