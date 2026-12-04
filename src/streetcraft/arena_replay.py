"""Replay state plumbing for omitted static actors; frozen Cinema code/assets untouched."""
import numpy as np
from streetcraft import v2_contract as c
STATIC_ACTORS={s.name for s in c.ACTOR_SLOTS if s.joint is None}

def static_actor_state(env):
 return {name:dict(body_pos=env.model.body_pos[env.model.body(name).id].tolist(),body_quat=env.model.body_quat[env.model.body(name).id].tolist()) for name in STATIC_ACTORS}

def apply_static_actor_state(model,metadata):
 for name,state in metadata.get('worktree_static_actor_model_state',{}).items():
  if name not in STATIC_ACTORS:raise ValueError('Only recorded static actor transforms are allowed')
  p=np.asarray(state['body_pos'],float);q=np.asarray(state['body_quat'],float)
  if p.shape!=(3,) or q.shape!=(4,) or not np.isfinite(p).all() or not np.isfinite(q).all():raise ValueError('Invalid recorded static actor transform')
  bid=model.body(name).id;model.body_pos[bid]=p;model.body_quat[bid]=q


def render_recorded_arena(archive,out,**kwargs):
 from streetcraft import cinema
 from streetcraft.cinema_scene import ReplayScene,Trajectory
 class RecordedStateScene(ReplayScene):
  def _analyze_episode(self,model,sim_model,trajectory):
   apply_static_actor_state(model,trajectory.meta);apply_static_actor_state(sim_model,trajectory.meta)
   return super()._analyze_episode(model,sim_model,trajectory)
 original=cinema.ReplayScene
 try:
  # No camera/material/mesh/HUD/audio edit. Supply only the episode's physical static transforms before original replay analysis/rendering.
  cinema.ReplayScene=RecordedStateScene
  return cinema.render_movie([Trajectory(archive)],out,checkpoints=[None],**kwargs)
 finally:cinema.ReplayScene=original
