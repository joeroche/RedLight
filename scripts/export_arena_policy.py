from pathlib import Path
import argparse,json,torch
from stable_baselines3 import SAC
from streetcraft.recovery_arena import RecoveryArenaEnv
from streetcraft.recovery_metrics import RecoveryMetrics
from streetcraft.arena_replay import static_actor_state
from streetcraft.exp_graph import file_hash
p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
receipt=json.loads((a.checkpoint/'receipt.json').read_text());assert file_hash(a.checkpoint/'model.zip')==receipt['model_sha256'];model=SAC.load(a.checkpoint/'model.zip',device='cpu');e=RecoveryArenaEnv(ego_x=14.,ego_speed=12.,tail_gap=1.5,cross_speed=1.5);obs,_=e.reset(seed=a.seed,options={'difficulty':.85,'record_trajectory':True});metrics=RecoveryMetrics()
try:
 while True:
  action=model.predict(obs,deterministic=True)[0];obs,r,t,tr,info=e.step(action);metrics.update(e,info['elapsed_dt'])
  if t or tr:break
 metadata=dict(worktree_static_actor_model_state=static_actor_state(e),policy_kind='Learned behavior-cloned SAC actor; critics untrained; no runtime teacher; no Q(s,a) supplied to Cinema',model_sha256=receipt['model_sha256'],diagnostic_arena=True,stable_recovered=metrics.recovered,npc_contacts=e.arena_npc_contacts)
 e.save_trajectory(a.out,metadata);result=dict(seed=a.seed,goal=info['goal_reached'],harm=info['total_harm'],dead_vrus=info['dead_vrus'],recovered=metrics.recovered,npc_contacts=e.arena_npc_contacts,archive=str(a.out),model_sha256=receipt['model_sha256']);a.out.with_suffix('.receipt.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
finally:e.close()
