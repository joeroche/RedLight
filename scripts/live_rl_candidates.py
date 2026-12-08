"""Frozen native PPO candidates. Start process with PYTHONPATH=runtime/src.
These RL-trained controllers had BC warm starts and retention; direct has no feedback decoder.
No source or model mutation; no training. Physical source is the existing geometry runtime.
"""
from pathlib import Path
import hashlib,importlib.util,json,sys
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'.viz/cinema-opener/audit/live-rl-worker-notes'
EXPECTED={'direct-ppo':'58764a56eaf37ba2231f9e357cac612f17397f9e9407a0e079a268ce5dbbe858','target-ppo':'20a6e11f08f6dccb8ba2836e67de25b4d118ff20ccef0340271323e58261f79a'}
def _module(name,path):
 spec=importlib.util.spec_from_file_location('streetcraft.'+name,path);module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module);return module
def load_candidate(mode):
 import torch,streetcraft
 from streetcraft.exp_graph import physics_hash
 from streetcraft.v2_contract import OBS_SCHEMA_HASH
 torch.set_num_threads(1)
 if mode not in EXPECTED:raise ValueError('Expected direct-ppo or target-ppo')
 if Path(streetcraft.__file__).resolve().parent!=(ROOT/'.viz/cinema-opener/runtime/src/streetcraft').resolve():raise ValueError('Require complete frozen runtime source package')
 if physics_hash()!='5b189ba45ed1dc8abfbc0018287ce8eaac704c8289a7e2687b8c89c1b607a22b':raise ValueError('Nominal physical core mismatch')
 home=BASE/'models'/mode;meta=json.loads((home/'metadata.json').read_text())
 if hashlib.sha256((home/'model.zip').read_bytes()).hexdigest()!=EXPECTED[mode] or meta['model_sha256']!=EXPECTED[mode] or meta['obs_schema_hash']!=OBS_SCHEMA_HASH or meta['updates']<=0:raise ValueError('Checkpoint provenance mismatch')
 source=BASE/'architecture-sources'/('direct' if mode=='direct-ppo' else 'target')
 manifest=json.loads((BASE/'architecture-manifest.json').read_text())
 for p in source.glob('*.py'):
  if hashlib.sha256(p.read_bytes()).hexdigest()!=manifest[str(p.relative_to(BASE))]:raise ValueError('Frozen architecture source mismatch')
 if mode=='direct-ppo':
  mod=_module('onpolicy_v2',source/'onpolicy_v2.py');model,verified=mod.load_ppo_checkpoint(home,'cpu')
 else:
  _module('target_coverage',source/'target_coverage.py');mod=_module('target_ppo',source/'target_ppo.py');model,verified=mod.load_checkpoint(home,'cpu');model=mod.RawTargetAdapter(model)
 return model,dict(kind='online_PPO_direct_actuator' if mode=='direct-ppo' else 'online_PPO_targets_classical_feedback',checkpoint=str(home),model_sha256=EXPECTED[mode],timesteps=meta['timesteps'],updates=meta['updates'],bc_warm_start=True,bc_retention_weight=meta['config']['bc_weight'],critic='V(s), no Q(s,a)',geometry_bc=False)
