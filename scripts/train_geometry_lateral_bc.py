"""Geometry-conditioned lateral classification; authenticate reused CE calibration."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,os,time
import numpy as np,torch
from stable_baselines3 import SAC
from streetcraft.lateral_mode_bc import LateralModeBC,migrate,eligible_vocabulary
from streetcraft.geometry_lateral_bc import GeometryLateralBC,migrate as add_geometry,source_hashes
from streetcraft.causal_kinematics import SCHEMA,FEATURE_NAMES
from streetcraft.bicycle_relabel import load
from streetcraft.traffic_correction import load_anchors,sample_anchors,sample_corrections
from streetcraft.exp_graph import file_hash,physics_hash
from streetcraft.target_control import contract_hash
from streetcraft.v2_contract import OBS_SCHEMA_HASH

def main():
 p=argparse.ArgumentParser()
 for k in ['initial','bank','mask','data','original-data','original-release','out']:p.add_argument('--'+k,type=Path,required=True)
 p.add_argument('--statistics',type=Path,required=True);p.add_argument('--calibration',type=Path);p.add_argument('--revision',required=True);p.add_argument('--updates',type=int,default=10000);p.add_argument('--device',default='cuda');a=p.parse_args()
 assert not a.out.exists()and a.updates>0;torch.set_num_threads(1)
 initial=json.loads((a.initial/'receipt.json').read_text());assert file_hash(a.initial/'model.zip')==initial['model_sha256']=='7bead32a20d8380a738a9472ad8c62e1e1b7d1078e59eb598a3a7347ea0b4657'
 assert initial['physics_hash']==physics_hash()and initial['obs_schema_hash']==OBS_SCHEMA_HASH and initial['internal_target_contract']==contract_hash('main')
 episodes,provenance,derived=load(a.original_data,a.original_release,a.data);assert derived['supervision_mode']=='corrected'
 anchor,groups,mask=load_anchors(a.bank,a.mask,'39d0f8ab4a463fa41543c948eb637da10c1edc4f3f0d405249f6650545143d61');vocabulary=eligible_vocabulary(episodes,anchor,groups)
 original=SAC.load(a.initial/'model.zip',device=a.device);model,migration=migrate(original,vocabulary,a.device)
 probe=torch.as_tensor(np.concatenate([e['x'][:16]for e in episodes[:8]]),device=a.device)
 with torch.no_grad():assert torch.equal(model.branches(probe)[1],original.actor.target_actions(probe,True)[:,1])
 migration['actual7bead_initial_continuous_speed_bitexact']=True
 x=torch.as_tensor(anchor['observations'],device=a.device);y=torch.as_tensor(anchor['targets'],device=a.device)
 def batch(rng,anchor_rng):
  xx,yy=sample_corrections(episodes,128,rng);ids=np.r_[sample_anchors(groups,0,64,anchor_rng),sample_anchors(groups,1,64,anchor_rng)]
  return torch.cat((torch.as_tensor(xx,device=a.device),x[ids])),torch.cat((torch.as_tensor(yy,device=a.device),y[ids])),ids
 original_binding=dict(module_sha256=file_hash(Path(__file__).parents[1]/'src/streetcraft/lateral_mode_bc.py'),trainer_sha256=file_hash(Path(__file__).with_name('train_lateral_mode_bc.py')),data_summary_sha256=file_hash(a.data/'summary.json'),bank_sha256=file_hash(a.bank),mask_sha256=file_hash(a.mask),initial_sha256=initial['model_sha256'],vocabulary=vocabulary.tolist(),vocabulary_bits=vocabulary.view(np.uint32).tolist())
 assert a.calibration is not None;calibration=json.loads(a.calibration.read_text());assert calibration['status']=='complete'and calibration['binding']==original_binding and calibration['optimizer_updates']==0 and not calibration['public_data_used']
 statistics=json.loads(a.statistics.read_text());assert file_hash(a.statistics)=='098b8a1b16943dbe516496ed652371cf07d91386ff762c5a4b45894402bac46a'
 assert statistics['status']=='complete'and statistics['schema']==SCHEMA and statistics['feature_names']==list(FEATURE_NAMES)and statistics['sampled_input_rows']==2560000
 assert statistics['feature_source_sha256']==source_hashes()['causal_kinematics.py']
 for key in ['data_summary_sha256','bank_sha256','mask_sha256']:assert statistics[key]==original_binding[key]
 base=model;model,geometry_migration=add_geometry(base,statistics['center'],statistics['scale']);migration.update(geometry_migration)
 before=torch.get_rng_state().clone();cuda_before=torch.cuda.get_rng_state_all()if torch.cuda.is_initialized()else[]
 crng=np.random.default_rng(2);carng=np.random.default_rng(3);input_hash=hashlib.sha256();indices_hash=hashlib.sha256()
 # HARD LIMIT: why: reuse the original CE coefficient only after all100 training-only initial-logit/speed/target/raw/gradient comparisons are BITEXACT, with authenticated streams; drop when: a separately versioned calibration is declared.
 for _ in range(100):
  bx,by,ids=batch(crng,carng);input_hash.update(bx.cpu().numpy().tobytes());input_hash.update(by.cpu().numpy().tobytes());indices_hash.update(ids.tobytes())
  bl,bs=base.branches(bx);gl,gs=model.branches(bx)
  assert torch.equal(bl,gl)and torch.equal(bs,gs)and torch.equal(base.target_actions(bx),model.target_actions(bx))and torch.equal(base(bx),model(bx))
  np.testing.assert_array_equal(base.predict(bx.cpu().numpy())[0],model.predict(bx.cpu().numpy())[0])
  bc=torch.nn.functional.cross_entropy(bl,base.classes(by));gc=torch.nn.functional.cross_entropy(gl,model.classes(by))
  bg=torch.autograd.grad(bc,tuple(base.trunk.parameters()));gg=torch.autograd.grad(gc,tuple(model.trunk.parameters()))
  assert all(torch.equal(x,y)for x,y in zip(bg,gg))
 assert input_hash.hexdigest()==calibration['input_stream_sha256']and indices_hash.hexdigest()==calibration['anchor_indices_sha256']
 assert torch.equal(before,torch.get_rng_state())and all(torch.equal(x,y)for x,y in zip(cuda_before,torch.cuda.get_rng_state_all()if torch.cuda.is_initialized()else[]))
 migration.update(all100_training_calibration_batches_initial_outputs_and_unclipped_shared_CE_gradient_tensors_bitexact=True,training_rng_unconsumed=True,extra_geometry_jointclip_difference_declared=True)
 binding=dict(module_sha256=source_hashes()['geometry_lateral_bc.py'],source_hashes=source_hashes(),trainer_sha256=file_hash(Path(__file__)),original_calibration_binding=original_binding,original_calibration_sha256=file_hash(a.calibration),statistics_sha256=file_hash(a.statistics))
 coefficient=calibration['ce_coefficient'];assert np.isfinite(coefficient)and coefficient>0;del original,base
 optimizer=torch.optim.Adam(model.parameters(),lr=1e-4);ids=[id(v)for g in optimizer.param_groups for v in g['params']];assert len(ids)==len(set(ids))and set(ids)=={id(v)for v in model.parameters()}
 rng=np.random.default_rng(0);arng=np.random.default_rng(1);a.out.mkdir(parents=True);start=time.monotonic();stream=hashlib.sha256();index_stream=hashlib.sha256()
 for k in range(1,a.updates+1):
  bx,by,indices=batch(rng,arng);stream.update(bx.cpu().numpy().tobytes());stream.update(by.cpu().numpy().tobytes());index_stream.update(indices.tobytes());logits,speed=model.branches(bx);ce=torch.nn.functional.cross_entropy(logits,model.classes(by));speed_mse=(speed-by[:,1]).square().mean();loss=.5*(coefficient*ce+speed_mse)
  optimizer.zero_grad();loss.backward()
  # ASSUMPTION: why:retain the reference customAdam1e-4/batch256/jointnorm1 protocol; drop when: safe matched closed-loop evidence warrants another optimization comparison.
  torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
  if k%1000==0:print('GEOMETRY_LATERAL_UPDATE',k,json.dumps(dict(ce=float(ce),speed_mse=float(speed_mse),scaled_loss=float(loss))),flush=True)
  # ASSUMPTION: why:fixed5k/10k endpoints match the continuous-control comparison; no automatic longer fit if both fail; drop when: safe paired retention justifies a separately declared continuation.
  if k%5000==0 or k==a.updates:
   expected=calibration['expected_training_stream'][str(k)]
   assert stream.hexdigest()==expected['input_and_target_stream_sha256']and index_stream.hexdigest()==expected['anchor_indices_stream_sha256']
   assert dict(bicycle=rng.bit_generator.state,anchors=arng.bit_generator.state)==expected['numpy_rng']
   home=a.out/f'{k}updates';home.mkdir();meta=dict(status='fitted',model_format='geometry-lateral-bc-v1',model_file='model.pt',git_sha=a.revision,initial_model_sha256=initial['model_sha256'],physics_hash=physics_hash(),obs_schema_hash=OBS_SCHEMA_HASH,internal_target_contract=contract_hash('main'),bc_updates=k,online_rl_transitions=0,critic_trained=False,calibration_sha256=file_hash(a.calibration),ce_coefficient=coefficient,binding=binding,migration=migration,collection_journals=provenance,source_identity=derived['runtime_identity'],input_and_target_stream_sha256=stream.hexdigest(),anchor_indices_stream_sha256=index_stream.hexdigest(),seconds=time.monotonic()-start)
   model.save(home/'model.pt',meta);loaded=GeometryLateralBC.load(home/'model.pt')
   for key,value in model.state_dict().items():assert torch.equal(value.cpu(),loaded.state_dict()[key]),key
   with torch.no_grad():
    gpu=model.target_actions(probe,True).cpu();cpu=loaded.target_actions(probe.cpu(),True);assert torch.equal(gpu[:,0],cpu[:,0]);difference=float((model(probe).cpu()-loaded(probe.cpu())).abs().max())
   # ASSUMPTION: why:referenceGPU-toCPU reload probe allows2e-5float32decoder roundoff, with EXACT lateral classes required separately; drop when: measured crossbackend numerical precision supplies a tighter contract.
   assert difference<=2e-5;del loaded
   torch.save(dict(optimizer=optimizer.state_dict(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()if torch.cuda.is_initialized()else[],updates=k),home/'optimizer-rng.pt');(home/'numpy-rng.json').write_text(json.dumps(dict(bicycle=rng.bit_generator.state,anchors=arng.bit_generator.state)))
   meta.update(model_sha256=file_hash(home/'model.pt'),optimizer_rng_sha256=file_hash(home/'optimizer-rng.pt'),cpu_reload_max_raw_action_difference=difference);(home/'receipt.json').write_text(json.dumps(meta,indent=2));print('GEOMETRY_LATERAL_CHECKPOINT',k,meta['model_sha256'],flush=True)
 (a.out/'complete.json').write_text(json.dumps(dict(status='complete',updates=a.updates,format='geometry-lateral-bc-v1')))
if __name__=='__main__':main()
