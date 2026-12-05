"""One matched actual-Adam continuation: old data versus certified visited-state mix."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,time
import numpy as np,torch
from streetcraft.bc_fresh_resume import restore,save_actual_state,objective,CONTRACT
from streetcraft.geometry_lateral_bc import GeometryLateralBC,FORMAT,source_hashes
from streetcraft.verified_visited import load_verified
from streetcraft.bicycle_relabel import load
from streetcraft.traffic_correction import load_anchors,sample_corrections,sample_anchors
from streetcraft.exp_graph import file_hash

def main():
 p=argparse.ArgumentParser()
 for k in ['checkpoint','bank','mask','data','original-data','original-release','visited-data','out']:p.add_argument('--'+k,type=Path,required=True)
 p.add_argument('--expected-sha',required=True);p.add_argument('--expected-numpy-sha',required=True);p.add_argument('--mode',choices=['fixedpoint','fresh_teacher','retention'],required=True);p.add_argument('--revision',required=True);p.add_argument('--updates',type=int,default=5000);p.add_argument('--device',default='cuda');p.add_argument('--calibrate-only',action='store_true');p.add_argument('--stream-proof',type=Path);a=p.parse_args();assert not a.out.exists()and a.updates>0;torch.set_num_threads(1)
 model,optimizer,rng,anchor_rng,new_rng,parent=restore(a.checkpoint,a.expected_sha,a.expected_numpy_sha,a.device);assert parent['model_format']==FORMAT
 old,provenance,derived=load(a.original_data,a.original_release,a.data);assert derived['supervision_mode']=='corrected'
 new,newrecord,coverage=load_verified(a.visited_data,newrecord_donor:=json.loads((a.visited_data/'summary.json').read_text())['binding']['actor_sha256']);assert coverage['fit_coverage_pass']
 # HARD LIMIT: why: certified corrections were collected by this frozen research donor, never by a dev-selected successor; intermediate16-step resume proofs preserve that inherited donor hash; drop when: a separately declared aggregation round changes the collection policy.
 inherited=parent.get('research_donor_sha256',a.expected_sha);assert newrecord_donor==inherited
 anchor,groups,_=load_anchors(a.bank,a.mask,'39d0f8ab4a463fa41543c948eb637da10c1edc4f3f0d405249f6650545143d61')
 for key in ['module_sha256','source_hashes']:assert parent['binding'][key]==(source_hashes()['geometry_lateral_bc.py']if key=='module_sha256'else source_hashes())
 donor_home=Path(parent.get('research_donor_checkpoint',str(a.checkpoint)));assert file_hash(donor_home/'model.pt')==inherited;donor=GeometryLateralBC.load(donor_home/'model.pt',a.device);donor.requires_grad_(False);donor.eval()
 coefficient=parent['ce_coefficient'];assert np.isfinite(coefficient)and coefficient>0
 binding=dict(start_model_sha256=a.expected_sha,start_receipt_sha256=file_hash(a.checkpoint/'receipt.json'),start_optimizer_rng_sha256=file_hash(a.checkpoint/'optimizer-rng.pt'),start_numpy_rng_sha256=a.expected_numpy_sha,mode=a.mode,old_data_summary_sha256=file_hash(a.data/'summary.json'),verified_data_summary_sha256=file_hash(a.visited_data/'summary.json'),bank_sha256=file_hash(a.bank),mask_sha256=file_hash(a.mask),source_hashes=source_hashes(),trainer_sha256=file_hash(Path(__file__)),resume_module_sha256=file_hash(Path(__file__).parents[1]/'src/streetcraft/bc_fresh_resume.py'),optimizer_contract=CONTRACT,ce_coefficient=coefficient,additional_updates=a.updates)
 if parent.get('optimizer_contract')==CONTRACT:
  assert parent['continuation_mode']==a.mode,'IMMUTABLE_RESUME_MODE_MISMATCH'
  for key in ['mode','old_data_summary_sha256','verified_data_summary_sha256','bank_sha256','mask_sha256','source_hashes','trainer_sha256','resume_module_sha256','ce_coefficient','optimizer_contract']:
   assert parent['continuation_binding'][key]==binding[key],('IMMUTABLE_RESUME_BINDING_MISMATCH',key)
 def batch():
  xx,yy=sample_corrections(old,128 if a.mode=='fixedpoint'else 64,rng)
  if a.mode!='fixedpoint':nx,ny=sample_corrections(new,64,new_rng);xx=np.concatenate((xx,nx));yy=np.concatenate((yy,ny))
  ids=np.r_[sample_anchors(groups,0,64,anchor_rng),sample_anchors(groups,1,64,anchor_rng)]
  return np.concatenate((xx,anchor['observations'][ids])),np.concatenate((yy,anchor['targets'][ids])),ids
 def states():return dict(bicycle=rng.bit_generator.state,anchors=anchor_rng.bit_generator.state,new=new_rng.bit_generator.state)
 marks={k for k in[16,32,a.updates]if k<=a.updates};stream=hashlib.sha256();index_stream=hashlib.sha256()
 if a.calibrate_only:
  before=torch.get_rng_state().clone();cuda_before=torch.cuda.get_rng_state_all()if torch.cuda.is_initialized()else[];expected={}
  for k in range(1,a.updates+1):
   xx,yy,ids=batch();stream.update(xx.tobytes());stream.update(yy.tobytes());index_stream.update(ids.tobytes())
   if k in marks:expected[str(k)]=dict(input_and_target_stream_sha256=stream.hexdigest(),anchor_indices_stream_sha256=index_stream.hexdigest(),numpy_rng=states())
  assert torch.equal(before,torch.get_rng_state())and all(torch.equal(x,y)for x,y in zip(cuda_before,torch.cuda.get_rng_state_all()if torch.cuda.is_initialized()else[]))
  a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(dict(status='complete',binding=binding,expected=expected,optimizer_updates=0,framework_RNG_unconsumed=True,public_data_used=False),indent=2));print('DONOR_RETENTION_STREAMS_AUTHENTICATED',a.mode,a.updates,flush=True);return
 assert a.stream_proof;proof=json.loads(a.stream_proof.read_text());assert proof['status']=='complete'and proof['binding']==binding and proof['optimizer_updates']==0
 a.out.mkdir(parents=True);start=time.monotonic();buffers={k:v.clone()for k,v in model.named_buffers()}
 for k in range(1,a.updates+1):
  xx,yy,ids=batch();stream.update(xx.tobytes());stream.update(yy.tobytes());index_stream.update(ids.tobytes());bx=torch.as_tensor(xx,device=a.device);by=torch.as_tensor(yy,device=a.device);loss,metrics=objective(model,donor,bx,by,a.mode,coefficient);optimizer.zero_grad();loss.backward()
  # ASSUMPTION: why: retain jointnorm1 clipping while deliberately resetting Adam once at the donor; drop when: complete matched driving adjudicates this optimizer/objective experiment.
  torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
  if k%1000==0:print('DONOR_RETENTION_UPDATE',a.mode,k,dict(**{key:float(value)for key,value in metrics.items()},loss=float(loss)),flush=True)
  if k in marks:
   expected=proof['expected'][str(k)];assert stream.hexdigest()==expected['input_and_target_stream_sha256']and index_stream.hexdigest()==expected['anchor_indices_stream_sha256']and states()==expected['numpy_rng'];assert all(torch.equal(v,dict(model.named_buffers())[key])for key,v in buffers.items())
   updates=parent['bc_updates']+k;home=a.out/f'{updates}updates';home.mkdir();meta={key:value for key,value in parent.items()if key not in['model_sha256','optimizer_rng_sha256','cpu_reload_max_raw_action_difference','seconds']};meta.update(status='fitted',git_sha=a.revision,bc_updates=updates,inherited_bc_updates=parent['bc_updates'],additional_bc_updates=k,research_donor_sha256=inherited,research_donor_checkpoint=str(donor_home),optimizer_contract=CONTRACT,optimizer_steps=parent['optimizer_steps']+k,continuation_start_model_sha256=a.expected_sha,continuation_mode=a.mode,continuation_binding=binding,verified_data_summary_sha256=binding['verified_data_summary_sha256'],verified_data_coverage=coverage,online_rl_transitions=0,critic_trained=False,input_and_target_stream_sha256=stream.hexdigest(),anchor_indices_stream_sha256=index_stream.hexdigest(),seconds=time.monotonic()-start)
   
   if a.mode=='fixedpoint':
    assert all(torch.equal(v,donor.state_dict()[key])for key,v in model.state_dict().items()),'FIXEDPOINT_CHANGED_POLICY'
   model.save(home/'model.pt',meta);loaded=GeometryLateralBC.load(home/'model.pt',device=a.device)
   for key,value in model.state_dict().items():assert torch.equal(value,loaded.state_dict()[key]),key
   with torch.no_grad():assert torch.equal(model(bx),loaded(bx));assert torch.equal(model.target_actions(bx),loaded.target_actions(bx))
   del loaded;save_actual_state(home,model,optimizer,rng,anchor_rng,new_rng,updates,parent['optimizer_steps']+k);meta.update(model_sha256=file_hash(home/'model.pt'),optimizer_rng_sha256=file_hash(home/'optimizer-rng.pt'),numpy_rng_sha256=file_hash(home/'numpy-rng.json'),same_backend_reload_outputs_bitexact=True);(home/'receipt.json').write_text(json.dumps(meta,indent=2));print('DONOR_RETENTION_CHECKPOINT',a.mode,updates,meta['model_sha256'],flush=True)
 (a.out/'complete.json').write_text(json.dumps(dict(status='complete',additional_updates=a.updates,total_bc_updates=parent['bc_updates']+a.updates,mode=a.mode,online_rl_transitions=0,no_automatic_extension=True)))
if __name__=='__main__':main()
