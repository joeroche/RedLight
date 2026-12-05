"""Matched bicycle-only versus bicycle-plus-clean-anchor supervised target learning."""
from pathlib import Path
import argparse,json,os,time
import numpy as np,torch
from stable_baselines3 import SAC
from streetcraft.traffic_correction import load_anchors,sample_anchors,sample_corrections
from streetcraft.bicycle_learning import identity
from streetcraft.target_actor import assert_zero_entropy
from streetcraft.target_control import contract_hash
from streetcraft.exp_graph import file_hash,physics_hash
from streetcraft.v2_contract import OBS_SCHEMA_HASH

def main():
    p=argparse.ArgumentParser()
    for key in ['initial','bank','mask','data','out']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--original-data',type=Path);p.add_argument('--original-release',type=Path)
    p.add_argument('--arm',choices=['bicycle_only','mixed_anchors'],required=True);p.add_argument('--revision',required=True);p.add_argument('--updates',type=int,default=10000);p.add_argument('--device',default='cuda');a=p.parse_args();assert not a.out.exists()and a.updates>0;torch.set_num_threads(1)
    initial=json.loads((a.initial/'receipt.json').read_text());assert file_hash(a.initial/'model.zip')==initial['model_sha256']=='7bead32a20d8380a738a9472ad8c62e1e1b7d1078e59eb598a3a7347ea0b4657'
    assert initial['physics_hash']==physics_hash()and initial['obs_schema_hash']==OBS_SCHEMA_HASH and initial['internal_target_contract']==contract_hash('main')
    anchor,groups,mask=load_anchors(a.bank,a.mask,'39d0f8ab4a463fa41543c948eb637da10c1edc4f3f0d405249f6650545143d61');summary=json.loads((a.data/'summary.json').read_text());episodes=[];provenance=[]
    if summary.get('format')=='bicycle-fixed-state-relabel-v1':
        if a.original_data is None or a.original_release is None:raise ValueError('Derived supervision requires explicit original data and frozen source')
        from streetcraft.bicycle_relabel import load
        episodes,provenance,record=load(a.original_data,a.original_release,a.data)
        supervision={k:record[k]for k in ['format','supervision_mode','original_collection_identity','runtime_identity','original_summary_sha256','producer_script_sha256','transformation_module_sha256','eligibility','phase_semantics','actions_semantics','supervision_semantics']}
    else:
        if a.original_data is not None or a.original_release is not None:raise ValueError('Original collection cannot use derived-data flags')
        assert summary['status']=='complete'and summary['identity']==identity()and len(summary['cases'])==96
        supervision=dict(format='original-teacher-collection',identity=summary['identity'])
        for i,meta in enumerate(summary['cases']):
            path=a.data/'episodes'/f'{i:03d}.npz'
            with np.load(path,allow_pickle=False)as z:
                assert json.loads(str(z['metadata_json']))==meta and meta['config']['identity']==identity()
                provenance.append(dict(index=i,sha256=file_hash(path),eligible=meta['clean_recovered']))
                if meta['clean_recovered']:
                    episodes.append(dict(x=z['observations'].copy(),y=z['target_actions'].copy(),phase=z['phase'].copy(),count=['stay','abort','cutin'].index(meta['parameters']['maneuver']),band=min(2,int(3*meta['difficulty']))))
    assert {e['count']for e in episodes}=={0,1,2}and {e['band']for e in episodes}=={0,1,2}
    model=SAC.load(a.initial/'model.zip',device=a.device);assert_zero_entropy(model);optimizer=torch.optim.Adam(model.actor.parameters(),lr=1e-4);rng=np.random.default_rng(0);anchor_rng=np.random.default_rng(1);x=torch.as_tensor(anchor['observations'],device=a.device);y=torch.as_tensor(anchor['targets'],device=a.device);a.out.mkdir(parents=True);start=time.monotonic()
    for k in range(1,a.updates+1):
        # ASSUMPTION: why:matched1e-4/256batch/10kupdates isolate anchor retention: bike-only256 versus bike128+main64+arena64; class/band/episode/encounter-phase balance prevents long lane-hold tails from dominating; drop when:measured forgetting/coverage evidence supports another sampler.
        xx,yy=sample_corrections(episodes,256 if a.arm=='bicycle_only'else 128,rng);bx=torch.as_tensor(xx,device=a.device);by=torch.as_tensor(yy,device=a.device)
        if a.arm=='mixed_anchors':
            ids=np.r_[sample_anchors(groups,0,64,anchor_rng),sample_anchors(groups,1,64,anchor_rng)];bx=torch.cat([bx,x[ids]]);by=torch.cat([by,y[ids]])
        pred=model.actor.target_actions(bx,True);loss=(pred-by).square().mean();optimizer.zero_grad();loss.backward()
        # ASSUMPTION: why:retain the measured target-BC norm1 guard across botharms; drop when:a matched alternative improves closed-loop recovery safely.
        torch.nn.utils.clip_grad_norm_(model.actor.parameters(),1.);optimizer.step()
        if k%1000==0:print('BICYCLE_BC_UPDATE',a.arm,k,float(loss.item()),flush=True)
        # ASSUMPTION: why:5k/10k checkpoints expose short-fit gains and forgetting seen in previoustargetfits; drop when:safe publiclearning curves justify longertraining.
        if k%5000==0 or k==a.updates:
            home=a.out/f'{k}updates';home.mkdir();model.save(home/'pending_model.zip');os.replace(home/'pending_model.zip',home/'model.zip');loaded=SAC.load(home/'model.zip',device='cpu');probe=episodes[0]['x'][:128];difference=float(np.max(abs(model.predict(probe,deterministic=True)[0]-loaded.predict(probe,deterministic=True)[0])));assert difference<=2e-5;del loaded
            torch.save(dict(optimizer=optimizer.state_dict(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()if torch.cuda.is_initialized()else[],updates=k),home/'optimizer-rng.pt');(home/'numpy-rng.json').write_text(json.dumps(dict(bicycle=rng.bit_generator.state,anchors=anchor_rng.bit_generator.state)))
            receipt=dict(status='fitted',arm=a.arm,git_sha=a.revision,model_sha256=file_hash(home/'model.zip'),initial_model_sha256=initial['model_sha256'],physics_hash=physics_hash(),obs_schema_hash=OBS_SCHEMA_HASH,internal_target_contract=contract_hash('main'),bc_updates=k,online_rl_transitions=0,critic_trained=False,source_identity=identity(),collection_summary_sha256=file_hash(a.data/'summary.json'),supervision_provenance=supervision,collection_journals=provenance,eligible_bicycle_episodes=len(episodes),anchor_mask_sha256=file_hash(a.mask),cpu_reload_max_action_difference=difference,optimizer_rng_sha256=file_hash(home/'optimizer-rng.pt'),seconds=time.monotonic()-start);(home/'receipt.json').write_text(json.dumps(receipt,indent=2));print('BICYCLE_BC_CHECKPOINT',a.arm,k,receipt['model_sha256'],flush=True)
    (a.out/'complete.json').write_text(json.dumps(dict(status='complete',updates=a.updates,arm=a.arm)))
if __name__=='__main__':main()
