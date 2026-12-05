"""Full-budget input/anchor sampling parity; never constructs a learner or optimizer."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from streetcraft.bicycle_relabel import load
from streetcraft.traffic_correction import sample_corrections,sample_anchors,load_anchors
from streetcraft.exp_graph import file_hash

def main():
    p=argparse.ArgumentParser()
    for key in ['source','source-release','data','bank','mask','out']:
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();assert not a.out.exists()
    derived,_,record=load(a.source,a.source_release,a.data)
    assert record['supervision_mode']=='corrected'
    original=[]
    for i,meta in enumerate(record['cases']):
        if not meta['clean_recovered']:continue
        with np.load(a.source/'episodes'/f'{i:03d}.npz',allow_pickle=False)as z:
            original.append(dict(x=z['observations'].copy(),y=z['target_actions'].copy(),phase=z['phase'].copy(),count=['stay','abort','cutin'].index(meta['parameters']['maneuver']),band=min(2,int(3*meta['difficulty']))))
    _,groups,_=load_anchors(a.bank,a.mask,'39d0f8ab4a463fa41543c948eb637da10c1edc4f3f0d405249f6650545143d61')
    rngs=[np.random.default_rng(0),np.random.default_rng(0)]
    anchor_rngs=[np.random.default_rng(1),np.random.default_rng(1)]
    inputs=[hashlib.sha256(),hashlib.sha256()];targets=[hashlib.sha256(),hashlib.sha256()];anchors=[hashlib.sha256(),hashlib.sha256()];changed=0
    # HARD LIMIT: why: verify all10000 batches of the declared matched128bike+64main+64runner fit, not an unrelated sampler budget; drop when: the paired experiment budget changes.
    for k in range(10000):
        oldx,oldy=sample_corrections(original,128,rngs[0]);newx,newy=sample_corrections(derived,128,rngs[1])
        assert np.array_equal(oldx,newx)
        changed+=int(np.any(oldy!=newy,axis=1).sum())
        ids=[np.r_[sample_anchors(groups,0,64,rng),sample_anchors(groups,1,64,rng)]for rng in anchor_rngs]
        assert np.array_equal(ids[0],ids[1])
        for j,(x,y)in enumerate([(oldx,oldy),(newx,newy)]):
            inputs[j].update(x.tobytes());targets[j].update(y.tobytes());anchors[j].update(ids[j].tobytes())
        if(k+1)%1000==0:print('RELABEL_SAMPLER_PARITY',k+1,'changed_supervision_draws',changed,flush=True)
    assert rngs[0].bit_generator.state==rngs[1].bit_generator.state
    assert anchor_rngs[0].bit_generator.state==anchor_rngs[1].bit_generator.state
    assert inputs[0].hexdigest()==inputs[1].hexdigest()and anchors[0].hexdigest()==anchors[1].hexdigest()
    result=dict(status='PASS',updates=10000,bicycle_draws=1280000,changed_supervision_draws=changed,changed_supervision_draw_fraction=changed/1280000,input_stream_sha256=[h.hexdigest()for h in inputs],target_stream_sha256=[h.hexdigest()for h in targets],anchor_index_stream_sha256=[h.hexdigest()for h in anchors],bicycle_rng=rngs[0].bit_generator.state,anchor_rng=anchor_rngs[0].bit_generator.state,all_sampled_inputs_anchors_and_RNG_identical=True,only_supervision_differs=True,source_summary_sha256=file_hash(a.source/'summary.json'),derived_summary_sha256=file_hash(a.data/'summary.json'),sampler_source_sha256=file_hash(Path(__file__).parents[1]/'src/streetcraft/traffic_correction.py'),script_sha256=file_hash(Path(__file__)),no_gradients_or_optimizer=True)
    a.out.write_text(json.dumps(result,indent=2));print('RELABEL_SAMPLER_PARITY_COMPLETE',json.dumps(result),flush=True)
if __name__=='__main__':main()
