from pathlib import Path
import argparse,json,tempfile,hashlib
import numpy as np,torch
from stable_baselines3 import SAC
from streetcraft.traffic_correction import load_anchors,collect,sample_anchors,sample_corrections
from streetcraft.target_actor import assert_zero_entropy
from streetcraft.exp_graph import file_hash
p=argparse.ArgumentParser();p.add_argument('--initial',type=Path,required=True);p.add_argument('--bank',type=Path,required=True);p.add_argument('--mask',type=Path,required=True);p.add_argument('--expected-bank-sha',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);initial=json.loads((a.initial/'receipt.json').read_text());assert file_hash(a.initial/'model.zip')==initial['model_sha256'];anchors,groups,proof=load_anchors(a.bank,a.mask,a.expected_bank_sha);model=SAC.load(a.initial/'model.zip',device='cpu');assert_zero_entropy(model)
with tempfile.TemporaryDirectory()as tmp:
 root=Path(tmp);xx,yy,phase,m=collect(model,2002,dict(ego_x=14.,ego_speed=12.,tail_gap=1.5,cross_speed=1.5),.85,2,root/'episode.npz',initial['model_sha256']);assert len(xx)>0;episodes=[dict(x=xx,y=yy,phase=phase,count=2,band=2)];rng=np.random.default_rng(0);indices=np.r_[sample_anchors(groups,0,8,rng),sample_anchors(groups,1,8,rng)];cx,cy=sample_corrections(episodes,16,rng);x=torch.as_tensor(np.r_[anchors['observations'][indices],cx]);y=torch.as_tensor(np.r_[anchors['targets'][indices],cy]);before={k:v.detach().clone()for k,v in model.actor.state_dict().items()};optimizer=torch.optim.Adam(model.actor.parameters(),lr=1e-4)
 for _ in range(32):
  pred=model.actor.target_actions(x,True);loss=(pred-y).square().mean();optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.actor.parameters(),1.);optimizer.step()
 assert any(not torch.equal(v,model.actor.state_dict()[k])for k,v in before.items());assert all(torch.isfinite(p).all()for p in model.actor.parameters());model.save(root/'model');reload=SAC.load(root/'model.zip',device='cpu');assert_zero_entropy(reload);np.testing.assert_array_equal(model.predict(x.numpy(),deterministic=True)[0],reload.predict(x.numpy(),deterministic=True)[0]);assert file_hash(a.initial/'model.zip')==initial['model_sha256'];r=dict(status='PASS',optimizer_steps=32,real_corrective_pairs=len(xx),prefix_closed_reason=m['closed_reason'],mask_domains=proof['domains'],original_model_unchanged=True,exact_cpu_reload=True,bank_sha256=a.expected_bank_sha,initial_model_sha256=initial['model_sha256']);a.out.write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)
