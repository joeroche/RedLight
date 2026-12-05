from pathlib import Path
from tempfile import TemporaryDirectory
import json,unittest
import numpy as np,torch
from streetcraft.bc_resume import restore,save_actual_state,same
from streetcraft.geometry_lateral_bc import GeometryLateralBC,FORMAT
from streetcraft.exp_graph import file_hash,physics_hash
from streetcraft.target_control import contract_hash
from streetcraft.v2_contract import OBS_SCHEMA_HASH

class BCResumeTests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1)
 def update(self,m,o,x,y):
  logits,speed=m.branches(x);loss=.5*(.1178031914872498*torch.nn.functional.cross_entropy(logits,m.classes(y))+(speed-y[:,1]).square().mean());o.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);o.step()
 def test_actual_custom_adam_all_sampler_and_framework_rng_resume(self):
  m=GeometryLateralBC([0.,.125,.4513889],[8]);o=torch.optim.Adam(m.parameters(),lr=1e-4);x=torch.zeros(3,776);x[:,393]=1;x[:,388]=.32;y=torch.tensor([[0.,.32],[.125,-.5],[.4513889,.32]]);r=np.random.default_rng(0);a=np.random.default_rng(1);n=np.random.default_rng(4)
  for _ in range(3):self.update(m,o,x,y);r.integers(100);a.integers(100);n.integers(100)
  with TemporaryDirectory()as tmp:
   h=Path(tmp);m.save(h/'model.pt',{});save_actual_state(h,o,r,a,n,3);meta=dict(model_format=FORMAT,model_sha256=file_hash(h/'model.pt'),optimizer_rng_sha256=file_hash(h/'optimizer-rng.pt'),bc_updates=3,physics_hash=physics_hash(),obs_schema_hash=OBS_SCHEMA_HASH,internal_target_contract=contract_hash('main'));(h/'receipt.json').write_text(json.dumps(meta));expected_torch=torch.rand(8);expected=[g.integers(100,size=5)for g in[r,a,n]]
   mm,oo,rr,aa,nn,_=restore(h,meta['model_sha256'],file_hash(h/'numpy-rng.json'),'cpu');self.assertTrue(torch.equal(expected_torch,torch.rand(8)))
   for e,g in zip(expected,[rr,aa,nn]):np.testing.assert_array_equal(e,g.integers(100,size=5))
   self.assertTrue(same(m.state_dict(),mm.state_dict()));self.assertTrue(same(o.state_dict(),oo.state_dict()))
   for _ in range(3):self.update(m,o,x,y);self.update(mm,oo,x,y)
   self.assertTrue(same(m.state_dict(),mm.state_dict()));self.assertTrue(same(o.state_dict(),oo.state_dict()))
   with self.assertRaises(ValueError):restore(h,meta['model_sha256'],'wrong','cpu')
if __name__=='__main__':unittest.main()
