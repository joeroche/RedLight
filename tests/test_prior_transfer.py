import tempfile,unittest
from pathlib import Path
import torch,random,numpy as np
from streetcraft.train_v2 import checkpoint,initialize_from_prior
from streetcraft.train_ppo import CachedTimedSAC
from streetcraft.sac_rlpd import LayerNormSACPolicy
from streetcraft.sweep import BASE,inference
from streetcraft.v2_contract import OBS_SCHEMA_HASH
from test_bc_retention import Toy
class TransferTests(unittest.TestCase):
 def test_randomized_domain_imports_actor_and_keeps_fresh_critics(self):
  torch.set_num_threads(1)
  prior=CachedTimedSAC(LayerNormSACPolicy,Toy(),buffer_size=1,seed=0,device='cpu',gamma=BASE['gamma'])
  target=CachedTimedSAC(LayerNormSACPolicy,Toy(),buffer_size=1,seed=1,device='cpu',gamma=BASE['gamma'])
  before={k:v.clone() for k,v in target.critic.state_dict().items()}
  with tempfile.TemporaryDirectory() as d:
   path=checkpoint(prior,Path(d),'prior',dict(obs_schema_hash=OBS_SCHEMA_HASH,config=BASE,inference_hash=inference(BASE)))
   from streetcraft.exp_graph import file_hash
   cfg=BASE|dict(prior_checkpoint=str(path),prior_model_sha256=file_hash(path/'model.zip'),prior_actor_only=True,ego_randomization=True)
   np_rng=np.random.get_state();py_rng=random.getstate();torch_rng=torch.random.get_rng_state()
   result=initialize_from_prior(target,cfg,'cpu');
   np.testing.assert_array_equal(np.random.get_state()[1],np_rng[1]);self.assertEqual(random.getstate(),py_rng);self.assertTrue(torch.equal(torch.random.get_rng_state(),torch_rng))
   self.assertEqual(result['mode'],'actor_only_fresh_critics')
   for k,v in target.actor.state_dict().items():torch.testing.assert_close(v,prior.actor.state_dict()[k])
   for k,v in target.critic.state_dict().items():torch.testing.assert_close(v,before[k])
   self.assertEqual(target._n_updates,0)
   with self.assertRaisesRegex(ValueError,'interface mismatch'):initialize_from_prior(target,cfg|dict(gamma=.999),'cpu')
if __name__=='__main__':unittest.main()
