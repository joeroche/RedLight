from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC
from streetcraft.target_actor import TargetSACPolicy
from streetcraft.lateral_mode_bc import LateralModeBC,migrate,eligible_vocabulary

class SpacesOnly(gym.Env):
    def __init__(self):
        self.observation_space=gym.spaces.Box(-1,1,(776,),dtype=np.float32)
        self.action_space=gym.spaces.Box(-1,1,(2,),dtype=np.float32)
    def reset(self,*args,**kwargs):raise RuntimeError('No physical rollout in offline test')
    def step(self,*args,**kwargs):raise RuntimeError('No physical rollout in offline test')

class LateralModeTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)
    def initial(self):return SAC(TargetSACPolicy,SpacesOnly(),policy_kwargs=dict(canonical_groups=True,net_arch=[16,16]),ent_coef=0.,target_entropy=-2.,buffer_size=1,device='cpu')
    def observations(self):
        x=torch.zeros(6,776);x[:,5]=1;x[:,393]=1;x[:,388]=.32
        x[:,395]=torch.linspace(-.01,.01,6)
        return x
    def test_initial_shared_tensors_speed_and_rng_match(self):
        original=self.initial();before=torch.get_rng_state().clone();model,proof=migrate(original,[0.,.125,.4513889]);x=self.observations()
        self.assertTrue(torch.equal(before,torch.get_rng_state()));self.assertTrue(proof['initial_whole_actions_not_equal'])
        self.assertTrue(torch.equal(model.branches(x)[1],original.actor.target_actions(x,True)[:,1]))
        for key,value in original.actor.latent_pi.state_dict().items():self.assertTrue(torch.equal(value,model.trunk.state_dict()[key]))
    def test_predict_single_batch_and_finite_decoder(self):
        model,_=migrate(self.initial(),[0.,.125,.4513889]);x=self.observations().numpy();a,_=model.predict(x);one,_=model.predict(x[0])
        self.assertEqual(a.shape,(6,2));self.assertEqual(one.shape,(2,));self.assertTrue(np.isfinite(a).all());self.assertTrue((abs(a)<=1).all())
        np.testing.assert_allclose(one,a[0],atol=2e-6,rtol=0)
        targets=model.target_actions(torch.tensor(x));self.assertTrue((targets[:,0,None]==model.vocabulary).any(1).all())
    def test_stochastic_density_online_and_bad_labels_rejected(self):
        m=LateralModeBC([0.,.125],hidden_sizes=[8])
        with self.assertRaises(ValueError):m.predict(self.observations()[0],deterministic=False)
        with self.assertRaises(RuntimeError):m.action_log_prob(self.observations())
        with self.assertRaises(RuntimeError):m.learn(32)
        with self.assertRaises(ValueError):m.classes(torch.tensor([[.01,.3]]))
        self.assertEqual(m.classes(torch.tensor([[.125,.3]])).item(),1)
    def test_predict_matches_original_sb3_float32_actuator_conversion(self):
        initial=self.initial();m,_=migrate(initial,[0.,.125,.4513889]);x=self.observations()
        with torch.no_grad():m.lateral_logits.weight.zero_();m.lateral_logits.bias.copy_(torch.tensor([1.,0.,0.]))
        raw=m(x).detach().numpy();actual=m.predict(x.numpy())[0]
        np.testing.assert_array_equal(actual,initial.policy.unscale_action(raw))
        np.testing.assert_array_equal(actual,initial.predict(x.numpy(),deterministic=True)[0])
    def test_eligible_vocabulary_excludes_ineligible_bank_rows(self):
        episodes=[dict(y=np.array([[.125,.32]],np.float32))]
        anchor=dict(targets=np.array([[.9,.3],[0.,.3],[.4513889,.3],[-.9,.3]],np.float32))
        v=eligible_vocabulary(episodes,anchor,{(0,0):[(1,2)]})
        np.testing.assert_array_equal(v,np.array([0,.125,.4513889],np.float32))
    def test_vocab_config_and_input_guards(self):
        for v in [[0,0],[1,0],[0,float('nan')],[-2,0],[0]]:
            with self.assertRaises(ValueError):LateralModeBC(v)
        m=LateralModeBC([0,.125],hidden_sizes=[8])
        with self.assertRaises(ValueError):m.predict(np.full(776,np.nan))
        with self.assertRaises(ValueError):m.predict(np.zeros(775))
    def update(self,model,optimizer,x):
        target=torch.tensor([[0.,.32],[.125,.32],[.4513889,-.5],[0.,.32],[.125,.32],[.4513889,.12]])
        logits,speed=model.branches(x);loss=.5*(.01*torch.nn.functional.cross_entropy(logits,model.classes(target))+(speed-target[:,1]).square().mean())
        optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
    def test_checkpoint_optimizer_and_interrupted_resume_are_exact(self):
        model,_=migrate(self.initial(),[0.,.125,.4513889]);x=self.observations();optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
        self.assertEqual({id(p)for g in optimizer.param_groups for p in g['params']},{id(p)for p in model.parameters()})
        for _ in range(3):self.update(model,optimizer,x)
        saved_optimizer=deepcopy(optimizer.state_dict());rng=torch.get_rng_state().clone()
        with TemporaryDirectory()as tmp:
            path=Path(tmp)/'model.pt';model.save(path,dict(test_only=True));restored=LateralModeBC.load(path)
            self.assertTrue(torch.equal(rng,torch.get_rng_state()));self.assertTrue(torch.equal(model(x),restored(x)))
            other=torch.optim.Adam(restored.parameters(),lr=1e-4);other.load_state_dict(saved_optimizer)
            for _ in range(3):self.update(model,optimizer,x);self.update(restored,other,x)
            for key,value in model.state_dict().items():self.assertTrue(torch.equal(value,restored.state_dict()[key]),key)
            for a,b in zip(optimizer.state.values(),other.state.values()):
                for key in a:self.assertTrue(torch.equal(a[key],b[key]))
            bad=torch.load(path,weights_only=True);bad['decoder_contract']='wrong';torch.save(bad,path)
            with self.assertRaises(ValueError):LateralModeBC.load(path)

if __name__=='__main__':unittest.main()
