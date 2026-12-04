"""Target selector inside a raw-action actor. Requires fixed zero SAC entropy."""
from stable_baselines3.sac.policies import Actor
from streetcraft.structured_actor import StructuredActor,StructuredSACPolicy
from streetcraft.target_control import decode_torch
class TargetActor(StructuredActor):
 def __init__(self,*args,decoder_contract='main',**kwargs):
  self.decoder_contract=decoder_contract;super().__init__(*args,**kwargs)
  if self.residual_control:raise ValueError('A raw-control residual prior cannot be interpreted as targets')
 def target_actions(self,obs,deterministic=False):return Actor.forward(self,obs,deterministic=deterministic)
 def forward(self,obs,deterministic=False):return decode_torch(obs,self.target_actions(obs,deterministic),self.decoder_contract)
 def action_log_prob(self,obs):
  targets,latent_log_prob=Actor.action_log_prob(self,obs)
  # HARD LIMIT: why:decoder is nonbijective; latent density is not raw actuator density. Fixedalpha0 removes both entropy terms, leaving valid reparameterized Q(raw_action) gradients; drop when: a correct raw-density method is implemented.
  return decode_torch(obs,targets,self.decoder_contract),latent_log_prob
 def _get_constructor_parameters(self):return super()._get_constructor_parameters()|dict(decoder_contract=self.decoder_contract)
class TargetSACPolicy(StructuredSACPolicy):
 def __init__(self,*args,decoder_contract='main',**kwargs):self.decoder_contract=decoder_contract;super().__init__(*args,**kwargs)
 def make_actor(self,features_extractor=None):
  kwargs=self._update_features_extractor(self.actor_kwargs,features_extractor)
  return TargetActor(**kwargs,residual_control=False,decoder_contract=self.decoder_contract).to(self.device)
 def _get_constructor_parameters(self):return super()._get_constructor_parameters()|dict(decoder_contract=self.decoder_contract)
def assert_zero_entropy(model):
 if not isinstance(model.ent_coef,(float,int)) or model.ent_coef!=0 or getattr(model,'ent_coef_optimizer',None) is not None or float(model.ent_coef_tensor.item())!=0. or getattr(model,'ent_coef_min',0.)!=0.:raise ValueError('Raw-output target actor requires fixed entropy coefficient0; its latent logprob is not actuator density')
