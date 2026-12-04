"""Matched fresh-training configuration and axis changes for the Stage 3 sweep."""
from dataclasses import asdict
import subprocess
from stable_baselines3.sac.policies import SACPolicy
from streetcraft.exp_graph import edit, file_hash, node
from streetcraft.sac_rlpd import LayerNormSACPolicy, compute_v2_inference_hash
from streetcraft.v2_contract import DEFAULT_GAMMA, OBS_SCHEMA_HASH, RewardConfig

# ASSUMPTION: why: fixed public workloads permit matched comparisons; drop when: measured capacity or suite coverage changes.
BASE = dict(lateral_pressure=False, fixed_entropy=None, eval_slots=1, prefix_curriculum=False, ego_randomization=False, prior_actor_only=False, prior_checkpoint=None, prior_model_sha256=None, bc_weight=0., initial_entropy=1., eval_workers=4, parallel_evaluation=True, steer_rate_cost=0.0, hard_band_probability=0.0, critic_count=2, policy='layernorm', demo_batch_size=64, seed=0, timesteps=1_000_000, n_envs=8,
            buffer_size=300_000, batch_size=256, learning_starts=10_000, gradient_steps=2,
            lr=.0003, gamma=DEFAULT_GAMMA, ent_coef_min=.02, ent_coef_min_end=None,
            eval_seeds_per_band=8, reward_config=asdict(RewardConfig()))
# ASSUMPTION: why: vary only the named physical cost or stability mechanism; drop when: matched public results reject it.
ARMS = {
    'A_ref_s0': ('architecture', 'Can mixed replay and LayerNorm sustain recovery to 1M?', {}),
    'B_zero_demo_s0': ('architecture', 'Does online-only replay reduce recovery?', {'demo_batch_size': 0}),
    'C_stock_mlp_s0': ('architecture', 'Does removing critic LayerNorm destabilize Q?', {'policy': 'mlp'}),
    'D_ref_s1': ('architecture', 'Does reference performance replicate with a new training seed?', {'seed': 1}),
    'swap_legality_crisp': ('legality', 'Do cheaper brief excursions enable evasive swerves without camping?',
                            {'reward_config': {'oncoming_cost_per_second': .025, 'oncoming_grace_seconds': 3.0}}),
    'swap_legality_strict': ('legality', 'Can stronger lane, bumper and stall costs improve discipline?',
                             {'reward_config': {'oncoming_cost_per_second': .10, 'bumper_cost_per_second': .4,
                                                'junction_stall_cost_per_second': 1.}}),
    'swap_harm_vru_sharp': ('harm', 'Does increasing VRU impact cost reduce contact speed without excess stalling?',
                            {'reward_config': {'vru_B': 100., 'vru_k': 4.}}),
    'swap_stability_ent_floor': ('exploration', 'Does a rising entropy floor prevent late collapse?',
                                 {'ent_coef_min': .04, 'ent_coef_min_end': .12}),
}


def changed(base, changes):
    if unknown := changes.keys() - BASE.keys():
        raise ValueError(f'Unknown training settings {sorted(unknown)}')
    config = base | changes
    config['reward_config'] = asdict(RewardConfig(**(base['reward_config'] | changes.get('reward_config', {}))))
    if config['policy'] not in ('layernorm', 'mlp'):
        raise ValueError('Unknown v2 policy')
    return config


def inference(config):
    policy = LayerNormSACPolicy if config['policy'] == 'layernorm' else SACPolicy
    import hashlib,json
    base=compute_v2_inference_hash(policy, reward_config=config['reward_config'])
    extra={k:config.get(k,v) for k,v in [('steer_rate_cost',0.),('hard_band_probability',0.),('critic_count',2)]}
    if config.get('lateral_pressure',False):
        from pathlib import Path
        extra['lateral_pressure_source']=file_hash(Path(__file__).with_name('lateral_pressure.py'))
        extra['lateral_pressure_factory_source']=file_hash(Path(__file__).with_name('vector_env.py'))
    if config.get('success_curriculum',False):
        from pathlib import Path
        extra['success_curriculum_source']=file_hash(Path(__file__).with_name('success_curriculum.py'))
        extra['success_curriculum_factory_source']=file_hash(Path(__file__).with_name('vector_env.py'))
    if config.get('ego_randomization',False):
        from pathlib import Path
        extra['ego_randomization_source']=file_hash(Path(__file__).with_name('ego_randomization.py'))
    if config.get('prefix_curriculum',False):
        from pathlib import Path
        extra['prefix_curriculum_source']=file_hash(Path(__file__).with_name('prefix_curriculum.py'))
    if config.get('ego_randomization',False) or config.get('prefix_curriculum',False):
        from pathlib import Path
        extra['training_domain_factory_source']=file_hash(Path(__file__).with_name('vector_env.py'))
    if config.get('gamma',BASE['gamma'])!=BASE['gamma']:extra['gamma']=config['gamma']
    if extra != dict(steer_rate_cost=0.,hard_band_probability=0.,critic_count=2):
        return hashlib.sha256((base+json.dumps(extra,sort_keys=True)).encode()).hexdigest()
    return base


def branch(nodes, key, parent, axis, hypothesis, changes, kind=None):
    config = changed(nodes[parent]['config'], changes)
    return node(nodes, key, parent, kind or ('baseline_run' if axis == 'architecture' else 'threshold_swap_run'),
                axis, hypothesis, config, inference_hash=inference(config), status='ready_for_ilab')


def initialize(root):
    import numpy as np
    from streetcraft.sac_rlpd import StratifiedDemoBank, reprice
    path = root / 'demo_bank.npz'
    bank = StratifiedDemoBank.load(path, RewardConfig())
    with np.load(path, allow_pickle=False) as z:
        np.testing.assert_allclose(reprice(z, RewardConfig()), bank.rewards, rtol=1e-6, atol=1e-6)
        ends = np.cumsum(z['episode_lengths']) - 1
        starts = np.r_[0, ends[:-1] + 1]
        clear = z['features'][ends, 1].astype(bool)
        timeouts = z['bootstrap_masks'][ends, 0].astype(bool)
        seeds = z['seeds']
        episodes = []
        for i, (start, end) in enumerate(zip(starts, ends)):
            episodes.append(dict(seed=int(seeds[i]), difficulty=float(z['difficulties'][i]),
                transitions=int(end-start+1), clear=bool(clear[i]), timeout=bool(timeouts[i])))
        receipt = dict(physics_hash=str(z['physics_hash']), per_episode=episodes,
                       clears=int(clear.sum()), timeouts=int(timeouts.sum()),
                       collisions=int((~clear & ~timeouts).sum()), first_seed=int(z['seeds'][0]), last_seed=int(z['seeds'][-1]),
                       episodes=len(z['seeds']), transitions=len(bank.actions), episodes_per_band=[32]*3,
                       archive=str(path), bytes=path.stat().st_size, transition_hash=bank.bank_hash)
    sha = subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip()
    with edit(root) as nodes:
        node(nodes, 'sim_v2', None, 'sim_commit', 'sim', 'Native v2 fixed-scale simulation.',
             git_sha=sha, obs_schema_hash=OBS_SCHEMA_HASH, status='frozen', delta_from_parent={'git_sha': sha})
        node(nodes, 'demo_96', 'sim_v2', 'demo_bank', 'data', 'Supply three matched witness bands.',
             bank_hash=file_hash(path), bank_receipt=receipt, status='frozen',
             delta_from_parent={'external_bank': str(path), 'sha256': file_hash(path)})
        for key, (axis, hypothesis, changes) in ARMS.items():
            if key.startswith('swap_'):
                branch(nodes, key, 'A_ref_s0', axis, hypothesis, changes)
            else:
                config = changed(BASE, changes)
                node(nodes, key, 'demo_96', 'baseline_run', axis, hypothesis, config,
                     inference_hash=inference(config), status='ready_for_ilab')
