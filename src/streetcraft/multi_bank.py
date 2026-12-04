"""Larger validated training corpora without changing the guarded SAC interface."""
import numpy as np
from streetcraft.sac_rlpd import StratifiedDemoBank

def load_many(paths, reward_config=None, steer_rate_cost=0.):
    """Validate each original shard, then sample equal band/episode quotas across it."""
    cls=StratifiedDemoBank
    if not paths:
        raise ValueError('No demonstration shards')
    banks, lengths, difficulties, seen = [], [], [], set()
    for path in paths:
        bank = cls.load(path, reward_config)
        with np.load(path, allow_pickle=False) as z:
            seeds = set(map(int,z['seeds']))
            if seen & seeds:
                raise ValueError('Overlapping training demonstration seeds')
            seen |= seeds
            lens = z['episode_lengths']; bands = z['difficulties']
            if steer_rate_cost:
                previous = np.r_[0.,bank.actions[:-1,0]].copy()
                previous[np.r_[0,np.cumsum(lens)[:-1]]] = 0.
                rewards = bank.rewards-steer_rate_cost*(bank.actions[:,0]-previous)[:,None]**2
                bank = cls(bank.observations,bank.actions,rewards,bank.next_observations,bank.bootstrap_masks,lens,bands)
            lengths.extend(lens); difficulties.extend(bands)
        banks.append(bank)
    if len(banks)==1:
        return banks[0]
    arrays = {k:np.concatenate([getattr(b,k) for b in banks]) for k in
              ('observations','actions','rewards','next_observations','bootstrap_masks')}
    return cls(**arrays,episode_lengths=lengths,difficulties=difficulties)
