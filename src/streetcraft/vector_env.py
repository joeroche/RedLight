"""Vectorize Sim v2 while keeping episode seed ownership in the environment."""
import numpy as np


def make_v2_vec(config, run_seed=0, n_envs=1, cases=None):
    """SB3 seeds VecEnv.reset with the algorithm seed. Keep episode seed ownership here."""
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    from streetcraft.env import UrbanStreetEnv

    def factory(rank):
        class EpisodeStream(UrbanStreetEnv):
            episode = 0

            def reset(self, *, seed=None, options=None):
                if cases is None:
                    # HARD LIMIT: why: isolate online data from every fixed suite; drop when: requirement changes.
                    key = np.random.SeedSequence([run_seed, rank, self.episode])
                    rng = np.random.default_rng(key)
                    scene_seed = int(rng.integers(10_000, 2**63 - 1))
                    difficulty = float(rng.uniform())
                else:
                    scene_seed, difficulty = cases[rank]
                self.episode += 1
                return super().reset(seed=scene_seed, options=dict(difficulty=difficulty, record_trajectory=False))
        return lambda: EpisodeStream(reward_config=config)

    if cases is not None:
        if not cases or any(not 6000 <= seed < 8000 for seed, _ in cases):
            raise ValueError("Fixed vector cases require validation or development seeds")
        n_envs = len(cases)
    factories = [factory(i) for i in range(n_envs)]
    if cases is None and n_envs > 1:
        return SubprocVecEnv(factories, start_method="spawn")
    return DummyVecEnv(factories)
