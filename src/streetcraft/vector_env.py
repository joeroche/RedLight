"""SAC observation normalization for replay storage."""
import numpy as np
from stable_baselines3.common.vec_env import VecNormalize


class ReplayVecNormalize(VecNormalize):
    """Clip policy inputs but preserve the terminal state SAC converts back to raw units."""

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        self.old_obs, self.old_reward = obs, rewards
        if self.training and self.norm_obs:
            if isinstance(obs, dict):
                for key, rms in self.obs_rms.items():
                    rms.update(obs[key])
            else:
                self.obs_rms.update(obs)
        obs = self.normalize_obs(obs)
        if self.training:
            self._update_reward(rewards)
        rewards = self.normalize_reward(rewards)
        if self.norm_obs:
            for done, info in zip(dones, infos):
                terminal = info.get("terminal_observation")
                if not done or terminal is None:
                    continue
                if isinstance(terminal, dict):
                    info["terminal_observation"] = {
                        **terminal,
                        **{key: (terminal[key] - rms.mean) / np.sqrt(rms.var + self.epsilon)
                           for key, rms in self.obs_rms.items()},
                    }
                else:
                    rms = self.obs_rms
                    info["terminal_observation"] = (terminal - rms.mean) / np.sqrt(rms.var + self.epsilon)
        self.returns[dones] = 0  # HARD LIMIT: auto-reset starts each new episode with no accumulated return.
        return obs, rewards, dones, infos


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
