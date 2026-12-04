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


def make_v2_vec(config, run_seed=0, n_envs=1, cases=None, steer_rate_cost=0., hard_band_probability=0., parallel_cases=False, ego_randomization=False, prefix_curriculum=False, success_curriculum=False, lateral_pressure=False):
    """SB3 seeds VecEnv.reset with the algorithm seed. Keep episode seed ownership here."""
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    from streetcraft.env import UrbanStreetEnv

    base_env=UrbanStreetEnv
    if cases is None and ego_randomization:
        from streetcraft.ego_randomization import RandomizedEgoEnv
        base_env=RandomizedEgoEnv
    if cases is None and prefix_curriculum:
        from streetcraft.prefix_curriculum import PrefixCurriculumEnv
        if ego_randomization:
            class CombinedDomain(PrefixCurriculumEnv,RandomizedEgoEnv):pass
            base_env=CombinedDomain
        else:base_env=PrefixCurriculumEnv

    if cases is None and lateral_pressure:
        if ego_randomization or prefix_curriculum or success_curriculum:
            raise ValueError('Lateral pressure experiment requires an isolated training domain')
        from streetcraft.lateral_pressure import LateralPressureEnv
        base_env=LateralPressureEnv

    def factory(rank):
        class EpisodeStream(base_env):
            episode = 0

            def reset(self, *, seed=None, options=None):
                if cases is None:
                    # HARD LIMIT: why: isolate online data from every fixed suite; drop when: requirement changes.
                    key = np.random.SeedSequence([run_seed, rank, self.episode])
                    rng = np.random.default_rng(key)
                    scene_seed = int(rng.integers(10_000, 2**63 - 1))
                    difficulty = float(rng.uniform())
                    # ASSUMPTION: why: increase pressure encounters without excluding calm training; drop when: matched transfer regresses.
                    if hard_band_probability and rng.random() < hard_band_probability:
                        difficulty = float(rng.uniform(.65,1.))
                    if success_curriculum:
                        if not hasattr(self,'difficulty_curriculum'):
                            from streetcraft.success_curriculum import DifficultyCurriculum
                            self.difficulty_curriculum=DifficultyCurriculum()
                        difficulty*=self.difficulty_curriculum.cap
                else:
                    scene_seed, difficulty = cases[rank]
                self.previous_steer = 0.
                self.episode += 1
                return super().reset(seed=scene_seed, options=dict(difficulty=difficulty, record_trajectory=False))
            def step(self, action):
                obs,reward,term,trunc,info=super().step(action)
                info['training_difficulty']=float(self.difficulty)
                if cases is None and success_curriculum:
                    info['training_curriculum_cap']=self.difficulty_curriculum.cap
                    if term or trunc:
                        clean=info['goal_reached'] and info['total_harm']==0 and not info['contacts']
                        if self.difficulty_curriculum.observe(clean):
                            print(f'CURRICULUM_ADVANCE rank={rank} cap={self.difficulty_curriculum.cap} training_episode={self.episode}',flush=True)
                cost=steer_rate_cost*(float(action[0])-self.previous_steer)**2
                self.previous_steer=float(action[0])
                if steer_rate_cost:
                    info['reward_parts']['steer_rate']=-cost
                    self._return-=cost
                    info['episode_return']=self._return
                return obs,reward-cost,term,trunc,info
        return lambda: EpisodeStream(reward_config=config)

    if cases is not None:
        if not cases or any(not 6000 <= seed < 8000 for seed, _ in cases):
            raise ValueError("Fixed vector cases require validation or development seeds")
        n_envs = len(cases)
    factories = [factory(i) for i in range(n_envs)]
    if n_envs > 1 and (cases is None or parallel_cases):
        return SubprocVecEnv(factories, start_method="spawn")
    return DummyVecEnv(factories)
