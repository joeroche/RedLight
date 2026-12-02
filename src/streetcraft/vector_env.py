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
