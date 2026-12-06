"""Pass 5 terminal observation and replay regression."""
import unittest

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv

from streetcraft.train_ppo import TimedSAC
from streetcraft.vector_env import ReplayVecNormalize


class TimeoutEnv(gym.Env):
    observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(2,), dtype=np.float32)  # ASSUMPTION: two coordinates cover both clip signs.
    action_space = gym.spaces.Box(-1, 1, shape=(1,), dtype=np.float32)  # ASSUMPTION: one continuous action suffices to exercise SAC.
    terminal = np.array([120.0, -80.0], dtype=np.float32)  # ASSUMPTION: both terminal coordinates exceed the normal clip after reset statistics.

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros_like(self.terminal), {}

    def step(self, action):
        return self.terminal.copy(), 0.0, False, True, {}  # HARD LIMIT: an immediate timeout isolates the terminal-state path.


class Pass5Tests(unittest.TestCase):
    def test_timeout_terminal_round_trip_and_real_sac_replay(self):
        torch.set_num_threads(1)  # ASSUMPTION: one CPU thread bounds the small regression cost.
        norm = ReplayVecNormalize(DummyVecEnv([TimeoutEnv]), norm_reward=False)
        try:
            norm.reset()
            obs, _, dones, infos = norm.step(np.zeros((1, 1)))  # HARD LIMIT: one environment with one action component.
            self.assertTrue(dones[0])
            self.assertTrue(infos[0]["TimeLimit.truncated"])
            np.testing.assert_array_equal(obs[0], np.zeros_like(TimeoutEnv.terminal))
            terminal = infos[0]["terminal_observation"]
            self.assertTrue(np.all(np.abs(terminal) > norm.clip_obs))
            np.testing.assert_array_equal(norm.unnormalize_obs(terminal).astype(np.float32), TimeoutEnv.terminal)
            self.assertTrue(np.all(np.abs(norm.normalize_obs(TimeoutEnv.terminal)) <= norm.clip_obs))

            model = TimedSAC("MlpPolicy", norm, learning_starts=2, buffer_size=2)  # ASSUMPTION: test only a single replay write before any updates.
            model.learn(1)  # HARD LIMIT: one timeout transition suffices to reach SAC's actual replay store.
            np.testing.assert_array_equal(model.replay_buffer.next_observations[0, 0], TimeoutEnv.terminal)
            self.assertTrue(model.replay_buffer.timeouts[0, 0])
        finally:
            norm.close()
