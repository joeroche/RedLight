"""Wave 2 contracts exercised through the installed SB3 SAC implementation."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import gymnasium as gym
import numpy as np

from streetcraft.v2_contract import OBS_DIM

_HAS_RL = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("stable_baselines3") is not None
)

if _HAS_RL:
    from stable_baselines3 import SAC
    from stable_baselines3.common.buffers import ReplayBuffer
    from stable_baselines3.sac.policies import SACPolicy
    import torch
    from torch import nn

    from streetcraft import sac_rlpd
    from streetcraft.sac_rlpd import (
        CachedEntropyFloorMixin, LayerNormSACPolicy, MixedReplayBuffer,
        StratifiedDemoBank, compute_v2_inference_hash, score_action_fan,
    )
    from streetcraft.train_ppo import TimedSAC


class TinyEnv(gym.Env):
    """One-step episodes alternate termination and truncation, with distinct reset states."""

    def __init__(self, asymmetric=False):
        self.observation_space = gym.spaces.Box(-1, 1, (OBS_DIM,), np.float32)
        low, high = ([-2, 0], [4, 10]) if asymmetric else ([-1, -1], [1, 1])
        self.action_space = gym.spaces.Box(np.array(low, np.float32), np.array(high, np.float32))
        self.episode = 0
        self.applied = []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.episode += 1
        return np.full(OBS_DIM, -self.episode / 100, np.float32), {}

    def step(self, action):
        self.applied.append(action.copy())
        terminated = self.episode % 2 == 1
        return (np.full(OBS_DIM, self.episode / 100, np.float32),
                -float(self.episode), terminated, not terminated, {})


def model_for(env, *, demo_batch_size=64):
    return SAC(LayerNormSACPolicy, env, replay_buffer_class=MixedReplayBuffer,
               replay_buffer_kwargs={"demo_batch_size": demo_batch_size},
               policy_kwargs={"net_arch": [16, 12]}, batch_size=256, buffer_size=6,
               learning_starts=20, tau=0.25, gradient_steps=1, seed=31, device="cpu")


def demo_data():
    lengths = [1, 9, 1, 3, 1, 5, 2, 4, 2, 3]
    row = np.arange(sum(lengths), dtype=np.float32)[:, None]
    obs = np.repeat(row / 100, OBS_DIM, axis=1)
    return dict(observations=obs, actions=np.concatenate((row / 100, -row / 100), axis=1),
                rewards=100 + row, next_observations=obs + 0.5, bootstrap_masks=row % 2,
                episode_lengths=lengths, difficulties=[0, 1/3-.001, 1/3, 2/3-.001, 2/3, .8, .9, .95, 1, 1])


@unittest.skipUnless(_HAS_RL, "Requires [rl] extras: pip install 'RedLight[rl]'")
class ReplayContracts(unittest.TestCase):
    def test_wrap_exact_quota_alignment_and_next_batch_resume(self):
        env = TinyEnv(asymmetric=True)
        model = model_for(env)
        replay = model.replay_buffer
        self.assertIs(type(replay).add, ReplayBuffer.add)
        data = demo_data()
        bank = StratifiedDemoBank(**data)
        replay.attach_demo_bank(bank)
        original_hash = bank.bank_hash
        model.learn(13)
        self.assertTrue(replay.full)
        self.assertEqual(replay.pos, 1)
        self.assertEqual(bank.bank_hash, original_hash)
        self.assertEqual(StratifiedDemoBank(**data).bank_hash, original_hash)
        state = replay.get_sampler_state()
        batch = replay.sample(256)
        advanced = replay.sample(256)
        self.assertFalse(torch.equal(batch.rewards, advanced.rewards))
        replay.set_sampler_state(state)
        restored = replay.sample(256)
        for name, width in (("observations", 776), ("actions", 2), ("next_observations", 776),
                            ("rewards", 1), ("dones", 1)):
            tensor = getattr(batch, name)
            self.assertEqual(tensor.shape, (256, width))
            self.assertEqual(tensor.device, replay.device)
            self.assertEqual(tensor.dtype, torch.float32)
            self.assertTrue(torch.equal(tensor, getattr(restored, name)))
        self.assertIsNone(batch.discounts)
        self.assertIsNone(restored.discounts)

        episode = -batch.rewards[:192].numpy()
        self.assertEqual(set(episode.ravel()), set(range(8, 14)))
        for name, values in (("observations", -episode / 100), ("next_observations", episode / 100)):
            np.testing.assert_array_equal(getattr(batch, name)[:192], np.repeat(values, OBS_DIM, axis=1))
        np.testing.assert_array_equal(batch.dones[:192], episode % 2)
        physical = np.array(env.applied)[episode.ravel().astype(int) - 1]
        np.testing.assert_allclose(batch.actions[:192], model.policy.scale_action(physical), atol=2e-7)

        rows = batch.rewards[192:, 0].numpy().astype(int) - 100
        self.assertTrue(np.all((rows >= 0) & (rows < len(bank.rewards))))
        counts, _ = np.histogram(rows, bins=[0, 10, 14, 31])
        np.testing.assert_array_equal(counts, [22, 21, 21])
        for name in ("observations", "actions", "next_observations", "rewards"):
            np.testing.assert_array_equal(getattr(batch, name)[192:], data[name][rows])
        np.testing.assert_array_equal(batch.dones[192:], 1 - data["bootstrap_masks"][rows])

    def test_uniform_episode_then_transition_and_immutable_hash(self):
        data = demo_data()
        bank = StratifiedDemoBank(**data)
        np.random.seed(77)
        counts = np.bincount(np.concatenate([bank.sample_indices()[:16] for _ in range(4096)]),
                             minlength=len(bank.rewards))[:10]
        # The singleton episode gets half the draws. Each of the other nine rows gets 1/18.
        np.testing.assert_allclose(counts / counts.sum(), [0.5] + [0.5 / 9] * 9, atol=0.008)
        for name in ("observations", "actions", "next_observations", "bootstrap_masks", "rewards"):
            with self.subTest(field=name):
                array = getattr(bank, name)
                with self.assertRaises(ValueError):
                    array.setflags(write=True)
                changed = data[name].copy()
                changed[0, 0] = 1
                self.assertNotEqual(bank.bank_hash, StratifiedDemoBank(**(data | {name: changed})).bank_hash)
        data["rewards"][0, 0] = -17
        self.assertEqual(bank.rewards[0, 0], 100)
        data = demo_data()
        data["episode_lengths"][:2] = [9, 1]
        self.assertNotEqual(bank.bank_hash, StratifiedDemoBank(**data).bank_hash)

    def test_strata_boundaries_and_invalid_batches(self):
        data = demo_data()
        for i, name in enumerate(("low", "medium", "high")):
            with self.subTest(missing=name):
                difficulties = list(data["difficulties"])
                difficulties = [(.5 if i == 0 else .1) if sac_rlpd._stratum(d) == name else d for d in difficulties]
                with self.assertRaisesRegex(ValueError, name):
                    StratifiedDemoBank(**(data | {"difficulties": difficulties}))
        for difficulty in (-.1, 1.01, float('nan')):
            with self.subTest(difficulty=difficulty), self.assertRaisesRegex(ValueError, "No demo stratum"):
                StratifiedDemoBank(**(data | {"difficulties": [difficulty] + data["difficulties"][1:]}))
        replay = model_for(TinyEnv()).replay_buffer
        with self.assertRaisesRegex(ValueError, "Attach a demo bank"):
            replay.sample(256)
        replay.attach_demo_bank(StratifiedDemoBank(**data))
        with self.assertRaisesRegex(ValueError, "at least 64"):
            replay.sample(63)
        with self.assertRaisesRegex(AssertionError, "env=None"):
            replay.sample(256, env=object())

    def test_online_only_terminal_observations_and_bootstrap(self):
        env = TinyEnv()
        model = model_for(env, demo_batch_size=0)
        model.learn(2)
        replay = model.replay_buffer
        self.assertIsNone(replay.demo_bank)
        self.assertEqual(model.n_steps, 1)
        self.assertTrue(replay.handle_timeout_termination)
        self.assertFalse(replay.optimize_memory_usage)
        np.testing.assert_array_equal(replay.dones[:2, 0], [1, 1])
        np.testing.assert_array_equal(replay.timeouts[:2, 0], [0, 1])
        batch = replay.sample(64)
        episodes = -batch.rewards.numpy()
        self.assertEqual(set(episodes.ravel()), {1, 2})
        np.testing.assert_array_equal(batch.next_observations, np.repeat(episodes / 100, OBS_DIM, axis=1))
        np.testing.assert_array_equal(1 - batch.dones, episodes - 1)
        self.assertIsNone(batch.discounts)


@unittest.skipUnless(_HAS_RL, "Requires [rl] extras: pip install 'RedLight[rl]'")
class PolicyContracts(unittest.TestCase):
    def test_online_and_target_layernorm_registration_optimization_and_polyak(self):
        model = model_for(TinyEnv())
        model.replay_buffer.attach_demo_bank(StratifiedDemoBank(**demo_data()))
        critic, target, actor = model.critic, model.critic_target, model.actor
        self.assertFalse(any(isinstance(layer, nn.LayerNorm) for layer in actor.modules()))
        for net in (critic, target):
            for i, head in enumerate(net.q_networks):
                self.assertIs(getattr(net, f"qf{i}"), head)
                self.assertEqual(list(map(type, head)),
                                 [nn.Linear, nn.LayerNorm, nn.ReLU, nn.Linear, nn.LayerNorm, nn.ReLU, nn.Linear])
                for pos in (1, 4):
                    self.assertEqual(head[pos].normalized_shape, (head[pos - 1].out_features,))
                    self.assertIs(net.get_parameter(f"qf{i}.{pos}.weight"), head[pos].weight)

        def optimizer_ids(optimizer):
            return {id(p) for group in optimizer.param_groups for p in group["params"]}

        for module in (critic, actor):
            self.assertEqual(optimizer_ids(module.optimizer), {id(p) for p in module.parameters()})
        self.assertTrue(optimizer_ids(actor.optimizer).isdisjoint(optimizer_ids(critic.optimizer)))
        self.assertTrue({id(p) for p in target.parameters()}.isdisjoint(optimizer_ids(critic.optimizer)))
        weights = {name: layer.weight.clone().detach() for name, layer in target.named_modules()
                   if isinstance(layer, nn.LayerNorm)}
        self.assertEqual(len(weights), 4)
        model.learn(model.learning_starts + 1)
        self.assertEqual(model._n_updates, 1)
        for name, before in weights.items():
            with self.subTest(module=name):
                online = critic.get_submodule(name).weight.detach()
                updated = target.get_submodule(name).weight.detach()
                self.assertFalse(torch.equal(before, online))
                self.assertFalse(torch.equal(before, updated))
                torch.testing.assert_close(updated, (1 - model.tau) * before + model.tau * online,
                                           rtol=0, atol=2e-7)

    def test_save_load_without_bank_and_physical_action_fan(self):
        for asymmetric in (False, True):
            with self.subTest(asymmetric=asymmetric), tempfile.TemporaryDirectory() as tmp:
                env = TinyEnv(asymmetric)
                model = model_for(env)
                model.replay_buffer.attach_demo_bank(StratifiedDemoBank(**demo_data()))
                model.learn(model.learning_starts + 1)
                low, high = env.action_space.low, env.action_space.high
                fractions = np.array([[1, 0], [0.75, 0.2], [0, 1], [0.25, 0.6]], dtype=np.float32)
                actions = low + (high - low) * fractions
                obs = np.linspace(-1, 1, OBS_DIM, dtype=np.float32)
                state, _ = model.policy.obs_to_tensor(obs)
                with torch.inference_mode():
                    qs = np.array([[q.item() for q in model.critic(state, torch.from_numpy(2 * p[None] - 1))]
                                   for p in fractions])
                expected = score_action_fan(model, obs, actions)
                np.testing.assert_allclose(expected, qs.min(axis=1), atol=3e-7, rtol=1e-5)
                self.assertEqual(expected.shape, (len(actions),))
                self.assertEqual(expected.dtype, np.float32)

                path = Path(tmp) / "model.zip"
                with patch.object(StratifiedDemoBank, "__reduce_ex__", side_effect=AssertionError("bank pickled")):
                    model.save(path)
                del model
                loaded = SAC.load(path, env=None, device="cpu")
                self.assertIsNone(loaded.env)
                self.assertIsNone(loaded.replay_buffer.demo_bank)
                with torch.inference_mode():
                    restored = np.array([[q.item() for q in loaded.critic(state, torch.from_numpy(2 * p[None] - 1))]
                                         for p in fractions])
                np.testing.assert_array_equal(qs, restored)
                np.testing.assert_array_equal(expected, score_action_fan(loaded, obs, actions))
                for invalid in ([], [[0]], [[np.nan, 0]], [[np.inf, 0]], [high + 1], [low - 1]):
                    with self.assertRaises(ValueError):
                        score_action_fan(loaded, obs, invalid)
                for invalid_obs in (obs[:-1], obs[None], np.full_like(obs, np.nan),
                                    obs.astype(complex) + 1j, np.full(OBS_DIM, 1e300)):
                    with self.assertRaises(ValueError):
                        score_action_fan(loaded, invalid_obs, actions)

    def test_cached_entropy_floor_in_optimizer_hook(self):
        class CachedTimedSAC(CachedEntropyFloorMixin, TimedSAC):
            pass

        model = CachedTimedSAC(LayerNormSACPolicy, TinyEnv(), buffer_size=2, device="cpu",
                               policy_kwargs={"net_arch": [8]}, ent_coef="auto_0.01",
                               ent_coef_min=1.00000001, ent_coef_min_end=2.0)
        floor = model._entropy_log_floor
        self.assertEqual(floor.device, model.log_ent_coef.device)
        self.assertEqual(floor.dtype, model.log_ent_coef.dtype)
        self.assertGreaterEqual(floor.exp().item(), model.ent_coef_min)
        model.log_ent_coef.grad = torch.ones_like(model.log_ent_coef)
        model.ent_coef_optimizer.step()
        self.assertIs(model._entropy_log_floor, floor)
        self.assertTrue(torch.equal(model.log_ent_coef.detach(), floor.reshape_as(model.log_ent_coef)))
        model._current_progress_remaining = 0
        model.ent_coef_optimizer.step()
        self.assertGreaterEqual(model.log_ent_coef.exp().item(), 2.0)

    def test_inference_hash_core_scope(self):
        original = compute_v2_inference_hash()
        self.assertRegex(original, r"^[0-9a-f]{64}$")
        self.assertEqual(original, compute_v2_inference_hash(action_space=TinyEnv().action_space))
        self.assertNotEqual(original, compute_v2_inference_hash(action_space=TinyEnv(True).action_space))
        self.assertNotEqual(original, compute_v2_inference_hash(policy_class=SACPolicy))
        with patch.object(sac_rlpd, "OBS_SCHEMA_HASH", "changed"):
            self.assertNotEqual(original, compute_v2_inference_hash())
        with tempfile.TemporaryDirectory() as tmp, patch.object(sac_rlpd, "__file__", str(Path(tmp) / "sac_rlpd.py")):
            files = [Path(tmp) / f for f in ("v2_contract.py", "env.py", "actors.py", "scene_builder.py", "sac_rlpd.py")]
            for path in files:
                path.write_bytes(b"original")
            base = compute_v2_inference_hash()
            for path in files:
                path.write_bytes(b"changed")
                self.assertNotEqual(base, compute_v2_inference_hash())
                path.write_bytes(b"original")
            (Path(tmp) / "video.py").write_bytes(b"new cinema edit")
            self.assertEqual(base, compute_v2_inference_hash())


if __name__ == "__main__":
    unittest.main()
