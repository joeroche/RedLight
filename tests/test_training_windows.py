"""Windows checkpoint save/resume and file-lock regressions."""
import tempfile
import hashlib
import json
import unittest
import os
import threading
from unittest.mock import Mock, patch
from pathlib import Path
import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from streetcraft import rewards
from streetcraft.train_ppo_windows import TimedSAC, atomic_checkpoint, load_checkpoint, make_env_fn, make_vec_env, evaluate_policy, source_digest
from streetcraft.train_ppo_windows import _retry_windows_io, train


class WindowsTrainingHarnessTests(unittest.TestCase):
    def test_retry_stops_and_propagates_unrelated_errors(self):
        locked = PermissionError(13, 'locked')
        locked.winerror = 32
        operation = Mock(side_effect=locked, __name__='rename')
        with self.assertRaises(PermissionError) as caught:
            _retry_windows_io(operation, timeout=0)
        self.assertEqual(operation.call_count, 1)
        self.assertIn('retry limit', caught.exception.__notes__[0])
        operation = Mock(side_effect=FileNotFoundError('missing'))
        with self.assertRaises(FileNotFoundError):
            _retry_windows_io(operation)
        self.assertEqual(operation.call_count, 1)

    def test_retry_transient_windows_errors(self):
        for winerror in (5, 32, 33):
            with self.subTest(winerror=winerror):
                locked = PermissionError(13, 'locked')
                locked.winerror = winerror
                operation = Mock(side_effect=[locked, None])
                with patch('streetcraft.train_ppo_windows.time.sleep'):
                    _retry_windows_io(operation)
                self.assertEqual(operation.call_count, 2)

    @unittest.skipUnless(os.name == 'nt', 'requires a native Windows directory handle')
    def test_directory_rename_retries_real_windows_lock(self):
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD,
            wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD,
            wintypes.HANDLE]
        kernel.CreateFileW.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.restype = wintypes.BOOL
        with tempfile.TemporaryDirectory() as folder:
            pending, target = Path(folder)/'step.pending', Path(folder)/'step'
            pending.mkdir()
            (pending/'data').write_bytes(b'complete checkpoint')
            # An open child file without FILE_SHARE_DELETE blocks directory moves.
            handle = kernel.CreateFileW(str(pending/'data'), 0x80000000, 3,
                                        None, 3, 0x80, None)
            if handle == ctypes.c_void_p(-1).value:
                raise ctypes.WinError(ctypes.get_last_error())
            timer = None
            try:
                with self.assertRaises(PermissionError):
                    _retry_windows_io(os.rename, pending, target, timeout=0)
                self.assertEqual((pending/'data').read_bytes(), b'complete checkpoint')
                self.assertFalse(target.exists())
                timer = threading.Timer(0.2, kernel.CloseHandle, args=(handle,))
                timer.start()
                _retry_windows_io(os.rename, pending, target)
                self.assertFalse(pending.exists())
                self.assertEqual((target/'data').read_bytes(), b'complete checkpoint')
            finally:
                if timer is None:
                    kernel.CloseHandle(handle)
                else:
                    timer.join()

    def test_existing_checkpoint_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Mock(num_timesteps=16)
            target = Path(folder)/'step_16'
            target.mkdir()
            (target/'sentinel').write_text('original')
            with self.assertRaises(FileExistsError):
                atomic_checkpoint(model, Mock(), Path(folder), dict(algo='sac'))
            self.assertEqual((target/'sentinel').read_text(), 'original')
            model.save.assert_not_called()

    def test_training_callback_saves_and_resumes(self):
        import argparse
        with tempfile.TemporaryDirectory() as folder:
            args = argparse.Namespace(algo='sac', timesteps=16, seed=7,
                device='cpu', n_envs=2, gradient_steps=2, threads=1,
                batch_size=8, buffer_size=64, learning_starts=4, lr=3e-4,
                eval_freq=8, out_dir=Path(folder), resume=None)
            # Keep the real evaluator, but shorten the seed list for this smoke run.
            def short_evaluation(model, norm, seeds):
                return evaluate_policy(model, norm, seeds[:1])
            with patch('streetcraft.train_ppo_windows.evaluate_policy',
                       side_effect=short_evaluation):
                train(args)
                args.resume = Path(folder)/'step_16'
                args.timesteps = 24
                train(args)
            self.assertTrue((Path(folder)/'step_24'/'manifest.json').exists())
            self.assertEqual((Path(folder)/'latest').read_text(), 'step_24')
            status = json.loads((Path(folder)/'status.json').read_text())
            self.assertEqual((status['status'], status['timesteps']), ('complete', 24))
            history = json.loads((Path(folder)/'eval_history.json').read_text())
            self.assertEqual([row['timesteps'] for row in history], [0, 8, 16, 24])

    def test_checkpoint_rejects_different_reward_version(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            metadata = path/'metadata.json'
            metadata.write_text(json.dumps(dict(
                reward_version=rewards.ACTIVE_REWARD_VERSION + 1,
                source_digest=source_digest(),
            )))
            (path/'manifest.json').write_text(json.dumps({
                metadata.name: hashlib.sha256(metadata.read_bytes()).hexdigest(),
            }))
            with self.assertRaisesRegex(ValueError, 'source/reward version mismatch'):
                load_checkpoint(path)

    def test_atomic_resume_preserves_next_transition_and_replay(self):
        torch.set_num_threads(1)  # ASSUMPTION: small test MLP uses one thread to avoid thread-pool overhead.
        norm = VecNormalize(DummyVecEnv([make_env_fn(seed=7)]), norm_reward=False)  # ASSUMPTION: fixed regression seed.
        resumed = None
        try:
            model = TimedSAC('MlpPolicy', norm, learning_starts=8, buffer_size=128, batch_size=16, gradient_steps=2,  # ASSUMPTION: tiny replay exercises real SAC quickly.
                policy_kwargs={'net_arch':[32,32]}, seed=7, device='cpu')  # ASSUMPTION: test architecture, not smoke configuration.
            model.learn(16)  # ASSUMPTION: collect and update before snapshot.
            with tempfile.TemporaryDirectory() as folder:
                path = atomic_checkpoint(model,norm,Path(folder),dict(algo='sac'))
                self.assertEqual(json.loads((path/'metadata.json').read_text())['reward_version'], rewards.ACTIVE_REWARD_VERSION)
                self.assertEqual((Path(folder)/'latest').read_text(),path.name)
                (Path(folder)/'step_999.pending').mkdir()  # ASSUMPTION: simulate an unpublished interrupted writer.
                loaded,resumed = load_checkpoint(path,resume=True)
                self.assertEqual(loaded.num_timesteps,model.num_timesteps)
                self.assertEqual(loaded._n_updates,model._n_updates)
                self.assertEqual(loaded.replay_buffer.size(),model.replay_buffer.size())
                action = np.array([[0.2,-0.1]],dtype=np.float32)  # ASSUMPTION: one fixed control probes exact continuation.
                obs,rew,done,_ = norm.step(action)
                obs2,rew2,done2,_ = resumed.step(action)
                np.testing.assert_array_equal(obs,obs2)
                np.testing.assert_array_equal(rew,rew2)
                np.testing.assert_array_equal(done,done2)
                loaded._last_obs = obs2
                loaded._last_original_obs = resumed.get_original_obs()
                loaded._last_episode_starts = done2
                loaded.learn(8,reset_num_timesteps=False)  # ASSUMPTION: resume must perform further gradient work.
                self.assertEqual(loaded.num_timesteps,24)  # HARD LIMIT: sixteen saved plus eight resumed transitions.
                self.assertFalse(np.any(loaded.replay_buffer.timeouts))
                report = evaluate_policy(loaded,resumed,[1000,1001])  # ASSUMPTION: two different mode cases expose obsolete quadrant lookup.
                self.assertEqual(report['n_episodes'],2)  # HARD LIMIT: both supplied seeds must have receipts.
                self.assertIn('npc_crash_pairs',report['per_seed'][0])
                self.assertIn('collision_time_s',report['per_seed'][0])
                self.assertEqual(len(report['per_seed']),2)  # HARD LIMIT: no failed seed is dropped.
                (path/'metadata.json').write_text('{}')
                with self.assertRaisesRegex(ValueError,'checksum'):
                    load_checkpoint(path)
        finally:
            norm.close()
            if resumed is not None:
                resumed.close()


    def test_parallel_resume_and_latest_only_replay(self):
        torch.set_num_threads(1)  # ASSUMPTION: deterministic small-network regression on local CPU.
        for learning_starts in (8, 100):  # ASSUMPTION: cover learned actions and action-space RNG warm-up independently.
            norm = VecNormalize(make_vec_env(2, seed=7), norm_reward=False)  # ASSUMPTION: two spawned workers expose state ordering errors.
            resumed = None
            try:
                model = TimedSAC('MlpPolicy', norm, learning_starts=learning_starts, buffer_size=128, batch_size=16,
                    gradient_steps=2, policy_kwargs={'net_arch':[32,32]}, seed=7, device='cpu')  # ASSUMPTION: small replay and network exercise actual SAC cheaply.
                model.learn(16)  # ASSUMPTION: populate both worker slots before snapshot.
                with tempfile.TemporaryDirectory() as folder:
                    first = atomic_checkpoint(model, norm, Path(folder), dict(algo='sac'))
                    model.learn(16, reset_num_timesteps=False)  # ASSUMPTION: eight vector steps test stochastic continuation.
                    loaded, resumed = load_checkpoint(first, resume=True)
                    loaded.learn(16, reset_num_timesteps=False)
                    np.testing.assert_array_equal(model.replay_buffer.observations, loaded.replay_buffer.observations)
                    np.testing.assert_array_equal(model.replay_buffer.actions, loaded.replay_buffer.actions)
                    np.testing.assert_array_equal(model.replay_buffer.rewards, loaded.replay_buffer.rewards)
                    np.testing.assert_array_equal(norm.obs_rms.mean, resumed.obs_rms.mean)
                    for key, value in model.policy.state_dict().items():
                        torch.testing.assert_close(value, loaded.policy.state_dict()[key], rtol=0, atol=0)  # HARD LIMIT: same-host continuation must preserve every policy/target parameter.
                    latest = atomic_checkpoint(loaded, resumed, Path(folder), dict(algo='sac'))
                    self.assertFalse((first/'replay.pkl').exists())
                    self.assertTrue((latest/'replay.pkl').exists())
                    old_model, old_norm = load_checkpoint(first)
                    old_norm.close()
                    with self.assertRaisesRegex(ValueError, 'Replay retired'):
                        load_checkpoint(first, resume=True)
            finally:
                norm.close()
                if resumed is not None:
                    resumed.close()
