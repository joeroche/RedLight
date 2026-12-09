"""Stage 3 public seed, lineage, reward repricing and checkpoint regression checks."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from streetcraft.v2_contract import RewardConfig

_HAS_RL = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("stable_baselines3") is not None
)

if _HAS_RL:
    from streetcraft.exp_graph import edit, node, read_graph
    from streetcraft.sac_rlpd import reprice
    from streetcraft.sweep import ARMS, BASE, branch, inference
    from streetcraft.train_v2 import checkpoint, dump_rollouts, pointer, train_standalone
    from streetcraft.vector_env import make_v2_vec


@unittest.skipUnless(_HAS_RL, "Requires [rl] extras: pip install 'RedLight[rl]'")
class Stage3Tests(unittest.TestCase):
    def test_sb3_algorithm_seed_and_auto_reset_cannot_escape_train_split(self):
        env = make_v2_vec(RewardConfig(), run_seed=1)
        self.addCleanup(env.close)
        env.seed(0)
        first = env.reset().copy()
        first_seed = env.get_attr('episode_seed')[0]
        self.assertGreaterEqual(first_seed, 10000)
        self.assertEqual(first.shape, (1, 776))
        env.env_method('__setattr__', 'steps', 1199)
        _, _, done, _ = env.step(np.array([[0, 0]]))
        self.assertTrue(done[0])
        self.assertGreaterEqual(env.get_attr('episode_seed')[0], 10000)
        self.assertNotEqual(first_seed, env.get_attr('episode_seed')[0])
        self.assertIsNone(env.get_attr('recorder')[0])
        fixed = make_v2_vec(RewardConfig(), cases=[(6000,.2),(6001,.7)])
        self.addCleanup(fixed.close)
        fixed.seed(1)
        fixed.reset()
        self.assertEqual(fixed.get_attr('episode_seed'), [6000,6001])
        with self.assertRaisesRegex(ValueError, '7000'):
            dump_rollouts(None,None,None,[8000],[.2],'cpu')

    def test_swaps_branch_from_reference_and_preserve_bank(self):
        with tempfile.TemporaryDirectory() as tmp:
            with edit(tmp) as nodes:
                node(nodes,'ref',None,'baseline_run','architecture','Reference',BASE,bank_hash='frozen')
                for key,(axis,hyp,delta) in ARMS.items():
                    child = branch(nodes,key,'ref',axis,hyp,delta)
                    self.assertEqual(child['bank_hash'],'frozen')
                    self.assertEqual(child['parent_id'],'ref')
                    self.assertEqual(set(child['delta_from_parent']),set(delta))
                    self.assertEqual(child['eval_metrics'],{})
                    if axis in ('legality','harm'):
                        self.assertNotEqual(child['inference_hash'], inference(BASE))
            before = read_graph(tmp)
            with self.assertRaisesRegex(ValueError, 'Cycle'):
                with edit(tmp) as nodes:
                    nodes['ref']['parent_id'] = 'ref'
            self.assertEqual(before, read_graph(tmp))
            self.assertIn('flowchart LR',(Path(tmp)/'GRAPH.md').read_text())

    def test_reward_repricing_counts_substeps_and_first_contacts(self):
        z = dict(features=np.array([[10., 0, .2, .4],[1.,1,0,0]]),
                 follow=np.array([[0,1.,10.,2.],[1,50.,10.,11.]]),
                 oncoming=np.array([[0,3.],[1,.1]]), impacts=np.array([[0,0,1,4.],[1,0,0,1.]]), physics_dt=.002)
        cfg = RewardConfig(vru_k=4.,bumper_cost_per_second=.5)
        result = reprice(z,cfg).ravel()
        first = (10*cfg.progress_reward_per_meter - .2*cfg.sidewalk_cost_per_second - .4*cfg.junction_stall_cost_per_second
                 - .002*(cfg.following_cost_per_second+.5) - cfg.vru_B - 16.
                 - .002*cfg.oncoming_cost_per_second*(1+min(cfg.oncoming_escalation_max,max(0,3.-cfg.oncoming_grace_seconds))))
        second = cfg.progress_reward_per_meter + cfg.clear_reward - 4. - .002*cfg.oncoming_cost_per_second
        np.testing.assert_allclose(result,[first,second],rtol=1e-6)

    def test_reward_repricing_supports_all_five_contact_tiers(self):
        z = dict(
            features=np.zeros((5, 4), dtype=np.float32),
            follow=np.empty((0, 4), dtype=np.float32),
            oncoming=np.empty((0, 2), dtype=np.float32),
            impacts=np.array([[0, 0, 1, 1.], [1, 1, 1, 1.], [2, 2, 1, 1.], [3, 3, 1, 2.], [4, 4, 1, 2.]]),
            physics_dt=.002,
        )
        cfg = RewardConfig()
        result = reprice(z, cfg).ravel()
        expected = -np.array([
            cfg.vru_B + cfg.vru_k,
            cfg.vehicle_B + cfg.vehicle_k,
            cfg.property_B + cfg.property_k,
            cfg.goose_B + 2. * cfg.goose_k,
            cfg.goose_B + 2. * cfg.goose_k,
        ], dtype=np.float32)
        np.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_standalone_training_saves_checkpoints_without_graph(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'run'
            train_standalone(out, {'timesteps': 8, 'learning_starts': 2, 'n_envs': 2,
                                   'buffer_size': 16, 'batch_size': 4, 'eval_seeds_per_band': 1})
            self.assertTrue((out / 'latest' / 'metadata.json').is_file())
            self.assertTrue((out / 'best_val' / 'model.zip').is_file())

    def test_interrupted_checkpoint_preserves_published_milestones(self):
        class Writer:
            fail = False

            def save(self, path):
                path.write_bytes(b'weights')
                if self.fail:
                    raise OSError('interrupted model save')

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            model = Writer()
            first = checkpoint(model, out, '400k', {})
            pointer(out, 'latest', first)
            pointer(out, 'best_val', first)
            model.fail = True
            with self.assertRaisesRegex(OSError, 'interrupted model save'):
                checkpoint(model, out, '750k', {})
            self.assertFalse((out/'750k').exists())
            self.assertEqual((out/'latest').resolve(), first.resolve())
            model.fail = False
            for step in ('750k', '1M'):
                pointer(out, 'latest', checkpoint(model, out, step, {}))
            self.assertEqual((out/'latest').resolve(), (out/'1M').resolve())
            self.assertEqual((out/'best_val').resolve(), first.resolve())
            self.assertEqual(len(list(out.rglob('model.zip'))), 3)
