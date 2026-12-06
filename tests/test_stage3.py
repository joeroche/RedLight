"""Stage 3 public seed, lineage, reward repricing and scheduler regression checks."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from streetcraft import ilab
from streetcraft.exp_graph import edit, node, read_graph
from streetcraft.sac_rlpd import reprice
from streetcraft.sweep import ARMS, BASE, branch, inference
from streetcraft.train_v2 import checkpoint, dump_rollouts, pointer
from streetcraft.v2_contract import RewardConfig
from streetcraft.vector_env import make_v2_vec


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

    def test_packed_gpu_jobs_keep_slots_and_test_every_submission(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'source.tar').write_bytes(b'source')
            graph = root/'graph'
            graph.mkdir()
            (graph/'demo_bank.npz').write_bytes(b'test bank')
            arms = [f'arm{i}' for i in range(5)]
            with edit(graph) as nodes:
                for arm in arms:
                    node(nodes,arm,None,'baseline_run','architecture','packing',BASE,
                         status='ready_for_ilab',bank_hash=ilab.file_hash(graph/'demo_bank.npz'))
            opts = dict(arms=arms,partition='unlimited',gpu='a4000',memory='12G',
                        walltime='24:00:00',python='python',arms_per_gpu=2,gpus_per_job=2)
            with patch.object(ilab,'command',side_effect=['','12345','','12346']) as command:
                accepted = ilab.submit(root,opts)
                self.assertEqual(accepted,{arm:'12345' if i<4 else '12346' for i,arm in enumerate(arms)})
                self.assertEqual(command.call_count,4)
                for index,call in enumerate(command.call_args_list):
                    args = call.args
                    self.assertIn('gpu:a4000:2',args)
                    self.assertIn('--test-only' if index%2==0 else '--parsable',args)
                    self.assertFalse({'-c','--cpus-per-task','--ntasks'} & set(args))
            rows = read_graph(graph)
            self.assertEqual([rows[a]['gpu_slot'] for a in arms],[0,1,0,1,0])
            self.assertEqual([rows[a]['packed_slot'] for a in arms],[0,1,2,3,0])

    def test_refresh_keeps_intentional_stop_reason_when_job_ends(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with edit(root/'graph') as nodes:
                for arm,status in [('retired','stopped_dominated'),('live','queued'),('done','complete')]:
                    node(nodes,arm,None,'baseline_run','architecture','refresh',BASE,
                         status=status,slurm_job_id='12345')
            with patch.object(ilab,'command',side_effect=['','12345|CANCELLED|rlab3','0 temporary']):
                result = ilab.refresh(root,dict(arms=['retired','live','done']))
            self.assertEqual(result['nodes']['retired']['status'],'stopped_dominated')
            self.assertEqual(result['nodes']['live']['status'],'failed')
            self.assertEqual(result['nodes']['done']['status'],'complete')

    def test_quota_and_sbatch_transport_with_temporary_graph(self):
        path = Path(__file__).resolve().parents[1]/'scripts/launch_ilab_sweep.py'
        spec = importlib.util.spec_from_file_location('launch',path)
        launch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(launch)
        self.assertEqual(launch.capacity('fs 20 100 120 0 0 0','fs'),(20480,102400))
        with self.assertRaises(ValueError):
            launch.capacity('fs 20 0 0 0 0 0','fs')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            graph = root/'graph'
            graph.mkdir()
            (root/'source.tar').write_bytes(b'source')
            (graph/'demo_bank.npz').write_bytes(b'test bank')
            with edit(graph) as nodes:
                node(nodes,'test_arm',None,'baseline_run','architecture','test',BASE,status='ready_for_ilab',
                     bank_hash=ilab.file_hash(graph/'demo_bank.npz'))
            opts = dict(arms=['test_arm'],partition='test',gpu='test_A6000',memory='16G',walltime='24:00:00',python='python')
            with patch.object(ilab,'command',side_effect=['','12345']) as mock:
                self.assertEqual(ilab.submit(root,opts),{'test_arm':'12345'})
                self.assertEqual(ilab.submit(root,opts),{'test_arm':'12345'})
                self.assertEqual(mock.call_count,2)
                args=mock.call_args.args
                self.assertNotIn('-c',args)
                self.assertFalse(any('--cpus-per-task' in a for a in args))
                self.assertIn('--parsable',args)
