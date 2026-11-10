import unittest

import numpy as np
import torch

from crosswalk.data import SceneConfig, constant_velocity, dataset, sample_track
from crosswalk.model import PedestrianPredictor, displacement_metrics, mixture_nll


class DataTests(unittest.TestCase):
    def test_reproducibility_and_split_separation(self):
        a = sample_track(42, "train", 0)
        b = sample_track(42, "train", 0)
        c = sample_track(42, "test", 0)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
        self.assertNotEqual(a[2]["scenario_id"], c[2]["scenario_id"])
        self.assertFalse(np.array_equal(a[0], c[0]))

    def test_observation_contract(self):
        x, y, audit = dataset(7, "train", 5)
        self.assertEqual(x.shape, (5, 20, 2))
        self.assertEqual(y.shape, (5, 30, 2))
        self.assertTrue(np.isfinite(x).all() and np.isfinite(y).all())
        self.assertTrue(all(a["observation_end_sec"] == 0 for a in audit))
        # Targets and behavior labels are returned separately, never concatenated.
        self.assertEqual(x.dtype, np.float32)

    def test_constant_velocity_units(self):
        dt = 0.2
        history = np.column_stack([np.arange(20) * dt * 1.5, np.zeros(20)])[None]
        result = constant_velocity(history, 10, dt)
        self.assertAlmostEqual(result[0, -1, 0], history[0, -1, 0] + 3.0)
        self.assertAlmostEqual(result[0, -1, 1], 0)

    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            SceneConfig(history=1)
        with self.assertRaises(ValueError):
            sample_track(0, "unknown", 0)


class ModelTests(unittest.TestCase):
    def test_finite_training_gradients(self):
        torch.manual_seed(1)
        x, y, _ = dataset(5, "train", 8)
        model = PedestrianPredictor()
        means, logits, scales = model(torch.from_numpy(x))
        self.assertEqual(means.shape, (8, 4, 30, 2))
        self.assertEqual(logits.shape, (8, 4))
        loss = mixture_nll(means, logits, scales, torch.from_numpy(y))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters()))

    def test_mode_permutation_does_not_change_likelihood(self):
        means = torch.zeros(3, 4, 5, 2)
        logits = torch.randn(3, 4)
        scales = torch.ones(3, 4)
        target = torch.ones(3, 5, 2)
        order = [2, 0, 3, 1]
        torch.testing.assert_close(mixture_nll(means, logits, scales, target),
                                   mixture_nll(means[:, order], logits[:, order],
                                               scales[:, order], target))

    def test_oracle_score_does_not_choose_deployment_mode(self):
        means = torch.tensor([[[[0., 0.]], [[10., 0.]]]])
        scores = displacement_metrics(means, torch.tensor([[0., 2.]]), torch.zeros(1, 1, 2))
        self.assertEqual(scores["top1_ade_m"], 10.)
        self.assertEqual(scores["oracle_minade_m"], 0.)


if __name__ == "__main__":
    unittest.main()
