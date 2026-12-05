from copy import deepcopy
from pathlib import Path
import json
import tempfile
import unittest
import numpy as np
import torch
from streetcraft.bc_fresh_resume import CONTRACT, objective, restore, save_actual_state
from streetcraft.geometry_lateral_bc import GeometryLateralBC, FORMAT
from streetcraft.exp_graph import physics_hash, file_hash
from streetcraft.v2_contract import OBS_DIM, OBS_SCHEMA_HASH
from streetcraft.target_control import contract_hash

class FreshAdamTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.model = GeometryLateralBC([-.8, .8], hidden_sizes=(8, 8), geometry_hidden=4)
        self.donor = deepcopy(self.model).requires_grad_(False).eval()
        self.x = torch.randn(256, OBS_DIM)
        self.y = torch.zeros(256, 2)
        self.y[:, 0] = .8
        self.y[:, 1] = .5

    def test_fresh_old_only_is_exact_fixedpoint(self):
        before = deepcopy(self.model.state_dict())
        opt = torch.optim.Adam(self.model.parameters(), lr=1e-5)
        for _ in range(4):
            opt.zero_grad()
            loss, _ = objective(self.model, self.donor, self.x, self.y, 'fixedpoint', .1178)
            self.assertEqual(float(loss), 0.)
            loss.backward()
            self.assertTrue(all(p.grad is not None and torch.count_nonzero(p.grad) == 0 for p in self.model.parameters()))
            opt.step()
        self.assertTrue(all(torch.equal(v, self.model.state_dict()[k]) for k, v in before.items()))

    def test_nonzero_inherited_moments_can_break_zero_loss_fixedpoint(self):
        opt = torch.optim.Adam(self.model.parameters(), lr=1e-5)
        loss, _ = objective(self.model, self.donor, self.x, self.y, 'fresh_teacher', .1178)
        loss.backward(); opt.step(); opt.zero_grad()
        donor = deepcopy(self.model).requires_grad_(False)
        before = deepcopy(self.model.state_dict())
        loss, _ = objective(self.model, donor, self.x, self.y, 'fixedpoint', .1178)
        self.assertEqual(float(loss), 0.)
        loss.backward(); opt.step()
        self.assertTrue(any(not torch.equal(v, self.model.state_dict()[k]) for k, v in before.items()))

    def test_certified_slice_produces_nonzero_learning_signal(self):
        loss, metrics = objective(self.model, self.donor, self.x, self.y, 'retention', .1178)
        self.assertEqual(float(metrics['logit_retention']), 0.)
        self.assertGreater(float(loss), 0.)
        loss.backward()
        self.assertTrue(any(p.grad is not None and torch.count_nonzero(p.grad) > 0 for p in self.model.parameters()))

    def test_new_contract_roundtrip_separates_bc_and_optimizer_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            opt = torch.optim.Adam(self.model.parameters(), lr=1e-5)
            loss, _ = objective(self.model, self.donor, self.x, self.y, 'fresh_teacher', .1178)
            loss.backward(); opt.step()
            rng, anchors, new = [np.random.default_rng(k) for k in range(3)]
            metadata = dict(model_format=FORMAT, physics_hash=physics_hash(), obs_schema_hash=OBS_SCHEMA_HASH, internal_target_contract=contract_hash('main'), bc_updates=10001, optimizer_steps=1, optimizer_contract=CONTRACT)
            self.model.save(home/'model.pt', metadata)
            save_actual_state(home, self.model, opt, rng, anchors, new, 10001, 1)
            metadata.update(model_sha256=file_hash(home/'model.pt'), optimizer_rng_sha256=file_hash(home/'optimizer-rng.pt'))
            (home/'receipt.json').write_text(json.dumps(metadata))
            loaded, restored, *rest = restore(home, metadata['model_sha256'], file_hash(home/'numpy-rng.json'), 'cpu')
            self.assertTrue(all(torch.equal(v, loaded.state_dict()[k]) for k, v in self.model.state_dict().items()))
            self.assertTrue(all(int(v['step']) == 1 for v in restored.state.values()))
            self.assertEqual(rest[-1]['bc_updates'], 10001)
            state = torch.load(home/'optimizer-rng.pt', weights_only=False)
            state['parameter_names'].reverse()
            torch.save(state, home/'optimizer-rng.pt')
            metadata['optimizer_rng_sha256'] = file_hash(home/'optimizer-rng.pt')
            (home/'receipt.json').write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, 'named parameter'):
                restore(home, metadata['model_sha256'], file_hash(home/'numpy-rng.json'), 'cpu')
