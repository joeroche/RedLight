"""Scoring regressions for nonterminal corridor excursions and post-goal diagnostics."""
import unittest
from types import SimpleNamespace
import numpy as np
from streetcraft.legacy.verify import rollout


class DiagnosticEnv:
    cfg = SimpleNamespace(max_episode_steps=3)
    traffic = SimpleNamespace(peds=[])
    data = SimpleNamespace(xpos=[])

    def reset(self, **kwargs):
        self.index = 0
        return np.zeros(2), {}

    def step(self, action):
        self.index += 1
        clear = self.index >= 2
        info = dict(goal_reached=clear, ego_collision=self.index == 3, oob=True,
                    terminal_reason='clear' if clear else 'active',
                    any_npc_crash=self.index == 3, npc_crash_pairs=[], phase=4,
                    ego_x=float(self.index), ego_y=1.8)
        return np.zeros(2), (1.0 if self.index < 3 else -8.0), clear, False, info


class VerifyScoreTests(unittest.TestCase):
    def test_soft_excursion_can_clear_and_post_goal_costs_do_not_change_return(self):
        policy = lambda obs, info: np.zeros(2)
        ordinary, _ = rollout(DiagnosticEnv(), policy, seed=0)
        diagnostic, _ = rollout(DiagnosticEnv(), policy, seed=0, full_horizon=True)
        self.assertTrue(ordinary['clear'])
        self.assertTrue(diagnostic['clear'])
        self.assertEqual(diagnostic['reason'], 'clear')
        self.assertEqual(ordinary['return_'], 2.0)
        self.assertEqual(diagnostic['return_'], ordinary['return_'])
        self.assertTrue(diagnostic['npc_crash'])
