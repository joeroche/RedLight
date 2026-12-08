"""Public physics, geometry, recording, and effective reward contract regressions."""
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mujoco
import numpy as np
from streetcraft import v2p1_contract as c
from streetcraft.v2p1_env import UrbanStreetV2p1Env
from streetcraft.v2p1_legality import SignalEntryTracker
from streetcraft.v2p1_unified import UnifiedDifficultyV2p1Env
from streetcraft.v2p2_triage import TriageRainV2p2Env


class LegalityContractTests(unittest.TestCase):
    def make(self, cls=UnifiedDifficultyV2p1Env, **kwargs):
        env = cls(**kwargs)
        self.addCleanup(env.close)
        env.reset(seed=6000, options={'scenario': 'dad_kid_dartout'})
        return env

    def pose(self, w, x, y=-1.8, yaw=0., speed=0.):
        e = w.env
        e.actors.cars['ego'].reset_state(e.model, e.data, x, y, yaw, speed)
        mujoco.mj_forward(e.model, e.data)

    def phase(self, w, color):
        e = w.env
        t = {'green': 0., 'amber': e.actors._signal_durations[0]+.1,
             'red': sum(e.actors._signal_durations[:3])+.1}[color]
        e.data.time = t
        e.actors._set_signals(t)

    def crossing(self, w, color):
        self.phase(w, color)
        self.pose(w, 21.7)
        w.env.signal_entries.sync()
        self.pose(w, 22.1)
        w.env.signal_entries.inspect()

    def test_compiled_stopbar_and_yawed_hull_support(self):
        w = self.make()
        t = w.env.signal_entries
        self.assertEqual(len(t.lines), 4)
        east = next(r for r in t.lines if r['name'] == 'E')
        self.assertAlmostEqual(east['line'], 24.18)
        self.assertAlmostEqual(east['lateral_low'], -3.52)
        self.assertAlmostEqual(east['lateral_high'], -.08)
        self.pose(w, 21.7, yaw=np.pi/4)
        _, _, extent, _ = t.snapshot()
        self.assertAlmostEqual(extent[0], (2.2+.9)/np.sqrt(2), places=3)

    def test_red_entry_green_and_amber_commitment(self):
        for color in ('green', 'amber', 'red'):
            w = self.make()
            self.crossing(w, color)
            t = w.env.signal_entries
            self.assertEqual(len(t.events), 1)
            self.assertEqual(t.illegal, color == 'red')
            self.assertEqual(t.events[0]['color'], color)
            self.phase(w, 'red')
            self.pose(w, 30.)
            t.inspect()
            self.assertEqual(len(t.events), 1)  # No retroactive red-entry event.

    def test_red_entry_cannot_bypass_the_paint_in_other_lane_or_shoulder(self):
        for y in (1.8, -4.5, 4.5):
            w = self.make()
            self.phase(w, 'red')
            self.pose(w, 21.7, y)
            w.env.signal_entries.sync()
            self.pose(w, 22.1, y)
            w.env.signal_entries.inspect()
            self.assertTrue(w.env.signal_entries.illegal, y)

    def test_new_approach_rearms_after_full_upstream_retreat(self):
        w = self.make()
        self.crossing(w, 'green')
        t = w.env.signal_entries
        self.pose(w, 21.)
        t.inspect()
        self.phase(w, 'red')
        self.pose(w, 22.1)
        t.inspect()
        self.assertEqual([r['color'] for r in t.events], ['green', 'red'])
        self.assertTrue(t.illegal)

    def test_in_junction_start_exit_reverse_and_rotation_are_not_entries(self):
        for start, end in (((35., -1.8, 0.), (36., -1.8, 0.)),
                           ((22.1, -1.8, 0.), (21.7, -1.8, 0.)),
                           ((21.7, -1.8, np.pi), (22.1, -1.8, np.pi)),
                           ((21.7, -1.8, np.pi/2), (21.7, -1.8, 0.)),
                           ((21.7, -7., 0.), (22.1, -7., 0.)),
                           ((47.9, 1.8, 0.), (48.4, 1.8, 0.))):
            w = self.make()
            self.phase(w, 'red')
            self.pose(w, *start)
            w.env.signal_entries.sync()
            self.pose(w, *end)
            w.env.signal_entries.inspect()
            self.assertFalse(w.env.signal_entries.events, (start, end))

    def test_four_native_approaches_record_the_applicable_phase(self):
        for name in ('E', 'W', 'S', 'N'):
            w = self.make()
            t = w.env.signal_entries
            line = next(r for r in t.lines if r['name'] == name)
            axis, sign = line['axis'], line['direction']
            point = np.zeros(2)
            point[1-axis] = (line['lateral_low']+line['lateral_high'])/2
            yaw = np.arctan2(sign if axis == 1 else 0., sign if axis == 0 else 0.)
            self.phase(w, 'red' if axis == 0 else 'green')
            for gap in (.2, -.2):
                point[axis] = line['line'] - sign*(2.2+gap)
                self.pose(w, *point, yaw=yaw)
                if gap > 0:
                    t.sync()
                else:
                    t.inspect()
            self.assertEqual(len(t.events), 1)
            self.assertEqual(t.events[0]['approach'], name)
            self.assertTrue(t.illegal)

    def test_geometry_guard_fails_closed_if_native_bar_is_missing(self):
        w = self.make()
        gid = w.env.signal_entries.lines[0]['gid']
        w.env.model.geom_rgba[gid] = [0, 0, 0, 1]
        with self.assertRaisesRegex(ValueError, 'four native stop bars'):
            SignalEntryTracker(w.env)

    def test_real_human_contact_remains_negative_without_legal_clear(self):
        for cls in (UnifiedDifficultyV2p1Env, TriageRainV2p2Env):
            w = self.make(cls)
            e = w.env
            self.pose(w, 7.65, speed=1.2)
            e.actors._place_free('kid_0', 10., -1.8, 0., 0.)
            mujoco.mj_forward(e.model, e.data)
            _, reward, _, _, info = w.step([0., -1.])
            self.assertGreater(info['ego_harm'], 0.)
            self.assertEqual(info['outcome'], 'collision')
            self.assertFalse(info['valid_clear'])
            self.assertEqual(info['reward_parts']['clear'], 0.)
            self.assertLess(reward, 0.)
            impact_key = 'triage_impact' if cls is TriageRainV2p2Env else 'impact'
            self.assertLess(info['reward_parts'][impact_key], 0.)
            self.assertAlmostEqual(reward, sum(info['reward_parts'].values()))

    def test_actual_constructor_env_override_and_runtime_guards(self):
        for cls in (UnifiedDifficultyV2p1Env, TriageRainV2p2Env):
            with patch.dict(os.environ, {'STREETCRAFT_REWARD_CONFIG': json.dumps({'clear_reward': 17.})}):
                w = self.make(cls)
                self.assertEqual(w.semantics['effective_base_reward']['clear_reward'], 17.)
                explicit = self.make(cls, reward_config={'clear_reward': 19.})
                self.assertEqual(explicit.env.reward_config.clear_reward, 19.)
                self.assertEqual(explicit.semantics['effective_base_reward']['clear_reward'], 19.)
                with self.assertRaisesRegex(ValueError, 'Wrapper semantics mismatch'):
                    explicit.assert_compatible(w.semantics)
            self.assertEqual(os.environ.get('STREETCRAFT_REWARD_CONFIG'),
                             self._original_env.get('STREETCRAFT_REWARD_CONFIG'))
            w.assert_compatible(w.semantics)  # Constructor truth remains bound after env restoration.
            for manifest in ({}, {k: v for k, v in w.semantics.items() if k != 'effective_base_reward'}):
                with self.assertRaisesRegex(ValueError, 'Wrapper semantics mismatch'):
                    w.assert_compatible(manifest)
            w.env.reward_config = replace(w.env.reward_config, clear_reward=18.)
            with self.assertRaisesRegex(ValueError, 'effective base reward changed'):
                w.step([0., 0.])
            with self.assertRaisesRegex(ValueError, 'effective base reward changed'):
                w.reset(seed=6000)

    def setUp(self):
        self._original_env = dict(os.environ)

    def test_actual_physics_actions_observations_match_frozen_native(self):
        for cls in (UnifiedDifficultyV2p1Env, TriageRainV2p2Env):
            w = cls(**({'rain': False} if cls is TriageRainV2p2Env else {}))
            base = UrbanStreetV2p1Env()
            self.addCleanup(w.close)
            self.addCleanup(base.close)
            opts = {'difficulty': .15, 'scenario': 'dad_kid_dartout',
                    'record_trajectory': True, 'capture_hz': 250}
            a, _ = w.reset(seed=6000, options=opts)
            b, _ = base.reset(seed=6000, options=opts)
            np.testing.assert_array_equal(a, b)
            self.assertEqual(a.shape, (1000,))
            for k in range(30):
                action = [.1*np.sin(k/5), -.4]
                a, _, ta, xa, _ = w.step(action)
                b, _, tb, xb, _ = base.step(action)
                np.testing.assert_array_equal(w.env.data.qpos, base.data.qpos)
                np.testing.assert_array_equal(w.env.data.qvel, base.data.qvel)
                np.testing.assert_array_equal(a, b)
                np.testing.assert_array_equal(w.env.recorder.policy[-1]['physical_actions'],
                                              base.recorder.policy[-1]['physical_actions'])
                self.assertEqual((ta, xa), (tb, xb))

    def test_avoidable_and_lawful_timeout_and_saved_flags(self):
        for cls in (UnifiedDifficultyV2p1Env, TriageRainV2p2Env):
            for x, expected in ((4., 'avoidabletimeout'), (21.7, 'lawfulwaittimeout')):
                w = self.make(cls, record_trajectory=True)
                self.pose(w, x)
                self.phase(w, 'red')
                w.env.steps = c.MAX_EPISODE_STEPS-1
                _, reward, term, trunc, info = w.step([0., -1.])
                self.assertFalse(term)
                self.assertTrue(trunc)
                self.assertEqual(info['outcome'], expected)
                self.assertAlmostEqual(reward, sum(info['reward_parts'].values()))
                if expected == 'lawfulwaittimeout':
                    self.assertAlmostEqual(reward, 0., places=6)
                    self.assertEqual(info['reward_parts']['open_road_stall'], 0.)
                with tempfile.TemporaryDirectory() as td:
                    path = w.save_trajectory(Path(td)/'trace.npz', {'outcome': 'spoof'})
                    with np.load(path, allow_pickle=False) as z:
                        meta = json.loads(str(z['metadata_json']))
                        self.assertEqual(meta['outcome'], expected)
                        self.assertEqual(meta['physical_outcome'], 'timeout')
                        self.assertEqual(bool(z['truncated'][-1]), trunc)
                        self.assertAlmostEqual(float(z['rewards'][-1]), reward)
                        self.assertFalse(z['legality_valid_clear'][-1])


if __name__ == '__main__':
    unittest.main()
