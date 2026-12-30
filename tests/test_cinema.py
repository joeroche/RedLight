"""Cinema regression tests use short local fixtures and public seed 7000."""

import importlib.util
import io
import json
import shutil
import subprocess
import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

_HAS_CINEMA = (
    importlib.util.find_spec("PIL") is not None
    and importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("stable_baselines3") is not None
    and shutil.which("ffmpeg") is not None
    and shutil.which("ffprobe") is not None
)

if _HAS_CINEMA:
    from PIL import Image, ImageDraw

    from streetcraft import cinema, video
    from streetcraft import v2_contract as c
    from streetcraft.cinema_audio import synthesize, write_wav
    from streetcraft.cinema_scene import (
        CAMERAS,
        FAN_ACTIONS,
        RENDER_MODES,
        ReplayScene,
        Trajectory,
        shadow_polygons,
    )
    from streetcraft.env import UrbanStreetEnv
    from streetcraft.exp_graph import edit, node
    from streetcraft.sac_rlpd import score_action_fan
    from streetcraft.sweep import inference
    from streetcraft.train_ppo import CachedTimedSAC
    from streetcraft.train_v2 import checkpoint, load_inference_checkpoint


def streams(path):
    probe = subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)])
    return {s["codec_type"]: s for s in json.loads(probe)["streams"]}


@unittest.skipUnless(_HAS_CINEMA, "Requires [rl,viz] extras plus ffmpeg and ffprobe")
class CinemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.store = cls.root / "graph"
        cls.store.mkdir()
        env = UrbanStreetEnv()
        cls.addClassCleanup(env.close)
        config = {"policy": "mlp", "reward_config": asdict(c.RewardConfig())}
        key = "fixture"
        cls.path = cls.store / "public.npz"
        model = CachedTimedSAC(
            "MlpPolicy", env, buffer_size=2, device="cpu", seed=4, policy_kwargs={"net_arch": [8]}
        )
        metadata = {
            "node_id": key,
            "obs_schema_hash": c.OBS_SCHEMA_HASH,
            "inference_hash": inference(config),
            "timesteps": 32,
            "config": config,
        }
        folder = checkpoint(model, cls.store, "32", metadata)
        cls.model, cls.meta = load_inference_checkpoint(folder)
        cls.cp = cls.model, cls.meta
        env.reset(seed=7000, options={"difficulty": 0.7, "record_trajectory": True})
        for a in ([0.2, -0.9], [-0.1, 1.0], [0, 0], [0, -1], [1, 1], [0, 0]):
            env.step(a)
        env.save_trajectory(
            cls.path,
            {
                "policy": "rlpd",
                **{k: cls.meta[k] for k in ("node_id", "inference_hash", "model_sha256", "timesteps")},
            },
        )
        with edit(cls.store) as nodes:
            node(
                nodes,
                key,
                None,
                "smoke_run",
                "architecture",
                "Test inference",
                config,
                checkpoints={k: "32" for k in ("32", "latest", "best_val", "1M", "750k", "400k")},
                trajectory_paths=["runs/exp_graph/public.npz"],
                inference_hash=inference(config),
                obs_schema_hash=c.OBS_SCHEMA_HASH,
            )

    def test_seeks_are_deterministic_and_never_step_physics(self):
        with patch.object(mujoco, "mj_step", side_effect=AssertionError("replay advanced physics")):
            tr = Trajectory(self.path)
            frozen = tr.qpos.copy()
            tr.flags["skid_intensity"][:] = 0.75
            tr.flags["high_beam_active"][:] = 1
            scene = ReplayScene(tr, 480, 270)
            self.addCleanup(scene.close)
            for cam in CAMERAS:
                image = np.array(scene.frame(0.18, cam))
                scene.frame(0.07, cam)
                np.testing.assert_array_equal(scene.frame(0.18, cam), image)
            np.testing.assert_array_equal(frozen, tr.qpos)
            self.assertEqual(tr.index(100), len(tr.times) - 1)
            self.assertEqual(tr.policy_index(0), 0)
            self.assertEqual(tr.policy_index(0.05), 1)
            self.assertEqual(tr.policy_index(100), len(tr.actions) - 1)
            self.assertEqual(tr.outcome, "INCOMPLETE")

    def test_driver_view_keeps_headlamps_without_road_ovals_or_speech_bubbles(self):
        tr = Trajectory(self.path)
        scene = ReplayScene(tr, 480, 270)
        self.addCleanup(scene.close)
        scene.dusk_mode = True
        tr.flags["high_beam_active"][:] = 0
        with patch.object(scene, "lamp", wraps=scene.lamp) as lamp:
            clean = scene.frame(0.15, "driver_pov", overlays=False)
        self.assertFalse(any(call.args[1][2] == 0.014 for call in lamp.call_args_list))
        self.assertEqual(scene.model.geom("ego_mesh_headlamps").rgba[3], 1)
        np.testing.assert_array_equal(clean, scene.renderer.render())
        dashboard = scene.frame(0.15, "driver_pov")
        tr.flags["horn_active"][:] = 1
        np.testing.assert_array_equal(dashboard, scene.frame(0.15, "driver_pov"))
        self.assertFalse(np.array_equal(dashboard, clean))

    def test_chassis_pitch_and_skid_residue_use_recorded_wheel_poses(self):
        tr = Trajectory(self.path)
        tr.flags["skid_intensity"][:] = 0
        tr.flags["skid_intensity"][:5] = 1
        scene = ReplayScene(tr, 480, 270)
        self.addCleanup(scene.close)

        def hood_vertical(t):
            scene.frame(t, "driver_pov")
            axes = scene.data.body("ego").xmat.reshape(3, 3)
            hood = scene.data.geom("ego_lower_sculpt").xmat.reshape(3, 3)
            return (axes.T @ hood)[2, 0]

        with patch.object(mujoco, "mj_step", side_effect=AssertionError):
            self.assertLess(hood_vertical(0.02), 0)
            self.assertGreater(hood_vertical(0.07), 0)
            with patch.object(scene, "lamp", wraps=scene.lamp) as effects:
                scene.frame(0.15, "birdseye")
                tracks = [call for call in effects.call_args_list if len(call.args) == 4]
                self.assertEqual(len(tracks), 4)
                for wheel, call in enumerate(tracks):
                    np.testing.assert_allclose(
                        call.args[0], (scene.wheels[0, wheel] + scene.wheels[5, wheel]) / 2
                    )
                alpha = tracks[0].args[2][-1]
                effects.reset_mock()
                scene.frame(0.29, "birdseye")
                self.assertLessEqual(effects.call_args_list[0].args[2][-1], alpha)

    def test_fan_scores_every_pre_action_state_and_labels_missing_checkpoint(self):
        tr = Trajectory(self.path)
        self.assertIsNone(tr.score(None))
        scene = ReplayScene(tr, 480, 270)
        self.addCleanup(scene.close)
        with patch.object(ImageDraw.ImageDraw, "text", autospec=True) as labels:
            scene.frame(0.15, "birdseye")
            self.assertIn("Q FAN: NO CHECKPOINT", [call.args[2] for call in labels.call_args_list])
        scores = tr.score(self.cp)
        self.assertEqual(scores.shape, (len(tr.observations), 21))
        for obs, row in zip(tr.observations, scores, strict=True):
            np.testing.assert_array_equal(row, score_action_fan(self.model, obs, FAN_ACTIONS))
        scored = ReplayScene(tr, 480, 270, scores)
        self.addCleanup(scored.close)
        with patch.object(ImageDraw.ImageDraw, "text", autospec=True) as labels:
            scored.frame(0.05, "birdseye")
            self.assertTrue(
                any(
                    f"Critic Q  {scores[1].min():+.2f} to {scores[1].max():+.2f}" in call.args[2]
                    for call in labels.call_args_list
                )
            )
        tr.meta["reward_config"]["clear_reward"] += 1
        with self.assertRaisesRegex(ValueError, "reward config"):
            tr.score(self.cp)
        tr.meta["reward_config"]["clear_reward"] -= 1
        tr.meta["model_sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "fingerprints"):
            tr.score(self.cp)

    def test_van_shadow_starts_at_far_hull_and_is_range_limited(self):
        source = np.array([40.0, -3.9])
        polygons = list(shadow_polygons(source))
        self.assertTrue(polygons)
        for near1, near2, far2, far1 in polygons:
            for near, far in ((near1, far1), (near2, far2)):
                # Rays can exit the far bumper or either side of the van.
                self.assertTrue(
                    np.isclose(near[0], c.VAN_OCCLUDER.x_max)
                    or any(np.isclose(near[1], y) for y in (c.VAN_OCCLUDER.y_min, c.VAN_OCCLUDER.y_max))
                )
                # Intersect the front face before reaching the reported shadow boundary.
                u = (c.VAN_OCCLUDER.x_min - source[0]) / (near[0] - source[0])
                y_entry = source[1] + u * (near[1] - source[1])
                self.assertLessEqual(c.VAN_OCCLUDER.y_min - 1e-8, y_entry)
                self.assertLessEqual(y_entry, c.VAN_OCCLUDER.y_max + 1e-8)
                self.assertAlmostEqual(np.linalg.norm(far - source), c.RADIAL_CLIP_METERS)
                self.assertGreater(far[0], near[0])
        self.assertEqual(list(shadow_polygons(np.array([-90.0, 0.0]))), [])

    def test_pcm_uses_event_timing_and_silences_ended_pane(self):
        tr = Trajectory(self.path)
        rate = 12000
        dry = synthesize(tr, 0.5, rate)
        np.testing.assert_array_equal(dry, synthesize(tr, 0.5, rate))
        for name in ("horn_active", "skid_intensity"):
            original = tr.flags[name].copy()
            tr.flags[name][10:16] = 1 - original[10:16]
            wet = synthesize(tr, 0.5, rate)
            self.assertTrue(np.any(wet != dry))
            np.testing.assert_array_equal(wet[:1100], dry[:1100])
            tr.flags[name][:] = original
        tr.contact_offsets[11:] = 1
        tr.contact_harm = np.array([42.0])
        tr.contact_v_rel_mps = np.array([5.5])
        impact = synthesize(tr, 0.5, rate)
        np.testing.assert_array_equal(impact[:1199], dry[:1199])
        self.assertTrue(np.any(impact[1200:1300] != dry[1200:1300]))
        self.assertLess(np.max(abs(impact.astype(int))), 32767)
        self.assertFalse(np.any(impact[3601:]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mix.wav"
            write_wav(path, [tr, tr], 0.5, rate)
            with wave.open(str(path)) as wav:
                self.assertEqual((wav.getsampwidth(), wav.getframerate(), wav.getnchannels()), (2, rate, 1))
                np.testing.assert_array_equal(
                    np.frombuffer(wav.readframes(wav.getnframes()), "<i2"), impact
                )

    def test_split_clock_mux_and_no_audio_cli(self):
        timepoints = []
        original = ReplayScene.frame

        def traced(scene, t, view):
            timepoints.append((t, scene.tr.index(t)))
            return original(scene, t, view)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(mujoco, "mj_step", side_effect=AssertionError),
        ):
            tr = Trajectory(self.path)
            short = Trajectory(self.path)
            short.times = short.times[:6]
            # Truncate all time-dependent rows as in a short archive.
            for key in ("qpos", "qvel", "actor_present", "geom_rgba", "occluded_mask", "van_hazards"):
                setattr(short, key, getattr(short, key)[:6])
            short.flags = {k: v[:6] for k, v in short.flags.items()}
            path = Path(tmp) / "split.mp4"
            with patch.object(ReplayScene, "frame", traced):
                cinema.render_movie([tr, short, tr], path, width=400, height=224, fps=20, duration_s=0.2)
            info = streams(path)
            self.assertEqual(
                (info["video"]["width"], info["video"]["height"], info["video"]["nb_frames"]),
                (1200, 224, "4"),
            )
            self.assertEqual(info["audio"]["codec_name"], "aac")
            np.testing.assert_allclose(np.array(timepoints)[::3, 0], [0, 0.05, 0.1, 0.15])
            self.assertEqual(timepoints[-3:], [(0.15, 15), (0.15, 5), (0.15, 15)])
            with Image.open(path.with_name("split_sample.png")) as image:
                self.assertEqual(image.size, (1200, 224))
            path = Path(tmp) / "silent.mp4"
            with (
                patch.object(cinema, "write_wav", side_effect=AssertionError("synthesized muted audio")),
                redirect_stdout(io.StringIO()),
            ):
                video.main(
                    [
                        "--split-screen",
                        *[str(self.path)] * 3,
                        "--no-audio",
                        "--fps",
                        "10",
                        "--duration-seconds",
                        ".1",
                        "--out",
                        str(path),
                        "--width",
                        "400",
                        "--height",
                        "224",
                    ]
                )
            self.assertEqual(set(streams(path)), {"video"})
            subprocess.run(
                ["ffmpeg", "-v", "error", "-xerror", "-i", str(path), "-f", "null", "-"], check=True
            )

    def test_node_saved_paths_milestones_tamper_and_comparison(self):
        n = cinema.CinemaNode(self.store, "fixture")
        for alias in ("best_val", "1M", "750k", "400k", "latest"):
            self.assertEqual(n.checkpoint(alias)[1], self.meta)
        [(path, cp)] = n.saved()
        self.assertEqual(path, self.path)
        self.assertEqual(cp[1], self.meta)
        with self.assertRaisesRegex(ValueError, "unavailable"):
            n.checkpoint("unknown")
        with self.assertRaisesRegex(ValueError, "Unknown experiment node"):
            cinema.CinemaNode(self.store, "missing")
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            out = Path(tmp) / "pair.mp4"
            cinema.main(
                [
                    "--store",
                    str(self.store),
                    "--compare",
                    "fixture",
                    "fixture",
                    "--out",
                    str(out),
                    "--duration-seconds",
                    ".1",
                    "--width",
                    "400",
                    "--height",
                    "224",
                    "--no-audio",
                ]
            )
            self.assertEqual(streams(out)["video"]["width"], 800)
        n.loaded.clear()
        n.row["inference_hash"] = "stale"
        with self.assertRaisesRegex(ValueError, "provenance"):
            n.checkpoint()

    def test_fresh_collection_freezes_before_replay_and_preserves_graph(self):
        n = cinema.CinemaNode(self.store, "fixture")
        snapshot = (self.store / "nodes.json").read_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            [(path, cp)] = n.collect(7000, [1.0], "latest", Path(tmp))
            with patch.object(mujoco, "mj_step", side_effect=AssertionError):
                tr = Trajectory(path)
                self.assertEqual(
                    (tr.seed, tr.difficulty, tr.meta["model_sha256"]),
                    (7000, 1.0, self.meta["model_sha256"]),
                )
                self.assertEqual(tr.score(cp).shape, (len(tr.policy_ends), len(FAN_ACTIONS)))
        self.assertEqual(snapshot, (self.store / "nodes.json").read_bytes())

    def test_legacy_receipt_full_resolution_and_numeric_only(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(mujoco, "mj_step", side_effect=AssertionError),
        ):
            result = video.render_archive(self.path, Path(tmp) / "w", duration_s=0.1, width=400, height=224)
            self.assertEqual(set(result), {"mp4s", "contact_sheets", "peaks", "hazard_frames"})
            self.assertEqual(len(result["mp4s"]), 2)
            self.assertEqual(len(result["contact_sheets"]), 2)
            self.assertEqual(len(result["hazard_frames"]), 6)
            for name in result["hazard_frames"]:
                with Image.open(name) as pic:
                    self.assertEqual(pic.size, (1920, 1080))
            bad = Path(tmp) / "bad.npz"
            np.savez(bad, seed=np.array([object()], dtype=object))
            with self.assertRaisesRegex(ValueError, "allow_pickle=False"):
                Trajectory(bad)

    def test_render_modes_default_fast_and_scale_quality(self):
        tr = Trajectory(self.path)
        fast = ReplayScene(tr, 960, 540)
        self.addCleanup(fast.close)
        self.assertEqual(fast.render_mode, "fast")
        self.assertEqual((fast.render_w, fast.render_h), (480, 270))
        with patch.object(fast, "_render_rearview_inset", wraps=fast._render_rearview_inset) as rv:
            fast.frame(0.05, "driver_pov")
            rv.assert_not_called()
        self.assertEqual(int(fast.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]), 0)

        balanced = ReplayScene(tr, 1280, 720, mode="balanced")
        self.addCleanup(balanced.close)
        self.assertEqual((balanced.render_w, balanced.render_h), (640, 360))
        with patch.object(balanced, "_render_rearview_inset", wraps=balanced._render_rearview_inset) as rv:
            balanced.frame(0.05, "driver_pov")
            rv.assert_called_once()
        self.assertEqual(int(balanced.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]), 1)

        quality = ReplayScene(tr, 960, 540, mode="quality")
        self.addCleanup(quality.close)
        self.assertEqual((quality.render_w, quality.render_h), (960, 540))
        self.assertEqual(quality.model.vis.quality.offsamples, 4)

        with self.assertRaisesRegex(ValueError, "Unknown render mode"):
            ReplayScene(tr, 480, 270, mode="ultra")

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            out = Path(tmp) / "balanced.mp4"
            video.main(
                [
                    str(self.path),
                    "--camera",
                    "birdseye",
                    "--render-mode",
                    "balanced",
                    "--no-audio",
                    "--duration-seconds",
                    ".1",
                    "--width",
                    "400",
                    "--height",
                    "224",
                    "--out",
                    str(out),
                ]
            )
            self.assertEqual(streams(out)["video"]["width"], 400)
        self.assertEqual(set(RENDER_MODES), {"fast", "balanced", "quality"})

    def test_v2p1_archive_schema_reports_clear_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "hi.npz"
            np.savez(bad, seed=6000, schema_version="v2.1-hi", obs_schema_hash=c.OBS_SCHEMA_HASH)
            with self.assertRaisesRegex(ValueError, r"Sim v2 \('v2\.1'\) archives only"):
                Trajectory(bad)


if __name__ == "__main__":
    unittest.main()
