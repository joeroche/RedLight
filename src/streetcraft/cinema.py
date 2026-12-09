"""Render post-hoc Sim v2 cinema from frozen numeric trajectories."""

import argparse
import json
import math
import os
import subprocess
import tempfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from streetcraft import v2_contract as c
from streetcraft.cinema_audio import write_wav
from streetcraft.cinema_scene import (
    CAMERAS,
    RENDER_MODES,
    ReplayScene,
    Trajectory,
    director_time_map,
    resolve_render_mode,
    safe_input,
)
from streetcraft.exp_graph import DEFAULT_STORE, MILESTONES, read_graph
from streetcraft.video import hazard_peaks, validate_duration


def output_file(path):
    path = Path(path)
    if any(p.name in ("pass4", "pass5") and p.parent.name == ".viz" for p in path.resolve().parents):
        raise ValueError("Protected historical preview directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def render_movie(
    trajectories,
    path,
    view="birdseye",
    *,
    checkpoints=None,
    fps=10,
    width=640,
    height=360,
    duration_s=60.0,
    audio=True,
    sheet=False,
    slowmo=False,
    mode="fast",
):
    """Render one, two or three panes on one simulation clock. Publish after encoder success."""
    if not 1 <= len(trajectories) <= 3 or view not in CAMERAS:
        raise ValueError("Expected one to three trajectories and a supported camera")
    render_cfg = resolve_render_mode(mode)
    validate_duration(duration_s)
    if fps <= 0 or width <= 0 or height <= 0 or width % 2 or height % 2:
        raise ValueError("Expected positive FPS and positive even pane dimensions")
    path = output_file(path)
    checkpoints = [None] * len(trajectories) if checkpoints is None else checkpoints
    rows = list(zip(trajectories, checkpoints, strict=True))
    end = min(duration_s, max(tr.times[-1] for tr in trajectories))
    with ExitStack() as stack:
        scenes = []
        want_scores = view in ("birdseye", "director")
        for tr, cp in rows:
            if cp is not None and not want_scores:
                tr.check_checkpoint(cp[1])
            scores = tr.score(cp) if want_scores else None
            scene = ReplayScene(tr, width, height, scores, mode=mode)
            stack.callback(scene.close)
            scenes.append(scene)
        scored = [scene for scene in scenes if scene.scores is not None]
        if scored:
            scale = min(s.q_range[0] for s in scored), max(s.q_range[1] for s in scored)
            for scene in scored:
                scene.q_range = scale
        time_map = None
        if (slowmo or view == "director") and len(scenes) == 1 and end >= 2.5:
            time_map = director_time_map(scenes[0].tr, fps=fps, duration_s=duration_s, scores=scenes[0].scores)
        out_duration = float(time_map[0][-1]) if time_map is not None else end
        count = max(1, math.ceil(round(out_duration * fps, 8)))
        sample_idx = count // 2
        sample = path.with_name(path.stem + "_sample.png")
        contact_sheet = path.with_name(path.stem + "_contact_sheet.jpg")
        chosen = np.rint(np.linspace(0, count - 1, 9)).astype(int)
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=path.parent)))
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width * len(rows)}x{height}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
        ]
        if audio:
            audio_view = (
                (lambda t_arr, s=scenes[0]: np.array([s._director_shot(float(tv)) == "driver_pov" for tv in t_arr[::40]], dtype=bool).repeat(40)[: len(t_arr)])
                if view == "director" and len(scenes) == 1
                else view
            )
            write_wav(tmp / "mix.wav", trajectories, count / fps, view=audio_view, time_map=time_map)
            cmd += ["-i", str(tmp / "mix.wav"), "-c:a", "aac", "-b:a", "96k"]
        else:
            cmd += ["-an"]
        cmd += [
            "-c:v",
            "libx264",
            "-preset",
            render_cfg.ffmpeg_preset,
            "-crf",
            str(render_cfg.ffmpeg_crf),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(tmp / "movie.mp4"),
        ]
        tiles = Image.new("RGB", (960, 540)) if sheet else None
        try:
            proc_cm = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        except FileNotFoundError as exc:
            raise RuntimeError("ffmpeg executable not found on PATH; install FFmpeg with libx264") from exc
        with proc_cm as proc:
            try:
                for j in range(count):
                    out_t = j / fps
                    t = float(np.interp(out_t, time_map[0], time_map[1])) if time_map is not None else out_t
                    frame = Image.new("RGB", (width * len(rows), height))
                    for k, scene in enumerate(scenes):
                        pane = scene.frame(t, view)
                        if t > scene.tr.times[-1] and len(scenes) > 1:
                            ImageDraw.Draw(pane).text(
                                (8, 46),
                                "FINAL FRAME",
                                fill="white",
                                stroke_width=1,
                                stroke_fill="black",
                                font=scene.small,
                            )
                        frame.paste(pane, (k * width, 0))
                    if j == sample_idx:
                        frame.save(tmp / "sample.png")
                    if sheet:
                        for n in np.flatnonzero(chosen == j):
                            tiles.paste(frame.resize((320, 180)), ((n % 3) * 320, (n // 3) * 180))
                    proc.stdin.write(frame.tobytes())
            finally:
                proc.stdin.close()
            if proc.wait():
                raise RuntimeError(f"ffmpeg exited with status {proc.returncode}")
        if sheet:
            tiles.save(contact_sheet)
        os.replace(tmp / "sample.png", sample)
        os.replace(tmp / "movie.mp4", path)
    return {"mp4": str(path), "sample": str(sample), "contact_sheet": str(contact_sheet) if sheet else None}


def render_legacy(archive, prefix, duration_s, fps, width, height, audio=True, checkpoint=None, mode="fast"):
    """Historical witness and trainer callers expect the original paths, sizes and receipt keys."""
    validate_duration(duration_s)
    resolve_render_mode(mode)
    tr = Trajectory(safe_input(archive))
    if isinstance(checkpoint, (str, Path)):
        from streetcraft.train_v2 import load_inference_checkpoint

        checkpoint = load_inference_checkpoint(checkpoint)
    peaks = hazard_peaks(archive)
    result = {"mp4s": [], "contact_sheets": [], "hazard_frames": [], "peaks": peaks}
    for view in ("birdseye", "driver_pov"):
        movie = render_movie(
            [tr],
            f"{prefix}_{view}.mp4",
            view,
            duration_s=duration_s,
            fps=fps,
            width=width,
            height=height,
            sheet=True,
            checkpoints=[checkpoint],
            audio=audio,
            mode=mode,
        )
        result["mp4s"].append(movie["mp4"])
        result["contact_sheets"].append(movie["contact_sheet"])
    scene = ReplayScene(tr, 1920, 1080, tr.score(checkpoint), mode=mode)
    try:
        for name, peak in peaks.items():
            for view in ("birdseye", "driver_pov"):
                path = Path(f"{prefix}_{name}_{view}.png")
                scene.frame(peak["time_s"], view).save(path)
                result["hazard_frames"].append(str(path))
    finally:
        scene.close()
    return result


def graph_path(store, value):
    """Resolve both absolute and checkout-relative artifact paths stored on a graph node."""
    path = Path(value)
    if path.is_absolute():
        return path
    if not store.is_absolute() and path.is_relative_to(store):
        return path
    if path.is_relative_to(DEFAULT_STORE):
        path = path.relative_to(DEFAULT_STORE)
    return store / path


class CinemaNode:
    def __init__(self, store, key):
        self.store = Path(store)
        try:
            graph = read_graph(self.store)
            self.row = graph[key]
            lineage = self.row
            if lineage["kind"] == "eval_receipt":
                lineage = graph[lineage["parent_id"]]
            self.checkpoint_row = lineage
        except KeyError:
            raise ValueError(f"Unknown experiment node {key} in {store}") from None
        self.key = key
        self.paths = self.checkpoint_row["checkpoints"]
        self.loaded = {}

    def checkpoint(self, milestone=None):
        from streetcraft.train_v2 import load_inference_checkpoint

        if milestone is None:
            milestone = next(
                (s for s in ("best_val", "1M", "750k", "400k", "latest", *self.paths) if s in self.paths),
                None,
            )
        if milestone not in self.paths:
            raise ValueError(f"Checkpoint {milestone} unavailable on {self.key}")
        path = graph_path(self.store, self.paths[milestone]).resolve()
        if path not in self.loaded:
            model, meta = load_inference_checkpoint(path)
            if (
                meta["inference_hash"] != self.row["inference_hash"]
                or meta["obs_schema_hash"] != self.row["obs_schema_hash"]
                or meta["config"]["reward_config"] != self.row["config"]["reward_config"]
                or (
                    self.checkpoint_row.get("model_sha256")
                    and meta["model_sha256"] != self.checkpoint_row["model_sha256"]
                )
                or meta["node_id"]
                != (
                    self.checkpoint_row["parent_id"]
                    if self.checkpoint_row["kind"] == "checkpoint"
                    else self.key
                )
            ):
                raise ValueError("Graph and checkpoint provenance differ")
            self.loaded[path] = model, meta
        return self.loaded[path]

    def saved(self, milestone=None, paths=None):
        result = []
        recorded = paths is None
        if recorded:
            paths = [graph_path(self.store, name) for name in self.row["trajectory_paths"]]
        for name in paths:
            path = safe_input(name)
            with np.load(path, allow_pickle=False) as archive:
                c.assert_seed_allowed(int(archive["seed"]))
                meta = json.loads(str(archive["metadata_json"]))
            step = meta.get("timesteps")
            if step is None and not recorded:
                # Score an explicitly supplied witness under this node's reward configuration.
                result.append((path, self.checkpoint(milestone)))
                continue
            step = MILESTONES.get(step, str(step))
            checkpoint = self.checkpoint(milestone or step)
            if meta["model_sha256"] != checkpoint[1]["model_sha256"] and milestone and recorded:
                continue
            if any(meta[k] != checkpoint[1][k] for k in ("node_id", "inference_hash", "model_sha256")):
                raise ValueError(f"Graph trajectory provenance differs at {path}")
            result.append((path, checkpoint))
        if not result:
            raise ValueError(
                f"No saved trajectories for {self.key} at {milestone or 'recorded checkpoints'}"
            )
        return result

    def collect(self, seed, difficulties, milestone, directory):
        from streetcraft.env import UrbanStreetEnv
        from streetcraft.train_v2 import record_rollout

        c.assert_seed_allowed(seed)
        checkpoint = self.checkpoint(milestone)
        model, meta = checkpoint
        env = UrbanStreetEnv(reward_config=meta["config"]["reward_config"])
        result = []
        try:
            for difficulty in difficulties:
                path = output_file(directory / f"{self.key}_{meta['timesteps']}_{seed}_d{difficulty}.npz")
                record_rollout(model, meta, env, seed, difficulty, path)
                result.append((path, checkpoint))
        finally:
            env.close()
        return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", nargs="?", type=Path)
    p.add_argument(
        "--out",
        type=Path,
        default=Path(".viz/v2-replay"),
        help="MP4 path for one movie, or filename prefix for multiple movies",
    )
    p.add_argument("--camera", choices=CAMERAS)
    p.add_argument("--node", help="Render the saved rollouts of this experiment node")
    p.add_argument(
        "--compare", nargs=2, metavar=("NODE_A", "NODE_B"), help="Compare matched seed/difficulty cases"
    )
    p.add_argument(
        "--split-screen",
        nargs="*",
        type=Path,
        metavar="NPZ",
        help="Three paths, or no paths for three rollouts from --node",
    )
    p.add_argument("--checkpoint", help="Checkpoint directory, model.zip, or a node milestone")
    p.add_argument("--milestone", help="Node checkpoint alias, e.g. best_val, 1M, 750k, 400k, latest")
    p.add_argument("--store", type=Path, default=DEFAULT_STORE)
    p.add_argument("--seed", type=int, help="Collect a fresh public rollout before rendering")
    p.add_argument("--difficulty", nargs="+", type=float, help="One or more fresh rollout difficulties")
    p.add_argument("--no-audio", action="store_true")
    p.add_argument("--slowmo", action="store_true", help="Slow down peak close-calls and collisions")
    p.add_argument(
        "--render-mode",
        choices=tuple(RENDER_MODES),
        default="fast",
        help="Rendering speed/quality preset (default: fast)",
    )
    p.add_argument("--duration-seconds", type=float, default=60.0)
    p.add_argument("--fps", type=int, default=10)
    p.add_argument("--width", type=int, default=640, help="Width of each pane")
    p.add_argument("--height", type=int, default=360, help="Height of each pane")
    args = p.parse_args(argv)
    opts = {
        "duration_s": args.duration_seconds,
        "fps": args.fps,
        "width": args.width,
        "height": args.height,
        "audio": not args.no_audio,
        "mode": args.render_mode,
    }
    movie_opts = {**opts, "slowmo": args.slowmo}
    if (
        args.archive
        and args.out.suffix != ".mp4"
        and not any(
            (
                args.camera,
                args.checkpoint,
                args.node,
                args.compare,
                args.milestone,
                args.split_screen is not None,
                args.seed is not None,
                args.difficulty,
            )
        )
    ):
        print(render_legacy(args.archive, args.out, **opts))
        return
    if args.compare and (args.node or args.archive or args.split_screen is not None):
        p.error("--compare requires two nodes as its only sources")
    if args.archive and args.split_screen is not None:
        p.error("Use one archive or --split-screen")
    if args.split_screen is not None and len(args.split_screen) not in (0, 3):
        p.error("--split-screen requires three paths or three saved node rollouts")
    if (args.seed is None) != (args.difficulty is None) or (
        args.seed is not None and (not (args.node or args.compare) or args.archive or args.split_screen)
    ):
        p.error("Fresh collection requires a node, --seed and --difficulty together")
    if args.seed is not None:
        c.assert_seed_allowed(args.seed)
        if any(not 0 <= d <= 1 for d in args.difficulty):
            p.error("Difficulty must be between 0 and 1")
    if args.milestone and (args.checkpoint or not (args.node or args.compare)):
        p.error("--milestone requires a node and cannot be combined with --checkpoint")
    if args.node or args.compare or args.checkpoint:
        import torch

        torch.set_num_threads(1)
    explicit = args.split_screen or ([args.archive] if args.archive else [])
    milestone = args.milestone or args.checkpoint

    def inputs(key):
        node = CinemaNode(args.store, key)
        if explicit:
            return node.saved(milestone, explicit)
        if args.seed is not None:
            return node.collect(args.seed, args.difficulty, milestone, args.out.parent / "rollouts")
        return node.saved(milestone)

    if args.compare:

        def matched(key):
            result = {}
            for path, cp in inputs(key):
                with np.load(path, allow_pickle=False) as z:
                    case = int(z["seed"]), float(z["difficulty"])
                if case in result:
                    p.error("Multiple checkpoints cover the same case. Choose --milestone.")
                result[case] = path, cp
            return result

        left, right = map(matched, args.compare)
        groups = [[left[k], right[k]] for k in sorted(left.keys() & right.keys())]
        if not groups:
            p.error("No matched seed/difficulty cases")
    else:
        if args.node:
            rows = inputs(args.node)
        else:
            if not explicit:
                p.error("Specify an archive, --node, --compare or three --split-screen paths")
            cp = None
            if args.checkpoint:
                from streetcraft.train_v2 import load_inference_checkpoint

                path = Path(args.checkpoint)
                cp = load_inference_checkpoint(path)
            rows = [(safe_input(path), cp) for path in explicit]
        if args.split_screen is not None:
            if len(rows) != 3:
                p.error("Select exactly three trajectories for --split-screen")
            groups = [rows]
        else:
            groups = [[row] for row in rows]
    for group in groups:
        trajectories = [Trajectory(path) for path, _ in group]
        view = args.camera or "birdseye"
        base = args.out.with_suffix("") if args.out.suffix == ".mp4" else args.out
        suffix = "_" + group[0][0].stem if len(groups) > 1 else ""
        suffix += "_split" if len(group) > 1 else "_" + view
        path = (
            args.out
            if args.out.suffix == ".mp4" and len(groups) == 1
            else Path(str(base) + suffix + ".mp4")
        )
        print(
            json.dumps(render_movie(trajectories, path, view, checkpoints=[cp for _, cp in group], **movie_opts)),
            flush=True,
        )


if __name__ == "__main__":
    main()
