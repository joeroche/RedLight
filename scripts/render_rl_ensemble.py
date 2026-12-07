#!/usr/bin/env python3
"""Render real RL checkpoint rollouts simultaneously in one continuous Cinema v2.1 scene.

No spliced clips or scripted paths: overlays solid opaque individually-rendered Forma
vehicle meshes from actual training-iteration rollouts (without inter-car physics
collisions), disappearing cleanly on crash, then smoothly accelerating into timelapse
so surviving cars finish down the street.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

from streetcraft.cinema_v2p1 import (
    G, Ghost, Recording, Replay, audio, extra, load_ghosts, mat, pill, view_from,
)


ITERATION_COLORS = (
    (0.32, 0.37, 0.46),  # early / initial
    (0.24, 0.48, 0.72),  # 25k-50k
    (0.16, 0.67, 0.76),  # 100k
    (0.92, 0.74, 0.28),  # 150k-200k
    (0.16, 0.82, 0.58),  # late / best
)


def _iter_bucket(stem: str, meta: dict) -> int:
    # ASSUMPTION: why: color groups only aid checkpoint identification; drop when: an explicit palette is supplied.
    steps = meta.get('controller_provenance', {}).get('steps')
    if steps is not None:
        return int(np.searchsorted([25000, 75000, 150000, 250000], int(steps), side='left'))
    it = str(meta.get('iteration') or stem).lower()
    if 'initial' in it or '25k' in it:
        return 0
    if '50k' in it or '75k' in it:
        return 1
    if '100k' in it or '150k' in it:
        return 2
    if '200k' in it or '250k' in it:
        return 3
    return 4


def load_colored_ghosts(rollout_dir: Path) -> list[Ghost]:
    ghosts = load_ghosts(rollout_dir)
    files = {p.stem: p for p in sorted(Path(rollout_dir).glob('*.npz'))}
    for g in ghosts:
        meta = {}
        p = files.get(g.name)
        if p is not None:
            with np.load(p, allow_pickle=False) as z:
                meta = json.loads(str(z['metadata_json']))
        g.color = ITERATION_COLORS[_iter_bucket(g.name, meta)]
        prov = meta.get('controller_provenance', {})
        if prov.get('steps') is not None:
            g.label = f"{prov.get('algorithm', 'RL')} {prov['steps']:,} STEPS"
    return ghosts


def build_sim_times(
    max_sim_t: float,
    *,
    fps: int = 60,
    realtime_s: float = 5.5,
    timelapse_rate: float = 3.0,
    ramp_s: float = 0.8,
) -> tuple[np.ndarray, np.ndarray]:
    """Posthoc smooth 1x->3x progression scaled to the actual scene duration."""
    import math
    if not math.isfinite(max_sim_t) or max_sim_t <= 0 or not math.isfinite(fps) or fps <= 0:
        raise ValueError('Positive finite scene duration and fps required')
    if not all(math.isfinite(v) for v in (timelapse_rate,realtime_s,ramp_s)) or timelapse_rate < 1 or realtime_s < 0 or ramp_s <= 0:
        raise ValueError('Invalid speed progression')
    # ASSUMPTION: why: short real episodes must reach requested speed before ending;
    # drop when: a different editorial timing contract replaces the relative ramp.
    start = min(realtime_s, max_sim_t * .30)
    ramp = min(ramp_s, max_sim_t * .35)
    def speed(t):
        u = float(np.clip((t-start)/ramp, 0., 1.))
        return 1. + (timelapse_rate-1.) * u*u*(3.-2.*u)
    times = [0.]
    while times[-1] < max_sim_t:
        times.append(min(max_sim_t, times[-1]+speed(times[-1])/fps))
    return np.asarray(times), np.asarray([speed(t) for t in times])


def draw_crash_sparks(rp: Replay, t: float, ghosts: list[Ghost]) -> None:
    """Brief 0.25 s impact flash marker at crash position right when a car vanishes."""
    # ASSUMPTION: why: a quarter-second flash marks the recorded contact without debris;
    # drop when: the editorial brief removes impact annotations.
    sc = rp.r.scene
    for g in ghosts:
        if g.impact_t is None:
            continue
        age = t - g.impact_t
        if 0.0 <= age <= 0.25:
            j = min(len(g.time) - 1, int(np.searchsorted(g.time, g.impact_t)))
            pos = g.pos[j].astype(float) + np.array([0.0, 0.0, 0.55 + age * 1.4])
            rad = 0.45 + age * 2.2
            extra(sc, G.mjGEOM_ELLIPSOID, (rad, rad, rad * 0.65), pos, (0.94, 0.25, 0.18, 0.65 * (1.0 - age / 0.25)))


def render_ensemble(
    hero_npz: Path,
    rollout_dir: Path,
    output: Path,
    *,
    title_pill: str | None = None,
    subtitle_pill: str | None = None,
    max_sim_seconds: float | None = None,
    realtime_s: float = 5.5,
    timelapse_rate: float = 3.0,
    show_speed_pill: bool = True,
    fps: int = 60,
    width: int = 1920,
    height: int = 1080,
) -> dict:
    tr = Recording(hero_npz, require_opener=False)
    ghosts = load_colored_ghosts(rollout_dir)
    legend = list({g.label: g.color for g in ghosts}.items())
    max_sim = max(float(g.time[-1]) for g in ghosts)
    if max_sim_seconds is not None:
        max_sim = min(float(max_sim_seconds), max_sim)
    sim_times, speeds = build_sim_times(max_sim, fps=fps, realtime_s=realtime_s, timelapse_rate=timelapse_rate)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rp = Replay(tr, width, height)
    # HARD LIMIT: why: leave headroom for parallel training workers; drop when: requirement changes.
    encoder_threads = 2
    cmd = [
        audio.ffmpeg_path(), '-nostdin', '-loglevel', 'error', '-y', '-filter_threads','2','-filter_complex_threads','2',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{width}x{height}', '-r', str(fps), '-i', 'pipe:0',
        '-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=mono', '-shortest',
        '-map', '0:v:0', '-map', '1:a:0',
        '-c:v', 'libx264', '-threads', str(encoder_threads), '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p',
        # ASSUMPTION: why: bound synthetic audio to the replay clock on pipe failure;
        # drop when: a recorded soundtrack supplies its own finite duration.
        '-c:a', 'aac', '-b:a', '128k', '-t',str(len(sim_times)/fps),'-movflags', '+faststart', str(output),
    ]
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
            try:
                for k, (t, spd) in enumerate(zip(sim_times, speeds)):
                    i = tr.index(float(t))
                    rp.pose(i)
                    members = {rp.m.body('ego').id}
                    for bid, parent in enumerate(rp.m.body_parentid):
                        if parent in members:
                            members.add(bid)
                    rp.m.geom_rgba[np.isin(rp.m.geom_bodyid, list(members)), 3] = 0
                    xs = [float(g.pos[min(len(g.time) - 1, np.searchsorted(g.time, t)), 0])
                          for g in ghosts if (g.impact_t is None or t < g.impact_t) and t <= g.time[-1]]
                    x_track = float(np.clip(np.median(xs) if xs else 22.0, -4.0, 102.0))
                    cam = view_from(np.array([x_track - 21.0, -3.2, 10.8]), np.array([x_track + 8.5, -1.2, 0.5]))
                    rp.m.vis.global_.fovy = 48
                    rp.r.update_scene(rp.d, camera=cam)
                    rp.puddle_fx()
                    rp.ensemble(float(t), ghosts)
                    draw_crash_sparks(rp, float(t), ghosts)
                    img = Image.fromarray(rp.r.render())
                    if title_pill:
                        pill(img, (width * 0.03, height * 0.05), title_pill, anchor='la', scale=0.024)
                    if subtitle_pill:
                        pill(img, (width * 0.03, height * 0.105), subtitle_pill, (164, 172, 186), anchor='la', scale=0.015)
                    if show_speed_pill and timelapse_rate > 1.0:
                        speed_txt = f"{spd:.1f}x {'REAL-TIME' if spd == 1.0 else 'TIMELAPSE'}"
                        col = (230, 190, 73) if spd >= 1.35 else (116, 246, 225)
                        pill(img, (width * 0.97, height * 0.05), speed_txt, col, anchor='ra', scale=0.016)
                    for legend_i, (label, color) in enumerate(legend):
                        x = width * (.03 + .94 * legend_i / len(legend))
                        pill(img, (x, height * .95), label,
                             tuple(round(c*255) for c in color), anchor='la', scale=.010)
                    if k == min(len(sim_times) - 1, round(min(2.5, len(sim_times) / fps * 0.35) * fps)):
                        img.save(output.with_suffix('.png'))
                    enc.stdin.write(img.tobytes())
            finally:
                enc.stdin.close()
            if enc.wait():
                raise RuntimeError('Video encoding failed')
    finally:
        rp.r.close()
    return dict(
        output=str(output),
        poster=str(output.with_suffix('.png')),
        ghost_count=len(ghosts),
        sim_duration_s=max_sim,
        video_duration_s=round(len(sim_times) / fps, 3),
        timelapse_rate=timelapse_rate,
        actual_speed_start=float(speeds[0]), actual_speed_end=float(speeds[-1]),
        width=width,
        height=height,
        fps=fps,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hero', type=Path, required=True)
    p.add_argument('--rollout-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--title', type=str, default=None)
    p.add_argument('--subtitle', type=str, default=None)
    p.add_argument('--max-sim-seconds', type=float, default=None)
    p.add_argument('--realtime-s', type=float, default=5.5)
    p.add_argument('--timelapse-rate', type=float, default=3.0)
    p.add_argument('--no-speed-pill', action='store_true')
    p.add_argument('--fps', type=int, default=60)
    args = p.parse_args()
    res = render_ensemble(
        args.hero, args.rollout_dir, args.output,
        title_pill=args.title, subtitle_pill=args.subtitle,
        max_sim_seconds=args.max_sim_seconds,
        realtime_s=args.realtime_s,
        timelapse_rate=args.timelapse_rate,
        show_speed_pill=not args.no_speed_pill,
        fps=args.fps,
    )
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
