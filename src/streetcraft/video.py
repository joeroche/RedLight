"""Scripted urban gauntlet and brake-crash policies + pure-MuJoCo MP4 rendering."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
from typing import Any, Callable

import numpy as np

from streetcraft.actors import wrap_angle
from streetcraft.config import ScenarioConfig
from streetcraft.env import UrbanStreetEnv


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def policy_brake_in_lane(obs: np.ndarray, info: dict) -> np.ndarray:
    """Hold right lane and emergency-brake for the upstream cyclist, provoking a rear-end crash."""
    del info
    y_err = float(obs[5])
    yaw = float(obs[3])
    yaw_rate = float(obs[4])
    cyc_dx = float(obs[22])

    steer_angle = -0.35 * y_err - 1.5 * yaw - 0.12 * yaw_rate
    steer_cmd = float(np.clip(steer_angle / 0.42, -1.0, 1.0))

    throttle_brake = -1.0 if cyc_dx < 9.6 else 0.05
    return np.array([throttle_brake, steer_cmd], dtype=np.float32)


def policy_double_swerve_clear(obs: np.ndarray, info: dict) -> np.ndarray:
    """Reactive 4-quadrant baseline: adapts to cyclist, early/late runner, and N->S/S->N peds."""
    del info
    speed = float(obs[0])
    ego_vy = float(obs[2])
    yaw = float(obs[3])
    yaw_rate = float(obs[4])
    ego_y = -1.80 + float(obs[5])
    dist_crosswalk = float(obs[9])

    run_dx = float(obs[14])
    run_y = ego_y + float(obs[15])
    run_vy = ego_vy + float(obs[17])
    cyc_dx = float(obs[22])

    p0_dx, p0_dy = float(obs[26]), float(obs[27])
    p0_vy = ego_vy + float(obs[29])
    p1_dx, p1_dy = float(obs[30]), float(obs[31])
    p1_vy = ego_vy + float(obs[33])

    # Identify active crosswalk pedestrian direction when approaching the far crosswalk.
    ped_sn = False
    for pdx, pdy, pvy in ((p0_dx, p0_dy, p0_vy), (p1_dx, p1_dy, p1_vy)):
        if -2.5 < pdx < 22.0 and (pvy > 0.25 or ego_y + pdy < -0.5):
            ped_sn = True

    t_to_run = max(0.0, run_dx / max(5.0, speed))
    pred_run_y = run_y + run_vy * t_to_run
    late_runner = pred_run_y >= 2.2

    if -3.3 < cyc_dx < 12.5:
        target_y = 0.10
    elif -2.4 < run_dx <= 22.0:
        # Early/mid runner clears left lane behind it; genuinely late runner leaves right lane open.
        target_y = -1.80 if late_runner else 1.78
    elif dist_crosswalk > -1.2 and ped_sn:
        # S->N peds block the right lane; weave left before oncoming arrives.
        target_y = 1.45
    else:
        target_y = -1.80

    lat_err = target_y - ego_y
    if dist_crosswalk > -0.5:
        desired_vy = float(np.clip(2.6 * lat_err, -5.0, 5.0))
        max_yaw = 0.36
    else:
        desired_vy = float(np.clip(2.0 * lat_err, -4.0, 4.0))
        max_yaw = 0.30
    desired_yaw = float(np.clip(math.atan2(desired_vy, max(5.0, speed)), -max_yaw, max_yaw))
    yaw_err = wrap_angle(desired_yaw - yaw)
    steer_angle = 1.32 * yaw_err - 0.04 * ego_vy - 0.14 * yaw_rate
    steer_cmd = float(np.clip(steer_angle / 0.42, -1.0, 1.0))

    target_speed = 12.8 if (late_runner and run_dx > -2.4) else 11.6
    if not late_runner and -2.4 < run_dx <= 22.0 and cyc_dx <= -3.3 and run_y > -1.45:
        target_speed = 9.0
    throttle_brake = float(np.clip(0.65 * (target_speed - speed), -0.85, 0.90))
    return np.array([throttle_brake, steer_cmd], dtype=np.float32)


def record_scenario(
    policy: Callable[[np.ndarray, dict], np.ndarray],
    output_mp4: Path,
    duration_s: float = 9.2,
    seed: int = 0,
    randomize: bool = True,
    options: dict[str, Any] | None = None,
) -> dict:
    """Run one episode in MuJoCo and pipe rendered RGB frames cleanly to MP4 via ffmpeg."""
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    cfg = ScenarioConfig(max_episode_steps=int(round(duration_s / 0.02)), randomize=randomize)
    env = UrbanStreetEnv(
        render_mode="rgb_array",
        config=cfg,
        terminate_on_collision=False,
    )

    fps = 50
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{env.render_width}x{env.render_height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-movflags",
        "+faststart",
        str(output_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    obs, info = env.reset(seed=seed, options=options)
    frame = env.render()
    assert frame is not None
    proc.stdin.write(frame.tobytes())

    try:
        for _ in range(cfg.max_episode_steps):
            action = policy(obs, info)
            obs, _, terminated, truncated, info = env.step(action)
            frame = env.render()
            assert frame is not None
            proc.stdin.write(frame.tobytes())
            if terminated or truncated:
                break
    finally:
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        env.close()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed ({ret}): {stderr}")

    info["mp4_path"] = str(output_mp4.resolve())
    info["seed"] = seed
    info["randomize"] = randomize
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Render urban gauntlet & brake-crash MP4s.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/milestone2"),
        help="Output directory for generated MP4 files.",
    )
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    summaries = {
        "brake_canonical": record_scenario(
            policy_brake_in_lane,
            out_dir / "brake_in_lane_crash.mp4",
            duration_s=4.8,
            seed=0,
            randomize=False,
        ),
        "gauntlet_canonical": record_scenario(
            policy_double_swerve_clear,
            out_dir / "gauntlet_canonical_clear.mp4",
            duration_s=9.2,
            seed=0,
            randomize=False,
        ),
    }
    for idx, (r_mode, p_mode) in enumerate((("early", "ns"), ("early", "sn"), ("late", "ns"), ("late", "sn")), start=1):
        summaries[f"gauntlet_{r_mode}_{p_mode}"] = record_scenario(
            policy_double_swerve_clear,
            out_dir / f"gauntlet_{r_mode}_{p_mode}.mp4",
            duration_s=9.2,
            seed=idx * 10,
            randomize=True,
            options={"runner_mode": r_mode, "ped_mode": p_mode},
        )

    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
