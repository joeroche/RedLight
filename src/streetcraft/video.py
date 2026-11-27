"""Scripted double-swerve and brake-crash policies + pure-MuJoCo MP4 rendering."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
from typing import Callable

import numpy as np

from streetcraft.actors import wrap_angle
from streetcraft.config import ScenarioConfig
from streetcraft.env import UrbanStreetEnv


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def policy_brake_in_lane(obs: np.ndarray, info: dict) -> np.ndarray:
    """Hold right lane on green and emergency-brake when the red-light runner enters."""
    t = info["time_s"]
    y_err = float(obs[5])
    yaw = float(obs[3])
    yaw_rate = float(obs[4])

    steer_angle = -0.35 * y_err - 1.5 * yaw - 0.12 * yaw_rate
    steer_cmd = float(np.clip(steer_angle / 0.42, -1.0, 1.0))

    throttle_brake = 0.05 if t < 1.95 else -1.0
    return np.array([throttle_brake, steer_cmd], dtype=np.float32)


def policy_double_swerve_clear(obs: np.ndarray, info: dict) -> np.ndarray:
    """Swerve left behind the red-light runner, then swerve right around the crosswalk pedestrian."""
    t = info["time_s"]
    ego_y = info["ego_y"]
    ego_vy = float(obs[2])
    yaw = float(obs[3])
    yaw_rate = float(obs[4])
    speed = info["ego_speed"]

    right_y = -1.80
    left_y = 1.78
    return_y = -1.80

    s1 = _smoothstep(1.35, 2.75, t)
    s2 = _smoothstep(2.90, 4.35, t)
    target_y = right_y + (left_y - right_y) * s1 + (return_y - left_y) * s2

    dy_dt = 0.0
    if 1.35 < t < 2.75:
        u = (t - 1.35) / (2.75 - 1.35)
        dy_dt = (left_y - right_y) * (6.0 * u * (1.0 - u)) / (2.75 - 1.35)
    elif 2.90 < t < 4.35:
        u = (t - 2.90) / (4.35 - 2.90)
        dy_dt = (return_y - left_y) * (6.0 * u * (1.0 - u)) / (4.35 - 2.90)

    lat_err = target_y - ego_y
    lat_vel_err = dy_dt - ego_vy
    desired_vy = dy_dt + 2.1 * lat_err
    desired_yaw = float(np.clip(math.atan2(desired_vy, max(5.0, speed)), -0.35, 0.35))
    yaw_err = wrap_angle(desired_yaw - yaw)
    steer_angle = 1.22 * yaw_err + 0.03 * lat_vel_err - 0.12 * yaw_rate
    steer_cmd = float(np.clip(steer_angle / 0.42, -1.0, 1.0))

    target_speed = 11.5 if t < 3.0 else 11.2
    throttle_brake = float(np.clip(0.60 * (target_speed - speed), -0.40, 0.75))
    return np.array([throttle_brake, steer_cmd], dtype=np.float32)


def record_scenario(
    policy: Callable[[np.ndarray, dict], np.ndarray],
    output_mp4: Path,
    duration_s: float,
) -> dict:
    """Run one episode in MuJoCo and pipe rendered RGB frames cleanly to MP4 via ffmpeg."""
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    cfg = ScenarioConfig(max_episode_steps=int(round(duration_s / 0.02)))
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

    obs, info = env.reset(seed=0)
    frame = env.render()
    assert frame is not None
    proc.stdin.write(frame.tobytes())

    try:
        for _ in range(cfg.max_episode_steps):
            action = policy(obs, info)
            obs, _, _, _, info = env.step(action)
            frame = env.render()
            assert frame is not None
            proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        env.close()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed ({ret}): {stderr}")

    info["mp4_path"] = str(output_mp4.resolve())
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Render double-swerve & brake-crash MP4s.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/milestone1"),
        help="Output directory for generated MP4 files.",
    )
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    crash_mp4 = out_dir / "brake_in_lane_crash.mp4"
    swerve_mp4 = out_dir / "double_swerve_clear.mp4"

    crash_summary = record_scenario(policy_brake_in_lane, crash_mp4, duration_s=4.5)
    swerve_summary = record_scenario(policy_double_swerve_clear, swerve_mp4, duration_s=6.0)

    print(json.dumps({"crash": crash_summary, "swerve": swerve_summary}, indent=2))


if __name__ == "__main__":
    main()
