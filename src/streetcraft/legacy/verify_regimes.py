"""Development-only Pass 2 maneuver receipts, discounted returns and optional MP4s."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess

import mujoco
import numpy as np

from streetcraft.legacy.env import UrbanStreetEnv
from streetcraft.legacy.video import make_yield_policy, policy_reactive_gauntlet

REPRESENTATIVES = ((4000, "A"), (4003, "B"), (4005, "C"))  # ASSUMPTION: public development representatives; never use confirmatory holdout cases.
GAMMAS = (0.995, 0.999, 0.9995)  # ASSUMPTION: compare the old discount with longer credit horizons before training.


def run_case(seed, maneuver, out, video=False, minimum_wait_s=0.0):
    env = UrbanStreetEnv(render_mode="rgb_array" if video else None, render_width=640, render_height=360)  # ASSUMPTION: lean diagnostic frames retain vehicle and pedestrian separation.
    policy = policy_reactive_gauntlet if maneuver == "swerve" else make_yield_policy(maneuver == "yield", minimum_wait_s)
    obs, info = env.reset(seed=seed)
    initial = asdict(env.episode_params)
    label = f"{initial['regime']}_{seed}_{maneuver}" + (f"_wait{minimum_wait_s:g}" if minimum_wait_s else "")
    trace, rewards, parts = [], [], []
    terms = ("progress", "steer", "throttle", "lane", "low_speed", "terminal")
    columns = ("time_s", "ego_x", "ego_y", "ego_speed", "ego_yaw", "tailgater_x", "tailgater_y", "tailgater_speed", "tailgater_accel_cmd", "yielding_to_conflict")
    min_hull_gap = float("inf")
    passed = merged = False
    proc = None
    frames = []
    try:
        if video:
            from PIL import Image, ImageDraw
            proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "640x360", "-r", "10", "-i", "-", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(out / f"{label}.mp4")], stdin=subprocess.PIPE)  # ASSUMPTION: ten rendered frames/s shows maneuvers without duplicating all 50 Hz control steps.
        for step in range(env.cfg.max_episode_steps):
            action = policy(obs, info)
            obs, reward, done, truncated, info = env.step(action)
            trace.append([*(float(info[key]) for key in columns), *map(float, action)])
            rewards.append(reward)
            parts.append([info["reward_parts"][key] for key in terms])
            passed |= float(obs[10]) > 8.0  # ASSUMPTION: rear follower clears ego by both hull lengths plus a merge stand-off.
            merged |= passed and float(obs[10]) > 7.0 and info["ego_y"] < -1.5  # ASSUMPTION: measured right-lane re-entry behind the passed follower.
            for gid, tag in env._geom_tags.items():
                if gid == env._ego_hull or (tag == "cyc_cross" and not initial["cross_cyc_active"]):
                    continue
                gap = mujoco.mj_geomDistance(env.model, env.data, env._ego_hull, gid, 100.0, None)  # ASSUMPTION: 100 m query ceiling exceeds any relevant urban near miss.
                min_hull_gap = min(min_hull_gap, float(gap))
            if video and (step % 5 == 0 or done or truncated):  # HARD LIMIT: sample 50 Hz physics at 10 fps; include the terminal frame.
                env.render()  # HARD LIMIT: initialize the renderer before configuring the diagnostic camera.
                env._camera.lookat[:] = [info["ego_x"] + 4.0, -0.2, 0.5]  # ASSUMPTION: place the current conflict ahead of frame center.
                env._camera.distance = 31.0  # ASSUMPTION: include ego, follower and intersecting traffic.
                env._camera.azimuth = -90.0  # ASSUMPTION: side-oriented overhead view exposes lateral clearance.
                env._camera.elevation = -65.0  # ASSUMPTION: raised camera avoids roadside occlusion.
                env._renderer.update_scene(env.data, camera=env._camera)
                frame = Image.fromarray(env._renderer.render())
                draw = ImageDraw.Draw(frame)
                draw.rectangle((0, 0, 640, 32), fill="black")  # ASSUMPTION: two-line annotation stays outside the maneuver area.
                draw.text((6, 3), f"{label} | t={info['time_s']:.2f}s | v={info['ego_speed']:.2f} m/s | {info['terminal_reason']}", fill="white")
                draw.text((6, 17), f"ego y={info['ego_y']:.2f} | tail x-ego={float(obs[10]):.2f}m | yielding={info['yielding_to_conflict']}", fill="white")
                proc.stdin.write(np.asarray(frame).tobytes())
                frames.append(frame)
            if done or truncated:
                break
    finally:
        if proc:
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("MP4 encoder failed")
        env.close()
    values = np.asarray(trace)
    totals = np.asarray(parts).sum(axis=0)
    discounted = {str(gamma): float(np.dot(np.asarray(rewards), gamma ** np.arange(len(rewards)))) for gamma in GAMMAS}
    np.savez_compressed(out / f"{label}.npz", trace=values, columns=[*columns, "throttle", "steer"], rewards=rewards, reward_parts=parts, reward_terms=terms)
    if frames:
        # ASSUMPTION: four columns and three rows preserve each source frame's aspect ratio.
        sheet = Image.new("RGB", (2560, 1080))
        for slot, index in enumerate(np.linspace(0, len(frames) - 1, 12, dtype=int)):
            sheet.paste(frames[index], ((slot % 4) * 640, (slot // 4) * 360))
        sheet.save(out / f"{label}_contact.jpg")
    result = dict(label=label, seed=seed, regime=initial["regime"], initial=initial, maneuver=maneuver,
                  reason=info["terminal_reason"], clear=info["goal_reached"], time_s=info["time_s"], steps=len(trace),
                  return_=sum(rewards), discounted_return=discounted, reward_parts=dict(zip(terms, map(float, totals))),
                  max_lateral_shift_m=float(np.abs(values[:, 2] - env.road.right_lane_y).max()), min_speed_mps=float(values[:, 3].min()),
                  low_speed_s=float(np.count_nonzero(values[:, 3] < 1.0) * env.dt),  # ASSUMPTION: report time below walking speed as a wait diagnostic.
                  conflict_yield_s=float(values[:, 9].sum() * env.dt),
                  min_hull_gap_m=min_hull_gap, tail_passed=bool(passed), merged_behind_tail=bool(merged),
                  ego_collision=info["ego_collision"], npc_crash_pairs=info["npc_crash_pairs"],
                  npc_pedestrian_impacts=info["npc_pedestrian_impacts"], dead_pedestrians=info["dead_pedestrians"],
                  biker_pass_margin_m=info["biker_pass_margin"])
    (out / f"{label}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({key: result[key] for key in ("label", "reason", "time_s", "return_", "discounted_return")}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path(".viz/pass2"))
    parser.add_argument("--videos", action="store_true")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cases = [run_case(seed, {"A": "brake", "B": "yield", "C": "swerve"}[regime], args.out_dir, args.videos) for seed, regime in REPRESENTATIVES]
    controls = [run_case(seed, "brake", args.out_dir) for seed in (4003, 4005)]  # ASSUMPTION: matched straight-braking controls verify the rear-end conflict remains in harder regimes.
    controls += [run_case(4000, "brake", args.out_dir, minimum_wait_s=delay) for delay in (8.0, 12.0)]  # ASSUMPTION: deliberate additional waits probe the ten-to-twenty-second reward horizon.
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    summary = dict(source_sha256=digest.hexdigest(), representatives=cases, controls=controls,
                   terminal_discount={str(gamma): {str(seconds): gamma ** round(seconds / 0.02) for seconds in (10, 15, 20, 30, 60)} for gamma in GAMMAS})  # HARD LIMIT: per 20 ms control step, including the former and current safety caps.
    summary["gate"] = dict(
        representatives_clear=all(row["clear"] and not row["ego_collision"] and not row["npc_crash_pairs"] for row in cases),
        expected_regimes=all(row["regime"] == regime for row, (_, regime) in zip(cases, REPRESENTATIVES)),
        straight_braking=cases[0]["max_lateral_shift_m"] < 0.1,  # ASSUMPTION: ten-centimetre physical drift tolerance distinguishes straight braking from a swerve.
        merge_behind_follower=cases[1]["merged_behind_tail"],
        evasive_swerve=cases[2]["max_lateral_shift_m"] > 3.5,  # ASSUMPTION: a full-lane lateral excursion distinguishes the hard evasive reference.
        harder_braking_controls_fail=all(row["reason"] == "tailgater" for row in controls[:2]),  # HARD LIMIT: the two matched harder-regime controls must fail by a physical rear-end.
        longer_waits_clear=all(row["clear"] for row in controls[2:]),
    )
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    if not all(summary["gate"].values()):
        raise SystemExit("Development maneuver/reward gate failed; inspect summary.json")


if __name__ == "__main__":
    main()
