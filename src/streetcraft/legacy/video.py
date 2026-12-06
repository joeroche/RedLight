"""Scripted reactive gauntlet, naive brake-crash, hold-speed T-bone policies + MuJoCo MP4 rendering."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import subprocess
from typing import Any, Callable

import numpy as np

from streetcraft.legacy.actors import wrap_angle
from streetcraft.config import ScenarioConfig
from streetcraft.legacy.env import UrbanStreetEnv


def _lane_track_steer(obs: np.ndarray, target_y: float, desired_vy_gain: float = 2.5, max_vy: float = 5.0) -> float:
    speed = float(obs[0])
    ego_vy = float(obs[2])
    yaw = float(obs[3])
    yaw_rate = float(obs[4])
    ego_y = -1.80 + float(obs[5])

    desired_vy = float(np.clip(desired_vy_gain * (target_y - ego_y), -max_vy, max_vy))
    desired_yaw = float(np.clip(math.atan2(desired_vy, max(5.0, speed)), -0.36, 0.36))
    yaw_err = wrap_angle(desired_yaw - yaw)
    steer_angle = 1.32 * yaw_err - 0.04 * ego_vy - 0.14 * yaw_rate
    return float(np.clip(steer_angle / 0.42, -1.0, 1.0))


def policy_brake_in_lane(obs: np.ndarray, info: dict) -> np.ndarray:
    """Hold right lane and emergency-brake for the red-light runner, provoking a tailgater rear-end."""
    del info
    obs = legacy_policy_obs(obs)
    steer_cmd = _lane_track_steer(obs, -1.80, desired_vy_gain=2.0, max_vy=3.5)
    run_dx = float(obs[14])
    dist_stop_bar = float(obs[46])
    brake_now = run_dx < 24.0 or dist_stop_bar < 15.0
    throttle_brake = -1.0 if brake_now else 0.06
    return np.array([throttle_brake, steer_cmd], dtype=np.float32)


def make_hold_speed_policy(target_speed: float | None = None) -> Callable[[np.ndarray, dict], np.ndarray]:
    """Hold right lane at constant cruising speed without swerving, provoking a T-bone by runner."""

    def _policy(obs: np.ndarray, info: dict) -> np.ndarray:
        del info
        obs = legacy_policy_obs(obs)
        speed = float(obs[0])
        des_spd = speed if target_speed is None else target_speed
        steer_cmd = _lane_track_steer(obs, -1.80, desired_vy_gain=2.0, max_vy=3.5)
        throttle_brake = float(np.clip(0.55 * (des_spd - speed), -0.4, 0.8))
        return np.array([throttle_brake, steer_cmd], dtype=np.float32)

    return _policy


def legacy_policy_obs(obs: np.ndarray) -> np.ndarray:
    """Adapt fixed actor slots for the existing baseline steering helpers."""
    actors = obs[10:70].reshape(12, 5)  # HARD LIMIT: schema has twelve five-feature actors after ten ego features.
    nearest = np.argsort(np.linalg.norm(actors[5:10, :2], axis=1))[:4]  # HARD LIMIT: baseline helper expects four nearest pedestrians, independent of schema identity.
    return np.concatenate([obs[:10], actors[:5, :4].ravel(), actors[5 + nearest, :4].ravel(), obs[70:71]])  # HARD LIMIT: original policy consumes five vehicles and four peds.


def policy_reactive_gauntlet(obs: np.ndarray, info: dict) -> np.ndarray:
    old = legacy_policy_obs(obs)
    ego_x = 45.8 - float(old[9])  # HARD LIMIT: far crosswalk origin used by baseline controller.
    if ego_x < 51.0:  # ASSUMPTION: finish crosswalk before new shoulder escape controller.
        return _legacy_reactive_gauntlet(old, info, obs[35:60].reshape(5, 5))  # HARD LIMIT: all five fixed pedestrian slots inform crossing direction.
    ego_y = -1.8 + float(old[5])  # HARD LIMIT: right lane center in canonical geometry.
    sc_dx, sc_dy = float(old[26]), float(old[27])
    committed = bool(obs[77])  # HARD LIMIT: context slot stores visible biker commitment.
    target = -2.2 if ego_x > 53.5 and sc_dx > -3.5 else -1.8  # ASSUMPTION: stage inside parked-car clearance.
    speed = 14.0  # ASSUMPTION: recover progress after safe escape.
    sc_y = ego_y + sc_dy
    if sc_dx > -3.5:  # ASSUMPTION: retain escape until ego rear clears cyclist hull.
        speed = 9.0 if ego_x > 53.5 else 11.8  # ASSUMPTION: buy reaction time without camping shoulder.
        if ego_x > 61.5 and sc_y < -5.8:  # ASSUMPTION: do not drive through biker while it still occupies shoulder.
            speed = 2.5  # ASSUMPTION: briefly yield to NPC-caused dive.
        if ego_x > 61.5 and committed and sc_y >= -5.8:  # ASSUMPTION: escape after bike vacates shoulder.
            target = -3.85  # ASSUMPTION: shoulder hull clearance inside physical curb.
            speed = 9.0 if ego_y > -3.2 else 14.0  # ASSUMPTION: controlled initial turn then pass quickly.
    desired_vy = float(np.clip(3.4 * (target - ego_y), -6.0, 6.0))  # ASSUMPTION: fast, bounded shoulder transition.
    desired_yaw = float(np.clip(math.atan2(desired_vy, max(4.0, old[0])), -0.38, 0.38))  # ASSUMPTION: avoid unstable extreme heading.
    steer = float(np.clip((1.75 * wrap_angle(desired_yaw-old[3])-0.04*old[2]-0.20*old[4])/0.42,-1.0,1.0))  # ASSUMPTION: use proven baseline yaw feedback.
    throttle = float(np.clip(0.8 * (speed - old[1]), -0.8, 0.9))  # ASSUMPTION: bounded acceleration feedback.
    return np.array([throttle, steer], dtype=np.float32)


def make_yield_policy(lateral_yield: bool = False, minimum_wait_s: float = 0.0) -> Callable:
    """Measured-state braking reference; optionally move aside and merge behind the follower."""
    passed = False

    def policy(obs: np.ndarray, info: dict) -> np.ndarray:
        nonlocal passed
        old = legacy_policy_obs(obs)
        x, y = info["ego_x"], info["ego_y"]
        vx = float(obs[1])
        tail_dx = float(obs[10])
        passed = passed or tail_dx > 8.0  # ASSUMPTION: both car hulls and a 3.6 m merge gap clear before ego returns.
        if lateral_yield and not passed:
            target = 0.6  # ASSUMPTION: 2.4 m lateral shift clears the right-lane follower without entering roadside parking.
            speed = 7.5 if y < -0.4 else 2.5  # ASSUMPTION: keep steering authority during departure, then slow to let the faster follower pass.
            steer = _lane_track_steer(old, target)
            throttle = float(np.clip(0.8 * (speed - vx), -0.35 if y < -0.4 else -0.8, 0.8))  # ASSUMPTION: brake firmly only after clearing the follower path.
            return np.array([throttle, steer], dtype=np.float32)
        if lateral_yield and x > 51.0:  # ASSUMPTION: crosswalk is behind ego; use the existing physical cyclist-pass reference.
            return policy_reactive_gauntlet(obs, info)
        speed = 11.0  # ASSUMPTION: cruise below ego's physical speed cap.
        runner_dx = float(obs[15])
        runner_y = y + float(obs[16])
        if runner_dx > -4.0 and runner_y > -5.5:  # ASSUMPTION: wait until the runner's rear clears the right-lane hull corridor.
            gap = info["runner_x"] - x - 7.0  # ASSUMPTION: stand off 7 m from runner center for perpendicular car clearance.
            speed = min(speed, math.sqrt(max(0.0, 2.0 * 3.0 * gap)))  # ASSUMPTION: conservative 3 m/s² stopping envelope before the intersection.
        for pdx, pdy, _, pvy_rel, active in obs[35:60].reshape(5, 5):  # HARD LIMIT: five fixed pedestrian slots.
            py, pvy = y + float(pdy), float(pvy_rel) + float(obs[2])
            predicted = py + pvy * 2.0  # ASSUMPTION: two-second pedestrian entry forecast before braking.
            crosses = min(py, predicted) < -0.4 and max(py, predicted) > -3.2  # ASSUMPTION: right-lane sedan plus pedestrian-radius envelope.
            if active and pdx > -3.0 and crosses:  # ASSUMPTION: keep yielding until the car rear passes the pedestrian track.
                gap = float(pdx) - 5.0  # ASSUMPTION: stop 5 m before the pedestrian track.
                speed = min(speed, math.sqrt(max(0.0, 2.0 * 2.5 * gap)))  # ASSUMPTION: smooth 2.5 m/s² pedestrian approach envelope.
        if minimum_wait_s > info["time_s"] and x > 10.0:  # ASSUMPTION: optional deliberate wait audits ten-to-twenty-second returns.
            speed = 0.0
        if lateral_yield and tail_dx > 0.0:  # HARD LIMIT: the passed follower now leads; do not accelerate through its hull.
            lead_v = vx + float(obs[12])
            gap = tail_dx - 7.0  # ASSUMPTION: follow behind with 2.6 m bumper stand-off.
            speed = min(speed, max(0.0, lead_v + 0.6 * gap))  # ASSUMPTION: damp merge closing speed.
        throttle = float(np.clip(0.8 * (speed - vx), -1.0, 0.9))  # ASSUMPTION: bounded longitudinal feedback uses full braking authority.
        steer = _lane_track_steer(old, -1.8) if lateral_yield else 0.0  # HARD LIMIT: straight reference never commands a swerve.
        return np.array([throttle, steer], dtype=np.float32)

    return policy


def policy_post_crosswalk_stall(obs: np.ndarray, info: dict) -> np.ndarray:
    """Clear the original hazards, then brake in lane to test real rear impact."""
    if info['ego_x'] < 51.0 or info['ego_y'] > -0.85:  # ASSUMPTION: finish the crosswalk and re-enter the right lane before testing a stop.
        return policy_reactive_gauntlet(obs, info)
    return np.array([-1.0, _lane_track_steer(legacy_policy_obs(obs), -1.8)], dtype=np.float32)  # ASSUMPTION: stop in the legal lane without a steering or shoulder confound.


def _legacy_reactive_gauntlet(obs: np.ndarray, info: dict, pedestrians: np.ndarray) -> np.ndarray:
    """Legacy control helper for fixed-slot reactive policy handling runner swerves, panic peds, oncoming, and darting biker."""
    del info
    speed = float(obs[0])
    ego_vx = float(obs[1])
    ego_vy = float(obs[2])
    ego_y = -1.80 + float(obs[5])
    dist_crosswalk = float(obs[9])

    run_dx = float(obs[14])
    run_y = ego_y + float(obs[15])
    run_vy = ego_vy + float(obs[17])

    onc_dx = float(obs[18])
    onc_y = ego_y + float(obs[19])

    sc_dx = float(obs[26])
    sc_y = ego_y + float(obs[27])
    sc_vy = ego_vy + float(obs[29])

    # Inspect nearest 4 pedestrians (indices 30..45) for panic-sprint direction across crosswalk.
    ped_ns = False
    ped_sn = False
    for pdx, pdy, _, pvy_rel, present in pedestrians:
        pvy = ego_vy + pvy_rel
        py = ego_y + pdy
        if -2.5 < pdx < 22.0:
            if pvy < -1.5 or (-0.2 < py < 3.6 and pvy < -0.2):
                ped_ns = True
            if pvy > 1.5 or (-3.6 < py < 0.2 and pvy > 0.2):
                ped_sn = True

    t_to_run = max(0.0, run_dx / max(5.0, speed))
    pred_run_y = run_y + run_vy * t_to_run
    late_runner = pred_run_y >= 2.2
    ttc_bumper = (run_dx - 3.10) / max(4.0, ego_vx)

    max_yaw = 0.38
    max_vy = 5.2
    gain = 2.6
    brake_min = -0.95
    runner_cleared = run_dx <= 0.5 or (run_y < -2.6 and ego_y > 0.35)

    # Begin the scripted escape at observed TTC 1.4 s; runner locks its plan at 1.25 s.
    if run_dx > 4.0 and ttc_bumper > 1.4 and run_y > 10.6:  # ASSUMPTION: early observed TTC response leaves substep hull clearance.
        target_y = -1.80
        target_speed = speed
    # 2. Intersection runner evasion: once runner commits, swerve left & ease speed to pass behind its tail.
    elif not runner_cleared and ttc_bumper <= 1.4:  # ASSUMPTION: same response threshold as approach branch.
        if late_runner:
            target_y = -1.80
            target_speed = 12.6
        else:
            target_y = 2.25  # ASSUMPTION: directed runner escape inside left lane.
            # Light initial brake for 0.2 s while clearing tailgater's path, then firmer brake.
            target_speed = 7.2 if ego_y > -1.62 else 10.0
            brake_min = -0.88 if ego_y > -1.62 else -0.35
            max_yaw = 0.50
            max_vy = 6.5
            gain = 3.4
    # 3. Far crosswalk panic-sprint pedestrians (weave opposite the sprinting crowd).
    elif dist_crosswalk > 0.2:
        if ped_sn and not ped_ns:
            target_y = 1.45
        else:
            target_y = -1.80
        target_speed = 11.6
        max_yaw = 0.48
        max_vy = 6.2
        gain = 3.2
    # 4. Post-intersection oncoming + darting sidewalk biker finale (past x = 82 m).
    else:
        ego_x = 45.8 - dist_crosswalk
        # Keep crosswalk clearance speed past x=48 m when pedestrians walk N->S across oncoming/right lane.
        onc_vx = ego_vx + float(obs[20])
        sc_vx = ego_vx + float(obs[28])
        oncoming_ahead = -0.35 < onc_dx < 48.0 and onc_y > -0.2
        biker_ahead = -3.15 < sc_dx < 18.5 and (sc_y > -4.9 or sc_vy > 0.35)

        closing_onc = max(2.0, ego_vx - onc_vx)
        t_onc = onc_dx / closing_onc if oncoming_ahead else -1.0
        x_meet_onc = ego_x + ego_vx * t_onc if oncoming_ahead else -1.0
        t_sc = max(0.0, sc_dx) / max(2.5, ego_vx - sc_vx)
        x_meet_sc = ego_x + ego_vx * t_sc
        pred_sc_y = min(-1.25, sc_y + max(0.0, sc_vy) * min(0.65, t_sc))

        # Stage inner-left to pass after oncoming if gap > 6.0 m AND ego has not already dipped below -1.25.
        stage_left = (
            oncoming_ahead
            and biker_ahead
            and ego_y > -1.25
            and (x_meet_onc < x_meet_sc - 6.0)
            and ego_x >= 51.0
            and onc_dx < 30.0
        )
        left_pinched = oncoming_ahead and (not stage_left) and (ego_y <= -1.25 or x_meet_onc >= x_meet_sc - 6.0)
        committed_right = sc_dx > -3.15 and (ego_y < -2.15 or (biker_ahead and ego_y < -1.78 and sc_dx < 6.8))

        # Dive cleanly (-3.52) when sc is low before x=68.0, then recover above parked_r_7 (-3.90 + 0.90 = -3.00).
        if ego_x < 68.0 and min(sc_y, pred_sc_y) < -1.68:
            curb_floor = -3.52
        elif ego_x < 69.5:
            curb_floor = -3.04
        else:
            curb_floor = -2.92
        curb_ceil = -2.95 if ego_x < 69.5 else -2.90
        if ego_x >= 69.5 and pred_sc_y >= -1.62:
            curb_floor = -2.92
        curb_target_y = float(np.clip(pred_sc_y - 1.58, curb_floor, curb_ceil))

        max_yaw = 0.36
        max_vy = 4.8
        gain = 2.8

        if dist_crosswalk > -2.2 and ped_ns and not ped_sn:
            # Finish clearing far crosswalk N->S pedestrians cleanly in the right lane before decelerating.
            target_y = -1.80
            target_speed = 11.6
            max_yaw = 0.44
            max_vy = 5.6
            gain = 3.2
        elif oncoming_ahead and ego_y > -0.78 and (dist_crosswalk < -1.8 or onc_dx < 24.0) and not (stage_left and ego_y <= -0.50):
            # Re-enter right lane promptly after clearing crosswalk pedestrians before oncoming arrives.
            target_y = -0.62 if stage_left else -1.70
            target_speed = 8.4 if onc_dx < 18.0 else 11.4
            max_yaw = 0.38 if stage_left else 0.42
            max_vy = 5.0 if stage_left else 5.6
            gain = 3.0 if stage_left else 3.2
        elif biker_ahead and committed_right:
            # Stay cleanly inside curb margin until rear bumper completely clears sc (sc_dx <= -3.15).
            target_y = curb_target_y
            clear_lat = ego_y <= sc_y - 1.32
            recover_r7 = ego_x >= 69.8 and ego_y < -2.92
            target_speed = 8.4 if recover_r7 else (10.4 if clear_lat else 7.6)
            max_yaw = 0.40 if recover_r7 else (0.34 if ego_x >= 69.8 else 0.38)
            max_vy = 5.2 if recover_r7 else 5.0
            gain = 3.4 if recover_r7 else 3.2
        elif biker_ahead and not oncoming_ahead:
            # Left lane is open: weave cleanly left around sc.
            target_y = 0.92
            target_speed = 9.0 if (sc_dx < 7.5 and ego_y < -0.2) else 11.8
            max_yaw = 0.44 if sc_dx < 9.0 else 0.36
            max_vy = 5.6 if sc_dx < 9.0 else 4.6
            gain = 3.4 if sc_dx < 9.0 else 2.8
        elif biker_ahead and left_pinched and ego_x >= 56.5:
            # Oncoming truly pinches left lane around darting biker: dive smoothly into right curb margin.
            target_y = curb_target_y
            clear_lat = ego_y <= sc_y - 1.32
            target_speed = 9.8 if clear_lat else 7.6
            max_yaw = 0.38
            max_vy = 5.2
            gain = 3.3
        elif oncoming_ahead:
            # Stage near the inner edge of the right lane (-0.62) when oncoming clears early enough for a left weave.
            target_y = -0.62 if stage_left else -1.75
            target_speed = 8.4 if (biker_ahead and onc_dx < 14.0) else 11.6
            max_yaw = 0.36
            max_vy = 4.8
            gain = 2.9
        else:
            # Clear of oncoming and biker: glide smoothly back to right-lane center toward x = 83 m.
            target_y = -1.80
            target_speed = 9.8 if (ego_y < -2.65 and 70.0 < ego_x < 76.0) else 12.4
            max_yaw = 0.24 if (ego_y < -2.65 and ego_x > 70.0) else 0.34
            max_vy = 4.4
            gain = 2.8

    desired_vy = float(np.clip(gain * (target_y - ego_y), -max_vy, max_vy))
    desired_yaw = float(np.clip(math.atan2(desired_vy, max(4.0, speed)), -max_yaw, max_yaw))
    yaw_err = wrap_angle(desired_yaw - float(obs[3]))
    steer_angle = 1.75 * yaw_err - 0.04 * ego_vy - 0.20 * float(obs[4])
    steer_cmd = float(np.clip(steer_angle / 0.42, -1.0, 1.0))
    throttle_brake = float(np.clip(0.80 * (target_speed - ego_vx), brake_min, 0.90))
    return np.array([throttle_brake, steer_cmd], dtype=np.float32)


def record_scenario(
    policy: Callable[[np.ndarray, dict], np.ndarray],
    output_mp4: Path,
    duration_s: float | None = None,
    seed: int = 0,
    randomize: bool = True,
    options: dict[str, Any] | None = None,
    camera_mode: str = "follow",
    config: ScenarioConfig | None = None,
    reward_version: int | None = None,
) -> dict:
    """Run one episode in MuJoCo and pipe rendered RGB frames cleanly to MP4 via ffmpeg."""
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    cfg = config or ScenarioConfig(randomize=randomize)
    if duration_s is not None:
        if not math.isfinite(duration_s) or duration_s <= 0.0:  # HARD LIMIT: an explicit render duration must be finite and positive.
            raise ValueError("duration_s must be finite and positive")
        steps = int(round(duration_s / (cfg.sim_dt * cfg.substeps)))
        if steps < 1:  # HARD LIMIT: a rendered episode must contain at least one control interval.
            raise ValueError("duration_s must span at least one control interval")
        cfg = replace(cfg, max_episode_steps=steps)
    env = UrbanStreetEnv(
        render_mode="rgb_array",
        config=cfg,
        terminate_on_collision=False,
        reward_version=reward_version,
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

    def render_frame():
        frame = env.render()
        if camera_mode == "crosswalk":
            env._camera.lookat[:] = [49.0, -1.5, 0.8]  # ASSUMPTION: fixed view includes the dodge tracks and downstream impact.
            env._camera.distance = 25.0  # ASSUMPTION: full car and pedestrian context remains visible.
            env._camera.azimuth = -90.0  # ASSUMPTION: side view makes the vertical hop and rear impact readable.
            env._camera.elevation = -48.0  # ASSUMPTION: raised camera clears parked-car occlusion.
            env._renderer.update_scene(env.data, camera=env._camera)
            frame = env._renderer.render()
        if camera_mode == "phase4":
            env._camera.lookat[:] = [env.road.parking_bay_x_start + 5.0, -4.0, 0.8]  # ASSUMPTION: focus on visible pedestrian/biker cause and shoulder gate.
            env._camera.distance = 24.0  # ASSUMPTION: close framing retains both sidewalk actor and passing ego.
            env._camera.azimuth = -35.0  # ASSUMPTION: oblique view avoids the roadside building occlusion.
            env._camera.elevation = -38.0  # ASSUMPTION: see hull separation and curb descent.
            env._renderer.update_scene(env.data, camera=env._camera)
            frame = env._renderer.render()
        return frame

    obs, info = env.reset(seed=seed, options=options)
    frame = render_frame()
    assert frame is not None
    proc.stdin.write(frame.tobytes())

    try:
        for _ in range(cfg.max_episode_steps):
            action = policy(obs, info)
            obs, _, terminated, truncated, info = env.step(action)
            frame = render_frame()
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
    info["camera_mode"] = camera_mode
    info["randomize"] = randomize
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Render upgraded scene proofs with honest outcome metadata.")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/scene_upgrade/videos"))
    cfg = ScenarioConfig()
    default_seconds = cfg.max_episode_steps * cfg.sim_dt * cfg.substeps
    parser.add_argument("--duration-seconds", type=float, default=None, help=f"Render cap in seconds (default: {default_seconds:g}).")
    args = parser.parse_args()
    from streetcraft.legacy.verify import options
    summaries = {}
    for seed in range(6):  # HARD LIMIT: six scene-mode representatives from the regression matrix.
        name = f"reactive_seed_{seed}"
        summaries[name] = record_scenario(policy_reactive_gauntlet, args.out_dir / f"{name}.mp4", seed=seed, options=options(seed), duration_s=args.duration_seconds)
    for name, policy in (("naive_brake", policy_brake_in_lane), ("hold_speed", make_hold_speed_policy(11.5))):  # ASSUMPTION: canonical hold-speed baseline at 11.5 m/s.
        summaries[name] = record_scenario(policy, args.out_dir / f"{name}.mp4", randomize=False, duration_s=args.duration_seconds)
    (args.out_dir / "rollouts.json").write_text(json.dumps(summaries, indent=2))
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
