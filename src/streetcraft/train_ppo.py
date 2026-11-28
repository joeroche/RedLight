"""SB3 PPO & SAC training, 40-seed quadrant eval, OOD stress, open-loop replay, and MP4 proofs."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor, VecNormalize
import torch

from streetcraft.config import ScenarioConfig
from streetcraft.env import UrbanStreetEnv
from streetcraft.video import policy_brake_in_lane, record_scenario

QUADRANTS: tuple[tuple[str, str], ...] = (
    ("early", "ns"),
    ("early", "sn"),
    ("late", "ns"),
    ("late", "sn"),
)


def make_env_fn(
    seed: int,
    randomize: bool = True,
    terminate_on_collision: bool = True,
    steer_delta_coef: float = 0.08,
):
    """Build a worker-safe environment thunk with single-thread BLAS pinned."""

    def _init():
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        torch.set_num_threads(1)
        env = UrbanStreetEnv(
            config=ScenarioConfig(randomize=randomize, steer_delta_coef=steer_delta_coef),
            terminate_on_collision=terminate_on_collision,
        )
        env.reset(seed=seed)
        return env

    return _init


def _bucket_reason(reason: str) -> str:
    if reason.startswith("ped_"):
        return "ped"
    if reason in ("tailgater", "cyclist", "runner", "oncoming", "oob", "clear"):
        return reason
    return "other"


def load_frozen_policy(ckpt_dir: Path, algo: str = "ppo") -> tuple[Any, VecNormalize]:
    """Load saved PPO/SAC model and frozen VecNormalize observation statistics."""
    dummy = DummyVecEnv([make_env_fn(seed=0, randomize=False)])
    vec_norm = VecNormalize.load(str(ckpt_dir / "vecnormalize.pkl"), dummy)
    vec_norm.training = False
    vec_norm.norm_reward = False
    cls = SAC if algo == "sac" else PPO
    model = cls.load(str(ckpt_dir / "model.zip"), device="cpu")
    return model, vec_norm


def make_rl_policy_fn(model: Any, vec_norm: VecNormalize):
    """Return a closed-loop policy(obs, info) callable compatible with record_scenario."""

    def _policy(obs: np.ndarray, info: dict) -> np.ndarray:
        del info
        norm_obs = vec_norm.normalize_obs(obs[None, :])
        action, _ = model.predict(norm_obs, deterministic=True)
        return np.asarray(action[0], dtype=np.float32)

    return _policy


def evaluate_policy(
    model: Any,
    vec_norm: VecNormalize,
    seeds: list[int],
    randomize: bool = True,
    stratified: bool = True,
    ood_stress: bool = False,
) -> dict[str, Any]:
    """Run deterministic evaluation over seeds (stratified across 4 quadrants when enabled)."""
    env = UrbanStreetEnv(config=ScenarioConfig(randomize=randomize), terminate_on_collision=True)
    buckets = {"tailgater": 0, "cyclist": 0, "runner": 0, "oncoming": 0, "ped": 0, "oob": 0, "other": 0}
    quad_stats: dict[str, dict[str, Any]] = {f"{r}_{p}": {"total": 0, "clear": 0} for r, p in QUADRANTS}
    clears = 0
    handoff_ready = 0
    rewards: list[float] = []
    final_ys_all: list[float] = []
    final_ys_clear: list[float] = []
    clear_times: list[float] = []
    abs_dsteers: list[float] = []
    steer_jerks: list[float] = []
    per_seed: list[dict[str, Any]] = []

    try:
        for idx, seed in enumerate(seeds):
            opts: dict[str, Any] = {}
            if randomize and stratified:
                r_mode, p_mode = QUADRANTS[idx % len(QUADRANTS)]
                opts["runner_mode"] = r_mode
                opts["ped_mode"] = p_mode
            if ood_stress:
                opts["ood_stress"] = True
            obs, info = env.reset(seed=seed, options=opts or None)
            q_key = f"{info['runner_mode']}_{info['ped_mode']}"
            quad_stats[q_key]["total"] += 1

            ep_reward = 0.0
            steer_cmds: list[float] = []
            while True:
                norm_obs = vec_norm.normalize_obs(obs[None, :])
                action, _ = model.predict(norm_obs, deterministic=True)
                act = np.asarray(action[0], dtype=np.float64)
                steer_cmds.append(float(np.clip(act[1], -1.0, 1.0)))
                obs, rew, terminated, truncated, info = env.step(action[0])
                ep_reward += float(rew)
                if terminated or truncated:
                    break

            if len(steer_cmds) >= 2:
                d1 = np.abs(np.diff(steer_cmds))
                abs_dsteers.append(float(np.mean(d1)))
            if len(steer_cmds) >= 3:
                d2 = np.abs(np.diff(steer_cmds, n=2)) / (0.02**2)
                steer_jerks.append(float(np.mean(d2)))

            reason = str(info["terminal_reason"])
            rewards.append(ep_reward)
            final_ys_all.append(float(info["ego_y"]))
            cleared = bool(info["goal_reached"] and not info["ego_collision"] and not info["oob"])
            ready = bool(
                cleared
                and abs(float(info["ego_y"]) + 1.8) < 0.35
                and abs(float(info["ego_yaw"])) < 0.10
                and abs(float(info["ego_wz"])) < 0.20
            )
            if cleared:
                clears += 1
                quad_stats[q_key]["clear"] += 1
                final_ys_clear.append(float(info["ego_y"]))
                clear_times.append(float(info["time_s"]))
            else:
                buckets[_bucket_reason(reason)] += 1
            if ready:
                handoff_ready += 1

            per_seed.append(
                {
                    "seed": seed,
                    "quadrant": q_key,
                    "reason": reason,
                    "handoff_ready": ready,
                    "reward": round(ep_reward, 2),
                    "time_s": round(float(info["time_s"]), 2),
                    "ego_x": round(float(info["ego_x"]), 2),
                    "ego_y": round(float(info["ego_y"]), 3),
                    "ego_yaw": round(float(info["ego_yaw"]), 4),
                    "ego_wz": round(float(info["ego_wz"]), 4),
                }
            )
    finally:
        env.close()

    n = len(seeds)
    quad_rates = {
        k: {
            "clear_count": v["clear"],
            "total": v["total"],
            "clear_rate": round(v["clear"] / max(1, v["total"]), 4),
        }
        for k, v in quad_stats.items()
    }
    return {
        "n_episodes": n,
        "clear_count": clears,
        "clear_rate": round(clears / max(1, n), 4),
        "handoff_ready_count": handoff_ready,
        "handoff_ready_rate": round(handoff_ready / max(1, n), 4),
        "quadrant_rates": quad_rates,
        "crash_breakdown": buckets,
        "mean_reward": round(float(np.mean(rewards)), 2),
        "mean_final_ego_y_all": round(float(np.mean(final_ys_all)), 4),
        "mean_final_ego_y_clear": round(float(np.mean(final_ys_clear)), 4) if final_ys_clear else None,
        "mean_completion_time_s": round(float(np.mean(clear_times)), 3) if clear_times else None,
        "mean_abs_dsteer": round(float(np.mean(abs_dsteers)), 5) if abs_dsteers else None,
        "mean_steer_jerk": round(float(np.mean(steer_jerks)), 2) if steer_jerks else None,
        "per_seed": per_seed,
    }


def open_loop_vs_closed_loop(
    model: Any,
    vec_norm: VecNormalize,
    source_seed: int,
    source_options: dict[str, Any] | None,
    test_seeds: list[int],
) -> dict[str, Any]:
    """Compare closed-loop RL vs open-loop replay of one seed's actions across 20 stratified seeds."""
    env = UrbanStreetEnv(config=ScenarioConfig(randomize=True), terminate_on_collision=True)
    recorded_actions: list[np.ndarray] = []
    try:
        obs, _ = env.reset(seed=source_seed, options=source_options)
        while True:
            norm_obs = vec_norm.normalize_obs(obs[None, :])
            action, _ = model.predict(norm_obs, deterministic=True)
            act = np.asarray(action[0], dtype=np.float32)
            recorded_actions.append(act.copy())
            obs, _, terminated, truncated, info = env.step(act)
            if terminated or truncated:
                break
        if not info["goal_reached"]:
            raise RuntimeError(f"Source seed {source_seed} did not clear: {info}")

        ol_clears = 0
        ol_buckets = {"tailgater": 0, "cyclist": 0, "runner": 0, "oncoming": 0, "ped": 0, "oob": 0, "other": 0}
        for idx, seed in enumerate(test_seeds):
            r_mode, p_mode = QUADRANTS[idx % len(QUADRANTS)]
            env.reset(seed=seed, options={"runner_mode": r_mode, "ped_mode": p_mode})
            for step_idx in range(env.cfg.max_episode_steps):
                act = recorded_actions[min(step_idx, len(recorded_actions) - 1)]
                _, _, terminated, truncated, info = env.step(act)
                if terminated or truncated:
                    break
            if info["goal_reached"] and not info["ego_collision"] and not info["oob"]:
                ol_clears += 1
            else:
                ol_buckets[_bucket_reason(str(info["terminal_reason"]))] += 1
    finally:
        env.close()

    closed_eval = evaluate_policy(model, vec_norm, test_seeds, randomize=True, stratified=True)
    return {
        "source_seed": source_seed,
        "source_options": source_options,
        "source_action_steps": len(recorded_actions),
        "n_test_seeds": len(test_seeds),
        "open_loop_clear_count": ol_clears,
        "open_loop_clear_rate": round(ol_clears / max(1, len(test_seeds)), 4),
        "open_loop_breakdown": ol_buckets,
        "closed_loop_clear_count": closed_eval["clear_count"],
        "closed_loop_clear_rate": closed_eval["clear_rate"],
        "closed_loop_breakdown": closed_eval["crash_breakdown"],
    }


class GauntletEvalCallback(BaseCallback):
    """Save model + VecNormalize checkpoints and run 40-seed stratified eval periodically."""

    def __init__(
        self,
        train_vec_norm: VecNormalize,
        out_dir: Path,
        eval_freq: int,
        eval_seeds: list[int],
    ) -> None:
        super().__init__(verbose=1)
        self.train_vec_norm = train_vec_norm
        self.out_dir = out_dir
        self.eval_freq = eval_freq
        self.eval_seeds = eval_seeds
        self._last_eval_step = 0
        self._best_score = (-1.0, -1e9)
        self.history: list[dict[str, Any]] = []

    def _save_snapshot(self, subdir: Path) -> None:
        subdir.mkdir(parents=True, exist_ok=True)
        self.model.save(str(subdir / "model.zip"))
        self.train_vec_norm.save(str(subdir / "vecnormalize.pkl"))

    def _run_eval(self) -> None:
        step_dir = self.out_dir / f"step_{self.num_timesteps}"
        self._save_snapshot(step_dir)

        eval_dummy = DummyVecEnv([make_env_fn(seed=0, randomize=False)])
        eval_vn = VecNormalize.load(str(step_dir / "vecnormalize.pkl"), eval_dummy)
        eval_vn.training = False
        eval_vn.norm_reward = False

        summary = evaluate_policy(self.model, eval_vn, self.eval_seeds, randomize=True, stratified=True)
        eval_vn.close()

        record = {
            "timesteps": int(self.num_timesteps),
            "clear_rate": summary["clear_rate"],
            "clear_count": summary["clear_count"],
            "handoff_ready_rate": summary["handoff_ready_rate"],
            "quadrant_rates": summary["quadrant_rates"],
            "mean_reward": summary["mean_reward"],
            "mean_final_ego_y_clear": summary["mean_final_ego_y_clear"],
            "mean_completion_time_s": summary["mean_completion_time_s"],
            "mean_abs_dsteer": summary["mean_abs_dsteer"],
            "mean_steer_jerk": summary["mean_steer_jerk"],
            "crash_breakdown": summary["crash_breakdown"],
        }
        self.history.append(record)
        (self.out_dir / "eval_history.json").write_text(json.dumps(self.history, indent=2))

        score = (summary["clear_rate"], summary["mean_reward"])
        if score > self._best_score:
            self._best_score = score
            self._save_snapshot(self.out_dir / "best")

        q_str = " ".join(
            f"{k}:{v['clear_count']}/{v['total']}" for k, v in summary["quadrant_rates"].items()
        )
        print(
            f"[eval @ {self.num_timesteps:,}] clear={summary['clear_count']}/{summary['n_episodes']} "
            f"({summary['clear_rate']*100:.1f}%) [{q_str}] | ready={summary['handoff_ready_rate']*100:.1f}% | "
            f"rew={summary['mean_reward']:.1f} | y_clear={summary['mean_final_ego_y_clear']} | "
            f"jerk={summary['mean_steer_jerk']} | fails={summary['crash_breakdown']}",
            flush=True,
        )

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_eval_step >= self.eval_freq:
            self._last_eval_step = self.num_timesteps
            self._run_eval()
        return True

    def _on_training_end(self) -> None:
        if self.num_timesteps > self._last_eval_step:
            self._last_eval_step = self.num_timesteps
            self._run_eval()


def linear_schedule(initial_value: float, final_value: float = 5e-5):
    def _sched(progress_remaining: float) -> float:
        return final_value + (initial_value - final_value) * progress_remaining

    return _sched


def train(args: argparse.Namespace) -> Path:
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    n_envs = args.n_envs
    vec_env = SubprocVecEnv(
        [
            make_env_fn(
                seed=args.seed + i,
                randomize=True,
                steer_delta_coef=args.steer_delta_coef,
            )
            for i in range(n_envs)
        ],
        start_method="spawn",
    )
    vec_env = VecMonitor(vec_env)
    vec_norm = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.995)

    if args.algo == "sac":
        model: Any = SAC(
            policy="MlpPolicy",
            env=vec_norm,
            learning_rate=args.lr,
            buffer_size=300_000,
            learning_starts=10_000,
            batch_size=args.batch_size,
            tau=0.005,
            gamma=0.995,
            train_freq=1,
            gradient_steps=2,
            ent_coef="auto",
            policy_kwargs={"net_arch": [256, 256]},
            seed=args.seed,
            device="cpu",
            verbose=0,
        )
    else:
        policy_kwargs: dict[str, Any] = {
            "net_arch": {"pi": [256, 256], "vf": [256, 256]},
            "log_std_init": -0.2,
        }
        model = PPO(
            policy="MlpPolicy",
            env=vec_norm,
            learning_rate=linear_schedule(args.lr, 5e-5),
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=0.995,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=args.ent_coef,
            vf_coef=0.5,
            max_grad_norm=0.5,
            use_sde=args.use_sde,
            sde_sample_freq=args.sde_sample_freq if args.use_sde else -1,
            policy_kwargs=policy_kwargs,
            seed=args.seed,
            device="cpu",
            verbose=0,
        )

    eval_seeds = list(range(1000, 1040))
    callback = GauntletEvalCallback(
        train_vec_norm=vec_norm,
        out_dir=out_dir,
        eval_freq=args.eval_freq,
        eval_seeds=eval_seeds,
    )

    t0 = time.perf_counter()
    try:
        model.learn(total_timesteps=args.timesteps, callback=callback)
    finally:
        elapsed = time.perf_counter() - t0
        vec_norm.close()

    train_meta = {
        "algo": args.algo,
        "timesteps": args.timesteps,
        "elapsed_s": round(elapsed, 2),
        "effective_sps": round(args.timesteps / max(1e-6, elapsed), 1),
        "n_envs": n_envs,
        "n_steps": args.n_steps if args.algo == "ppo" else None,
        "batch_size": args.batch_size,
        "n_epochs": args.n_epochs if args.algo == "ppo" else None,
        "lr": args.lr,
        "ent_coef": "auto" if args.algo == "sac" else args.ent_coef,
        "gamma": 0.995,
        "gae_lambda": 0.95 if args.algo == "ppo" else None,
        "clip_range": 0.2 if args.algo == "ppo" else None,
        "use_sde": args.use_sde if args.algo == "ppo" else False,
        "sde_sample_freq": args.sde_sample_freq if (args.algo == "ppo" and args.use_sde) else None,
        "steer_delta_coef": args.steer_delta_coef,
        "net_arch": [256, 256],
        "seed": args.seed,
    }
    (out_dir / "train_meta.json").write_text(json.dumps(train_meta, indent=2))
    print(f"[{args.algo.upper()}] Training complete in {elapsed:.1f}s ({train_meta['effective_sps']} effective SPS)", flush=True)
    return out_dir / "best"


def full_checkpoint_audit(ckpt_dir: Path, algo: str) -> dict[str, Any]:
    """Run 40-seed eval, 20-seed OOD stress eval, and 20-seed open-loop vs closed-loop audit."""
    model, vec_norm = load_frozen_policy(ckpt_dir, algo=algo)
    eval_40 = evaluate_policy(model, vec_norm, list(range(1000, 1040)), randomize=True, stratified=True)
    ood_20 = evaluate_policy(
        model, vec_norm, list(range(3000, 3020)), randomize=True, stratified=True, ood_stress=True
    )

    cleared_items = [item for item in eval_40["per_seed"] if item["reason"] == "clear"]
    if cleared_items:
        src = cleared_items[0]
        r_m, p_m = src["quadrant"].split("_")
        replay = open_loop_vs_closed_loop(
            model,
            vec_norm,
            source_seed=src["seed"],
            source_options={"runner_mode": r_m, "ped_mode": p_m},
            test_seeds=list(range(2000, 2020)),
        )
    else:
        replay = {"error": "No cleared seed in 1000..1039 for open-loop replay."}

    vec_norm.close()
    audit = {
        "checkpoint": str(ckpt_dir),
        "algo": algo,
        "eval_40": eval_40,
        "ood_20": ood_20,
        "open_vs_closed_20": replay,
    }
    (ckpt_dir.parent / "audit_report.json").write_text(json.dumps(audit, indent=2))
    return audit


def render_winner_mp4s(ckpt_dir: Path, algo: str, video_dir: Path, eval_40: dict[str, Any]) -> dict[str, Any]:
    """Render canonical RL vs naive brake crash and 4 unseen quadrant MP4 proofs."""
    model, vec_norm = load_frozen_policy(ckpt_dir, algo=algo)
    rl_policy = make_rl_policy_fn(model, vec_norm)
    cleared_items = [item for item in eval_40["per_seed"] if item["reason"] == "clear"]

    video_dir.mkdir(parents=True, exist_ok=True)
    mp4s = {
        "canonical_brake_crash": record_scenario(
            policy_brake_in_lane,
            video_dir / "canonical_brake_crash.mp4",
            duration_s=4.8,
            seed=0,
            randomize=False,
        ),
        "canonical_rl_clear": record_scenario(
            rl_policy,
            video_dir / "canonical_rl_clear.mp4",
            duration_s=9.2,
            seed=0,
            randomize=False,
        ),
    }
    for q_idx, (r_mode, p_mode) in enumerate(QUADRANTS):
        q_key = f"{r_mode}_{p_mode}"
        q_cleared = [it["seed"] for it in cleared_items if it["quadrant"] == q_key]
        chosen_seed = q_cleared[0] if q_cleared else (1000 + q_idx)
        mp4s[f"rl_{q_key}"] = record_scenario(
            rl_policy,
            video_dir / f"rl_{q_key}_seed_{chosen_seed}.mp4",
            duration_s=9.2,
            seed=chosen_seed,
            randomize=True,
            options={"runner_mode": r_mode, "ped_mode": p_mode},
        )

    vec_norm.close()
    return mp4s


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and audit SB3 PPO / SAC on streetcraft.")
    parser.add_argument("--algo", choices=("ppo", "sac"), default="ppo")
    parser.add_argument("--timesteps", type=int, default=3_000_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--n-steps", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--use-sde", action="store_true")
    parser.add_argument("--sde-sample-freq", type=int, default=4)
    parser.add_argument("--steer-delta-coef", type=float, default=0.08)
    parser.add_argument("--eval-freq", type=int, default=250_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/ppo_base"))
    parser.add_argument("--video-dir", type=Path, default=Path("runs/milestone3"))
    parser.add_argument("--eval-checkpoint", type=Path, default=None)
    parser.add_argument("--render-mp4s", action="store_true")
    args = parser.parse_args()

    ckpt_dir = args.eval_checkpoint.resolve() if args.eval_checkpoint else train(args)
    audit = full_checkpoint_audit(ckpt_dir, algo=args.algo)
    if args.render_mp4s:
        mp4s = render_winner_mp4s(ckpt_dir, args.algo, args.video_dir.resolve(), audit["eval_40"])
        audit["mp4s"] = mp4s
        (ckpt_dir.parent / "audit_report.json").write_text(json.dumps(audit, indent=2))

    summary = {
        "algo": args.algo,
        "checkpoint": str(ckpt_dir),
        "eval_40": {k: v for k, v in audit["eval_40"].items() if k != "per_seed"},
        "ood_20": {k: v for k, v in audit["ood_20"].items() if k != "per_seed"},
        "open_vs_closed_20": audit["open_vs_closed_20"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
