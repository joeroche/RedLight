"""Bounded training and held-out prediction diagnostics; no robot control."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from .data import SceneConfig, constant_velocity, dataset
from .model import PedestrianPredictor, displacement_metrics, mixture_nll


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def train(args):
    if args.epochs < 1 or args.samples < 1 or args.batch_size < 1:
        raise ValueError("Training budgets must be positive")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    scene = SceneConfig()
    x, y, _ = dataset(args.seed, "train", args.samples, scene)
    vx, vy, _ = dataset(args.seed, "validation", args.validation_samples, scene)
    x, y, vx, vy = [torch.from_numpy(a) for a in (x, y, vx, vy)]
    model = PedestrianPredictor(scene.history, scene.horizon)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    config = {"seed": args.seed, "epochs": args.epochs, "samples": args.samples,
              "validation_samples": args.validation_samples, "batch_size": args.batch_size,
              "scene": asdict(scene), "modes": model.modes, "device": "cpu",
              "input": "observed XY histories only", "test_used_for_selection": False}
    repo = Path(__file__).resolve().parents[2]
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo,
                              capture_output=True, text=True)
    config["source_revision"] = revision.stdout.strip() or "uncommitted"
    status = subprocess.run(["git", "status", "--porcelain"], cwd=repo,
                            capture_output=True, text=True)
    config["source_dirty"] = bool(status.stdout.strip())
    config["versions"] = {"torch": str(torch.__version__), "numpy": np.__version__}
    save_json(output / "config.json", config)
    history, best = [], float("inf")
    for epoch in range(args.epochs):
        model.train()
        order = torch.randperm(len(x))
        for indices in order.split(args.batch_size):
            loss = mixture_nll(*model(x[indices]), y[indices])
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            value = mixture_nll(*model(vx), vy).item()
        history.append({"epoch": epoch + 1, "validation_nll_nats_per_trajectory": value})
        if value < best:
            best = value
            torch.save({"state_dict": model.state_dict(), "config": config}, output / "best.pt")
        print(json.dumps(history[-1]), flush=True)
    save_json(output / "history.json", history)


def evaluate(args):
    if args.samples < 1:
        raise ValueError("Evaluation sample count must be positive")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    scene = SceneConfig(**config["scene"])
    model = PedestrianPredictor(scene.history, scene.horizon, config["modes"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    x, y, metadata = dataset(config["seed"], "test", args.samples, scene)
    with torch.no_grad():
        means, logits, scales = model(torch.from_numpy(x))
        scores = displacement_metrics(means, logits, torch.from_numpy(y))
        scores["nll_nats_per_trajectory"] = mixture_nll(means, logits, scales,
                                                       torch.from_numpy(y)).item()
    cv = constant_velocity(x, scene.horizon, scene.dt)
    distances = np.linalg.norm(cv - y, axis=-1)
    report = {"scope": "Synthetic held-out track prediction, not closed-loop navigation",
              "samples": args.samples, "scene": asdict(scene), "neural": scores,
              "constant_velocity": {"ade_m": float(distances.mean()),
                                    "fde_m": float(distances[:, -1].mean())},
              "checkpoint_sha256": hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
              "split": "test", "seed": config["seed"],
              "warning": "Oracle minimum errors do not score probability calibration or safety"}
    save_json(output / "metrics.json", report)
    np.savez_compressed(output / "predictions.npz", observed=x, target=y,
                        means=means.numpy(), probabilities=logits.softmax(-1).numpy(),
                        scales=scales.numpy(), constant_velocity=cv)
    save_json(output / "scenarios.json", metadata)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--output", required=True)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--samples", type=int, default=4000)
    training.add_argument("--validation-samples", type=int, default=512)
    training.add_argument("--epochs", type=int, default=20)
    training.add_argument("--batch-size", type=int, default=128)
    training.add_argument("--threads", type=int, default=2)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--checkpoint", required=True)
    evaluation.add_argument("--output", required=True)
    evaluation.add_argument("--samples", type=int, default=1000)
    evaluation.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    (train if args.command == "train" else evaluate)(args)


if __name__ == "__main__":
    main()
