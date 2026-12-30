# RedLight

A MuJoCo + Gymnasium benchmark for learning to drive through traffic, blind corners, and sudden crossings.

[![RedLight intro — a curb-side encounter from the sidewalk and the driver's seat](presentation/media/intro-poster.jpg)](https://youtu.be/vy4MHJWHOkU)

[Watch the intro · 24 seconds](https://youtu.be/vy4MHJWHOkU)

[Visual tour](presentation/README.md) · [Repo map](docs/MAP.md) · [Experiments](docs/EXPERIMENTS.md) · [Reward design](LATEST_SIM_REWARDS.md)

## Recorded work

| Training steps | Training runs | Summed training runtime | Evaluation episodes |
|---:|---:|---:|---:|
| **6.05M+** | **18** | **17.1 hours** | **1,050** |

Counts from archived experiments; runtime covers seven timed runs. [How these are counted](docs/TRAINING.md).

## The street is only partly visible

Parked cars hide pedestrians. Traffic closes the gap behind you. Braking buys time, but waiting forever does not clear the street.

RedLight puts those decisions in a physical simulation. Policies receive a structured, ego-centric view of the scene and control steering and acceleration. The simulator handles tire grip, skids, contact, and collision harm.

- **Physics at 500 Hz.** MuJoCo rigid-body dynamics, tire grip, skids, and multi-actor collisions.
- **Perception out to 70 m.** Raycasts stop at solid obstacles. Replay cameras show the scene from the sidewalk, driver's seat, or overhead.
- **Difficulty from 0 to 1.** Continuous control over traffic speeds, gaps, and hazards.
- **Seeded randomness.** Every new seed creates another version of the encounter: different actors, starting positions, speeds, and event timing.
- **Learning and inspection.** Behavior cloning, PPO, and SAC with demonstration replay; recorded trajectories reveal perception and the critic's action values.

For evaluation, use a fresh held-out seed each time to test an encounter the policy did not train on. Save the seed and difficulty to replay the same setup.

The [visual tour](presentation/README.md) walks through driving footage, training timelapses, results, and the code behind them.

## Beyond imitation

SAC goes beyond imitation. In a 50-seed evaluation, it cleared **74%** of encounters versus **24%** for its behavior-cloned starting policy, with **93% lower mean harm**. Fresh held-out seeds test it on new encounters instead of replaying the training runs. [See the comparison](docs/EXPERIMENTS.md#learning-from-demonstrations).

## Run it

Python 3.11 or newer, on macOS or Linux.

```sh
git clone https://github.com/joeroche/RedLight.git
cd RedLight
python3 -m venv .venv
.venv/bin/python -m pip install '.[rl,viz,test]'
```

```python
from streetcraft import UrbanStreetEnv

with UrbanStreetEnv() as env:
    observation, info = env.reset(seed=6000, options={"difficulty": 0.55})
    observation, reward, terminated, truncated, info = env.step([0.0, -1.0])
```

Actions are `[steering, longitudinal]`. The example applies full braking with neutral steering.

## Under the hood

The [street simulation](src/streetcraft/v2p1_env.py) models traffic and contact. The [perception contract](src/streetcraft/v2p1_contract.py) defines the policy's observations. [SAC training](src/streetcraft/train_v2.py) mixes online experience with demonstrations, and the [replay renderer](src/streetcraft/cinema.py) turns recorded trajectories into multi-camera footage.

I also used Forma to model vehicle and character assets, then exported the meshes into MuJoCo.

See [experiments](docs/EXPERIMENTS.md) for the training comparisons and additional physics experiments.

## Render and train

Generate a development witness and render an MP4:

```sh
.venv/bin/python -m streetcraft.verify_v2_witnesses --quick --no-render
.venv/bin/streetcraft-render .viz/v2-witnesses/intense.npz --out .viz/v2-witnesses/intense.mp4 --camera birdseye --no-audio
```

Rendering needs `ffmpeg` on `PATH`. On headless Linux, set `MUJOCO_GL=egl` or `osmesa`. See [trajectory recorder](scripts/record_v2p1.py) for street trajectory recording.

Start an online SAC run, or add `--demo-bank` for demonstration replay:

```sh
.venv/bin/streetcraft-train --out-dir runs/local_sac --timesteps 20000 --learning-starts 1000 --seed 0
```

Run tests with `.venv/bin/python -m pytest`. Use development seeds for experiments; seeds `9000–9023` are reserved holdouts.

[MIT license](LICENSE).
