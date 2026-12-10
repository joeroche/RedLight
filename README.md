# RedLight

### Driving decisions under uncertainty.

A MuJoCo + Gymnasium benchmark for urban driving: occluded pedestrians, crossing traffic, wet roads, and the cost of getting a decision wrong.

[![RedLight intro — a curb-side encounter from the sidewalk and the driver's seat](presentation/media/intro-poster.jpg)](https://youtu.be/vy4MHJWHOkU)

[Watch the intro · 24 seconds](https://youtu.be/vy4MHJWHOkU)

[Visual tour](presentation/README.md) · [Experiments](docs/EXPERIMENTS.md) · [Reward design](LATEST_SIM_REWARDS.md)

## The street is only partly visible

Parked cars hide pedestrians. Traffic closes the gap behind you. Braking buys time, but waiting forever does not clear the street.

RedLight puts those decisions in a physical simulation. Policies receive a structured, ego-centric view of the scene and control steering and acceleration. The simulator handles tire grip, skids, contact, and collision harm.

- **Physics at 500 Hz.** MuJoCo rigid-body dynamics, with rain and puddles changing tire friction.
- **Perception out to 70 m.** Raycasts stop at solid obstacles. Replay cameras show the scene from the sidewalk, driver's seat, or overhead.
- **Difficulty from 0 to 1.** A continuous control over traffic speeds, gaps, and hazards in the Living Street environment.
- **Seeded randomness.** Encounters vary in actor presence, starting positions, speeds, and event timing. The seed fixes the random draws; difficulty scales the pressure. Reuse both to compare policies on the same scene setup.
- **Learning and inspection.** Behavior cloning, PPO, and SAC with demonstration replay; recorded trajectories reveal perception and the critic's action values.

See the [visual tour](presentation/README.md) for the critic replay and difficulty comparison.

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

## Choose an environment

| Environment | What it adds | Observation size |
|---|---|---:|
| [`UrbanStreetEnv`](src/streetcraft/env.py) | Base urban corridor | 776 |
| [`UnifiedDifficultyV2p1Env`](src/streetcraft/v2p1_unified.py) | Living Street, parked-car occlusions, signal legality, lawful waiting | 1,000 |
| [`TriageRainV2p2Env`](src/streetcraft/v2p2_triage.py) | Wet asphalt, puddles, harm priorities, secondary impacts | 1,000 |

The [experiment notes](docs/EXPERIMENTS.md) cover BC, PPO, and SAC results across the scene versions.

## Render and train

Generate a development witness and render an MP4:

```sh
.venv/bin/python -m streetcraft.verify_v2_witnesses --quick --no-render
.venv/bin/streetcraft-render .viz/v2-witnesses/intense.npz --out .viz/v2-witnesses/intense.mp4 --camera birdseye --no-audio
```

Rendering needs `ffmpeg` on `PATH`. On headless Linux, set `MUJOCO_GL=egl` or `osmesa`. See [record_v2p1.py](scripts/record_v2p1.py) for Living Street trajectory recording.

Start an online SAC run, or add `--demo-bank` for demonstration replay:

```sh
.venv/bin/streetcraft-train --out-dir runs/local_sac --timesteps 20000 --learning-starts 1000 --seed 0
```

Run tests with `.venv/bin/python -m pytest`. Use development seeds for experiments; seeds `9000–9023` are reserved holdouts.

[MIT license](LICENSE).
