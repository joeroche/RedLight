# RedLight

**A MuJoCo + Gymnasium urban driving benchmark built around 500 Hz rigid-body physics, 70 m occluded raycasts, and a single `0.0–1.0` difficulty dial.**

Python import: `streetcraft`. See the [replay guide](presentation/README.md) and [reward specification](LATEST_SIM_REWARDS.md).

![Scripted MuJoCo opener](presentation/media/cold_open_preview.webp)

Scripted yard play, occluded curb dart-out, and braking recovery. This is a reference trajectory, not a learned policy rollout.

![SAC critic action fan and occlusion rays](presentation/media/sac_qfan_occlusion.webp)

Frozen SAC critic `Q(s, a)` action fan and 70 m occlusion rays on development seed `6801`, `d = 0.60`. Critic values estimate discounted return; they are not collision probabilities.

![Frozen SAC replay at three difficulty settings](presentation/media/butterfly_effect_3pane.webp)

The same frozen 200k-step SAC policy on development seed `6801` at `d = 0.20`, `0.60`, and `1.00`. The first two runs time out while waiting; the third collides.

---

## Core Engineering

- **500 Hz rigid-body MuJoCo physics:** 4-wheel dynamics, surface friction, skids, and continuous `v_rel²` collision harm—no kinematic rails or instant stops ([`v2_contract.py`](src/streetcraft/v2_contract.py)).
- **70 m occluded raycasts:** Three rays per actor hull stop at parked cars, buildings, and delivery vans (`present=1, visible=0` when blocked). Policies see structured vectors only—never RGB pixels or hidden timers.
- **Deterministic `0.0–1.0` scaling:** Quantile sampling scales traffic speeds, gaps, and hazards smoothly on one axis, backed by SHA-256 observation, reward, and checkpoint contracts ([`sac_rlpd.py`](src/streetcraft/sac_rlpd.py)).
- **Post-hoc multi-camera Cinema & Q-fan visualizer:** Renders `driver_pov`, `dad_pov`, `birdseye`, `director` cuts, spatial audio, and critic `Q(s, a)` fans strictly from saved `.npz` traces ([`cinema.py`](src/streetcraft/cinema.py)).

---

## Historical Development Results

RedLight benchmarks Behavior Cloning (`initialBC`), on-policy **PPO**, and off-policy **SAC with stratified demonstration replay (RLPD)**—combining twin critic `LayerNorm`, balanced low/medium/high difficulty replay quotas, and an adaptive entropy floor in [`train_v2.py`](src/streetcraft/train_v2.py).

These measurements come from earlier development evaluations with different scene and reward versions. Raw evaluation bundles and trained checkpoints are not included in this source release.

| Benchmark (`50` development seeds, `d = 0.15`) | Policy | Clear Rate | Collisions / Timeouts | Mean Harm |
|---|---|---:|---:|---:|
| Earlier non-unified scene | Behavior Cloning (`initialBC`) | **24%** (`12/50`) | `36` / `2` | `39.36` |
| Earlier non-unified scene | **SAC w/ demos (`200k` steps)** | **74%** (`37/50`) | **`7` / `6`** | **`2.76`** |

- **Earlier non-unified comparison:** SAC recorded `37/50` clears versus BC's `12/50`, with mean harm `2.76` versus `39.36` at `d = 0.15`. Both recorded `0/50` clears at `d = 0.65`.
- **Later strict-legality audit:** Seven policies were evaluated on development seeds `7000–7049` across `d = 0.15`, `0.65`, and `1.00` (1,050 episodes). All recorded `0/50` valid clears in each difficulty band under legal signal entry and one-second downstream recovery. SAC at 200k steps had lower mean harm than PPO at 400k steps (`1.61` vs `3.41`, `7.36` vs `10.34`, and `21.24` vs `24.24`). This comparison does not establish a general sample-efficiency advantage.
- **Stall-cost design:** A stronger stall penalty reduced timeouts (`24 → 7`) but increased collisions (`26 → 43`) in a development comparison. The [unified wrapper](src/streetcraft/v2p1_unified.py) exempts recognized red-light, queue, and hazard waits. That mechanism alone does not demonstrate that tailgating is solved.
- **Rain/triage audit:** At `d = 1.0`, one 50-seed Rain SAC evaluation reported zero child or adult hits, but vehicle contact in `20/50` episodes, property contact in `50/50`, and `0/50` valid clears. The harder Living Street and rain environments remain unsolved in these evaluations.

---

## Environments

| Environment | Module | Obs | Focus |
|---|---|---:|---|
| `UrbanStreetEnv` (Sim v2) | [`env.py`](src/streetcraft/env.py) | `776` | Base 26-slot corridor. Supported by `streetcraft-train`, `streetcraft-render`, and `verify_v2_witnesses`. |
| `UrbanStreetV2p1Env` / `UnifiedDifficultyV2p1Env` | [`v2p1_env.py`](src/streetcraft/v2p1_env.py), [`v2p1_unified.py`](src/streetcraft/v2p1_unified.py) | `1000` | 34 slots (occluding parked car), articulated limbs, VRU severity tiers, signal legality, lawful-wait shaping. |
| `TriageRainV2p2Env` | [`v2p2_triage.py`](src/streetcraft/v2p2_triage.py) | `1000` | Wet asphalt (`0.65`) + puddles (`0.28`), `4.0 s` post-crash continuation, tiered triage harm weights. |

---

## Quickstart

Requires Python `>=3.11` (macOS or Linux; set `MUJOCO_GL=egl` or `osmesa` on headless Linux).

```sh
git clone https://github.com/joeroche/RedLight.git
cd RedLight
python3 -m venv .venv
.venv/bin/python -m pip install '.[rl,viz,test]'
.venv/bin/python -m pytest
```

Run a public rollout (seeds `9000–9023` are reserved sealed holdouts):

```python
from streetcraft import UrbanStreetEnv, TriageRainV2p2Env

env = UrbanStreetEnv()
try:
    obs, info = env.reset(seed=6000, options={"difficulty": 0.55})
    obs, reward, terminated, truncated, info = env.step([0.0, -1.0])  # [steering, longitudinal]
    print(obs.shape, reward, terminated, truncated)
finally:
    env.close()

rain_env = TriageRainV2p2Env(rain=True)
obs, info = rain_env.reset(seed=6001, options={"difficulty": 0.65})
rain_env.close()
```

Generate a quick witness trace, render an MP4 (`--render-mode fast` by default; `balanced` / `quality` add shadows, MSAA, and rearview inset), or train standalone SAC:

```sh
# 1-scene witness + fast MP4 render (requires ffmpeg on PATH)
.venv/bin/python -m streetcraft.verify_v2_witnesses --quick --no-render
.venv/bin/streetcraft-render .viz/v2-witnesses/intense.npz --out .viz/v2-witnesses/intense.mp4 --camera birdseye --no-audio

# Standalone online SAC (pass --demo-bank for RLPD mixed replay)
.venv/bin/streetcraft-train --out-dir runs/local_sac --timesteps 20000 --learning-starts 1000 --seed 0
```

For `v2.1`/`v2.2` `.npz` trajectory recording, see [`scripts/record_v2p1.py`](scripts/record_v2p1.py).

---

## License

[MIT License](LICENSE). See [`CONTRIBUTING.md`](CONTRIBUTING.md) before opening a PR.
