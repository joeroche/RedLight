# RedLight

**A MuJoCo + Gymnasium urban driving benchmark built around 500 Hz rigid-body physics, 70 m occluded raycasts, and a single `0.0–1.0` difficulty dial.**

PyPI package: `RedLight` (`import streetcraft`). See the [slide deck walkthrough](https://github.com/joeroche/RedLight/blob/main/presentation/README.md) and [reward spec](https://github.com/joeroche/RedLight/blob/main/LATEST_SIM_REWARDS.md).

<p align="center">
  <img src="https://raw.githubusercontent.com/joeroche/RedLight/main/presentation/media/cold_open_preview.webp" alt="RedLight cold-open preview: Dad POV to occluded curb dart-out and Driver POV braking recovery" width="760" />
</p>
<p align="center">
  <em>Scripted MuJoCo cinema opener: yard play → occluded curb dart-out → braking recovery.</em>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/joeroche/RedLight/main/presentation/media/sac_qfan_occlusion.webp" alt="70 m occlusion rays and SAC critic Q(s, a) action fan" width="49%" />
  <img src="https://raw.githubusercontent.com/joeroche/RedLight/main/presentation/media/butterfly_effect_3pane.webp" alt="Same frozen 200k SAC policy across difficulty 0.20, 0.60, and 1.00" width="49%" />
</p>
<p align="center">
  <em>Left: 70 m raycast visibility + frozen SAC critic <code>Q(s, a)</code> action fan (seed <code>6801</code>, <code>d=0.60</code>). Right: same policy scaled across <code>d=0.20</code>, <code>0.60</code>, and <code>1.00</code>.</em>
</p>

---

## Core Engineering

- **500 Hz rigid-body MuJoCo physics:** 4-wheel dynamics, surface friction, skids, and continuous `v_rel²` collision harm—no kinematic rails or instant stops ([`v2_contract.py`](https://github.com/joeroche/RedLight/blob/main/src/streetcraft/v2_contract.py)).
- **70 m occluded raycasts:** Three rays per actor hull stop at parked cars, buildings, and delivery vans (`present=1, visible=0` when blocked). Policies see structured vectors only—never RGB pixels or hidden timers.
- **Deterministic `0.0–1.0` scaling:** Quantile sampling scales traffic speeds, gaps, and hazards smoothly on one axis, backed by SHA-256 observation, reward, and checkpoint contracts ([`sac_rlpd.py`](https://github.com/joeroche/RedLight/blob/main/src/streetcraft/sac_rlpd.py)).
- **Post-hoc multi-camera Cinema & Q-fan visualizer:** Renders `driver_pov`, `dad_pov`, `birdseye`, `director` cuts, spatial audio, and critic `Q(s, a)` fans strictly from saved `.npz` traces ([`cinema.py`](https://github.com/joeroche/RedLight/blob/main/src/streetcraft/cinema.py)).

---

## Training & Key Results

RedLight benchmarks Behavior Cloning (`initialBC`), on-policy **PPO**, and off-policy **SAC with stratified demonstration replay (RLPD)**—combining twin critic `LayerNorm`, balanced low/medium/high difficulty replay quotas, and an adaptive entropy floor in [`train_v2.py`](https://github.com/joeroche/RedLight/blob/main/src/streetcraft/train_v2.py).

| Benchmark (`50` public seeds, `d = 0.15`) | Policy | Clear Rate | Collisions / Timeouts | Mean Harm |
|---|---|---:|---:|---:|
| Base Sim v2 | Behavior Cloning (`initialBC`) | **24%** (`12/50`) | `36` / `2` | `39.36` |
| Base Sim v2 | **SAC w/ demos (`200k` steps)** | **74%** (`37/50`) | **`7` / `6`** | **`2.76`** |

- **3× higher clear rate, 14× less harm than BC:** Mixing expert braking and evasion demonstrations into replay stopped compounding drift (`39.36 → 2.76` mean harm at `d = 0.15`, and `79.07 → 16.01` at `d = 0.65`).
- **SAC generalized better and was 2× more sample-efficient than PPO:** Across a matched `1,050`-episode audit (`seeds 7000–7049`), `200k`-step SAC with demo replay beat `400k`-step PPO on harm across every difficulty band (`1.61` vs `3.41` at `d = 0.15`; `7.36` vs `10.34` at `d = 0.65`; `21.24` vs `24.24` at `d = 1.00`). Replaying rare near-miss transitions let off-policy critics learn caution from half the environment steps.
- **Fixing the wait-vs-crash reward cliff:** Increasing naive stall penalties cut timeouts (`24 → 7`) but doubled crashes (`26 → 43`) by pushing policies to rush intersections. Exempting lawful waits (`red`, `queue`, `hazard`) while charging avoidable mid-road stalls cured tailgating without breaking red-light stops ([`v2p1_unified.py`](https://github.com/joeroche/RedLight/blob/main/src/streetcraft/v2p1_unified.py)).
- **Future direction — Unified Living Street & Rain Triage (`v2.1` / `v2.2`):** The repo also includes a harder `1,000`-dim benchmark adding parked-car blind spots, strict signal legality, `0.28`-grip rain puddles, and tiered harm weights (`child > adult > vehicle > property`). Rain SAC policies already achieved `0/50` pedestrian hits at `d = 1.0` via vehicle/property tradeoffs; achieving zero-collision clears across the full `living_street` suite is the open next frontier.

---

## Environments

| Environment | Module | Obs | Focus |
|---|---|---:|---|
| `UrbanStreetEnv` (Sim v2) | [`env.py`](https://github.com/joeroche/RedLight/blob/main/src/streetcraft/env.py) | `776` | Base 26-slot corridor. Supported by `streetcraft-train`, `streetcraft-render`, and `verify_v2_witnesses`. |
| `UrbanStreetV2p1Env` / `UnifiedDifficultyV2p1Env` | [`v2p1_env.py`](https://github.com/joeroche/RedLight/blob/main/src/streetcraft/v2p1_env.py), [`v2p1_unified.py`](https://github.com/joeroche/RedLight/blob/main/src/streetcraft/v2p1_unified.py) | `1000` | 34 slots (occluding parked car), articulated limbs, VRU severity tiers, signal legality, lawful-wait shaping. |
| `TriageRainV2p2Env` | [`v2p2_triage.py`](https://github.com/joeroche/RedLight/blob/main/src/streetcraft/v2p2_triage.py) | `1000` | Wet asphalt (`0.65`) + puddles (`0.28`), `4.0 s` post-crash continuation, tiered triage harm weights. |

---

## Quickstart

Requires Python `>=3.11` (macOS or Linux; set `MUJOCO_GL=egl` or `osmesa` on headless Linux).

```sh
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

For `v2.1`/`v2.2` `.npz` trajectory recording, see [`scripts/record_v2p1.py`](https://github.com/joeroche/RedLight/blob/main/scripts/record_v2p1.py).

---

## License

[MIT License](https://github.com/joeroche/RedLight/blob/main/LICENSE). See [`CONTRIBUTING.md`](https://github.com/joeroche/RedLight/blob/main/CONTRIBUTING.md) before opening a PR.
