# RedLight Repo Map (Plain English)

Start here. Over time this repo accumulated several simulator generations with internal names (`v1`, `v2`, `v2p1`, `v2p2`, `legal-v4`). This page maps each name to what it actually is and which numbers belong to which run.

## The environments

| Plain name | Internal name(s) | Key files | What it is |
|---|---|---|---|
| **Original Crossing** | v1, `scene_builder` | `src/streetcraft/scene_builder.py`, `checkpoints/{sac_run,ppo_base,ppo_smooth,ppo_gauntlet}` | Single-block crossing: parked cars, cyclist, red crossing car, oncoming car, two crosswalk pedestrians. No yard/kid. |
| **Corridor (early v2)** | `v2`, `env.py` | `src/streetcraft/env.py`, `src/streetcraft/v2_contract.py` | Adds parked-car occlusion rays and the family/yard hazard, scored without the later strict signal-entry legality requirement. |
| **Full Street** | `v2.1`, `living_street`, `v2p1` | `src/streetcraft/v2p1_env.py`, `src/streetcraft/v2p1_scene.py`, `src/streetcraft/v2p1_unified.py` | Unified continuous-difficulty street (0.0 to 1.0) with strict legal signal entry and 1-second downstream recovery. |
| **Wet Road** | `v2.2`, `triage`, `v2p2` | `src/streetcraft/v2p2_triage.py` | Experimental friction drop (`1.00` dry / `0.65` wet / `0.28` puddles), 4 s post-contact continuation, and harm weights. |
| **Renderer** | Cinema | `src/streetcraft/cinema.py`, `src/streetcraft/cinema_scene.py`, `src/streetcraft/cinema_meshes.py` | Post-hoc MuJoCo replay renderer. Clean default preserves vehicle paint through contact with **no** black skid streaks, black wreck swaps, debris, or smoke puffs. |
| **Archive** | Legacy effects | `archive/legacy-cinema-effects/` | Frozen copy of the retired skid/wreck/smoke renderer. Design history only. |

## Do not mix numbers across runs

Each result below belongs **only** to its own environment and checkpoint:

| Run | Environment | Evaluation | Result |
|---|---|---|---|
| **Original SAC (`sac_run`, seed 100)** | Original Crossing (v1) | 100 dev seeds (`4000–4099`) | `0%` (0k) → `0%` (250k) → `42%` (500k) → **`45%` (600k)**; rules baseline `100%` |
| **Original PPO (`ppo_base`, `ppo_smooth`)** | Original Crossing (v1) | 40-case eval (`eval_history.json`) | **`0/40`** clears across all saved checkpoints (`sac_run`: `17/40 = 42.5%`) |
| **Portfolio dense SAC (`redlight-take`, seed 100)** | Original Crossing (v1) | 25 checkpoints (0–600k every 25k), dev scan | Seed `4027` clears at 500k & 550k; 100-seed scan: `5%` (550k), `0%` (575k), `0%` (600k) |
| **BC → SAC with demos (retained direct)** | Corridor (early v2, `d=0.15`) | 50 dev seeds (`sac_existing_50seed.json`) | BC **`12/50` (24%, harm 39.36)** → SAC 200k **`37/50` (74%, harm 2.76)** |
| **7-model legality audit** | Full Street (v2.1, seeds `7000–7049`) | 7 models × 3 bands × 50 seeds = 1,050 eps | **`0/50`** valid clears for all 7 policies (lower harm for SAC 200k vs. PPO 400k: `1.61` vs `3.41` at `d=0.15`) |
| **Wet Road SAC (`bc-rain200k`, `d=1.00`)** | Wet Road (v2.2) | 50 dev seeds | **`0/50`** valid clears; `0/50` child, `0/50` adult, `20/50` vehicle, `50/50` property; mean native harm `16.23` |

## Rules to keep the repo organized

1. **One canonical folder per artifact.** Do not leave key checkpoints or receipts in `/tmp/` or outside `docs/MAP.md`.
2. **Every metric carries its exact run and environment name.** Never put a Corridor (`74%`) stat on a Full Street (`0/50`) video caption.
3. **Never delete historical evidence**; archive retired visuals under `archive/` with a short README.

## Post-release TODO

- Re-run or pull fine-grained Full Street (v2.1) checkpoints if a dense multi-event Full Street slider is needed later (the original `sac_step_0050000_s6001_d0.15_0.npz` symlink pointed to a deleted `/tmp/` directory, and the retained `74%` corridor `step-0200000.zip` weights are no longer in `/common/home/jdr317/`).
