# RedLight (streetcraft) — Sim v2

MuJoCo + Gymnasium urban defensive recovery. [VISION.md](VISION.md) owns intent;
[PRD.md](PRD.md) owns behavioral goals. The frozen technical interface is
[`v2_contract.py`](src/streetcraft/v2_contract.py).

```sh
.venv/bin/pip install -e '.[rl,viz]'
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/verify_v2_witnesses.py --out-dir .viz/v2-witnesses
.venv/bin/streetcraft-render .viz/v2-witnesses/intense.npz --out .viz/replay
```

The native environment runs 500 Hz physics, 100 Hz causal NPC updates and
20 Hz policy control. Normal episodes have a 1,200-step / 60-second cap. A first
impact starts one second of physical max braking; all secondary contacts still
charge harm. A contact immediately before the normal cap can extend physical
settling beyond the cap by at most one second. Cinema accepts at most 60 seconds.
The settling transition can be shorter than 50 ms. Costs use actual elapsed time.

```python
from streetcraft import UrbanStreetEnv

env = UrbanStreetEnv()
obs, info = env.reset(seed=6000, options={
    "difficulty": 0.55,
    "record_trajectory": True,
    "enable_potholes": False,
})
# Normalized [steering, longitudinal]. Negative longitudinal means brake.
obs, reward, terminated, truncated, info = env.step([0.0, -1.0])
env.save_trajectory(".viz/example.npz")
env.close()
```

Observations are native `(776,)` float32 arrays. Each 388-value frame contains
24 ego/map/signal features and 26 actor slots of 14 features. Frames are **oldest,
current**. Physical divisors and bounds are fixed by the schema. Do not use
VecNormalize. Actor positions and relative velocities use ego heading axes.
Three rays to each hull test van, parked-car and building occlusion. Absent or
out-of-range slots are zero. Hidden slots contain only `present=1, visible=0`.
Interchangeable actor assignments are shuffled once per seeded episode; the
archive stores the mapping. No difficulty, time remaining, reaction
latch, or future fake-out result enters the observation.

NPCs use keyed seed quantiles, timestamped perception delays, physical wheel
controls and bounded forces. Signals and reactive lights reset each episode.
The football follows ballistic physics between catches and throws. Family
reactions require an observed physical curb crossing. Upright human figures use
force support because the current scene has no articulated contact feet; their
poses are not teleported during movement. There are no pedestrian hops.
Cyclists weave, glance, drift and either abort or merge. Human or cyclist vehicle
contacts disable active balance and locomotion for the rest of that episode.

Harm charges base `B` once per actor per episode, plus `k * v_rel_mps**2` for each separated impact: property `(5, .1)`,
moving vehicle `(20, .5)`, VRU `(80, 2)`. It is a relative-speed score, not Joules.
`impact_ke` is a separate diagnostic using ego mass. Solver separations shorter
than 150 ms remain one contact episode. Progress rewards `0.1` per metre; a valid
road/shoulder finish adds `20`. Oncoming, sidewalk, junction stall and active
following and bumper riding costs integrate over actual time. Timeout adds no terminal penalty.
`info` exposes every impact, components, headway applicability, minimum bumper
gap, and close-follow duration.

The retired barricade slots now hold `ped_1` and `oncoming2`. The second oncoming
car follows real traffic in the opposing lane. Both crosswalk pedestrians walk
through curb cuts. Runner arrivals, traffic spacing, speeds, family reactions,
and cyclist cues use distinct seeded quantiles. The risky football throw uses
measured ego approach time. Cyclists slow when they see the family bolt.

`RewardConfig` is a frozen dataclass in `v2_contract.py`. Pass it (or a partial
field dictionary) as `UrbanStreetEnv(reward_config=...)`. JSON in the environment
variable `STREETCRAFT_REWARD_CONFIG` supplies defaults; explicit constructor fields
override it. The witness CLI accepts `--reward-config /absolute/path/weights.json`.
For example, `{"clear_reward": 25, "oncoming_grace_seconds": 3}` changes those two
fields. Costs, following thresholds, and tier `B`/`k` weights are configurable.
Invalid or reversed harm tiers are rejected.

The standalone `streetcraft.rewards` module retains the earlier contributor's
`RewardContext`, versioned reward calculations (`1`, `2`, `3`, `4`), and registry for
offline comparisons. These helpers use the legacy `ScenarioConfig`. Their
`ACTIVE_REWARD_VERSION` constant does not select the native Sim v2 reward or
change the main legacy trainer's checkpoint reward contract. The separate
Windows legacy trainer explicitly opts into this registry (see below). Use `RewardConfig` for
Sim v2. Reward experiments require an isolated worktree and fresh training;
these alternative calculations do not establish better learned performance.
 Pass the same config to
`compute_v2_inference_hash(reward_config=...)`; it includes all resolved weights
and scene/controller sources. Reward changes do not change `OBS_SCHEMA_HASH`.

`StratifiedDemoBank.build(env, controller_factory)` collects 96 episodes, with 32
in each equal third of `[0, 1]`. Each 64-row demo batch uses quotas `(22, 21, 21)`.
No side labels are retained. The main legacy trainer and its checkpoint resume tests use numeric
`replay.npz` archives; no `replay.pkl` is written.

The witness script writes both MP4 views, contact sheets, and 1920x1080 PNGs for
runner, van, and cyclist peaks. `report.json` records exact peak times and whether
each hazard was present. An absent bolt/cut-in frame shows the fake-out context.
Human stride animation runs only in frozen trajectory replay. Witness controllers
use privileged physical state and are not learned-policy performance evidence.

Recording is opt-in. With it disabled, no recorder or recording buffers exist.
Archives contain 100 Hz qpos/qvel, lights, masks and event flags; 20 Hz pre-action
observations, mean applied steering radians and commanded acceleration, rewards
and endings; contact offsets; the schema hash and JSON metadata. All arrays load
with `np.load(path, allow_pickle=False)`. Both movies replay the same stored
trajectory; rendering never advances actors or physics. Telemetry is for replay,
not policy input. Potholes are currently visual optional scenery, not a validated
suspension perturbation model.

Witnesses read `get_physical_state()` and are **privileged scripted references**.
They do not establish learned-policy performance or general recoverability.
The runner/cyclist/family events are causal and seeded. Difficulty `1.0` has
natural moving traffic and no staged box-in. Impossible contact may emerge on
extreme seeds; no witness proves universal recoverability. Public seeds are
development evidence.
Seeds `9000–9023` are rejected by default; sealed files remain untouched.

The old 111-value simulator is retired from the default environment and renderer.
Its isolated checkpoint/policy support remains in `streetcraft.legacy`; see
[historical/README.md](historical/README.md) and the preserved
[baseline notes](historical/BASELINE.md). `train_ppo.py` still trains that historical
runtime; its continuation replay now uses numeric NPZ. Sim v2 requires fresh learner integration,
new replay, new checkpoints and the frozen schema hash. Old normalization and
weights are incompatible.

`runs/`, `checkpoints/`, and `.viz/` stay ignored. Keep failed attempts as evidence.
Notion holds short dated receipts; raw test logs, trajectories, MP4s, and contact
sheets remain in the repository workspace.

## Stage 3 experiment graph and native SAC

Run the following commands from the repository root. The graph, bank, checkpoint weights and Cinema archives live under the ignored `runs/exp_graph/` directory. On a new checkout, build the bank once with `.venv/bin/python scripts/build_v2_bank.py`, then initialize the graph with `.venv/bin/python scripts/exp_graph.py init`. An existing bank is immutable. The initial graph contains the four architecture arms and four fresh-training swaps.

```sh
.venv/bin/python scripts/exp_graph.py tree
.venv/bin/python scripts/exp_graph.py show A_ref_s0
.venv/bin/python scripts/exp_graph.py diff A_ref_s0 swap_legality_strict --config-only
.venv/bin/python scripts/exp_graph.py spawn my_swap --parent A_ref_s0 --axis legality \
  --hypothesis 'Longer oncoming grace permits a short evasive swerve.' \
  --set '{"reward_config":{"oncoming_grace_seconds":3.5}}'
.venv/bin/python scripts/launch_ilab_sweep.py --dry-run
.venv/bin/python scripts/launch_ilab_sweep.py
.venv/bin/python scripts/launch_ilab_sweep.py --refresh
```

The launcher checks home storage quota, node resources, typed A6000 GRES, existing jobs and the Python runtime before upload. It accepts an existing cluster interpreter via `--python /absolute/venv/bin/python`. It freezes a checksummed source archive and bank under `~/streetcraft-stage3/`. Each allocation unpacks private source into scratch and writes its own checkpoints. Use `--nodes my_swap` to launch a prepared child. Refresh with the same node selection to pull scheduler states, metrics and remote artifact paths. A job ID with an empty metric table means the evaluation is still pending. The remote preflight receipt records measured quota and scheduler inventory. An ambiguous submission stays marked `submitting` for reconciliation with Slurm.

The v2 learner uses fixed-scale observations and a three-band witness bank. The bank records physical reward inputs so swaps can recompute demo labels without changing transitions. Each checkpoint stores model weights, optimizers, a SHA-256 checksum, resolved reward settings, per-seed validation and development results, timing, and the minimum twin-critic Q over fixed state/action pairs. Fresh runs use the full learning schedule across all three milestones. The `best_val` and `latest` links share the retained milestone files. The v2 checkpoints support inference and post-hoc evaluation. Exact continuation of the online replay ring is available only in the legacy training path.

```sh
.venv/bin/streetcraft-train --sim v2 --node A_ref_s0 --child local_example \
  --timesteps 32 --learning-starts 8 --buffer-size 256 --n-envs 1 --eval-seeds-per-band 1
.venv/bin/streetcraft-train --sim v2 \
  --eval-checkpoint runs/exp_graph/checkpoints/local_example/latest \
  --dump-rollouts runs/exp_graph/rollouts --dev-seeds 7000 --difficulties .2 .7 1
```

Add `--render-mp4s` to the rollout command for post-hoc bird's-eye and driver views. The graph records each archive and video on its run, checkpoint and evaluation receipt. A public smoke checks execution and file compatibility. Use the matched 400k, 750k and 1M receipts to assess recovery and late collapse.

**December 3, 2026 local receipt.** Source `c6a7716593fe6df05ae4e5b01c4e485dbc9dd42e` produced the verified Stage 3 run. The frozen bank SHA-256 is `3b043f0b5d67bbe99f694cffa10a4553af765417aff20e7d73d79fba275a9004`. Two independent collections matched on all transition arrays. The witness cleared 74 of 96 episodes. The CPU reference smoke made 48 optimizer updates in 32 online transitions. It collided in all six public evaluation cases. Its three reloaded development trajectories reproduced the recorded returns. See `runs/exp_graph/GRAPH.md`, `runs/exp_graph/checkpoints/A_ref_s0_local_smoke/32/metadata.json`, and `runs/exp_graph/rollouts/`. Batch SSH denied login. The eight 1M-step runs await iLab submission.


## Windows legacy training and reward v4

`streetcraft.train_ppo_windows` explicitly uses `streetcraft.legacy.env`, with
its legacy action and observation layout, and selects the versioned reward using
`ACTIVE_REWARD_VERSION` in `src/streetcraft/rewards.py` (currently `4`). It does
not train the native Sim v2 environment. Native Sim v2 continues to use
`RewardConfig`; the main legacy trainer retains its existing reward contract.

Version 4 has ten times version 3's low-speed cost and four times its lane
exposure cost. It adds `0.10 * dx` inside the right driving lane, for a total
`0.25 * dx` progress reward there. Stopping earns no lane-progress bonus;
reversing in lane subtracts it. The speed deficit still uses a two-second window
and a 4 m/s threshold. The versioned costs scale `ScenarioConfig`: with the
current `low_speed_cost_per_second=0.2`, a full stall costs 4 reward/second in v4
(versus 0.4 in v3). The earlier 0.1 base configuration gives 2 reward/second.

The Windows trainer uses writable file handles for checkpoint flushes, omits
POSIX directory flushes, and retries Windows access/sharing/lock errors during
checkpoint renames and live/evaluation-file replacement for up to ten seconds.
Persistent errors are reported and unpublished checkpoint data is retained.
It keeps its separate pickle continuation format, including `replay.pkl`;
these checkpoints cannot be interchanged with the main legacy trainer's NPZ
checkpoints or native Sim v2 checkpoints.

From PowerShell, with the project installed in `.venv`:

```powershell
.\.venv\Scripts\python.exe -m streetcraft.train_ppo_windows --algo sac --timesteps 200000 --n-envs 4 --gradient-steps 4 --threads 1 --device cpu --batch-size 256 --buffer-size 200000 --learning-starts 10000 --lr 0.0003 --eval-freq 25000 --seed 0 --out-dir checkpoints/sac_reward_v4_200k_windows_seed0
```

Use a fresh output directory after this merge: scene, observation, reward, and
source compatibility checks reject old checkpoints. The Windows trainer's
default output paths are `checkpoints/sac_stationary_windows` and
`runs/sac_stationary_windows`. Versioned reward weights are experimental choices,
not measured improvements in learned performance.
