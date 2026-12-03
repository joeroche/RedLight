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

Observations are native `(496,)` float32 arrays. Each 248-value frame contains
24 ego/map/signal features and 16 actor slots of 14 features. Frames are **oldest,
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
Invalid or reversed harm tiers are rejected. Pass the same config to
`compute_v2_inference_hash(reward_config=...)`; it includes all resolved weights
and scene/controller sources. Reward changes do not change `OBS_SCHEMA_HASH`.

`StratifiedDemoBank.build(env, controller_factory)` collects 96 episodes, with 32
in each equal third of `[0, 1]`. Each 64-row demo batch uses quotas `(22, 21, 21)`.
No side labels are retained. Legacy checkpoint resume tests use numeric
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
