# RedLight (streetcraft)

A Python urban driving simulator built with MuJoCo and Gymnasium. Read [VISION.md](VISION.md) for the defensive-recovery vision and [PRD.md](PRD.md) for the three-tier Sim v2 target and behavioral evaluations. [IDEAS_BACKLOG.md](IDEAS_BACKLOG.md) is optional creative scope. Notion owns durable vision, human tasks, ideas, and dated receipts; this repo owns technical specs and raw evidence.

The technical notes below describe the existing Streetcraft baseline, not completed Sim v2 features. The baseline scene contains a red-light runner, a rear follower, a crosswalk crowd, oncoming traffic, and a cyclist/shoulder encounter. Run `./scripts/brief.sh` for recent commits, working-tree status, the PRD, and the newest results-table summary.

The Python package is `streetcraft`. Both `redlight-*` and `streetcraft-*` command names are available after installation.

## Run

```sh
.venv/bin/pip install -e '.[rl,viz]'
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/streetcraft-render --help  # alias: .venv/bin/redlight-render --help
.venv/bin/streetcraft-train --help   # alias: .venv/bin/redlight-train --help
```

Use a fresh output directory for training. Checkpoints save the reward version, source digest, observation normalization, and continuation state. Old checkpoints must not resume after scene, reward, or observation changes.

Training, evaluation, and rendering use a 60-second safety cap (3,000 control steps at 50 Hz). The render CLI accepts `--duration-seconds` for diagnostics. At the safety cap the environment truncates an episode with no deadline penalty. SAC can bootstrap from the final state.

## Policy and observations

SAC produces throttle/brake and steering commands. The current 111-value observation uses simulator state: ego motion, fixed actor identities, relative positions and velocities, road context, rolling average forward speed, and speed-window coverage, actor headings relative to ego, and a physical-conflict yielding flag. It is a privileged state benchmark. The rendered camera is for visualization; it is not a vision perception pipeline.

The scripted reactive controller provides a feasible reference. It is not a trained policy or a proof of optimality. Nearby pedestrians walking in the same direction respond to each other's measured pace and spacing. This response does not provide general crowd intelligence, opposing-flow avoidance, or guaranteed separation. Pedestrians can continue crossing when ego slows to walking speed; this prevents a wait deadlock. Escape dodges and hops are removed.

Building bodies collide physically. A vehicle-pedestrian hull contact marks the pedestrian dead for the episode, disables every walking and balance actuator, and preserves impact momentum for physical knockdown and ground rest. Reset restores the pedestrian. This is a contact-based simulated death rule, not an injury-severity model. `dead_pedestrians`, `ego_pedestrian_impacts`, and `npc_pedestrian_impacts` report deaths and deduplicated impact events with vehicle, pedestrian, time, and whether the impact caused death. NPC pedestrian impacts do not terminate or penalize the ego; ego pedestrian impacts use the normal terminal crash cost.

## Traffic regimes and development checks

`reset(seed=...)` samples geometry and one of three traffic regimes deterministically. Each episode also samples the follower's speed, gap, reaction delay, braking authority, and aggressiveness. The follower measures rotated hull overlap, gap, and closing speed through its delayed perception queue. It tracks its lane and responds to traffic and pedestrians. There is no charging latch or low-speed pursuit override.

- A: a patient follower and a cyclist that stays on the sidewalk allow straight braking and waiting.
- B: a faster follower permits a moving lateral yield, a pass by the follower, and a merge behind it. The downstream cyclist merge remains active.
- C: a tight, late-reacting follower retains the runner, oncoming, crowd, and cyclist conflicts for hard evasive maneuvers.

Use `options={"regime": "A"}` (or B/C) for a matched development control. Fixed, nonrandom episodes retain the canonical C scene. The family label and sampled driver parameters are diagnostics, not policy inputs. Driver preference and the delay queue remain hidden state; this is not a fully observed Markov-state claim.

The original observation slots 0–85 keep their order. Slots 86–109 append `(cos(relative_heading), sin(relative_heading))` for each of the same twelve actor identities. Slot 110 is the yielding flag. Actor blocks at 10–69 contain `(dx, dy, dvx, dvy, presence)`: follower 10–14, oncoming 20–24, and five pedestrians 35–59. Inactive cyclist slots, including heading, are zero. Relative velocity uses world axes; headings use ego's heading.

Run the development maneuver and reward audit with optional ten-fps videos and contact sheets:

```sh
.venv/bin/pip install -e '.[rl,viz]'
.venv/bin/python -m streetcraft.verify_regimes --out-dir .viz/dev-audit --videos
```

This uses public seeds 4000 (A), 4003 (B), and 4005 (C). It saves JSON metrics, compressed 50 Hz traces, three MP4s, and three contact sheets. It also checks matched straight-braking controls and longer waits. No confirmatory holdout cases are used. The older `streetcraft.verify` scene-audit CLI enforces the former forced-swerve gates; do not use its all-baselines-fail gate for this multi-regime benchmark.

## Reward

Each control interval rewards forward displacement by `0.1 * dx`, capped at the goal position, and subtracts steering tracking and throttle-change costs.

- Lane departure costs `0.05 * outside_distance * dt`, using the ego center’s distance beyond the right driving lane. Sidewalk and other off-road travel add `0.10 * off_road_distance * dt`, using the distance to the nearer of the main road and cross street. Both distances are in metres. Corridor exit permits short evasions and carries a continuous cost.
- Low speed costs `0.2 * dt * clip((4 - average_forward_speed) / 4, 0, 1)` after a full two-second window. Forward speed uses displacement along the road. Measured or predicted hull conflicts waive up to 12 seconds of speed deficit until average forward progress returns to 4 m/s. The actor observes whether the waiver is active. The window, waiver duration, and coefficients are tunable in `ScenarioConfig`.
- First physical ego collision: `-8`, terminal during training.
- Safety cap without completion: `0` deadline penalty, truncated with reason `timeout`. Interval costs still apply.
- Safe completion past the bicycle: `+20`, terminal. The full rotated ego hull must finish inside the driving lanes or the open right shoulder. Earlier lane or corridor excursions remain soft costs and do not veto completion after re-entry.

At 50 Hz, `gamma=0.995` retains 0.665% of a reward at 20 s. Pass 4 uses `--gamma 0.999`, which retains 36.77% at 20 s and 4.97% at 60 s. The CLI keeps 0.995 as the historical default and rejects a changed discount on resume. The undiscounted reward-bound test covers in-corridor clears within 20 s.

The compatibility version is `interval-v11-60s-trunc-low-speed-off-road`. Source or reward mismatches require fresh replay and normalization.

There is no hard minimum-speed clamp. Corridor excursions remain diagnostic information. Full-horizon scene audits retain post-terminal contacts as diagnostics but freeze the episode return at its first terminal event.

## Artifacts

`runs/`, `checkpoints/`, and `.viz/` are ignored by Git. Store raw videos, score traces, and exploratory viewers there. Scene checks and scripted clears do not establish learned-policy performance. Fresh training is required for the current reward and observation schema.

Pass 3 harness: `streetcraft-train --regime {all,A,B,C}` applies the selected
regime on every worker reset and to the `1000–1039` training validation cases.
Fresh training does not evaluate the legacy `4000–4039` diagnostics.
`eval-history.json` (also `eval_history.json`) and `training-status.json` retain
SAC losses and a fixed 256-transition replay critic probe (`q_mean`, `q_max`,
both critics, normalized observations and stored replay actions).

Evaluate a saved compatible checkpoint with
`streetcraft-train --eval-checkpoint PATH --eval-dev-suite --video-dir OUT`.
The frozen development suite uses `5000–5009` forced A, `5010–5019` forced B,
and `5020–5029` forced C. It reports ten episodes per regime, thirty total.
Maneuver tags use physical follower passage, lane excursion, and minimum speed;
they describe observed behavior and do not establish safety or optimality.
