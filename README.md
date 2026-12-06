# RedLight

A Python urban driving simulator built with MuJoCo and Gymnasium. The scene contains a red-light runner, a rear follower, a crosswalk crowd, oncoming traffic, and a cyclist/shoulder encounter.

The Python package is `streetcraft`. Both `redlight-*` and `streetcraft-*` command names are available after installation.

## Run

```sh
python -m pip install -e '.[rl]'
python -m unittest discover -s tests -v
python -m streetcraft.video --help
python -m streetcraft.train_ppo --help
```

For native Windows, use `streetcraft.train_ppo_windows` with the same training
options. It uses writable file handles for checkpoint flushes, omits POSIX
directory flushes, and retries Windows access/sharing/lock errors during checkpoint
renames and status-file replacement for up to ten seconds. Persistent errors are
reported and unpublished checkpoint data is retained. Its default output paths
are `checkpoints/sac_stationary_windows` and `runs/sac_stationary_windows`.

For example, from PowerShell with the project installed in `.venv`:

```powershell
.\.venv\Scripts\python.exe -m streetcraft.train_ppo_windows --algo sac --timesteps 200000 --n-envs 4 --gradient-steps 4 --threads 1 --device cpu --batch-size 256 --buffer-size 200000 --learning-starts 10000 --lr 0.0003 --eval-freq 25000 --seed 0 --out-dir checkpoints/sac_reward_v4_200k_windows_seed0
```

The reward version is still selected in `src/streetcraft/rewards.py`; a directory
name does not change it. Adding or editing a training module changes the source
digest, so checkpoints from the earlier implementation require a fresh run.

Use a fresh output directory for training. Checkpoints save the reward version, source digest, observation normalization, and continuation state. Old checkpoints must not resume after scene, reward, or observation changes.

The default episode budget is 30 seconds (1,500 control steps at 50 Hz). This is a tunable timeout for braking and yielding, not a required completion speed. Rendering uses the same default; pass `--duration-seconds 60` for a longer diagnostic. Saved threshold-sweep results used the previous 10.4-second budget. Recheck accumulated costs against completion and failure rewards when changing this budget.

## Policy and observations

SAC produces throttle/brake and steering commands. The current 86-value observation uses simulator state: ego motion, fixed actor identities, relative positions and velocities, road context, rolling average forward speed, and speed-window coverage. It is a privileged state benchmark. The rendered camera is for visualization; it is not a vision perception pipeline.

The scripted reactive controller provides a feasible reference. It is not a trained policy or a proof of optimality. Nearby pedestrians walking in the same direction respond to each other's measured pace and spacing. This response does not provide general crowd intelligence, opposing-flow avoidance, or guaranteed separation. Vehicle-triggered waits remain active; escape dodges and hops are removed.

Building bodies collide physically. A vehicle-pedestrian hull contact marks the pedestrian dead for the episode, disables every walking and balance actuator, and preserves impact momentum for physical knockdown and ground rest. Reset restores the pedestrian. This is a contact-based simulated death rule, not an injury-severity model. `dead_pedestrians`, `ego_pedestrian_impacts`, and `npc_pedestrian_impacts` report deaths and deduplicated impact events with vehicle, pedestrian, time, and whether the impact caused death. NPC pedestrian impacts do not terminate or penalize the ego; ego pedestrian impacts use the normal terminal crash cost.

## Reward

Select the reward function using `ACTIVE_REWARD_VERSION` at the top of
`src/streetcraft/rewards.py`. Version `1` is the original reward described below;
versions `2`, `3`, and `4` provide alternative priorities. Version `4` is active
by default.

| Weight (default config) | 1: Original | 2: Safety and smoothness | 3: Efficient progress | 4: Anti-stall and lane progress |
| --- | ---: | ---: | ---: | ---: |
| Forward displacement | 0.10 | 0.10 | 0.15 | 0.15 |
| Extra displacement reward inside right driving lane | 0 | 0 | 0 | 0.10 |
| Steering tracking error squared | 0.025 | 0.050 | 0.0125 | 0.0125 |
| Absolute throttle change | 0.001 | 0.002 | 0.0005 | 0.0005 |
| Lane exposure, per metre-second | 0.05 | 0.10 | 0.025 | 0.10 |
| Maximum low-speed cost, per second | 0.10 | 0.05 | 0.20 | 2.00 |
| Collision / timeout | -8 | -16 | -12 | -12 |
| Safe completion | +20 | +30 | +25 | +25 |

Version 2 increases collision, lane, and control costs while reducing pressure to
maintain speed. Version 3 increases progress and low-speed weights and reduces
lane and control costs to encourage timely evasions. Version 4 applies ten times
version 3's low-speed cost and four times its lane exposure cost. It adds
`0.10 * dx` when the ego center is inside the right driving lane, for a total
`0.25 * dx` progress reward there. Stopping earns no lane-progress bonus;
reversing in lane subtracts it. The low-speed penalty is linear in the speed
deficit, reaching 2 reward/second at zero or negative average forward speed.
All versions retain the two-second speed window and 4 m/s threshold by default.
Steering, lane, and low-speed
coefficients scale their corresponding `ScenarioConfig` settings. These are
experimental weight choices, not measured improvements in learned performance.

To add a version, define `reward_v5(context, config)` with the same signature and
`(reward, reward_parts)` return value as `reward_v1`, register it as
`5: reward_v5` in `REWARD_FUNCTIONS`, then set `ACTIVE_REWARD_VERSION = 5`.
Restart training or evaluation after changing the constant. All environments use
the selected version; checkpoints record it and reject incompatible loads.
Existing checkpoints from before this refactor require a fresh run under the
existing source-digest compatibility check.

For version 1, each control interval rewards forward displacement by `0.1 * dx`, capped at the goal position, and subtracts steering tracking and throttle-change costs.

- Lane departure: `0.05 * outside_distance * dt`, where outside distance is the ego center’s distance in metres beyond the nearest driving-lane boundary. This integrates distance exposure rather than counting outside intervals. Corridor exit does not terminate the episode. It permits short evasions.
- Low speed: after a full two-second window, subtract `0.1 * dt * clip((4 - average_forward_speed) / 4, 0, 1)`. Forward speed uses displacement along the road, not speed magnitude. The window and coefficients are tunable in `ScenarioConfig`.
- First physical ego collision: `-8`, terminal during training.
- Deadline without completion: `-8`, terminal.
- Safe completion past the bicycle: `+20`, terminal. The full rotated ego hull must finish inside the driving lanes or the open right shoulder. Earlier lane or corridor excursions remain soft costs and do not veto completion after re-entry.

There is no hard minimum-speed clamp. Corridor excursions remain diagnostic information. Full-horizon scene audits retain post-terminal contacts as diagnostics but freeze the episode return at its first terminal event.

## Artifacts

`runs/`, `checkpoints/`, and `.viz/` are ignored by Git. Store raw videos, score traces, and exploratory viewers there. Scene checks and scripted clears do not establish learned-policy performance. Fresh training is required for the current reward and observation schema.
