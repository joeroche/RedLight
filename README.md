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

Use a fresh output directory for training. Checkpoints save the reward version, source digest, observation normalization, and continuation state. Old checkpoints must not resume after scene, reward, or observation changes.

## Policy and observations

SAC produces throttle/brake and steering commands. The current 86-value observation uses simulator state: ego motion, fixed actor identities, relative positions and velocities, road context, rolling average forward speed, and speed-window coverage. It is a privileged state benchmark. The rendered camera is for visualization; it is not a vision perception pipeline.

The scripted reactive controller provides a feasible reference. It is not a trained policy or a proof of optimality. Nearby pedestrians walking in the same direction respond to each other's measured pace and spacing. This response does not provide general crowd intelligence, opposing-flow avoidance, or guaranteed separation. Vehicle-triggered waits and emergency dodges remain active.

## Reward

Select the reward function using `ACTIVE_REWARD_VERSION` at the top of
`src/streetcraft/rewards.py`. Version `1` is the original reward described below;
versions `2` and `3` provide alternative priorities.

| Weight (default config) | 1: Original | 2: Safety and smoothness | 3: Efficient progress |
| --- | ---: | ---: | ---: |
| Forward displacement | 0.10 | 0.10 | 0.15 |
| Steering tracking error squared | 0.025 | 0.050 | 0.0125 |
| Absolute throttle change | 0.001 | 0.002 | 0.0005 |
| Lane exposure, per metre-second | 0.05 | 0.10 | 0.025 |
| Maximum low-speed cost, per second | 0.10 | 0.05 | 0.20 |
| Collision / timeout | -8 | -16 | -12 |
| Safe completion | +20 | +30 | +25 |

Version 2 increases collision, lane, and control costs while reducing pressure to
maintain speed. Version 3 increases progress and low-speed weights and reduces
lane and control costs to encourage timely evasions. Both retain the two-second
speed window and 4 m/s threshold by default. Steering, lane, and low-speed
coefficients scale their corresponding `ScenarioConfig` settings. These are
experimental weight choices, not measured improvements in learned performance.

To add a version, define `reward_v4(context, config)` with the same signature and
`(reward, reward_parts)` return value as `reward_v1`, register it as
`4: reward_v4` in `REWARD_FUNCTIONS`, then set `ACTIVE_REWARD_VERSION = 4`.
Restart training or evaluation after changing the constant. All environments use
the selected version; checkpoints record it and reject incompatible loads.
Existing checkpoints from before this refactor require a fresh run under the
existing source-digest compatibility check.

Each control interval rewards forward displacement by `0.1 * dx`, capped at the goal position, and subtracts steering tracking and throttle-change costs.

- Lane departure: `0.05 * outside_distance * dt`, where outside distance is the ego center’s distance in metres beyond the nearest driving-lane boundary. This integrates distance exposure rather than counting outside intervals. Corridor exit does not terminate the episode. It permits short evasions.
- Low speed: after a full two-second window, subtract `0.1 * dt * clip((4 - average_forward_speed) / 4, 0, 1)`. Forward speed uses displacement along the road, not speed magnitude. The window and coefficients are tunable in `ScenarioConfig`.
- First physical ego collision: `-8`, terminal during training.
- Deadline without completion: `-8`, terminal.
- Safe completion past the bicycle: `+20`, terminal.

There is no hard minimum-speed clamp. Corridor excursions remain diagnostic information. Full-horizon scene audits retain post-terminal contacts as diagnostics but freeze the episode return at its first terminal event.

## Artifacts

`runs/`, `checkpoints/`, and `.viz/` are ignored by Git. Store raw videos, score traces, and exploratory viewers there. Scene checks and scripted clears do not establish learned-policy performance. Fresh training is required for the current reward and observation schema.
