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

Each control interval rewards forward displacement by `0.1 * dx`, capped at the goal position, and subtracts steering tracking and throttle-change costs.

- Lane departure: `0.05 * outside_distance * dt`, where outside distance is the ego center’s distance in metres beyond the nearest driving-lane boundary. This integrates distance exposure rather than counting outside intervals. Corridor exit does not terminate the episode. It permits short evasions.
- Low speed: after a full two-second window, subtract `0.1 * dt * clip((4 - average_forward_speed) / 4, 0, 1)`. Forward speed uses displacement along the road, not speed magnitude. The window and coefficients are tunable in `ScenarioConfig`.
- First physical ego collision: `-8`, terminal during training.
- Deadline without completion: `-8`, terminal.
- Safe completion past the bicycle: `+20`, terminal.

There is no hard minimum-speed clamp. Corridor excursions remain diagnostic information. Full-horizon scene audits retain post-terminal contacts as diagnostics but freeze the episode return at its first terminal event.

## Artifacts

`runs/`, `checkpoints/`, and `.viz/` are ignored by Git. Store raw videos, score traces, and exploratory viewers there. Scene checks and scripted clears do not establish learned-policy performance. Fresh training is required for the current reward and observation schema.
