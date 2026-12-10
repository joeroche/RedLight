# Reward design

The street environment rewards progress and stable recovery, and charges for collision harm, unsafe following, and avoidable delay.

| Factor | Default reward effect |
|---|---|
| Forward progress | +0.10 per metre; reversing subtracts reward. |
| Successful recovery | +20 for stable, collision-free recovery with legal signal entry. |
| Oncoming lane | Costs 0.05/second, escalating with prolonged exposure. |
| Sidewalk | Costs 2/second while the ego center is outside roadway/shoulder bounds. |
| Junction stall | Costs 0.50/second when stopped below 0.5 m/s inside the junction. |
| Open-road stall | The street wrapper charges 0.50/second for avoidable stops below 0.5 m/s outside the junction. |
| Unsafe following | Costs 0.20/second per eligible vehicle; active bumper riding adds another 0.20/second. |
| Collision harm | Each new impact adds a cost based on actor type and squared relative speed. |

Recognized red-light, queue, and hazard waits are exempt from stall costs. Illegal red-light entry removes the completion bonus. Administrative timeout adds no terminal penalty.

The signed components are available in `info["reward_parts"]`. Defaults come from the [reward configuration](src/streetcraft/v2_contract.py), [environment](src/streetcraft/v2p1_env.py), [signal accounting](src/streetcraft/v2p1_legality.py), and [street wrapper](src/streetcraft/v2p1_unified.py).

Wet-road friction, a four-second impact continuation, and alternative collision weights are separate [experiments](docs/EXPERIMENTS.md#wet-road-experiment).
