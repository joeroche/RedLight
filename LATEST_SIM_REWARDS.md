# Latest rewards: Sim v2.2 rain/triage

Applies to `TriageRainV2p2Env`; values below are defaults.

| Factor | Reward effect |
| --- | --- |
| Forward progress | +0.10 per metre; reversing subtracts reward. |
| Successful recovery | +20 for stable, collision-free recovery with legal signal entry. |
| Oncoming lane | Costs 0.05/second, escalating to 0.25/second with prolonged exposure. |
| Sidewalk | Costs 2/second while the ego center is outside the roadway/shoulder bounds. |
| Junction stall | Costs 0.50/second when stopped below 0.5 m/s inside the junction. |
| Open-road stall | Costs 1.50/second for avoidable stops below 0.5 m/s outside the junction, before any ego impact. |
| Unsafe following | Costs 0.20/second per eligible vehicle; active bumper riding adds another 0.20/second. |
| Collisions | Each new impact costs a base amount plus squared relative-speed harm: child > adult VRU > vehicle > property > animal. |

- Recognized red-light, queue, and hazard waits are exempt from stall costs.
- Illegal red-light entry removes the completion bonus; there is no separate flat fine.
- Administrative timeout adds no terminal penalty.
- Secondary impacts during the default four-second collision continuation add harm.
- Rain changes physical friction rather than adding a separate reward term.
- There is no direct positive in-lane bonus or steering/throttle smoothness term.

The final reward is the sum of the signed components in `info["reward_parts"]`.
Source: [v2p2_triage.py](src/streetcraft/v2p2_triage.py), with inherited running costs from [v2p1_env.py](src/streetcraft/v2p1_env.py).
