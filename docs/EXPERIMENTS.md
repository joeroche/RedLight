# Experiments

RedLight's development runs compare behavior cloning (BC), PPO, and SAC with demonstration replay. Scene and reward versions matter: the early corridor results and the later strict street audit use different completion criteria.

## Learning from demonstrations

An earlier 50-seed corridor evaluation at difficulty `0.15` compared the initial BC policy with SAC after 200k steps:

| Policy | Clears | Collisions | Timeouts | Mean harm |
|---|---:|---:|---:|---:|
| Initial BC | 12/50 | 36 | 2 | 39.36 |
| SAC with demonstrations, 200k steps | 37/50 | 7 | 6 | 2.76 |

At difficulty `0.65`, both policies recorded `0/50` clears. Mean harm was `79.07` for BC and `16.01` for SAC.

## The harder street audit

Seven policies were evaluated on development seeds `7000–7049` at difficulties `0.15`, `0.65`, and `1.00`: 1,050 episodes in total. A valid clear required legal signal entry and one second of stable downstream recovery. All seven policies recorded `0/50` valid clears in each difficulty band.

SAC at 200k steps produced less mean harm than PPO at 400k steps in this comparison:

| Difficulty | SAC 200k | PPO 400k |
|---:|---:|---:|
| 0.15 | 1.61 | 3.41 |
| 0.65 | 7.36 | 10.34 |
| 1.00 | 21.24 | 24.24 |

## Waiting has a cost

A stronger stall penalty reduced timeouts from `24` to `7`, while collisions rose from `26` to `43` in a development comparison at difficulty `0.65`. The street wrapper now exempts recognized red-light, queue, and hazard waits while charging for avoidable open-road stalls.

See the [reward specification](../LATEST_SIM_REWARDS.md) for the street environment defaults.

## Wet-road experiment

This experiment adds wet asphalt and two puddle zones. Friction changes from `1.00` on dry asphalt to `0.65` on wet asphalt and `0.28` inside puddles. A four-second continuation after contact captures secondary impacts.

The experiment also tests different impact weights and a `1.50/s` avoidable-stall cost:

| Actor | Collision cost at relative speed v |
|---|---|
| Child | 140 + 3.0 v² |
| Adult pedestrian or cyclist | 75 + 2.0 v² |
| Vehicle | 22 + 0.5 v² |
| Property | 4 + 0.1 v² |

Implementation: [experimental environment](../src/streetcraft/v2p2_triage.py).

A 50-seed SAC evaluation of this experiment at difficulty `1.00` recorded:

| Measure | Result |
|---|---:|
| Valid clears | 0/50 |
| Episodes with child contact | 0/50 |
| Episodes with adult contact | 0/50 |
| Episodes with vehicle contact | 20/50 |
| Episodes with property contact | 50/50 |
| Episodes with multiple impacts | 28/50 |
| Mean native harm | 16.23 |

These are historical development measurements. The source checkout includes the simulator and training tools; evaluation bundles and trained checkpoints are stored separately.

[RedLight](../README.md) · [Visual tour](../presentation/README.md) · [Reward design](../LATEST_SIM_REWARDS.md)
