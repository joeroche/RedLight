# Inside RedLight

Driving footage, training progress, and the system behind it.

[![Watch the RedLight intro](media/intro-poster.jpg)](https://youtu.be/vy4MHJWHOkU)

[Watch the intro · 24 seconds](https://youtu.be/vy4MHJWHOkU)

## Through an occluded street

![SAC driving through the street and across the junction](media/street-drive.webp)

The blue car drives past parked cars, crosses the junction, and continues down the street. This recording uses a 50k-step SAC checkpoint on seed `6001`.

## Training over time

![PPO and SAC training timelapses extracted from the slideshow](media/training-timelapse.webp)

**PPO on the left, SAC on the right.** These are the **Original Crossing (v1)** training timelapses from the slideshow, played at 3× speed. The overlays show the checkpoint's training step as the videos advance: PPO from 250k to 1.75 million, SAC from 250k to 600k. (See [docs/MAP.md](../docs/MAP.md) for how Original Crossing differs from the Full Street clip above.)

## The training runs

| Training steps | Training runs | Summed training runtime | Evaluation episodes |
|---:|---:|---:|---:|
| **6.05M+** | **18** | **17.1 hours** | **1,050** |

Counts from archived experiments; runtime covers seven timed runs. [How these are counted](../docs/TRAINING.md).

## What learning changed

![Clear rate and collision harm for BC and SAC](media/learning-results.svg)

In an earlier 50-seed comparison at difficulty `0.15`, SAC reached **37 clears versus 12** for the initial behavior-cloned policy. Mean harm fell from **39.36 to 2.76**: **93% lower harm**, with just over **3× as many clears**. SAC learns beyond its behavior-cloned starting point. [Full experiment results](../docs/EXPERIMENTS.md).

## The control loop

![Street, perception, policy, and physical simulation in a feedback loop](media/control-loop.svg)

MuJoCo advances the physical scene at **500 Hz**. The observation builder turns that scene into a bounded, ego-centric description. The policy chooses steering and acceleration; tire forces, inertia, and contact determine what happens next.

The street environment represents **34 actor slots** in **1,000 observation values**, stacking two frames. Positions, velocities, heading, dimensions, visibility, and actor type give the policy a compact view of the traffic around it.

[Physics](../src/streetcraft/v2p1_scene.py) · [Observations](../src/streetcraft/v2p1_contract.py) · [Environment](../src/streetcraft/v2p1_env.py)

## A hidden actor stays hidden

![Visibility rays stop at a parked car before reaching an occluded pedestrian](media/occlusion.svg)

Three rays test the center and lateral edges of each actor's hull, out to **70 m**. Parked cars and buildings block those rays. The policy receives structured observations with a visibility mask; the replay camera can show the whole scene.

[Raycasts and visibility](../src/streetcraft/v2p1_env.py)

## Randomness you can replay

Each seed changes the actors, positions, speeds, and event timing. Use fresh held-out seeds for evaluation, or keep the seed and difficulty fixed to replay the same setup.

[Seeded sampling](../src/streetcraft/v2_contract.py) · [Actor behavior](../src/streetcraft/actors.py)

## How the policies learn

Behavior cloning gives the policy a starting point from demonstrations. PPO learns from fresh on-policy rollouts. SAC mixes collected experience with demonstrations in its replay buffer, so rare braking and evasive examples can be revisited during training.

```mermaid
flowchart LR
    D[Demonstrations] --> BC[Behavior cloning]
    BC --> A[Initial actor]
    R[Environment rollouts] --> PPO[PPO: fresh rollouts]
    A --> SAC[SAC: online + demonstration replay]
    PPO --> C[Checkpoint]
    SAC --> C
    C --> E[Evaluation on held-out seeds]
```

The SAC implementation includes twin critics, LayerNorm, stratified replay, and an adaptive entropy floor. Observation schemas, reward settings, and source checksums bind checkpoints to the simulator they were trained against.

[SAC and replay](../src/streetcraft/sac_rlpd.py) · [Training entry point](../src/streetcraft/train_v2.py) · [PPO](../src/streetcraft/train_ppo.py)

## Modeling in Forma

I also used Forma to model vehicle and character assets, then exported the meshes into MuJoCo.

## Find it in the repo

| Start here | What it owns |
|---|---|
| [Environment](../src/streetcraft/v2p1_env.py) | Reset, step, observations, reward, and contact accounting |
| [Scene](../src/streetcraft/v2p1_scene.py) and [actors](../src/streetcraft/actors.py) | Street geometry, vehicles, pedestrians, signals, and seeded behavior |
| [Observation contract](../src/streetcraft/v2p1_contract.py) | Feature definitions, actor slots, and compatibility hashes |
| [Training](../src/streetcraft/train_v2.py) and [SAC](../src/streetcraft/sac_rlpd.py) | Demonstrations, replay, optimization, checkpoints, and evaluation |
| [Cinema](../src/streetcraft/cinema.py) | Cameras, meshes, overlays, audio, and video export |
| [Tests](../tests) | Physics, observation, learning, legality, and replay checks |

Additional experiments, including wet-road friction and secondary impacts, live in the [experiment notes](../docs/EXPERIMENTS.md).

[Run RedLight](../README.md#run-it) · [Reward design](../LATEST_SIM_REWARDS.md) · [Media and evidence](media/SOURCES.md)
