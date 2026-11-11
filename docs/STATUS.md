# Current state

Updated: 2026-11-11, America/New_York.

## Implemented starter pieces

- Independent Python package with synthetic pedestrian XY histories.
- Cross, wait, turn-away, and hesitation behavior generators.
- Deterministic, distinct train/validation/test streams.
- Constant-velocity prediction baseline.
- Small PyTorch four-mode probabilistic trajectory predictor.
- Bounded training and explicit held-out evaluation commands, new output directories, validation-selected checkpoint, and saved metrics/predictions.
- Documentation describing the intended neural world model, research comparisons, and demo.
- Attributed C++ DBSCAN/PointCloud2 detector source, organized-cloud verifier, RViz/detector configuration, sensor reference models and numerical parity tests from IGVC branch `0ee0c35`.
- Standalone numerical build and an optional, separate `mlai_lidar` ROS2 package with input-only bridge and launch wrappers. See [integration details](LIDAR_INTEGRATION.md).
- Gazebo Harmonic pedestrian starter under `simulation/`: crosswalk/closed-room SDFs, schema-v2 YAML starts/goals, a reusable C++17/yaml-cpp reactive crowd library, and a world plugin moving cylinder pedestrians. Deterministic local steering reacts to current pedestrian positions/velocities, supported static SDF collision geometry, and an optional existing robot model. Scripted waypoints and timed behavior programs have been removed. Simulation-time pause/reset and a bounded motion duration are implemented. A diagnostic pose topic is explicitly labeled privileged simulator ground truth. See [pedestrian simulation commands and limits](PEDESTRIAN_SIMULATION.md).

## Not implemented

Learned robot-action conditioning, latent scene memory, learned multi-agent prediction, visibility-aware perception, camera/LiDAR-to-neural-input integration, pedestrian identification/tracking, robot dynamics/control in the Gazebo scenes, MPPI integration, closed-loop collision/clearance evaluation, nvblox integration, RL training, or real-world deployment. Reactive simulator pedestrians use privileged full-scene state and conservative swept-step guards; they do not establish realistic human responses, global route planning, formal collision guarantees, or validated physical contact behavior. Stochastic pedestrian behavior is not implemented. The imported detector consumes clouds but does not supply tracked-person histories or connect to the neural predictor yet. The Gazebo environment and predictor are not connected.

There is no imported winning-team neural policy, no substantial training result, no demonstrated advantage over MPPI, and no physical validation.

## Verification

Reactive pedestrian verification (2026-11-11): the goal-based C++ library and Gazebo Harmonic plugin build passed. The core tests cover free-space speed/acceleration and arrival, head-on/crossing/stationary-pedestrian encounters, swept separation, static blockers, robot velocity response, reset/replay and ID-order invariance, and strict schema rejection. Both headless scene tests exercise actual Gazebo motion, pause/reset/replay, supported SDF obstacle extraction with swept-path checks, a moving kinematic robot proxy, and a mid-route duration cutoff. This establishes operational behavior on these development fixtures, not human realism, formal collision guarantees, or model/planner quality. Development failures and passing logs are retained separately under ignored `runs/reactive-pedestrians-20261111`. No stochastic behavior, training, dependency installation, GUI validation, or hardware run was performed.

Historical prescribed-motion verification (2026-11-11, before the reactive replacement): C++ build passed on Ubuntu with Gazebo Harmonic 8.15.0 and yaml-cpp 0.8.0. All three CTest targets passed: behavior/config checks plus headless crosswalk and room integration tests. The integration tests verified cylinder collision geometry, actual applied Gazebo poses, pause, full world reset, destination stopping, and final poses after the configured duration. The separate Gazebo-disabled build and behavior test also passed. Verification used two build workers, a three-minute limit per build attempt, 45 seconds per Gazebo test, and less than 1 GiB of local artifacts. Failed resource-path and paused-test-harness attempts are preserved with subsequent test logs under ignored `runs/pedestrian-integration-20261111`; build artifacts remain under ignored `build/mlai-sim` and `build/mlai-behavior`. GUI appearance, camera/LiDAR observations, physical contacts, and navigation outcomes were not validated. The existing Python predictor suite could not run in this environment because system Python lacks PyTorch; no training or dependency installation was performed.

Initial setup verification passed seven unit tests covering the observation contract, reproducible/disjoint data streams, baseline units, finite gradients, mixture-mode permutation, and oracle-versus-top-1 scoring. Internal documentation links were checked.

LiDAR integration verification: standalone C++ library/probe build passed on macOS; 30 upstream numerical tests passed, including 18 native C++/Python parity cases and 12 reference behavior/filter cases. All 14 imported files matched the manifest. The seven predictor tests still pass. Package XML and launch/tool syntax were checked. The optional sister-package ROS build/live node were not tested on this Mac; no new remote simulation or hardware run was started for this import. The ignored local build is retained under `build/mlai-lidar` for reproducibility.

A bounded operational check trained on 32 synthetic tracks for two epochs, saved and reloaded a checkpoint, and evaluated 16 separate test tracks. Commands completed and produced finite metrics. These tiny checks are not model-quality evidence; no forecasting or navigation advantage is claimed. Their ignored local artifacts are retained under `runs/setup-check` and `runs/setup-evaluation` for reproducibility. No full training campaign, remote compute, or hardware run was started.

Full experimental results belong in individually identified run directories and reports. An independent design review supplied leakage, scoring, and claim-boundary recommendations before the complete scaffold was available; it was not a code audit.

## Open decisions

- Club presentation date and the minimum demonstration needed by then.
- Robot and observation integration in the initial Gazebo Harmonic environment; whether later interaction/world-model experiments need a different simulator or a faster reference backend.
- Whether to prioritize trajectory mixtures or future occupancy for the next model.
- Robot motion/braking assumptions and observation model for closed-loop evaluation.
- License and any later public release.

No substantial job is launched automatically. The immediate emphasis is the documented experiment, not an unbounded implementation or training campaign.
