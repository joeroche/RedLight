# Repository index

Start with [current state](STATUS.md), the [project brief](PROJECT_BRIEF.md), and the document relevant to your task. [Project working rules](../AGENTS.md) apply throughout this independent repository.

The implemented neural component is a supervised pedestrian trajectory predictor using synthetic privileged XY tracks. The separate LiDAR component performs geometric filtering and DBSCAN. Tracking, sensor-to-neural integration, action conditioning, latent scene memory, MPPI, closed-loop evaluation, and RL remain unimplemented. See [STATUS.md](STATUS.md) for verification records and claim boundaries.

## Python prediction package

| File | Responsibility and entry points |
| --- | --- |
| [pyproject.toml](../pyproject.toml) | Python ≥3.10, NumPy/PyTorch dependencies, optional LiDAR test dependencies, setuptools package discovery, and the `crosswalk` command. |
| [src/crosswalk/__init__.py](../src/crosswalk/__init__.py) | Package boundary; no ROS or hardware runtime dependency. |
| [src/crosswalk/data.py](../src/crosswalk/data.py) | `SceneConfig`, `sample_track`, `dataset`, and `constant_velocity`; seeded split-specific streams for cross, wait, turn-away, and hesitation behaviors. Audit metadata stays separate from inputs. |
| [src/crosswalk/model.py](../src/crosswalk/model.py) | `PedestrianPredictor` MLP, `mixture_nll` training objective, and `displacement_metrics` with separate top-1 and oracle scores. |
| [src/crosswalk/cli.py](../src/crosswalk/cli.py) | `main`, `train`, and `evaluate`; CPU training, validation-selected checkpoint, held-out test evaluation, provenance, and saved predictions. |
| [tests/test_core.py](../tests/test_core.py) | Seven unit tests: data reproducibility/split separation, observation contract, baseline units, invalid configuration, finite gradients, mixture permutation, and oracle versus deployment selection. |

Default input is `[batch, 20, 2]`: observed XY positions at 10 Hz ending at decision time. Targets are `[batch, 30, 2]`: the next three seconds. The model returns four trajectory means `[batch, 4, 30, 2]`, logits `[batch, 4]`, and scales `[batch, 4]`. Behavior labels and future positions are excluded from inputs.

Training flows from `dataset(train/validation)` through `PedestrianPredictor` and `mixture_nll` to a validation-selected `best.pt`. Evaluation reloads that checkpoint, uses `dataset(test)`, and compares the neural forecasts with `constant_velocity`. All three splits currently share the same generator family; split separation does not establish distribution-shift generalization.

From an environment with the project installed:

```bash
python -m unittest discover -s tests -v
crosswalk --help
crosswalk train --help
crosswalk evaluate --help
```

Actual training/evaluation commands and setup are in the [README](../README.md#small-executable-starting-point). Experiments require explicit runtime/storage budgets and fresh output directories. Training saves `config.json`, `history.json`, and `best.pt`; evaluation saves `metrics.json`, `predictions.npz`, and `scenarios.json`. These generated artifacts belong outside Git.

## LiDAR / DBSCAN integration

All paths in this table are under `integrations/igvc_lidar/`. Imported files under `upstream/` retain their original contents and namespaces; local adapters live outside that directory.

| File or directory | Responsibility |
| --- | --- |
| [README.md](../integrations/igvc_lidar/README.md) | Standalone CMake/CTest instructions, optional ROS2 build/launch instructions, stream/TF requirements, limitations, and attribution. |
| [CMakeLists.txt](../integrations/igvc_lidar/CMakeLists.txt) | C++17 core library, numerical probe/parity tests, and optional `MLAI_BUILD_ROS` build. |
| [package.xml](../integrations/igvc_lidar/package.xml) | Separate `mlai_lidar` ROS2 package and dependencies. |
| [requirements-test.txt](../integrations/igvc_lidar/requirements-test.txt) | Numerical test dependencies. |
| [upstream-manifest.json](../integrations/igvc_lidar/upstream-manifest.json) | Imported file paths, upstream revision, and SHA-256 identities. |
| [tools/verify_upstream.py](../integrations/igvc_lidar/tools/verify_upstream.py) | Verify imported files against the manifest without running ROS. |
| [tools/verify_lidar.py](../integrations/igvc_lidar/tools/verify_lidar.py) | Installed ROS wrapper for the preserved organized-cloud verifier. |
| [launch/obstacles.launch.py](../integrations/igvc_lidar/launch/obstacles.launch.py) | Detector launch with optional input bridge and RViz; consumes an existing cloud stream. |
| [config/point_cloud_bridge.yaml](../integrations/igvc_lidar/config/point_cloud_bridge.yaml) | Gazebo-to-ROS clock/cloud bridge configuration. |
| [upstream/src/igvc_rl/perception/cpp/include/igvc_rl/obstacle_detection.hpp](../integrations/igvc_lidar/upstream/src/igvc_rl/perception/cpp/include/igvc_rl/obstacle_detection.hpp) | `Point`, `DetectorConfig`, `Detection`, `filter_points`, `dbscan`, and `detect_obstacles` public interface. |
| [upstream/src/igvc_rl/perception/cpp/obstacle_detection.cpp](../integrations/igvc_lidar/upstream/src/igvc_rl/perception/cpp/obstacle_detection.cpp) | Native range/height filtering and spatially indexed 3D DBSCAN. |
| [upstream/src/igvc_rl/perception/cpp/test/obstacle_core_probe.cpp](../integrations/igvc_lidar/upstream/src/igvc_rl/perception/cpp/test/obstacle_core_probe.cpp) | Numerical probe used by Python/C++ parity tests. |
| [upstream/src/igvc_rl/ros/cpp/obstacle_detector_node.cpp](../integrations/igvc_lidar/upstream/src/igvc_rl/ros/cpp/obstacle_detector_node.cpp) | PointCloud2 decoding, timestamped transform, filtering/clustering, and cloud/marker/status publications. |
| [upstream/src/igvc_rl/ros/verify_lidar.py](../integrations/igvc_lidar/upstream/src/igvc_rl/ros/verify_lidar.py) | Organized-cloud layout and timestamped TF checks for the upstream sensor configuration. |
| [upstream/tests/perception/test_cpp_obstacles.py](../integrations/igvc_lidar/upstream/tests/perception/test_cpp_obstacles.py) | Native C++ versus Python reference parity cases. |
| [upstream/tests/perception/test_obstacles.py](../integrations/igvc_lidar/upstream/tests/perception/test_obstacles.py) | Filter boundaries, DBSCAN behavior, and invalid configuration cases. |
| [upstream/tests/support/obstacle_reference.py](../integrations/igvc_lidar/upstream/tests/support/obstacle_reference.py) | NumPy/SciPy reference implementation for numerical tests. |
| [upstream/sim/gazebo/igvc_blender_course/config/](../integrations/igvc_lidar/upstream/sim/gazebo/igvc_blender_course/config/) | Preserved detector YAML and RViz configuration. |
| [upstream/robot/description/](../integrations/igvc_lidar/upstream/robot/description/) | Reference SDF/Xacro sensor geometry; not automatically spawned. |

The detector publishes filtered clouds, clusters, markers, and status. It does not identify pedestrians or produce persistent tracks for the predictor. The [integration plan](LIDAR_INTEGRATION.md) defines the missing association/tracking interface and validation gates. Numerical parity establishes implementation agreement, not measured perception accuracy.

Upstream attribution and license status are preserved in the [integration README](../integrations/igvc_lidar/README.md#attribution-and-redistribution) and manifest.

## Gazebo pedestrian environment

The [simulation guide](PEDESTRIAN_SIMULATION.md) has complete build/run commands and modeling limits. This environment does not yet contain a robot/planner or connect to the predictor.

| Path | Responsibility |
| --- | --- |
| [simulation/CMakeLists.txt](../simulation/CMakeLists.txt) | C++17/yaml-cpp build, optional Gazebo Harmonic plugin, and CTest targets. |
| [simulation/scenes/](../simulation/scenes/) | Crosswalk and room SDF geometry with YAML pedestrian starts/goals, motion settings, optional robot reference, bounds, and duration. |
| [behavior.hpp](../simulation/include/mlai_sim/behavior.hpp) and [behavior.cpp](../simulation/src/behavior.cpp) | Deterministic goal-directed crowd motion, predictive avoidance, and simultaneous updates. |
| [scenario.hpp](../simulation/include/mlai_sim/scenario.hpp) and [scenario.cpp](../simulation/src/scenario.cpp) | Strict configuration schema and footprint-bound validation. |
| [pedestrian_system.cpp](../simulation/src/pedestrian_system.cpp) | World plugin, cylinder spawning, simulation-time movement/reset, and privileged ground-truth poses. |
| [behavior_test.cpp](../simulation/tests/behavior_test.cpp) | Arrival, pedestrian/obstacle avoidance, robot velocity response, replay/order invariance, and schema checks. |
| [gazebo_test.cpp](../simulation/tests/gazebo_test.cpp) | Headless applied motion, separation, reset/replay, scene-obstacle and moving-robot fixtures, and duration checks. |

## Documentation by task

| Document | Read it for |
| --- | --- |
| [STATUS.md](STATUS.md) | Implemented capabilities, missing components, historical checks, and open decisions. |
| [PROJECT_BRIEF.md](PROJECT_BRIEF.md) | Research question, hypotheses, scope, and success criteria. |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Target neural world model, observation contract, staged model scope, and MPPI's intended role. |
| [SCENARIOS.md](SCENARIOS.md) | Initial and proposed pedestrian behaviors, variation axes, and scenario identity. |
| [DATA_AND_TRAINING.md](DATA_AND_TRAINING.md) | Input/target semantics, provenance, training stages, and experiment budgets. |
| [EVALUATION.md](EVALUATION.md) | Fair baselines, prediction metrics, oracle reporting, and proposed closed-loop evaluation. |
| [LIDAR_INTEGRATION.md](LIDAR_INTEGRATION.md) | Current detector boundary and proposed tracking/planning interfaces. |
| [PEDESTRIAN_SIMULATION.md](PEDESTRIAN_SIMULATION.md) | Gazebo scene/config layout, C++ pedestrian library/plugin, modeling limits, verification, and build/run commands. |
| [ROADMAP.md](ROADMAP.md) | Implementation stages and evidence gates. |
| [DEMO.md](DEMO.md) | Proposed presentation, visualization, demo controls, and claim boundaries. |
| [DECISIONS.md](DECISIONS.md) | Design rationale and independent-project boundaries. |
| [REFERENCES.md](REFERENCES.md) | External architecture/research references and their roles. |

## Local artifacts and maintenance

[.gitignore](../.gitignore) excludes environments, caches, generated data, checkpoints, run outputs, and build/install/log directories. Such directories are local artifacts, not source entry points. Never commit credentials or machine-specific paths.

When adding or moving entry points, update this index and its links. Update [STATUS.md](STATUS.md) when capabilities change; keep proposed features distinct from implemented and measured behavior.
