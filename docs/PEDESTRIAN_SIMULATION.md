# Gazebo pedestrian simulation

This is an implemented starter environment for the neural world-model project: local SDF scenes, YAML pedestrian starts/goals, a reusable deterministic reactive C++ motion library, and a Gazebo Harmonic world plugin. It is a classical synthetic behavior generator, not a learned model or RL policy. There is no robot, planner, neural-input adapter, or perception pipeline in these scenes yet.

## Files and responsibilities

| Path | Responsibility |
| --- | --- |
| [simulation/scenes/crosswalk/scene.sdf](../simulation/scenes/crosswalk/scene.sdf) | One crosswalk on a road with sidewalks and local primitive geometry. |
| [simulation/scenes/crosswalk/pedestrians.yaml](../simulation/scenes/crosswalk/pedestrians.yaml) | Four development/demo pedestrians: opposing and crossing goals plus one arrived pedestrian. |
| [simulation/scenes/room/scene.sdf](../simulation/scenes/room/scene.sdf) | Closed rectangular room with four walls and a floor. |
| [simulation/scenes/room/pedestrians.yaml](../simulation/scenes/room/pedestrians.yaml) | Room starts/goals using the same behavior engine. |
| [simulation/include/mlai_sim/behavior.hpp](../simulation/include/mlai_sim/behavior.hpp) and [behavior.cpp](../simulation/src/behavior.cpp) | Goal-directed crowd motion, predictive avoidance, bounded acceleration, arrival, and reset. |
| [scenario.hpp](../simulation/include/mlai_sim/scenario.hpp) and [scenario.cpp](../simulation/src/scenario.cpp) | Strict YAML loading, field validation, unique IDs, nonoverlapping starts, and rectangular footprint bounds. |
| [pedestrian_system.cpp](../simulation/src/pedestrian_system.cpp) | World plugin; creates cylinder models, advances behavior on simulation time, applies poses, and publishes privileged ground truth. |
| [CMakeLists.txt](../simulation/CMakeLists.txt) | Standalone C++17 build; optional Gazebo integration. |
| [simulation/tests/](../simulation/tests/) | Behavior/config checks and actual headless Gazebo integration checks. |

The scene SDF selects YAML through the plugin's `<scenario>crosswalk/pedestrians.yaml</scenario>` element (or `room/pedestrians.yaml`). Relative paths resolve through `GZ_SIM_RESOURCE_PATH`, which the run commands below set to `simulation/scenes`. They do not depend on the shell's working directory. Absolute scenario paths are also accepted for local experiments; do not commit machine-specific paths. No remote models or Fuel downloads are needed.

## Build

Target: ROS2 Jazzy's Gazebo Harmonic (`gz-sim8`) on Ubuntu 24.04, CMake, a C++17 compiler, and yaml-cpp. The simulator has no ROS node dependency; sourcing ROS here exposes its Gazebo vendor libraries. Jazzy/Harmonic is an [officially supported pairing](https://gazebosim.org/docs/harmonic/ros_installation/). Install the distribution's development packages if needed (`build-essential`, `cmake`, `libyaml-cpp-dev`, `ros-jazzy-ros-gz`, and the Gazebo development/vendor packages).

From the repository root:

```bash
source /opt/ros/jazzy/setup.bash
cmake -S simulation -B build/mlai-sim -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build/mlai-sim --parallel 2
ctest --test-dir build/mlai-sim --output-on-failure
```

To build just the behavior library and its tests without Gazebo or ROS:

```bash
cmake -S simulation -B build/mlai-behavior -DMLAI_BUILD_GAZEBO=OFF
cmake --build build/mlai-behavior --parallel 2
ctest --test-dir build/mlai-behavior --output-on-failure
```

## Run and switch scenes

Set the plugin search path and use a dedicated transport partition in each participating terminal:

```bash
source /opt/ros/jazzy/setup.bash
export GZ_SIM_SYSTEM_PLUGIN_PATH="$PWD/build/mlai-sim${GZ_SIM_SYSTEM_PLUGIN_PATH:+:$GZ_SIM_SYSTEM_PLUGIN_PATH}"
export GZ_SIM_RESOURCE_PATH="$PWD/simulation/scenes${GZ_SIM_RESOURCE_PATH:+:$GZ_SIM_RESOURCE_PATH}"
export GZ_PARTITION=mlai-pedestrian-demo
gz sim -r simulation/scenes/crosswalk/scene.sdf
```

The GUI should display four blue cylinders. Three react to one another on their way to their goals; one has already arrived and stays put. Stop with Ctrl-C. Run the room with the same compiled plugin:

```bash
gz sim -r simulation/scenes/room/scene.sdf
```

Each configuration allows 30 seconds of pedestrian motion, after which positions remain fixed until reset. Gazebo and the GUI remain open. For a bounded server-only check (no display needed), run 3,200 steps at the configured 0.01-second timestep, with a 45-second wall-clock limit:

```bash
timeout 45s gz sim -s -r --iterations 3200 simulation/scenes/crosswalk/scene.sdf
```

The normal run does not record datasets or video. For verification, keep builds to two workers, each build attempt to three minutes, each headless test to 45 seconds, and total local build/log artifacts below 1 GiB. CTest enforces 10 seconds for the behavior suite and 45 seconds per Gazebo test. Any later data collection or training needs its own explicit runtime/storage budget and new output directory.

Read the diagnostic pose stream in another terminal using the same `GZ_PARTITION`:

```bash
gz topic -e -t /world/mlai_crosswalk/mlai/ground_truth/pedestrians
```

For the room, replace `mlai_crosswalk` with `mlai_room`. Messages are `gz.msgs.Pose_V`, published at up to 10 Hz of simulation time with a world-frame timestamp and `source=privileged_simulator_ground_truth`. They contain actual Gazebo cylinder poses and stable configured names, not behavior labels or future positions. They are not perception/tracking measurements, and are not connected to the neural predictor.

The following commands target only this dedicated crosswalk world. Substitute the room world name when appropriate:

```bash
# Pause; use pause: false to resume.
gz service -s /world/mlai_crosswalk/control \
  --reqtype gz.msgs.WorldControl --reptype gz.msgs.Boolean \
  --timeout 2000 --req 'pause: true'

# Restore initial positions, velocities, controller state, and simulation time.
gz service -s /world/mlai_crosswalk/control \
  --reqtype gz.msgs.WorldControl --reptype gz.msgs.Boolean \
  --timeout 2000 --req 'reset: {all: true}'
```

## Goal-based schema (version 2)

All positions are ground-plane XY in the world frame, in meters. Times are seconds, speeds meters/second, accelerations meters/second², and headings radians. Cylinder model origins remain at z=0 and geometry is centered at half its height.

```yaml
schema_version: 2
frame: world
duration_s: 30
bounds: [-6, 6, -8, 8]  # min_x, max_x, min_y, max_y
motion:                  # optional shared controller settings
  horizon_s: 2
  acceleration_mps2: 2
  clearance_m: 0.15
pedestrians:
  - id: pedestrian_example
    start: [-4, 0]
    goal: [4, 0]
    speed_mps: 1.2        # optional preferred speed
    radius_m: 0.3        # optional body footprint radius
    height_m: 1.7        # optional cylinder height
```

Only `id`, `start`, and `goal` are required per pedestrian. Paths are computed during simulation; there are no scripted waypoints, pauses, behavior labels, or random draws. Version 1 configurations are rejected. Remove the old `behavior`, `waypoints`, and `start_delay_s` fields and provide `goal`. A pedestrian with `start == goal` is already arrived; arrived pedestrians remain as stationary obstacles for the others. Arrival tolerance is 0.06 m, followed by stopping.

Defaults: heading 0, speed 1.2, radius 0.3, height 1.7; the shared motion defaults are shown above. Require 1–64 pedestrians, unique IDs matching `[A-Za-z][A-Za-z0-9_]{0,63}`, finite numeric fields, positive speed ≤5, radius ≤2, height ≤3, and duration in (0, 3600]. Horizon must be in [0.5, 5], acceleration in (0, 10], and clearance in [0, 1]. Initial body footprints must not overlap. Starts/goals must fit inside the declared rectangle and outside extracted static obstacle proxies. Unknown/duplicate keys and invalid supplied values fail rather than selecting defaults.

## Reactive motion

The library evaluates 42 steering/speed candidates against a short prediction horizon using the same current position/velocity snapshot for every pedestrian. Other agents are extrapolated using their current velocity, not their true future. Close-range separation and a deterministic right-side passing preference help resolve conflicts. Candidate costs balance progress toward the goal, steering preference, predicted clearance, and static obstacle/bound violations. Decisions are committed together. IDs are sorted so reordering the YAML list does not change pedestrian updates.

Normal changes in velocity are limited by the configured acceleration. A conservative swept-footprint guard rejects immediate overlaps between pedestrian bodies and static obstacle proxies and can apply an emergency stop. Emergency stops and episode expiry can override acceleration limits. There is no articulated gait, angular acceleration model, physical momentum/contact response, calibrated human behavior, ORCA guarantee, or learned pedestrian policy. This is a project-specific deterministic local controller. It may wait or deadlock in dense, concave, blocked, or infeasible layouts; it is not a global route planner.

The plugin reads supported static SDF collision geometry at startup: boxes, cylinders, and spheres are conservatively projected to world-axis-aligned rectangles. Rotated geometry is therefore approximated. Horizontal ground planes, floor geometry ending at z≤0.02 m, and geometry entirely above the tallest pedestrian are excluded. Other static collision shapes fail with an explanatory error instead of being silently ignored. Rendering-only markings are not obstacles. Static obstacles are cached at startup; later obstacle insertion/movement and general moving obstacles are not supported. Walkable `bounds` still need to agree with the scene.

The simulator-independent `Crowd` library accepts steps up to 0.05 seconds. The Gazebo adapter subdivides larger physics steps, reads current robot state once per physics tick, and uses that observed velocity for internal short-step extrapolation. Replays use the same scene, configuration, physics timestep, and external motion. No stochastic behavior is implemented; adding stochastic parameter/decision sampling remains later work.

## Reacting to a robot

The default scenes contain no robot. To react to an existing top-level robot model in a scene, add this optional root-level YAML block:

```yaml
robot:
  model: my_robot
  radius_m: 0.45
```

`my_robot` must exist before the first world update and must have a distinct name. The plugin reads its actual Gazebo world position and estimates planar velocity from successive simulation-time positions; the first sample and the first sample after reset use zero velocity. Set the radius to a conservative circular enclosure of the robot footprint. The controller uses current pose/velocity, not hidden future commands, and never commands the robot. Missing configured robot models fail explicitly. Other moving entities are not automatically treated as robots.

A robot can still drive into a stopped pedestrian; unilateral pedestrian steering and emergency stopping do not guarantee collision avoidance against an uncontrolled robot. Robot dynamics/control and a navigation planner remain separate work. Automated headless tests supply a moving kinematic robot proxy to exercise this interface; that proxy is not a physical robot model.

## Gazebo and learning boundaries

One C++ world plugin manages the crowd, using Gazebo's [system lifecycle](https://gazebosim.org/api/sim/8/createsystemplugins.html) and [model pose commands](https://gazebosim.org/api/sim/8/classgz_1_1sim_1_1Model.html). Pausing holds motion. Full world reset restores starts, velocities, robot history, and the motion budget. The behavior library has no ROS/Gazebo dependency, and no ROS node timing determines pedestrian motion.

Pedestrians remain SDF cylinder models with visual/collision geometry. Static bodies are repositioned kinematically; physical contact is not the source of their behavioral reactions. The controller uses privileged simulator state with full visibility, so avoidance does not establish sensor-limited perception or human realism. A later animated appearance could use Gazebo [actors](https://gazebosim.org/docs/harmonic/actors/), which do not themselves respond to contact forces.

Goals, controller internals, and complete scene state are privileged simulator information. Keep these out of neural observation features. The diagnostic ground-truth pose stream remains separate from the predictor. These examples are development/demo episodes, not a frozen train/validation/test benchmark. Future datasets must split whole episodes and related counterfactual families and preserve configuration/source identity.

This work advances scene/pedestrian infrastructure in roadmap stage 2 and deterministic simulator interaction in stage 3. Learned robot-action conditioning, latent memory, observation/visibility modeling, robot planning, and matched neural/baseline navigation evaluation remain outstanding. No roadmap stage is completed by these controller changes.

## Verification record

On 2026-11-11, the reactive library and plugin passed the core suite and both Gazebo scene tests. Checks include free-space speed/acceleration and stopping, head-on/crossing/stationary-pedestrian encounters, swept separation, static blockers, robot motion response, deterministic reset/replay, YAML order invariance, schema rejection, actual SDF-obstacle avoidance, and a mid-route duration freeze with a moving robot proxy. These fixtures are development checks, not model-quality or navigation-performance results.

The earlier prescribed-motion version passed its initial headless operational checks; its logs remain under ignored `runs/pedestrian-integration-20261111`. Reactive-controller development and regression logs are preserved separately under ignored `runs/reactive-pedestrians-20261111`, including failed attempts. See [STATUS.md](STATUS.md) for current results. GUI rendering, sensors, physical contacts, and model-quality/navigation benefits require separate validation.
