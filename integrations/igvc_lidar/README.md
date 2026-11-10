# IGVC LiDAR and DBSCAN integration

This focused import brings ChineseChen123's `feat/lidar-point-cloud` source at `0ee0c35e6b14e3087043ec1e490a22f27ebe596c` into the private MLAI sister project. It is not a merge of IGVC navigation, training, repository history, machine policy, or uncommitted local work.

## Included

- Byte-preserved C++ filtering/DBSCAN library and ROS2 obstacle detector.
- Organized 3D point-cloud/TF verification tool.
- Detector YAML, RViz configuration, and reference Gazebo robot sensor descriptions.
- Native/Python parity tests and their Python/SciPy reference.
- A local standalone CMake build and optional ROS2 package named `mlai_lidar`.
- A minimal Gazebo input bridge for clock and point clouds. It has no command output or ground-truth pose/TF bridge.

See [the provenance manifest](upstream-manifest.json) for every imported path and SHA-256. Upstream source files remain unchanged; adapted build/launch/bridge files live outside `upstream/`. The original namespaces/include paths are retained for traceability, while the local ROS package name avoids colliding with `igvc_blender_course`.

## Standalone numerical checks

From the repository root, using an environment with NumPy, SciPy and pytest:

```bash
python -m pip install -r integrations/igvc_lidar/requirements-test.txt
cmake -S integrations/igvc_lidar -B build/mlai-lidar \
  -DMLAI_BUILD_ROS=OFF \
  -DPython3_EXECUTABLE="$(command -v python)"
cmake --build build/mlai-lidar
ctest --test-dir build/mlai-lidar --output-on-failure
```

This tests the actual C++ implementation against the upstream numerical reference without installing the PyTorch project. It does not run ROS, Gazebo, a tracker, or the neural predictor. Tests that compare two implementations establish parity, not perception accuracy.

## Optional ROS2 Jazzy build

On a machine with the required ROS dependencies already installed:

```bash
source /opt/ros/jazzy/setup.bash
colcon build --base-paths integrations/igvc_lidar \
  --cmake-args -DMLAI_BUILD_ROS=ON -DBUILD_TESTING=OFF
source install/setup.bash
ros2 launch mlai_lidar obstacles.launch.py rviz:=true
```

The ROS build defaults on when ament is discoverable; the explicit `MLAI_BUILD_ROS=ON` flag above makes the intended build unambiguous. Set it off for a numerical-only build even in a sourced ROS shell.

The launch consumes an existing `/lidar/points` ROS stream. Its `input_topic` launch argument takes precedence over `input_topic` in a supplied detector YAML. Use that argument when changing the detector input.

`bridge:=true` enables the optional Gazebo clock/cloud bridge only. Its default endpoints stay `/lidar/points` even if the detector input changes. To bridge another source or destination, supply an edited bridge YAML using `bridge_config:=/path/to/bridge.yaml`; keep it consistent with the detector input. `use_sim_time:=true` requires an advancing ROS `/clock`, provided by this bridge or separately. Match the source simulation's ROS domain and Gazebo partition; do not attach to shared or physical systems accidentally. Do not enable another bridge if that stream is already bridged.

Supply timestamped cloud-frame → `base_link` TF externally. The preserved RViz config uses `world` as its fixed frame and also needs a valid transform to that frame, or an explicitly changed fixed frame. This package does not invent localization, launch a simulator, spawn a model, or command motion. The reference robot descriptions document the upstream sensor geometry; they are not automatically loaded.

For non-simulation ROS inputs, pass `use_sim_time:=false` and a suitable input topic and detector configuration. Defaults reflect the upstream simulated robot, not calibrated physical hardware.

```bash
ros2 run mlai_lidar verify_lidar.py --timeout 15
```

The preserved verifier is specifically for the upstream organized 640×32 `lidar_link` stream and timestamped world TF, with width/height options. It is not a universal PointCloud2 acceptance test; an unorganized cloud may still be valid for the detector.

## What is connected

```text
PointCloud2 → base_link transform at cloud header time → range/height filter → DBSCAN
    → /obstacles/filtered
    → /obstacles/clusters
    → /obstacles/markers
    → /obstacles/status
```

One transform at the cloud's header timestamp is applied to every point in the scan; this is not per-point motion deskewing. The filter uses an 8 m outer range, 0.6 m inner exclusion, z ≥ −0.20 m in the upstream `base_link`, DBSCAN ε=0.35 m and minimum five points. Processing is capped at 5 Hz with stale-input clearing. Tune against the actual sensor geometry and data; these defaults are not accuracy guarantees.

## What is not connected

The detector does not identify humans, assign persistent track IDs, estimate pedestrian velocity, infer intent, identify a ramp as traversable, fit ground planes, build a persistent map, or feed the neural predictor/MPPI. Cluster indices are per-scan labels, not person IDs.

The next integration stage is detection association and tracking → timestamped observed-person histories with visibility/uncertainty → the neural input contract. That stage requires separate implementation and tests; never feed raw cluster IDs or simulator intent to the predictor as if they were reliable human tracks. See [the interface plan](../../docs/LIDAR_INTEGRATION.md).

## Attribution and redistribution

Source: [ChineseChen123/igvc-rl](https://github.com/ChineseChen123/igvc-rl/tree/0ee0c35e6b14e3087043ec1e490a22f27ebe596c). The upstream package declares `LicenseRef-Project-License-Unspecified` and has no root LICENSE at this revision. That status is preserved; no new license or public redistribution permission is asserted. This import is for the user-requested private sister repo. Obtain appropriate permission before a public release or relicensing.
