# LiDAR / DBSCAN connection to the world model

## Imported source and ownership

The sister repo now contains a focused, attributed import from `ChineseChen123/igvc-rl`, branch `feat/lidar-point-cloud`, commit `0ee0c35`. Original source, reference sensor models, detector/RViz configuration and numerical tests are preserved under `integrations/igvc_lidar/upstream/`. A manifest records file hashes. Local build/launch wrappers create the separate `mlai_lidar` ROS package.

No IGVC checkout, branch, robot source, or local uncommitted changes were modified. The MLAI repository remains independent; this is a component import rather than an unrelated-history Git merge.

## Current component boundary

The C++ detector accepts PointCloud2, looks up one transform at the cloud header timestamp and applies it to the whole scan, applies robot-relative range/height filters, clusters points, and publishes filtered clouds, colored clusters, markers, and status. It does not deskew individual points using per-point acquisition times. The optional input bridge carries clock/cloud data only. Localization and TF must come from the source system.

This is geometric clustering, not a learned perception model. A ramp may form a cluster or split into scan-row clusters. Clustering it does not establish that it is traversable. Detection and world-model accuracy remain unmeasured here.

## Proposed tracking interface — not implemented

The neural predictor needs observed histories with stable identities. A future adapter should:

1. Validate timestamp, coordinate frame, sensor age, and detector state.
2. Convert cluster geometry into candidate detections, preserving extents and uncertainty.
3. Associate detections across scans; handle new, lost, merged, and split clusters.
4. Estimate motion using observations available up to the current time.
5. Identify which candidates are pedestrians using a separately validated semantic source, or explicitly label the study as generic moving-obstacle prediction.
6. Resample histories onto the declared model time grid without using future observations. Supply visibility/missing-data masks instead of pretending a stale track is a current observation.
7. Attach source/frame/age metadata for audit while excluding hidden identity/intent labels from model inputs.

The current neural starter expects complete, fixed-rate XY histories. Missing-data masks and observation uncertainty require a model/data-interface extension; they cannot be silently appended to the current 40-value input.

## Cost / planning interface — not implemented

Static observed geometry can inform obstacle-distance costs after mapping, frame transformation and robot-footprint inflation. Dynamic forecasts should become time-indexed occupancy or sampled pedestrian futures. A planner then scores candidate robot trajectories against those predictions, accounting for uncertainty and stale evidence.

Do not interpret a cluster label as a class probability, future-crossing probability, or persistent person ID. Neither this import nor the upstream branch connects detections to navigation costs automatically.

## Validation gates

- Native implementation/reference parity and filter-boundary checks.
- ROS package build, message/timestamp/TF checks, empty/stale clearing, and binary-layout validation.
- Detection/association quality on labeled sequences with occlusion and cluster merges/splits.
- Causal construction of observed histories and explicit sensor latency.
- Prediction metrics under detector/tracker errors, followed by matched closed-loop planning evaluation.

Standalone numerical parity does not validate the other gates. Historical upstream ROS/Gazebo records remain historical evidence, not a fresh sister-package runtime test.
