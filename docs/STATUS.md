# Current state

Updated: 2026-11-09, America/New_York.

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

## Not implemented

Robot-action conditioning, latent scene memory, multi-agent interaction, visibility-aware perception, camera/LiDAR-to-neural-input integration, pedestrian identification/tracking, a crosswalk robot simulator, MPPI integration, closed-loop collision/clearance evaluation, nvblox integration, RL training, or real-world deployment. The imported detector consumes clouds but does not supply tracked-person histories or connect to the neural predictor yet.

There is no imported winning-team neural policy, no substantial training result, no demonstrated advantage over MPPI, and no physical validation.

## Verification

Initial setup verification passed seven unit tests covering the observation contract, reproducible/disjoint data streams, baseline units, finite gradients, mixture-mode permutation, and oracle-versus-top-1 scoring. Internal documentation links were checked.

LiDAR integration verification: standalone C++ library/probe build passed on macOS; 30 upstream numerical tests passed, including 18 native C++/Python parity cases and 12 reference behavior/filter cases. All 14 imported files matched the manifest. The seven predictor tests still pass. Package XML and launch/tool syntax were checked. The optional sister-package ROS build/live node were not tested on this Mac; no new remote simulation or hardware run was started for this import. The ignored local build is retained under `build/mlai-lidar` for reproducibility.

A bounded operational check trained on 32 synthetic tracks for two epochs, saved and reloaded a checkpoint, and evaluated 16 separate test tracks. Commands completed and produced finite metrics. These tiny checks are not model-quality evidence; no forecasting or navigation advantage is claimed. Their ignored local artifacts are retained under `runs/setup-check` and `runs/setup-evaluation` for reproducibility. No full training campaign, remote compute, or hardware run was started.

Full experimental results belong in individually identified run directories and reports. An independent design review supplied leakage, scoring, and claim-boundary recommendations before the complete scaffold was available; it was not a code audit.

## Open decisions

- Club presentation date and the minimum demonstration needed by then.
- Simulator choice for the interactive stage; do not assume Isaac is required for the first prediction study.
- Whether to prioritize trajectory mixtures or future occupancy for the next model.
- Robot motion/braking assumptions and observation model for closed-loop evaluation.
- License and any later public release.

No substantial job is launched automatically. The immediate emphasis is the documented experiment, not an unbounded implementation or training campaign.
