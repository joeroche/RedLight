# Implementation roadmap

## 0. Project definition and independent repository

Deliver the question, architecture, scenarios, data contracts, evaluation plan, and presentation outline. Keep this project separate from active IGVC source and make current limitations easy to find.

Exit evidence: coherent documentation and a source scaffold whose claims match its implementation. No trained-model advantage is implied.

## 1. Observable-history prediction

Implement tracked-person history generation, constant-velocity extrapolation, a probabilistic neural predictor, bounded training, checkpoint save/load, and prediction metrics. The repository contains an initial version of these pieces.

Next evidence: verified pipeline, multiple training seeds, independent evaluation, forecast visualizations, and a failure breakdown. Do not move on simply because training loss falls.

## 2. Crosswalk simulation and matched planning

Implement robot dynamics, road/crosswalk geometry, pedestrian motion, collision checks, visibility, and a planner baseline. Initially make the available observations explicit rather than implying that perception already exists.

Current progress: [Gazebo pedestrian infrastructure](PEDESTRIAN_SIMULATION.md) supplies crosswalk/room SDF geometry, YAML starts/goals and deterministic reactive pedestrian motion, a reusable C++ behavior library, and a world plugin moving cylinder pedestrians. Static-obstacle and agent avoidance are implemented as local heuristics with swept-step guards. Robot dynamics/control, full collision scoring, visibility, and matched planning remain unimplemented. This stage is not complete.

Exit evidence: ordinary navigation cases work; emergency stopping and stale observations have defined behavior; the baseline's limits and costs are documented. Compare constant-velocity and neural forecasts through the same planner.

## 3. Interaction and partial observability

Add occluders, ambiguous history, multiple agents, and pedestrians reacting to the robot. Introduce candidate-action conditioning and memory where needed.

Exit evidence: paired-action tests demonstrate meaningful conditional predictions; hidden state is excluded; uncertainty under occlusion is scored; results include unfamiliar scenario families.

## 4. Neural world model and imagined planning

Extend the predictor into learned scene-state transitions conditioned on actions. Batch candidate futures and compare against a known-model simulator. Consider model-based RL only after rollout fidelity and uncertainty have been measured.

Exit evidence: multi-step error characterization, actual inference/rollout budgets, planning benefit on frozen cases, and explicit model-exploitation failures. A forecast illustration alone is not an imagined-planning result.

## 5. Club demonstration

Produce matched baseline/model video, forecast probabilities, cost breakdowns, measured tables, reproducible commands, and one failure example. State which portions are synthetic tracks, learned prediction, classical optimization, and proposed work.

## Later, optional

Camera/LiDAR detection and tracking; Isaac Sim scenarios; nvblox geometric context; richer terrain or ramps; IGVC integration. None is a prerequisite for an honest first neural-prediction experiment. Revisit scope based on the club date and measured results rather than adding every feature at once.
