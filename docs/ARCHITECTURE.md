# System architecture

## Target system

```mermaid
flowchart LR
  O[Observed history and visibility] --> E[Neural history encoder]
  G[Observed scene geometry] --> E
  E --> B[Latent scene state / belief]
  A[Candidate robot action sequences] --> W[Action-conditioned neural world model]
  B --> W
  W --> F[Multiple future scene rollouts]
  F --> C[Collision / progress / comfort costs]
  C --> P[Planner selects action]
  P --> X[Execute first action, observe, replan]
  X --> O
```

This is the target architecture. The initial code implements only a small neural predictor of pedestrian trajectories from observed position histories. It does not yet implement the latent belief, robot-action conditioning, scene geometry input, planning loop, or learned multi-agent responses.

A separate [Gazebo pedestrian environment](PEDESTRIAN_SIMULATION.md) supplies SDF scenes and YAML-goal-driven reactive cylinder motion through a reusable C++ behavior library and world plugin. Its state is privileged simulator ground truth; it does not feed the predictor or implement the target planning loop yet.

## Observation contract

At decision time, the model may receive:

- Recent pedestrian tracks with timestamps, visibility masks, and measurement uncertainty.
- Observed robot pose, velocity, and recent commands.
- Crosswalk, curb, roadway, and occluder geometry available to the robot.
- Visual body-orientation or pose cues only if a perception system actually estimates them.
- For conditional forecasts, a proposed robot control sequence or feasible trajectory. This is a hypothetical input, not the future action the robot is secretly guaranteed to take.

Do not provide the hidden pedestrian controller's mode, target, scheduled crossing time, future trajectory, or random seed as observation features. Ground-truth tracks are acceptable for an initial prediction study only when labeled as privileged inputs.

## Three distinct development levels

### 1. Pedestrian trajectory prediction

Encode recent tracks and output K future trajectories with probabilities. A small MLP is sufficient to validate the interface; GRU/temporal-convolution/attention encoders are possible later comparisons. Architecture complexity must earn its cost.

This level predicts humans but does not learn general scene dynamics. Calling it a complete world model would overstate the implementation.

### 2. Action-conditioned interaction model

Include candidate robot actions and predict joint future pedestrian and robot states. The dataset must contain meaningful variation in robot actions and pedestrian responses. A network cannot learn responses to braking if every training robot drives the same way.

Compare different robot actions from the same initial scenario in simulation. Hold exogenous random draws fixed where possible, while allowing the pedestrian response to change with the action. Do not use hindsight to select which forecast is scored.

### 3. Learned latent world model

Maintain a compact scene state from observation history and predict transitions conditioned on actions. Train observation/state prediction and uncertainty, then evaluate multi-step rollouts and planning utility. Model-based RL could train an actor/value function using these imagined transitions, with explicit checks for model exploitation.

This stage is a larger project. A supervised trajectory mixture does not become RL merely because a planner uses it.

## MPPI's role

MPPI optimizes candidate robot controls using a supplied dynamics model and cost. It can use constant-velocity pedestrian forecasts, neural forecasts, or sampled futures from a richer world model. This project primarily changes what the planner predicts; replacing the optimizer is not required.

For the main ablation, hold planning horizon, robot dynamics, cost terms, constraints, and total decision-time budget fixed. Account for neural inference time. Learned trajectory proposals and learned dynamics are separate research questions; do not change both in the initial comparison.

Batching candidate action sequences and scene futures through one network provides parallel inference. It does not require training one network per candidate. Record actual batch throughput, latency tails, memory use, and resulting planner frequency before claiming a performance benefit.

## Probability and cost

Let the model predict futures with weights p(k). An illustrative objective combines progress and control smoothness with expected collision/clearance cost across futures. A tail-risk term or collision-probability constraint can supplement the expectation; it must be specified and tested, not treated as a guarantee.

Keep hard geometric feasibility checks separate from tunable preferences. If no candidate satisfies the configured stopping/clearance conditions, execute the explicit fallback. A model's confidence score alone must not authorize an otherwise invalid trajectory.

## Nvblox, DBSCAN, and map semantics

Nvblox reconstructs geometry and distance fields from observations and pose. It can provide spatial context; it is not the neural predictor of human futures. A useful learned scene model can start with a simple synthetic map without deploying Isaac ROS.

DBSCAN groups points by spatial density. Clusters could support tracking and map updates, but are not behavior predictions, persistent identities, or human-intent classes. The inspected IGVC DBSCAN branch publishes clusters without feeding navigation costs; this sister repo does not silently change that integration.

Distance fields describe known geometry, not future occupancy probabilities. Dynamic agents should have explicit forecast layers rather than being permanently baked into a static map.

## Ramp extension

The crosswalk experiment initially has no ramp. If a ramp is later added, separate distance to its toe, local height change, grade, terrain support, robot attitude, and predicted traction. Neither a DBSCAN box nor a 2D occupancy forecast establishes traversability. Add observations, dynamics, labels, and validation before claiming ramp competence.
