# Project brief

## The problem

A robot approaches a crosswalk. Pedestrians may cross, wait, turn away, hesitate, follow someone else, or emerge from behind an obstruction. Their future motion depends partly on observable history and sometimes on what the robot does.

A planner can optimize a trajectory only against the futures represented in its model. Cheap optimization does not solve missing behavioral information. Conversely, a neural model adds little if the simple prediction model already supports good decisions. This project investigates that distinction rather than assuming that learning must win.

## Research question

**Can a neural model of pedestrian futures improve robot decisions at a crosswalk compared with simple prediction, using the same planning budget and constraints?**

The intended extension is action-conditioned prediction: given recent observations and a candidate robot action sequence, predict how the scene may evolve. The first implementation is a simpler tracked-pedestrian predictor to establish a testable data and evaluation pipeline.

## Hypotheses

1. Observable approach, stopping, and turning patterns can improve predictions over constant velocity in cue-rich scenarios.
2. Multiple possible futures can represent ambiguous crossing behavior better than a single averaged trajectory.
3. Conditioning on candidate robot motion may help when pedestrians respond to the robot, provided training data actually contains those interactions.
4. Better predictions may reduce abrupt braking and needless stops while maintaining or improving clearance and collision outcomes.
5. Gains may disappear on constant-velocity scenarios, truly unpredictable actions, unfamiliar behaviors, or when inference consumes too much of the planning budget.

These are hypotheses, not measured results.

## What the model predicts

Predict externally observable movement and occupancy. Do not assign psychological motives or infer self-harm intent. “Sudden entry” means an agent enters the vehicle corridor with short warning; the benchmark varies how much advance evidence was actually observable.

The eventual output is a distribution over future scene states, not a confident statement that a person will do one particular thing. A trajectory model may represent this distribution using several weighted pedestrian paths; a richer model may predict a time-indexed occupancy distribution.

## Boundaries

Initial scope: a single crosswalk, one robot, a few pedestrians, tracked XY histories, a planar motion model, synthetic episodes, and explicit uncertainty. Begin with supervised prediction and ordinary planning.

Later scope: partial visibility, track uncertainty, multiple agents, robot-conditioned responses, richer learned state transitions, and possibly model-based RL. Camera perception, photorealistic weather, city-scale traffic, raw-video world generation, full vehicle dynamics, and deployment are separate expansions.

## What would count as a useful result

- A reproducible comparison with honest negative or positive findings.
- Gains on independent scenarios, rather than memorized clips.
- A clear explanation of the cues the model used and the failures it still has.
- Predictions that improve closed-loop decisions, not only visually pleasing forecast paths.
- A demo that displays uncertainty, input history, predictions, costs, and actual outcomes together.

“The neural model does not beat the baseline under this budget” is a valid outcome. It should guide the next experiment rather than lead to changing the scoring until the network wins.
