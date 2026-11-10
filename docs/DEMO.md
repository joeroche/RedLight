# MLAI club presentation and demo

## Main story

“A planner can optimize its actions, but it still needs a useful prediction of the world. We test whether a neural model predicts pedestrian crossings well enough to improve those actions.”

Frame this as an experiment, not a claim that neural methods are inherently better than MPPI. The planner and predictor address different parts of the system.

## Suggested presentation sequence

1. Show an ambiguous crosswalk approach. Pause before the pedestrian's decision and show the observation history available at that moment.
2. Explain the constant-velocity baseline and what it can already handle.
3. Show the model's several predicted futures and their probabilities. Reveal the actual future afterward.
4. Explain inputs, targets, loss, and split design in one diagram. Identify privileged simulator tracks clearly.
5. Show matched planning runs with the same costs and limits. Use a common time scale; never speed up one method selectively.
6. Present measured prediction, navigation, and latency results, with uncertainty and sample counts.
7. Show a failure: false braking, a missed crossing, an unexpected pedestrian response, or overconfidence under occlusion.
8. Explain the next step toward an action-conditioned neural world model.

The current code supports the prediction pipeline only. Steps involving live planning need the subsequent simulator/planner work in the roadmap.

## Visualization layout

Main view: top-down crosswalk, robot footprint, observed pedestrian tracks, visibility/occluders, and predicted futures. Distinguish forecasts from ground truth through line style and labels, not just color.

Side view: candidate robot trajectories and selected trajectory, time-to-crossing estimate, forecast probabilities, and a cost breakdown. For action conditioning, compare predictions under “continue,” “slow,” and “stop” from the same observation history.

Results view: baseline versus neural method, number of scenes, failure counts, forecast error, clearance, unnecessary stops, traversal time, and total planning latency. Omit metrics not measured yet.

## Demo controls

Use a fixed scenario seed, pause/step, forecast horizon, and a small scenario selector. Reveal actual futures only after the prediction is committed. Include an explicit view of what the model observes; a hidden-intent label must never masquerade as an input.

## Language and claims

Use “sudden entry,” “risky crossing,” and “crossing intent.” Predict observable behavior rather than assigning motives. Explain that probabilities can be wrong and that a sudden action without visible evidence may be unpredictable.

Say “supervised prediction” for the initial neural model. Reserve “RL” for a policy trained through rewards and interaction, and “action-conditioned world model” for a model actually conditioned on candidate robot actions and trained to predict their consequences.

## Delivery checklist

Keep exact run commands and model/source identifiers, independent evaluation, failed scenes, original videos, and playback rates. Prepare a local reproducible demo that does not require a live training job or network connection. No club message, slides, or publication has been sent or produced as part of the initial repository creation.
