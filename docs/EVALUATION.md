# Evaluation protocol

## Separate three questions

1. Does the predictor forecast pedestrian motion accurately and express uncertainty sensibly?
2. Does using that forecast improve robot decisions?
3. Does the whole system meet its runtime budget?

Good trajectory error does not imply good navigation. A controller that always stops can avoid many collisions while failing the task. A model that emits many paths may achieve low oracle error without assigning useful probabilities.

## Baselines and ablations

| Comparison | Hold fixed | What it isolates |
|---|---|---|
| Constant position vs constant velocity | Same histories and targets | Benefit of motion information |
| Constant velocity vs neural prediction | Same planner, constraints, scenarios, costs | Benefit of learned forecasting |
| Single prediction vs multiple futures | Encoder, data and planning setup where feasible | Benefit/cost of multimodality |
| No robot conditioning vs conditioning | Paired scene families and evaluation actions | Benefit of interaction prediction |
| Geometric map vs learned future occupancy | Same robot limits and planning budget | Benefit of forecasting beyond current occupancy |

MPPI with a strong simple predictor is the main control baseline. Do not intentionally cripple its horizon, sampling, cost tuning, or observation access to manufacture a neural advantage. Report both equal total latency and fixed-rollout comparisons if informative; neural inference counts toward the decision-time budget.

## Prediction metrics

- ADE: mean Euclidean position error over the horizon, in meters.
- FDE: final-position error, in meters.
- Top-1 ADE/FDE: use the highest-probability mode, not the true future, to select a trajectory.
- Minimum ADE/FDE: oracle best-of-K diagnostics. Report K and keep these explicitly separate from deployable selection. Best ADE and best FDE can choose different modes.
- Negative log likelihood: probability-sensitive score with stated units and distribution assumptions. The starter reports nats per full trajectory.
- Crossing-probability Brier score, reliability diagrams, and probability calibration: planned once crossing events/probabilities have a defined extraction rule.
- Warning lead time and false-alarm rate for entry into the robot corridor, with the threshold and event definition frozen before final evaluation.

Report per-behavior and per-visibility breakdowns. Include uncertainty intervals across independent episodes/seeds. Do not treat correlated frames as independent samples.

## Closed-loop metrics — not implemented yet

Measure collisions, minimum body-to-person clearance, crossing completion rate, traversal time, unnecessary stops, emergency braking, acceleration/jerk, planner deadlines missed, and behavior after prediction failures. Use full geometry and explicit collision timing, not center distance alone.

Define each event before running the final test. Count failures and timeouts. Report how the controller responds when observations are stale or every candidate is infeasible. Keep the simulator's avoidability diagnostic separate from ordinary outcomes.

## Fair test execution

Freeze the evaluated model and planner settings. Use independent scenario families excluded from training and tuning. For each method, start from matched initial states and exogenous random draws; in interactive scenarios, allow different robot actions to cause different legitimate pedestrian responses.

Run several training seeds and several scenario seeds. A held-out sample from the same synthetic generator demonstrates within-generator generalization only. A new layout, unseen behavior rule, sensor condition, or response pattern is a separate distribution-shift test.

## Failure review

Retain observations, model probabilities, candidate robot trajectories, selected actions, costs, ground-truth futures, collision geometry, and timing. Review false positives, missed crossings, mode collapse, confident failures, prolonged stopping, occlusion errors, track switches, and model exploitation.

Do not select only attractive videos. The demo should include at least one negative case and describe what failed.

## Accuracy claims

There are no measured substantial-training or navigation results in the initial scaffold. Tiny operational checks establish that commands execute, not forecasting quality. Synthetic input tracks bypass detection and tracking; their prediction accuracy is not sensor accuracy. No result from this repository establishes real pedestrian intent, hardware readiness, or guaranteed collision avoidance.
