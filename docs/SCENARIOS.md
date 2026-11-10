# Pedestrian scenarios

## Initial set

| Scenario | Observable pattern | Challenge | Control comparison |
|---|---|---|---|
| Cross | Approach and continue across | Forecast entry time | Constant velocity may already do well |
| Wait | Approach, decelerate, remain at curb | Avoid unnecessary stopping | Similar approach history to crossing |
| Turn away | Approach and move along/away from curb | Reject false alarms | Some cues can be ambiguous |
| Hesitate | Pause before continuing | Represent more than one future | Single mean path may describe neither choice |

The starter generator includes simplified, noisy motion cues correlated with these behaviors. Those cues are deliberate synthetic assumptions, not established evidence about real people. Behavior names are audit labels, not model features.

## Subsequent scenarios

- Sudden entry: vary visible preparation and time-to-entry independently. Include entries with no observable warning.
- Occlusion: a parked vehicle hides a pedestrian. Evaluate visibility-aware uncertainty before emergence and prediction after emergence. Never feed the hidden person's exact position to an allegedly sensor-limited model.
- Retreat: step out, stop, then return to the curb.
- Groups: followers enter with varied delays; split groups rather than assuming all people follow the first.
- Robot interaction: the pedestrian may yield, proceed, or hesitate in response to observable robot motion. Script variation alone is not proof of realistic human behavior.
- Distracted crossing: the pedestrian does not respond to approaching motion. Avoid assuming eye contact or intent is directly measurable.
- Multiple simultaneous pedestrians: conflicting directions and track association errors.

## Variation axes

Vary initial distance, approach angle, walking/running speed, pause duration, crossing side, robot approach speed, actuation delay, braking capability, sensor noise, missing observations, and occluder placement. Store the exact realized values in an audit record outside the model input.

Weather is a later extension. Specify its effects: visibility loss, measurement corruption, track dropout, or altered braking/traction. Rain graphics alone do not change the learning problem.

## Randomness and predictability

Separate predictable patterns from irreducible randomness. An unobservable random decision should widen the predicted distribution. Do not construct a benchmark in which the only successful predictor receives secret intent labels.

Include simple constant-velocity scenes, ambiguous histories with multiple outcomes, false-positive cues, and behavior changes outside the training distribution. The network should not get credit merely because the generator makes every pre-crossing motion perfectly diagnostic.

## Avoidability

Some encounters begin too late for any controller to stop or steer within the modeled limits. Tag these with a separately defined feasibility diagnostic. Report their frequency and outcomes separately; do not remove them silently or claim that the diagnostic proves physical unavoidability.

## Scenario identity

Split entire episodes and related scenario families, not overlapping video windows. For counterfactual robot actions from a shared starting scene, keep the entire family in one split. Record which random variables are shared and which are action-dependent.
