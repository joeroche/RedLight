# Design decisions

## Independent sister project

Keep the MLAI experiment separate from the shared IGVC navigation stack. The experiment can evolve without merging unfinished research into the robot's code or importing its machine-specific state.

## Neural prediction is the central contribution

The user's intended project is neural world modeling with humans, not speed-only RL. Start with future pedestrian predictions, then make the model action-conditioned and capable of representing interactions. Do not quietly substitute a classical map and describe it as the neural model.

## MPPI is a baseline and possible consumer

Cheap sampling is not itself a reason to add a network. The question is whether the network predicts futures unavailable to a simple dynamics/behavior model and whether those predictions improve decisions. Keep neural sampling proposals separate from this hypothesis.

## Multiple futures rather than one average

An ambiguous pedestrian can plausibly wait or cross. Averaging those outcomes can put a prediction where the pedestrian would never go. Use explicit probability-bearing modes initially and evaluate probability quality as well as oracle path proximity.

## Begin with privileged tracks, label the limitation

Testing motion prediction separately from perception makes the experiment understandable. It also bypasses detector/tracker failures. Real sensing claims require a later observation pipeline and matched validation.

## Patterns, not impossible foresight

Behavioral cues must be observable and imperfect. Random choices without advance evidence should produce uncertainty. Simulator intent is never a shortcut feature.

## Documentation before expansion

The repository begins with a substantial research outline and small executable scaffold. Further features, GPU jobs, robotics frameworks, and full training campaigns need a bounded task. The current build is not a completed world model.
