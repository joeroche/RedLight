# Data and training plan

## Starter interface

Implemented input: 20 observed XY positions over 1.9 seconds at 10 Hz, ending at decision time t=0. Implemented target: 30 future XY positions, t=0.1 through 3.0 seconds. Units are meters and seconds. The coordinate frame is fixed per synthetic scene: X crosses the road; Y follows the sidewalk.

The MLP encodes position history relative to the last observed position, then outputs four future trajectory means, mixture logits, and one isotropic scale per mode. Absolute predicted coordinates are restored relative to the last observation. The loss is negative log likelihood of the full future trajectory under that Gaussian mixture.

The component likelihood assumes independent per-step coordinate noise within a mode and a shared scale for that mode. It does not express arbitrary temporal covariance. Four modes need not correspond to the four scenario labels, and their ordering has no semantic meaning.

## Data provenance

The initial generator uses observed kinematic cues correlated with its hidden behavior choice. Noise and overlapping cue distributions create ambiguity. Generated labels are exact only relative to that simulator; they do not establish behavioral realism.

The default train/validation/test streams derive independent random generators from experiment seed, split identifier, and sample index. IDs are disjoint. This prevents exact reuse of generated samples but does not create a distribution-shift benchmark: all initial splits use the same behavior generator. Expand to independent scene families and behavior parameters before making generalization claims.

Hidden labels, future samples, scenario IDs, RNG state, and future robot observations never enter the starter network. Metadata is saved separately for audit and later breakdowns.

## Training stages

### A. Verify the prediction pipeline

Run a tiny bounded train/save/load/evaluate check. Test shapes, finite loss and gradients, deterministic data, split separation, baseline units, and oracle-versus-top-1 scoring. This is operational validation only.

### B. Establish baseline prediction results

Use several fixed training seeds, validation-only checkpoint selection, and a frozen evaluation set. Compare constant position, constant velocity, and the neural mixture. Report means, variability, latency, and errors broken down by scenario. Plot forecasts and probabilities for failures as well as successes.

### C. Improve uncertainty and temporal modeling

Consider an encoder with memory, visibility masks, multiple-agent context, and calibrated crossing probabilities. Change one major component at a time. Compare mixture likelihood and calibration with a single-trajectory predictor. An ensemble may help characterize model disagreement but increases cost.

### D. Add robot-action conditioning

Generate paired responses to candidate robot approaches, braking, stopping, and yielding. Input the candidate action sequence explicitly. Evaluate whether predictions change appropriately when the same observed scene is paired with different actions. The current starter model lacks this input and is not ready for these claims.

### E. Learn scene transitions and consider RL

Learn state evolution over longer rollouts, monitor compounding error, and test planning in the learned model against simulator outcomes. If training a policy in imagined futures, measure exploitation of model errors and validate the policy in the actual simulator. Record the reward, discount, rollout horizon, termination conditions, and training budget.

Supervised trajectory prediction is the initial method. Imitating an existing planner, training a latent transition model, and optimizing an RL policy are distinct stages, not interchangeable names.

## Budgets and records

For each authorized experiment record source revision and dirty state, dependency versions, seed, split definitions, model configuration, checkpoint identity, runtime, device, peak memory, and output path. Preserve failed attempts. No unbounded training loop or automatic continuation is part of the starter repository.

Defaults are small CPU experiments, not a hardware performance forecast. Benchmark a short representative job before requesting GPU resources or promising a completion time.
