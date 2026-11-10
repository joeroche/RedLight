# Project working rules

- This is an independent MLAI crosswalk prediction project. Do not modify IGVC repositories, NUC source, robot hardware, external accounts, or other projects as part of routine work here.
- Start with `docs/STATUS.md`, the project brief, and the document relevant to the task. Keep the current-state document accurate when capabilities change.
- The central goal is a neural predictive world model. Do not quietly reduce the scope to speed-only RL, relabel classical geometry as a learned model, or claim that a trajectory predictor already models all interactions.
- Clearly separate implemented behavior, proposals, assumptions, historical references, and measured results. Cite external architecture claims and preserve third-party attribution.
- Model inputs must contain only observations available at decision time. Keep hidden pedestrian intent, behavior-program state, future trajectories, and future random draws out of input features.
- Label privileged simulator tracks and ground-truth pose. Do not present synthetic prediction scores as perception accuracy, real human-intent inference, or physical robot readiness.
- Keep train, validation, and test scenarios separate. Do not tune on the final test set or select trajectory modes using their true futures at deployment. Report oracle metrics separately.
- Use fixed, explicit runtime and storage budgets for experiments. Do not start a substantial training campaign, cloud GPU job, remote run, or hardware experiment without task-specific authorization. Preserve failed attempts and never overwrite evidence.
- Inspect the current Git state before edits; preserve unowned changes. Never commit credentials, datasets, checkpoints, generated media, environments, or machine-specific paths.
- A network is not automatically RL. Describe supervised prediction, imitation learning, and RL according to the actual training objective and interaction loop.
- Do not send club/team messages or publish presentation claims unless asked. Verify the exact destination and visibility for later publication.
