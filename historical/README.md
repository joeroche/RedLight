# Pre-v2 evidence

The 111-value simulator is retired from the public environment and renderer.
The incompatible actor, physics, and regime tests remain here as historical
specifications. Git history preserves their original versions. Current tests
live in `tests/` and use the frozen Sim v2 contract.

`streetcraft.legacy` preserves the isolated runtime needed by the old
`train_ppo.py` checkpoint/resume harness and historical policy scripts. Its
observations, actions, rewards, and snapshots are incompatible with Sim v2.
`ReplayVecNormalize` and `build_street_xml` remain for those callers only.
The old trainer is not a Sim v2 training entry point. New Sim v2 training must
use native bounded observations without VecNormalize and new checkpoints.
