# RedLight (streetcraft)

Formerly Crosswalk World Model.

## Defensive Recovery ("Not GTA")

Start lawfully. Minimize illegal and annoying driving while maximizing survival and recovery.
Solid physics and credible traffic constraints do the heavy lifting before reward shaping.
Keep control action-neutral: brake, yield, or swerve because the encounter requires it.
Physical contacts matter; buildings are solid and pedestrian death persists for the episode.

## Living Street

An emergent roadside playground has two kids tossing a football with randomized overthrow.
Parents react, cyclists rubberneck, and ambient street life responds to the encounter.
Working signals create stopped cross-street queues and red-light runners.
Reactive horns and brake lights communicate what traffic is doing.
Randomize timing, geometry, and interactions statistically so different seeds do not share one choreography.

## Continuous Difficulty and Visible Seed Proof

A visible difficulty knob runs from `0.0 -> 1.0` with a visible seed.
Scale smoothly from calm defensive braking through conditional yield/swerve to extreme multi-hazard recovery.
At maximum difficulty, use perception to choose the least-bad sacrifice when recovery is unavoidable triage.
Shed kinetic energy and prefer inanimate property over humans, with hazards randomized across left and right.
Separate recoverable encounters from unavoidable triage in every performance claim.

## Decoupled Cinematic Showcase

Render the same frozen rollout from Dad POV (sprint and look-back), Driver POV, and Bird's-Eye Technical HUD.
Show the seed, difficulty slider, perception rays, and Critic `Q(s,a)` Risk Fan in replay.
All cameras, HUD effects, bystander visual reactions, and audio run after trajectory collection.
POV cameras are replay visualizations. Policy inputs are structured ego-centric perception; never claim raw-RGB pixel control.
Use one frozen closed-loop policy across unseen seeds without regime-ID leaks or cherry-picking.
Disclose privileged simulator state, sensor limits, failures, and matched classical baseline results honestly.
End with a live founder "pick any seed" challenge outside the sealed evaluation set.
Credit collaborators accurately. Rehearse the live demo and keep a clearly labeled recorded backup.

## Ownership

Notion owns durable vision, human tasks, optional ideas, and short dated run receipts.
The repository owns live technical specifications and raw evidence.
This file mirrors the canonical Notion vision; `PRD.md` owns acceptance criteria and pivotable mechanisms.
