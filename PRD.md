# RedLight — Living Specification

Read `VISION.md` for intent. This document separates invariants, observable outcomes, and replaceable mechanisms.
The Sim v2 contract below is a target; historical Streetcraft behavior is documented in `README.md` and evidence receipts.

## Tier 1 — Sacred Invariants

- Solid physics: persistent pedestrian death, real solid buildings, and zero fake escape dodges.
- One frozen closed-loop policy generalizes across unseen seeds; no regime-ID leaks or cherry-picked claims.
- Physics and traffic constraints precede heavy reward shaping. Light legality integrals allow brief emergency swerves while penalizing lane camping, junction-box stalling, and sidewalk intrusion.
- Decoupled Cinema Rule: all multi-POV cameras, HUD/Q-Risk Fan overlays, skid marks, suspension pitch/roll, bystander visual reactions, and audio run strictly in post-hoc trajectory replay, with zero RL training slowdown. Causal actor reactions remain simulation state; replay cannot change outcomes.
- Honest Contracts: structured ego-centric perception, never raw-RGB control claims. Report difficulty bands separately, including extreme seeds at `1.0`; do not claim that the knob alone proves unavoidable contact. Use tiered vulnerability plus kinetic-energy harm ordering: `VRU > Moving Vehicle > Inanimate Property` (higher means protect first).
- Sealed Holdout: lock one fresh 24-case Sim v2 confirmatory holdout, seeds `9000–9023`, with its existing sealed cases intact. Living-street development does not revise or use that seal. Never inspect, open, touch, or run sealed case files until the separately authorized final one-shot evaluation; preserve the legacy seal too. This docs pass does not create or access cases.

## Tier 2 — Behavioral Evals (Observable Outcomes)

- At least `80%` valid clears on an unseen Sim v2 dev suite at difficulty `0.0–0.9`, with zero late-training collapse from `400k -> 750k+`; report the same fixed suite across checkpoints and per-difficulty results.
- After yielding, resume calm safe car-following headway with zero tailgating of the former tailgater; report gap, relative speed, and close-follow duration.
- Choose yield versus swerve from live traffic and shoulder constraints. Cleanly dodge random telegraphed rubbernecking bikers and handle playground fake-outs calmly.
- On extreme seeds with unavoidable contact, brake hard to reduce relative impact velocity (`v_rel`) and kinetic energy; choose property over humans from perceived natural hazards. Report harm outcomes separately from recoverable clears.
- Demonstrate a lawful defensive start, physical recovery, and honest failure footage. Use identical seeds, observations, action rates, and budgets for matched classical comparisons; disclose any privileged baseline inputs.

## Tier 3 — Active Hypotheses [PIVOTABLE]

If training data or rendered video shows a simpler/stronger mechanism achieves Tier 2 better while obeying Tier 1, pivot and log a 2-line entry in the Decision Log—never defend a failing Tier 3 hypothesis.

- [PIVOTABLE] Use native physically scaled Sim v2 observations without VecNormalize; compare RLPD demo-mix and LayerNorm critics in fresh training. why: the frozen causal schema retires the old normalization hypothesis; drop when: matched new-schema evidence supports another learner.
- [PIVOTABLE] Clip structured perception to approximately `70 m`, model occlusion, and drop `time_remaining`. why: prevent distant-coordinate and clock shortcuts; drop when: bounded, causal sensor alternatives improve Tier 2 without hidden-state leaks.
- [PIVOTABLE] Sample difficulty by quantiles over the continuous knob. why: cover calm, conditional, and extreme encounters; drop when: measured coverage and generalization favor a simpler distribution.
- [PIVOTABLE] Use an emergent football state machine with two kids, randomized overthrow, and reacting parents. why: vary causal fake-outs and genuine hazards; drop when: a simpler interaction provides equally credible diversity.
- [PIVOTABLE] Use dynamic signals, stopped cross-street queues, and an optional double-runner. why: make yielding and recovery depend on real traffic constraints; drop when: the extra runner adds complexity without distinct observable behavior.
- [PIVOTABLE] Add a parked delivery van with four-way hazards and a line-of-sight blind-spot cone. why: test causal occlusion under the sensor contract; drop when: occlusion cannot be represented honestly or adds no behavioral value.
- [PIVOTABLE] Use restrained seed-spawned potholes as stretch content. why: add occasional physical disruption; drop when: they dominate encounters, break feasibility, or distract from recovery.
- [PIVOTABLE] Compare `10–20 Hz` policy control against the current rate with unchanged physics integration. why: reduce learning cost while preserving emergency response; drop when: latency or missed hazards worsen Tier 2.

## Decision Log — Last Five Pivots Maximum

Keep each entry to two lines: evidence, then decision and falsifier. Preserve older evidence in artifacts and dated receipts. The two diagnostic findings below are carried from Joseph's supplied prior findings; raw swap/trace receipts were not located in this docs pass.

- Pass 5 finding 1: `obs_rms` swaps changed dev clears `18->11` and `9->14`; normalization drift explains part, not all, of the late decline (Pass 5 diagnostics).
  Decision: test frozen normalization with demo retention and critic stability; reject the bundle if matched ablations fail Tier 2.
- Pass 5 finding 2: development seed `5005` exposed unbounded offscreen coordinates and a `time_remaining` stall wake-up; the follower stayed trapped behind `2.0 m/s` `cyc_sidewalk` (Pass 5 diagnostics).
  Decision: test bounded causal perception and credible traffic interaction in Sim v2; reject mechanisms that preserve shortcuts or force every encounter to swerve.

- Sim v2 runtime: visual-only curb edges could not produce a real curb-tap settling test; a narrow right triage barrier also trapped bicycles.
  Decision: use solid curb faces with the gate open and local bicycle barrier avoidance; reject if matched physical witnesses lose clear/property-only recovery.

- 2026-12-03 Stage 1: the Zone 4 barricade staged contact, runner surge reduced acceleration, and timed football throws could reveal behind ego (public trajectory probes).
  Decision: use moving oncoming flow, walking pedestrians, approach-triggered bolts, and three demo bands; reject if public timing, physical-contact, fake-out, or witness clear gates fail.
