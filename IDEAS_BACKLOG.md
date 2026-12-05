# RedLight — Creative Sandbox

Strictly non-binding. Tags express intended scope, not implementation commitments or acceptance gates.
`VISION.md` owns intent; `PRD.md` owns live criteria. Notion `Ideas & Research` holds curated related entries.

| Idea | Tag | Intended effect / question |
| --- | --- | --- |
| Two kids tossing a football with randomized overthrow | Dec 7 Core (Sim v2) | Emergent playground state machine; distinguish fake-outs from genuine road entry. |
| Reacting parents | Dec 7 Core (Sim v2) | Causal parent movement responds to the ball and children. |
| Dad POV sprint with look-back | Dec 7 Core (Replay Cinema) | Replay the same trajectory from a parent's moving viewpoint. |
| Driver POV | Dec 7 Core (Replay Cinema) | Show hazard timing and occlusion; disclose structured policy inputs. |
| Bird's-Eye HUD with seed, difficulty slider, perception rays | Dec 7 Core (Replay Cinema) | Explain the frozen encounter and the policy's visible information. |
| Random telegraphed rubbernecking bikers | Dec 7 Core (Sim v2) | Attention and lane incursions vary by seed, with a credible dodge window. |
| Working traffic signals and stopped cross-street queues | Dec 7 Core (Sim v2) | Make lane and junction constraints physically meaningful. |
| Optional double red-light runner | Dec 7 Core (Sim v2) | Test compounded conflicts without hardcoding a swerve solution. |
| Delivery van with four-way hazards and line-of-sight occlusion | Dec 7 Core (Sim v2) | Hide actors causally; expose only a justified blind-spot cone. |
| Delivery-van hazard lights and blind-spot cone overlay | Dec 7 Core (Replay Cinema) | Show recorded hazard state and sensor limits after collection. |
| Bystander head-turns and ambient street life | Dec 7 Core (Replay Cinema) | Add recorded-event-driven visual reactions with no training rendering cost. |
| Brake lights and high-beam flashes | Dec 7 Core (Replay Cinema) | Communicate braking and reactions from logged vehicle state. |
| Suspension pitch and roll | Dec 7 Core (Replay Cinema) | Convey acceleration and impact without changing recorded physics. |
| Asphalt skid marks | Dec 7 Core (Replay Cinema) | Visualize logged slip and braking rather than inventing traction events. |
| Reactive car horns and synthesized physics-driven audio telemetry | Dec 7 Core (Replay Cinema) | Motor hum, tire chirp, and horns derive from recorded state/events. |
| Live Critic `Q(s,a)` Risk Fan on asphalt | Dec 7 Core (Replay Cinema) | Query the frozen critic over candidate actions; label value estimates, not calibrated collision probabilities. |
| Three-pane quantile "Butterfly Effect": `d=0.2 \| 0.7 \| 1.0` | Dec 7 Core (Replay Cinema) | Three closed-loop rollouts share a seed and frozen policy; synchronize replays and disclose difficulty changes. |
| Live founder "pick any seed" challenge | Dec 7 Core (Replay Cinema) | Run a fresh nonsealed seed, then replay it; disclose collection/render delay and keep a recorded backup. |
| Oblique shotgun-side impact asymmetry | Stretch | Weight driver versus passenger corners in the local frame; validate physical meaning before scoring. |
| Extreme max-difficulty multi-VRU triage | Stretch | Randomize humans/property left and right; prioritize vulnerable road users and reduce impact energy. |
| Restrained seed-spawned potholes | Stretch | Occasional physical disturbances; preserve plausible traffic and avoid hazard clutter. |
| Action-conditioned neural risk map | Post-Demo | Test useful spatial action-dependent risk estimates against simpler alternatives. |
| Matched strong MPPI comparison | Post-Demo | Match encounter, sensing, action rate, and compute budget; disclose information advantages. |
| Hybrid categorical-lateral and Gaussian-speed PPO from the geometry BC donor | Optional research; separate worktree only | Existing BC uses argmax and rejects stochastic density/learning; existing PPO imports a continuous actor. Require deterministic donor parity, joint log-density and sampled-action storage checks, speed squash/clip semantics, entropy/value integration, and actual optimizer/RNG resume proofs before any future fit. This is a new algorithm project after the tested continuation axes; it is not a pending overnight run or minimal main plumbing. Evidence: runs/exp_graph/advisor-astra60-plateau-next-20261205/PRIMARY_VERIFICATION.md. |
| Globally frozen lateral computation with a speed-only corrective fit | Deferred; no queued run | The completed TRAIN3117 audit found five repeated single-command rescues, all achievable by changing longitudinal control alone. These are five frontiers of one trajectory, not cross-seed evidence. After repeated continuation regressions, reject another fit for this campaign. Reconsider only with prospective evidence of transferable correction. A future trial needs a separate versioned subset and row-specific optimizer/RNG contract; preserve the original 377-pair/nine-cell loader. Freezing lateral parameters preserves the function at identical observations, not the steering trajectory after speed changes. Evidence: runs/exp_graph/advisor-astra60-speed-only-final-20261205/PRIMARY_VERIFICATION.md and overnight-bootstrap/train3117-component-parent-decision.json. |

Cinema is post-hoc replay. Causal actors and any policy-visible signals belong in simulation; visual effects cannot rewrite a trajectory.
The same frozen rollout supports multiple cameras. The difficulty split-screen requires separate rollouts because difficulty changes the encounter.
Log new deferred ideas here and in the project's curated Notion ideas. Combine related ideas to avoid clutter.
