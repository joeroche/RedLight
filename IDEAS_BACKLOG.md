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
| Dooring trigger, impatient tailgater pass (`d >= 0.75`), and leaking hydrant wet patch | Post-Freeze Sim | Shoulder car door swings open 0.9 m ahead of passing cyclist, tailgater flashes/honks into left pass, and low-friction hydrant puddle induces panic-brake slide (deferred from initial iLab freeze). |
| False-start curb pedestrians & wet asphalt splash spray | Post-Freeze Sim / Cinema | Sidewalk pedestrians stride swiftly toward the curb and stop dead on the sidewalk edge to test true curb-entry cues without needless braking; pair with low-poly tire splash spray in Cinema. |
| Higher-res / upscaled Cinema vs. low-poly side-by-side comparison | Post-Freeze Cinema | Bump MuJoCo render resolution & mesh detail cleanly for an upscaled pass and render a side-by-side comparison against the low-poly pixelated style. |
| Smaller `kid_0` scale & physical Dad pick-up carry pose | Post-Freeze Cinema / Sim | Make `kid_0` slightly smaller relative to `dad` and elevate/tuck `kid_0` cleanly into Dad's arms during `dad_grab` / `escort` so Dad visibly picks him up, plus iterative pose-tint polish. |
| Bounded static-obstacle perception audit | Post-Freeze Observation | Frozen Aref400k seed7000/d0.7 hits parked_r_1 at0.724s; parked cars have no direct slot in the26-actor schema. Compare causal static ranges/slots with a new schema and fresh training. Global coordinates may encode the fixed layout; omission is not a proven cause. Evidence: runs/exp_graph/OUT_OF_SCOPE_LOG.md. |
| Frozen-component and corrected-state follow-ups | Optional after campaign | If the fixed component-function test is uninformative, audit positive-prefix visited states where legacy and corrected teacher labels differ. Verify full simulator/controller/observation/metric state replay and native clean rescue before any data fit. Preserve binary sampling and retention. Defer joint modes, hysteresis and discrete RL until measured failures justify them. Evidence: runs/exp_graph/advisor-astra60-bicycle-head-swap-20261205/PRIMARY_VERIFICATION.md. Keep frozen main and Cinema intact. Dec5 rescue result: learner14/24, old/corrected teachers24/24each with0harm; no differentialgain, no teacher-bug-only fit. Optional classification-specific visited-state correction remains conditional on complete CEgeometry results; freeze6classes, keep3maneuver/phase sampling and anchors, exactcontrolAdam/RNG continuation and all163 checks. Evidence: runs/exp_graph/overnight-bootstrap/{corrected-rescue-parent-decision.json,conditional-classifier-dagger-hypothesis.json}; Notion idea42d71c9c107e816796c2eb94ac136de8 staysSomeday/Low. |

Cinema is post-hoc replay. Causal actors and any policy-visible signals belong in simulation; visual effects cannot rewrite a trajectory.
The same frozen rollout supports multiple cameras. The difficulty split-screen requires separate rollouts because difficulty changes the encounter.
Log new deferred ideas here and in the project's curated Notion ideas. Combine related ideas to avoid clutter.
