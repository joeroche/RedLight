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

## Living Street priority and TODOs — 2026-12-06

User priority: get the policy working in Living Street. Preserve the successful non-Living-Street / gauntlet behavior. This section records requested outcomes and pending work; controller, observation, reward, and training changes below are proposals until tested. No new training is started by this documentation update.

Evidence and scope:
- Joseph reports frequent Living Street timeouts. Some stops may be lawful waits for a red signal; do not classify every stop as deadlock.
- Separately, the selected 200k target SAC hybrid hits `parked_r_1` first in all ten public Living Street comparison cases through difficulty 0.9, at 0.57–0.83 seconds; these are collisions, not timeouts. Source: `/tmp/streetcraft-exp-sim-v2p1-showcase/audit/final-evaluation-notes/public-final/summary.json`, controller `target-ec60c432bd959bf9`.
- The same selected hybrid recovers 10/10 gauntlet cases through difficulty 0.9. Keep this matched regression panel. Neither panel is sealed confirmation.
- The hybrid tracks learned target speed and offset without calling the separate classical obstacle-braking baseline. Existing static-obstacle perception concerns remain unresolved; do not assume the policy can directly observe the parked car or that reward shaping alone fixes it.

Pending tasks, in order:
- [ ] Trace the first second of public parked-car failures: causal obstacle observations, requested speed/offset, decoded controls, actual swept vehicle footprint, and first contact. Distinguish missing perception, unsafe target selection, and tracking errors before choosing a fix.
- [ ] Audit causal static-obstacle coverage and signal visibility. Verify that the actor can observe the relevant traffic signal, stop line, and nearby occupied space without seed, clock, future-state, or regime-ID shortcuts. Add observations only when a measured omission justifies a new schema and fresh training.
- [ ] Prototype obstacle-aware target execution: check the swept footprint of the requested turn and stopping path; slow or select a checked feasible alternative when needed. Test rear pressure and crossing actors. Record interventions so controller assistance cannot be mistaken for learned avoidance. This is a candidate mechanism, not a proven fix.
- [ ] Audit timeout cases separately from early collisions. Record stop location, signal state, queue/hazard blockage, whether a safe exit exists, progress after the obstruction clears, and final outcome. Report lawful red waits, forced waits, avoidable open-road stalls, and junction blocking separately; keep uncertain cases explicit.
- [ ] Verify lawful signal behavior: stop before the junction on red; wait while red or physically blocked; resume when green and the path is safe. Green alone must not force entry into an occupied junction. Check that episode budgets permit required signal waits and subsequent recovery; derive any budget change from measured cycle and traversal times.
- [ ] Test a strong penalty for avoidable timeout while blocking the street, as Joseph requests, plus a sustained cost for avoidable junction blocking. Separate these from lawful red-light/queue/hazard waits and administrative truncation. Do not use a blanket low-speed penalty. Choose coefficients from reward-scale and behavioral checks; do not invent an untested value. Verify that waiting remains preferable to a red-light violation or harmful contact and that moving unsafely is not a way to escape the penalty.
- [ ] Check timeout learning semantics before changing them: preserve the distinction between an actual task failure and an external time-limit truncation, including critic bootstrapping. Log physical task-failure reasons separately from the cap. Add `why:` / `drop when:` comments to changed thresholds, limits, or timeout rules.
- [ ] Before training, test classical control and the revised decoder on matched public cases: parked cars on either side, clear roads, red-to-green waits, queues, occupied junctions, rear pressure, and conditional evasions. Reject solutions that merely replace collisions with indefinite waiting.
- [ ] Audit demonstrations and the continued imitation anchor for unsafe obstacle targets and persistent stops. After any scene, observation, reward, or action-decoder semantics change, train fresh with source/schema/reward guards; preserve old checkpoints and evidence.
- [ ] Compare classical alone, the frozen current hybrid, and the revised SAC hybrid on identical public cases. Report Living Street and gauntlet separately: recoveries, contacts/harm, timeouts by cause, red-light violations, junction blocking duration, restart after green, controller interventions, and checkpoint stability. Keep frequent saved evaluations and stop on measured regression or lack of improvement.
- [ ] Revisit PPO only after the repeated obstacle and waiting failures are understood; do not start another algorithm sweep without a specific testable hypothesis. Keep all sealed files unopened and historical runs intact.

Acceptance direction: safe progress through Living Street, lawful waiting followed by safe restart, no avoidable mid-street timeout, and retained gauntlet recovery. The PRD owns numerical acceptance criteria; these TODOs do not claim success or silently revise the benchmark.
