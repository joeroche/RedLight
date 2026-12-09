# RedLight Stage Deck

Slide-by-slide overview of the 7-slide presentation (`RedLight_Stage_Deck.pptx`).

---

## 1. Cold Open

![Slide 1 — Cold Open](slides/slide-1.webp)

> *"Can autonomous vehicles model uncertainty in high stakes situations?"*

Opens with a scripted Dad POV / Driver POV trajectory (non-learned witness reference) showing calm yard play transitioning into an occluded curb dart-out and recovery. Replay cameras visualize structured perception only—policies never receive raw RGB pixels.

---

## 2. Driving Is an Uncertainty Problem

![Slide 2 — Driving is an uncertainty problem](slides/slide-2.webp)

* **MuJoCo rigid-body physics:** 500 Hz dynamics (`PHYSICS_DT = 0.002`), physical tire grip, inertia, and multi-actor contacts.
* **70 m occluded line-of-sight rays:** Three rays per actor hull stop at solid parked cars, buildings, and the delivery van (`present=1, visible=0` when hidden).
* **Continuous difficulty (`0.0` to `1.0`):** Single `living_street` scene (`v2p1_unified.py`) without discrete mode splits or `time_remaining` leaks.

---

## 3. Learning to Navigate (BC → PPO → SAC)

![Slide 3 — Learning to Navigate](slides/slide-3.webp)

* **Early non-unified 50-seed run (`d = 0.15`):** Behavior cloning (`initialBC`) cleared `12/50` (`24%`, `39.36` mean harm) vs. 200k SAC at `37/50` (`74%`, `2.76` mean harm); both dropped to `0/50` at `d = 0.65`.
* **Matched 7-model final audit (1,050 episodes, seeds `7000–7049`):** Under strict signal legality + 1 s downstream recovery, all 7 policies recorded `0/50` valid clears across `d = 0.15, 0.65, 1.0`.
* **Wait-vs-crash reward cliff:** Raising naive stall penalties reduced `d = 0.65` timeouts (`24 → 7`) while increasing collisions (`26 → 43`) and mean harm (`7.36 → 15.21`). Exempting lawful waits (`red`, `queue`, `hazard`) while charging `-0.50/s` only for open-road stalls preserves safe waiting.

---

## 4. Inside the Critic (`Q(s, a)` Fan)

![Slide 4 — Inside the critic](slides/slide-4.webp)

Post-hoc replay on public seed `6801` (`d = 0.60`, BC-initialized 200k SAC):
* Cyan/amber rays show the 70 m structured perception beams (amber highlights occluded ground truth only during replay).
* The fan sweeps candidate steering/braking actions through the frozen SAC twin critic `Q(s, a)`—showing **discounted return estimates, not calibrated collision probabilities**.

---

## 5. Continuous Sensitivity (`0.20` vs `0.60` vs `1.00`)

![Slide 5 — Sensitivity](slides/slide-5.webp)

Synchronized 3-pane replay of the same frozen 200k SAC policy on the same public seed (`6801`) across three difficulty points:
* `d = 0.20` and `d = 0.60` stay collision-free (`0.00` ego harm, timing out while waiting).
* `d = 1.00` incurs contact at `2.70 s` (`24.77` ego harm) and terminates after physical settling.

---

## 6. Rain & Harm Priority

![Slide 6 — Rain and harm priority](slides/slide-6.webp)

Defined in [`src/streetcraft/v2p2_triage.py`](../src/streetcraft/v2p2_triage.py):
* **Surface friction (updated at 20 Hz):** `1.00` dry asphalt, `0.65` wet asphalt, `0.28` in two puddle zones (`[36, 50]` m and `[60, 74]` m), plus a `4.0 s` post-contact continuation window so secondary impacts still accrue cost.
* **Tiered harm hierarchy:** Child (`140 + 3.0 v²`) > Adult VRU (`75 + 2.0 v²`) > Vehicle (`22 + 0.5 v²`) > Property (`4 + 0.1 v²`).
* **50-seed Rain SAC audit (`bc-rain200k`, `d = 1.0`):** `0/50` child, `0/50` adult, `20/50` vehicle, `50/50` property (`28` multi-impact episodes, `16.23` mean native harm, `33.27` mean triage proxy harm, `0/50` valid clears)—an observed cost tradeoff, not learned ethics.

---

## 7. Interactive Benchmark & Replay

![Slide 7 — Live Demo](slides/slide-7.webp)

Stage-demo slide showing overhead `Q(s, a)` fan and 70 m occlusion rays across `0.0` to `1.0` difficulty. Local playback uses [`streetcraft-render`](../README.md#witness-benchmark-video-replay--training).
