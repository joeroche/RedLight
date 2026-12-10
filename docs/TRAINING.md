# Training records

The archived subset contains **6,050,000 environment steps across 18 training runs**. Seven timed runs account for **17.13 summed training-process hours**. A separate matched development audit evaluated seven policies across **1,050 episodes**.

The [machine-readable inventory](evidence/training-inventory.json) includes the per-run counters, source hashes, timing scopes, and calculations.

## Environment steps

| Archived group | Runs | Environment steps |
|---|---:|---:|
| Early SAC experiments, including smoke runs | 5 | 1,050,000 |
| Four 750k-step experiments | 4 | 3,000,000 |
| Seven policies in the matched development audit | 7 | 1,600,000 |
| Two retained 200k-step SAC runs | 2 | 400,000 |
| **Total counted** | **18** | **6,050,000** |

A checkpoint's step count is cumulative. Each run contributes its maximum recorded step count once; intermediate checkpoints and same-run resumes do not add to the total. These are environment transitions, rather than optimizer updates.

## Runtime

The seven timed runs sum to **61,655.68 seconds**, or **17.13 hours**. This includes capture overhead. PPO timing covers its resumed segment; BC pretraining and final evaluation are excluded. This is summed process runtime, rather than calendar elapsed time or GPU-hours.

The totals are a lower bound from the archived subset. They include different historical scene and reward versions.

## Evaluation scale

Seven policies × three difficulty settings × 50 development seeds = **1,050 episodes**. The [experiment results](EXPERIMENTS.md) report clears, collisions, timeouts, and harm for the comparisons.

## Slideshow timelapses

The tour includes the exact embedded PPO and SAC training clips from slide 2 of the five-slide showcase. The visible checkpoint labels run from **250k to 1.75M** for PPO and **250k to 600k** for SAC. Those video labels are reported separately from the receipt-based inventory above.

[Visual tour](../presentation/README.md) · [Run RedLight](../README.md#run-it)
