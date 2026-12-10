# RedLight Replay Guide

These previews show recorded simulator trajectories. They are included in the repository; no hosted demo or presentation download is required.

## Scripted opener

![Scripted yard-to-street opener](media/cold_open_preview.webp)

Dad POV and Driver POV replay a scripted yard-play, curb dart-out, and braking sequence. This reference trajectory does not show learned policy performance.

## Critic action fan

![SAC critic action fan](media/sac_qfan_occlusion.webp)

A frozen, BC-initialized 200k-step SAC policy is replayed on development seed `6801` at difficulty `0.60`. Cyan and amber rays show structured perception; amber exposes occluded ground truth during replay only. The fan shows critic estimates of discounted return, not calibrated collision probabilities.

## Difficulty comparison

![Same SAC policy at three difficulty settings](media/butterfly_effect_3pane.webp)

The same frozen policy and development seed `6801` are replayed at `0.20`, `0.60`, and `1.00` difficulty. The first two runs time out while waiting with zero ego harm. The third contacts another actor at `2.70 s` and records `24.77` ego harm. These examples do not establish a success rate across seeds.

## Generate a local replay

Follow the [installation instructions](../README.md#quickstart), then generate a public development witness and render it:

```sh
.venv/bin/python -m streetcraft.verify_v2_witnesses --quick --no-render
.venv/bin/streetcraft-render .viz/v2-witnesses/intense.npz --out .viz/v2-witnesses/intense.mp4 --camera birdseye --no-audio
```

Rendering requires `ffmpeg` on `PATH`. This command generates a new scripted witness; the trained checkpoints used in the previews are not included in this repository. For v2.1/v2.2 trajectory recording, see [record_v2p1.py](../scripts/record_v2p1.py). For the current rain/triage reward defaults, see the [reward specification](../LATEST_SIM_REWARDS.md).
