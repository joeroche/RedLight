# Inside RedLight

A street encounter has two sides: what is happening, and what the driver can see.

[![RedLight intro — the view from the sidewalk](media/intro-poster.jpg)](https://youtu.be/vy4MHJWHOkU)

[Watch the intro · 24 seconds](https://youtu.be/vy4MHJWHOkU)

The opening film follows the same curb-side encounter from the sidewalk and the driver's seat.

## See the decision unfold

![Animated replay of perception rays and the SAC critic action fan](media/critic-replay.webp)

The blue car is the ego vehicle. Rays trace its view of the street; the fan shows how the SAC critic values candidate steering and braking actions as the encounter unfolds.

| In the replay | What it means |
|---|---|
| Cyan rays | Structured line-of-sight perception, bounded to 70 m |
| Amber markers | Occluded actors revealed by the replay overlay |
| Action fan | The critic's estimated return for candidate actions |

The policy uses structured observations. Cameras and overlays make its behavior inspectable after the run. Critic values are estimates of return, rather than collision probabilities.

## Turn up the pressure

Difficulty changes traffic speeds, gaps, and hazard timing. Higher settings put more pressure on the same policy.

In one matched replay, the same 200k-step SAC policy and seed `6801` produced these outcomes:

| Difficulty | Outcome | Ego harm |
|---:|---|---:|
| 0.20 | Waited until timeout | 0.00 |
| 0.60 | Waited until timeout | 0.00 |
| 1.00 | Contact at 2.70 s | 24.77 |

Waiting avoided contact in the first two runs. The highest-pressure run ended in a collision. The [experiment notes](../docs/EXPERIMENTS.md) show how these examples relate to the wider evaluations.

## Change the road, change the cost

The rain environment changes the physics under the wheels. Dry asphalt uses friction `1.00`, wet asphalt `0.65`, and puddles `0.28`. A four-second continuation window captures secondary impacts.

Collision costs combine actor type and squared relative speed, with higher weights for children and adult pedestrians than for vehicles or property. The [reward specification](../LATEST_SIM_REWARDS.md) gives the current terms and defaults.

## Make your own replay

[Install RedLight](../README.md#run-it), then generate and render a development witness:

```sh
.venv/bin/python -m streetcraft.verify_v2_witnesses --quick --no-render
.venv/bin/streetcraft-render .viz/v2-witnesses/intense.npz --out .viz/v2-witnesses/intense.mp4 --camera birdseye --no-audio
```

Use `--render-mode balanced` or `quality` for shadows, MSAA, and a rearview inset. The [Living Street recorder](../scripts/record_v2p1.py) supports a reference controller or a compatible checkpoint.

[Back to RedLight](../README.md) · [Experiments](../docs/EXPERIMENTS.md) · [Media sources](media/SOURCES.md)
