# Media and evidence

## Slideshow source

The source artifact is the five-slide `RedLight_Minimal_White.pptx`. The original deck and slide renders are retained locally under ignored `.artifacts/docs-redesign/`. The published tour uses extracted clips and diagrams tied to the source code.

The PPO and SAC videos were extracted directly from slide 2's embedded media. Their SHA-256 hashes match the source recordings below.

## Published media

| Asset | Source recording | Selection |
|---|---|---|
| `intro-poster.jpg` | `cold_open_pov_1080p60.mp4` | Frame at 8.70 s; 1280 × 720 |
| `street-drive.webp` | `slide3_sac_occluded_clear.mp4` | Full 12.6 s recording; 960 × 540, 12 fps |
| `training-timelapse.webp` | `PPO_new_cinema_3x.mp4` | Slide 2 left video; paired with SAC at 1200 × 338, 8 fps |
| `training-timelapse.webp` | `SAC_new_cinema_3x.mp4` | Slide 2 right video; full duration; shorter PPO side holds its final frame |

The [full intro](https://youtu.be/vy4MHJWHOkU) is hosted on YouTube as an unlisted video.

## Diagrams and measurements

- `control-loop.svg`: observation, action, and physical-state flow in the environment.
- `occlusion.svg`: schematic of hull raycasts and obstacle masking; not a simulator capture.
- `learning-results.svg`: initial BC versus 200k-step SAC, 50 development seeds at difficulty 0.15. Values: 12/50 versus 37/50 clears; mean harm 39.36 versus 2.76.
- [Training inventory](../../docs/evidence/training-inventory.json): deduplicated environment-step totals, timing scopes, and source hashes.

## Source hashes

```text
1bbab9baf411e8bd0ebf26128d77f27ec5325ce6a61e24effab00344f08c98f8  RedLight_Minimal_White.pptx
6b8e1e9ab31a90aa60e62fcbfd0a6863bc55c7113a2af76f5817c448d4b6578b  cold_open_pov_1080p60.mp4
ab6917523a5094dbda1215429c4459d09f1bdaf13c02601e709237cd77cd3df4  slide3_sac_occluded_clear.mp4
65ef4d91144af5bdc511b4d73a04150128ebd0f6532d647fe43225a84c962091  PPO_new_cinema_3x.mp4
cd175d3ab0850c0cf262da77fd480e6fefee470abb630207b263df11e1c124db  SAC_new_cinema_3x.mp4
```
