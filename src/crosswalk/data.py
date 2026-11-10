"""Seeded synthetic track histories, not camera perception or real pedestrian data."""
from dataclasses import dataclass

import numpy as np

SPLITS = {"train": 0, "validation": 1, "test": 2}
BEHAVIORS = ("cross", "wait", "turn_away", "hesitate")


@dataclass(frozen=True)
class SceneConfig:
    history: int = 20
    horizon: int = 30
    dt: float = 0.1
    noise: float = 0.025

    def __post_init__(self):
        if self.history < 2 or self.horizon < 1 or self.dt <= 0 or self.noise < 0:
            raise ValueError("Require history >=2, horizon >=1, dt >0 and noise >=0")


def sample_track(seed, split, index, config=SceneConfig()):
    """Return observed XY, future XY and audit metadata kept outside model inputs.

    X crosses the road; Y follows the sidewalk. Synthetic pre-crossing motion is
    correlated with future behavior by design. No observation occurs after t=0.
    """
    if split not in SPLITS or seed < 0 or index < 0:
        raise ValueError("Invalid split, seed or sample index")
    rng = np.random.default_rng(np.random.SeedSequence([seed, SPLITS[split], index]))
    behavior = BEHAVIORS[int(rng.integers(len(BEHAVIORS)))]
    past_t = np.arange(1 - config.history, 1) * config.dt
    future_t = np.arange(1, config.horizon + 1) * config.dt
    endpoint = np.array([-2.3 + rng.normal(0, 0.12), rng.uniform(-1.5, 1.5)])
    # These overlapping, noisy kinematic cues are observable, not intent labels.
    cue_mean = {"cross": 0.65, "wait": 0.15, "turn_away": -0.05, "hesitate": 0.35}
    approach = rng.normal(cue_mean[behavior], 0.2)
    sidewalk_speed = rng.normal(0, 0.18)
    past = endpoint + past_t[:, None] * np.array([approach, sidewalk_speed])
    past += rng.normal(0, config.noise, past.shape)
    speed = rng.uniform(0.8, 1.6)
    if behavior == "cross":
        crossing = speed * future_t
    elif behavior == "wait":
        crossing = np.zeros_like(future_t)
    elif behavior == "turn_away":
        crossing = -0.6 * speed * future_t
    else:
        delay = rng.uniform(0.5, 1.5)
        crossing = speed * np.maximum(0, future_t - delay)
    future = endpoint + np.column_stack([crossing, sidewalk_speed * future_t])
    future += rng.normal(0, config.noise, future.shape)
    metadata = {"scenario_id": f"{seed}:{split}:{index}", "behavior": behavior,
                "source": "synthetic privileged tracks", "observation_end_sec": 0.0}
    return past.astype(np.float32), future.astype(np.float32), metadata


def dataset(seed, split, count, config=SceneConfig()):
    if count < 1:
        raise ValueError("count must be positive")
    samples = [sample_track(seed, split, i, config) for i in range(count)]
    return (np.stack([s[0] for s in samples]), np.stack([s[1] for s in samples]),
            [s[2] for s in samples])


def constant_velocity(history, horizon, dt):
    """Extrapolate the last five observed intervals, using observations only."""
    intervals = min(5, history.shape[-2] - 1)
    velocity = (history[..., -1, :] - history[..., -1 - intervals, :]) / (intervals * dt)
    times = np.arange(1, horizon + 1, dtype=np.float32) * dt
    return history[..., -1:, :] + velocity[..., None, :] * times[:, None]
