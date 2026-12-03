"""Deterministic mono PCM from the two archive clocks and ragged contact events."""

import wave

import numpy as np


def synthesize(tr, duration, rate=24000):
    n = round(duration * rate)
    t = np.arange(n) / rate
    active = t < tr.times[-1]
    visual = np.maximum(0, np.searchsorted(tr.times, t, side="right") - 1)
    speed = np.linalg.norm(tr.qvel[:, tr.ego_dof : tr.ego_dof + 2], axis=1)
    speed = np.interp(t, tr.times, speed)
    throttle = np.zeros(n)
    if len(tr.actions):
        policy = np.minimum(tr.policy_ends.searchsorted(t, side="right"), len(tr.actions) - 1)
        throttle = np.maximum(0, tr.actions[policy, 1] / 3)
    phase = np.cumsum(2 * np.pi * (35 + 2.4 * speed + 17 * throttle) / rate)
    noise = np.random.default_rng(tr.seed).standard_normal(n)
    # ASSUMPTION: why: mix engine, road, horn and impacts with speech-like headroom;
    # drop when: calibrated recordings are available.
    mix = (0.052 + 0.038 * throttle) * (np.sin(phase) + 0.32 * np.sin(2 * phase))
    mix += 0.018 * np.tanh(speed / 12) * noise
    skid = np.clip(tr.flags["skid_intensity"][visual], 0, 1)
    mix += skid * (0.082 * np.sin(2 * np.pi * 970 * t + 3 * np.sin(2 * np.pi * 37 * t)) + 0.038 * noise)
    horn = tr.flags["horn_active"][visual]
    mix += 0.077 * horn * (np.sin(2 * np.pi * 390 * t) + 0.67 * np.sin(2 * np.pi * 494 * t))
    for i in np.flatnonzero(np.diff(tr.contact_offsets)):
        start = round(tr.times[i] * rate)
        end = min(n, start + round(0.27 * rate))
        if end <= start:
            continue
        events = slice(tr.contact_offsets[i], tr.contact_offsets[i + 1])
        strength = np.max(
            0.12
            + 0.19 * np.tanh(tr.contact_v_rel_mps[events] / 8)
            + 0.15 * np.tanh(tr.contact_harm[events] / 40)
        )
        age = np.arange(end - start) / rate
        mix[start:end] += (
            strength * np.exp(-age * 19) * (0.56 * noise[start:end] + np.sin(2 * np.pi * 84 * age))
        )
    fade = np.clip(np.minimum(t, np.minimum(duration, tr.times[-1]) - t) / 0.012, 0, 1)
    return np.rint(26000 * np.tanh(mix) * active * fade).astype("<i2")


def write_wav(path, trajectories, duration, rate=24000):
    """Equal-weight pane mix. Ended panes contribute silence on the shared clock."""
    tracks = [synthesize(tr, duration, rate) for tr in trajectories]
    pcm = np.rint(np.mean(tracks, axis=0)).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, rate, len(pcm), "NONE", "not compressed"))
        wav.writeframes(pcm.tobytes())
