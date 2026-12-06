"""Deterministic mono PCM from the two archive clocks and ragged contact events."""

import wave

import numpy as np


def _horn_signal(t):
    return np.sin(2 * np.pi * 390 * t) + 0.67 * np.sin(2 * np.pi * 494 * t)


def synthesize(tr, duration, rate=24000, *, view=None, time_map=None):
    n = round(duration * rate)
    t_out = np.arange(n) / rate
    if time_map is not None:
        src_grid_out, src_grid_tr = time_map
        t = np.interp(t_out, src_grid_out, src_grid_tr)
        # Slow-mo stretch factor slightly deepens road/engine tone cleanly without lookahead leak.
        dt_out = np.maximum(1.0e-6, np.gradient(t_out))
        warp = np.clip(np.gradient(t) / dt_out, 0.25, 1.5)
    else:
        t = t_out
        warp = np.ones(n)

    active = t < tr.times[-1]
    visual = np.maximum(0, np.searchsorted(tr.times, t, side="right") - 1)
    speed = np.linalg.norm(tr.qvel[:, tr.ego_dof : tr.ego_dof + 2], axis=1)
    speed = np.interp(t, tr.times, speed)
    throttle = np.zeros(n)
    brake = np.zeros(n)
    if len(tr.actions):
        policy = np.minimum(tr.policy_ends.searchsorted(t, side="right"), len(tr.actions) - 1)
        accel_cmd = tr.actions[policy, 1]
        throttle = np.maximum(0, accel_cmd / 3.0)
        brake = np.clip(-accel_cmd / 8.0, 0.0, 1.0)

    engine_freq = (35.0 + 2.4 * speed + 17.0 * throttle) * (0.65 + 0.35 * warp)
    phase = np.cumsum(2 * np.pi * engine_freq / rate)
    noise = np.random.default_rng(tr.seed).standard_normal(n)

    # ASSUMPTION: why: mix engine, road, horn, barks, screeches and impacts with clean headroom;
    # drop when: calibrated field recordings replace procedural synthesis.
    mix = (0.050 + 0.036 * throttle) * (np.sin(phase) + 0.32 * np.sin(2 * phase))
    mix += 0.019 * np.tanh(speed / 12.0) * noise

    # Dual-band rubber squeal + tire friction hiss for hard braking and swerves.
    skid = np.clip(tr.flags["skid_intensity"][visual], 0.0, 1.0)
    squeal = (
        0.078 * np.sin(2 * np.pi * 945 * t + 3.4 * np.sin(2 * np.pi * 37 * t))
        + 0.042 * np.sin(2 * np.pi * 1410 * t + 2.1 * np.sin(2 * np.pi * 23 * t))
        + 0.038 * noise
    )
    mix += skid * squeal

    # Subtle ABS/brake relay click when slamming brakes hard.
    abs_click = (brake > 0.65) & ((t * 14.0) % 1.0 < 0.08)
    mix += 0.016 * abs_click * (np.sin(2 * np.pi * 1850 * t) + 0.4 * noise)

    horn = tr.flags["horn_active"][visual]
    mix += 0.075 * horn * _horn_signal(t)

    # Outdoor ambience attenuated cleanly inside driver_pov cabin vs open air (supports per-sample director cuts).
    if callable(view):
        ext_gain = np.where(view(t), 0.45, 1.0)
    elif view == "driver_pov":
        ext_gain = 0.45
    else:
        ext_gain = 1.0
    ego_x = np.interp(t, tr.times, tr.qpos[:, 0])
    play_prox = 1.0 / (1.0 + ((ego_x - 57.5) / 22.0) ** 2)
    chatter_mod = np.maximum(0.0, np.sin(2 * np.pi * 2.1 * t + 0.6) * np.sin(2 * np.pi * 0.45 * t))
    kid_f0 = 510 + 135 * np.sin(2 * np.pi * 3.4 * t) + 45 * np.sin(2 * np.pi * 7.5 * t)
    kid_phase = np.cumsum(2 * np.pi * kid_f0 / rate)
    ambient = play_prox * chatter_mod * (0.017 * np.sin(kid_phase) + 0.008 * np.sin(2 * kid_phase + 0.4))

    dad_idx = tr.flags["dad_state"][visual].astype(int)
    yell_states = [idx for idx, name in enumerate(tr.dad_state_names) if str(name) in ("sprint", "look_back")]
    yell_flag = tr.flags.get("dad_yell")
    yelling = np.isin(dad_idx, yell_states).astype(float) if yell_states else np.zeros(n)
    if yell_flag is not None:
        yelling = np.maximum(yelling, np.clip(yell_flag[visual], 0.0, 1.0))
    if np.any(yelling > 0):
        syllable = np.maximum(0.0, np.sin(2 * np.pi * 1.95 * t)) ** 1.4
        dad_f0 = 235 + 88 * np.sin(2 * np.pi * 1.95 * t)
        dad_phase = np.cumsum(2 * np.pi * dad_f0 / rate)
        yell_wave = 0.044 * (np.sin(dad_phase) + 0.72 * np.sin(3 * dad_phase) + 0.45 * np.sin(5 * dad_phase))
        ambient += yelling * syllable * (0.45 + 0.55 * play_prox) * yell_wave

    quack = tr.flags.get("goose_quack")
    if quack is not None:
        quack_on = np.clip(quack[visual], 0.0, 1.0)
        q_cyc = (t * 2.4) % 1.0
        q_env = np.where((q_cyc < 0.24) | ((q_cyc > 0.32) & (q_cyc < 0.56)), 1.0, 0.0)
        q_f0 = 182.0 - 42.0 * ((q_cyc % 0.28) / 0.28)
        q_phase = np.cumsum(2 * np.pi * q_f0 / rate)
        q_tone = 0.40 * np.sin(q_phase) + 0.72 * np.sin(4 * q_phase) + 0.55 * np.sin(7 * q_phase)
        ambient += 0.056 * quack_on * q_env * q_tone

    # Dog bark ONLY when dog_bark fires while bolting into the road.
    dog_bark = tr.flags.get("dog_bark")
    if dog_bark is not None:
        bark_on = np.clip(dog_bark[visual], 0.0, 1.0)
        b_cyc = (t * 3.3) % 1.0
        b_env = np.where(b_cyc < 0.34, np.exp(-np.minimum(b_cyc, 0.34) * 16.0), 0.0)
        b_f0 = 315.0 - 135.0 * np.clip(b_cyc / 0.34, 0.0, 1.0)
        b_phase = np.cumsum(2 * np.pi * b_f0 / rate)
        chest = 0.52 * np.sin(b_phase) + 0.44 * np.sin(2 * b_phase) + 0.28 * np.sin(3 * b_phase) + 0.24 * noise
        ambient += 0.072 * bark_on * b_env * (0.45 + 0.55 * play_prox) * chest

    # Shoulder construction jackhammer rattle attenuated by proximity to mocap_pos[0].
    c_flag = tr.flags.get("construction_active")
    mocap = tr.meta.get("mocap_pos")
    if c_flag is not None and mocap:
        const_on = np.clip(c_flag[visual], 0.0, 1.0)
        cx = float(mocap[0][0])
        c_prox = 1.0 / (1.0 + ((ego_x - cx) / 18.0) ** 2)
        hammer_pulse = (np.sin(2 * np.pi * 19.0 * t) > 0.25).astype(float)
        ambient += 0.036 * const_on * c_prox * hammer_pulse * (0.65 * noise + 0.55 * np.sin(2 * np.pi * 145 * t))

    mix += ext_gain * ambient

    # Impact thud + sheet-metal crunch + scattered debris tick aligned with contact clock.
    for i in np.flatnonzero(np.diff(tr.contact_offsets)):
        event_t = float(tr.times[i])
        if time_map is not None:
            out_t = float(np.interp(event_t, time_map[1], time_map[0]))
        else:
            out_t = event_t
        start = round(out_t * rate)
        events = slice(tr.contact_offsets[i], tr.contact_offsets[i + 1])
        max_v = float(np.max(tr.contact_v_rel_mps[events]))
        max_harm = float(np.max(tr.contact_harm[events]))
        severe = max_v > 3.0 or max_harm > 20.0
        span = 0.48 if severe else 0.27
        end = min(n, start + round(span * rate))
        if end <= start:
            continue
        strength = float(
            0.13
            + 0.22 * np.tanh(max_v / 8.0)
            + 0.18 * np.tanh(max_harm / 40.0)
        )
        age = np.arange(end - start) / rate
        thud = np.exp(-age * (12.0 if severe else 19.0)) * (0.58 * noise[start:end] + np.sin(2 * np.pi * 64 * age))
        crunch = (
            np.exp(-age * 9.5) * (0.42 * noise[start:end] + 0.25 * np.sin(2 * np.pi * 340 * age) * noise[start:end])
            if severe
            else 0.0
        )
        mix[start:end] += strength * (thud + crunch)

    end_t = float(min(duration, t_out[-1]))
    fade_end = end_t if time_map is not None else min(duration, float(tr.times[-1]))
    fade = np.clip(np.minimum(t_out, fade_end - t_out) / 0.012, 0.0, 1.0)
    return np.rint(26000 * np.tanh(mix) * active * fade).astype("<i2")


def write_wav(path, trajectories, duration, rate=24000, *, view=None, time_map=None):
    """Equal-weight pane mix. Ended panes contribute silence on the shared clock."""
    tracks = [synthesize(tr, duration, rate, view=view, time_map=time_map) for tr in trajectories]
    pcm = np.rint(np.mean(tracks, axis=0)).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, rate, len(pcm), "NONE", "not compressed"))
        wav.writeframes(pcm.tobytes())
