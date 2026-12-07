"""Recorded-stem post-production; no speech generation and no simulator imports.

Timeline JSON: {duration, time_map: {output_times: [...], source_times: [...]},
beats: [{beat: 1, start: 0, end: 5}, ...], events: [{name: 'dad_yell',
time: 1, clock: 'source'}]}. Source knots may reverse at replay
cuts. Events use source seconds unless clock='output'. NPZ is never pickled.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import wave

import numpy as np

STEMS = ('ambient_kids_street', 'dad_yell', 'car_horn', 'tire_screech', 'car_engine_passby')
FORMATS = ('.wav', '.mp3', '.ogg', '.flac', '.m4a')
RATE = 48000
DEFAULT_STEM_DIR = Path(__file__).resolve().parents[2] / 'assets/audio/cinema'


def ffmpeg_path():
    path = shutil.which('ffmpeg')
    if path is None:
        raise RuntimeError('ffmpeg is required to decode stems and remux video')
    return path


def discover_stems(directory):
    """WAV has explicit priority so an existing compressed preview cannot mask a take."""
    directory = Path(directory)
    found = {}
    for name in STEMS:
        for suffix in FORMATS:
            path = directory / (name + suffix)
            if path.is_file():
                found[name] = path
                break
        if name not in found:
            raise FileNotFoundError(f'Missing stem {name}: expected one of {FORMATS} in {directory}')
    return found


def decode_stem(path, rate=RATE):
    result = subprocess.run([ffmpeg_path(), '-v', 'error', '-i', str(path), '-f', 'f32le',
                             '-ac', '1', '-ar', str(rate), '-'], capture_output=True, check=True)
    data = np.frombuffer(result.stdout, dtype='<f4').astype(np.float64)
    if not len(data) or not np.all(np.isfinite(data)) or not np.any(data):
        raise ValueError(f'Empty, silent or non-finite stem: {path}')
    return data


def load_telemetry(path):
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    times = np.asarray(data.get('time_hi', data.get('times', [])), dtype=float)
    if times.ndim != 1 or len(times) < 2 or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError('NPZ requires finite, increasing time_hi with at least two samples')
    data['time_hi'] = times
    names = data.get('event_flag_names', [])
    if len(names):
        flags = data['event_flags']
        for i, name in enumerate(names):
            data.setdefault(str(name), flags[:, i])
    return data


def default_timeline(end):
    """Deterministic preview only; pass the director timeline for frame-exact delivery."""
    # ASSUMPTION: why: a standalone preview needs five beats without a director file;
    # drop when: the renderer always supplies its authoritative beat/time map.
    slow_end = end * .2 / .225
    b1 = slow_end
    b2 = b1 + end * .3
    b3 = b2 + end * .5
    b4 = b3 + 1.0
    b5 = b4 + end
    return {'duration': b5, 'time_map': {'output_times': [0, b1, b2, b3, b4, b5],
            'source_times': [0, end*.2, end*.5, end, end, end*2]},
            'beats': [{'beat': i+1, 'start': a, 'end': b} for i, (a, b) in
                      enumerate(zip([0, b1, b2, b3, b4], [b1, b2, b3, b4, b5]))]} | {
            'source_overrides': [{'start': b4, 'end': b5, 'source_start': 0, 'source_end': end}]}


def _knots(timeline):
    mapping = timeline.get('time_map', timeline.get('time_remap'))
    if mapping is None:
        duration = float(timeline['duration'])
        return np.array([0., duration]), np.array([0., duration])
    if isinstance(mapping, dict):
        out = mapping.get('output_times', mapping.get('out_times'))
        src = mapping.get('source_times', mapping.get('sim_times', mapping.get('tr_times')))
    else:
        out, src = mapping
    out, src = np.asarray(out, float), np.asarray(src, float)
    if out.ndim != 1 or src.shape != out.shape or len(out) < 2 or not np.all(np.isfinite(out)) or not np.all(np.isfinite(src)) or np.any(np.diff(out) <= 0) or out[0] != 0:
        raise ValueError('time_map requires matching finite knots and strictly increasing output_times starting at zero')
    return out, src


def sample_clock(timeline, rate=RATE):
    out, src = _knots(timeline)
    duration = float(timeline.get('duration', out[-1]))
    if not np.isfinite(duration) or duration <= 0 or duration > out[-1]:
        raise ValueError('duration must be positive and within the output map')
    t = np.arange(round(duration * rate)) / rate
    source = np.interp(t, out, src)
    segment = np.minimum(np.searchsorted(out, t, side='right') - 1, len(out)-2)
    warp = (np.diff(src) / np.diff(out))[segment]
    # Explicit segments permit replay jumps without interpolating across a camera cut.
    for entry in timeline.get('source_overrides', []):
        start, end = float(entry['start']), float(entry['end'])
        if end <= start:
            raise ValueError('source override end must follow start')
        mask = (t >= start) & (t < end)
        slope = (float(entry['source_end'])-float(entry['source_start']))/(end-start)
        source[mask] = float(entry['source_start'])+(t[mask]-start)*slope
        warp[mask] = slope
    beat = np.full(len(t), 3, dtype=int)
    for entry in timeline.get('beats', []):
        value = entry.get('beat', entry.get('id', 3))
        value = int(str(value).lower().replace('beat', '').strip(' _-'))
        mask = (t >= float(entry['start'])) & (t < float(entry['end']))
        beat[mask] = value
    return t, source, warp, beat


def lowpass(signal, rate=RATE, cutoff=1200.):
    """Causal windowed-sinc low-pass; no pre-echo before telemetry events."""
    if not len(signal):
        return signal.copy()
    # ASSUMPTION: why: a 3 ms FIR keeps event onset causal with a short group delay;
    # drop when: listening evidence requires another filter/window or cutoff.
    taps = max(33, int(rate*.003) | 1)
    offset = np.arange(taps)-(taps-1)/2
    kernel = 2*cutoff/rate*np.sinc(2*cutoff/rate*offset)*np.hamming(taps)
    kernel /= kernel.sum()
    return np.convolve(signal, kernel, mode='full')[:len(signal)]


def _stream(data, name, source, default=0.):
    if name not in data:
        return np.full(len(source), default, dtype=float)
    values = np.asarray(data[name])
    if values.ndim > 1:
        values = np.max(np.abs(values), axis=tuple(range(1, values.ndim)))
    if values.shape != data['time_hi'].shape:
        raise ValueError(f'{name} must align with time_hi')
    idx = np.clip(np.searchsorted(data['time_hi'], source, side='right')-1, 0, len(values)-1)
    result = values[idx].astype(float)
    result[(source < data['time_hi'][0]) | (source > data['time_hi'][-1])] = default
    return result


def _loop(stem, seconds, rate):
    # Interpolate fractional phase to avoid sample-clock quantization under smooth remaps.
    phase = np.mod(seconds * rate, len(stem))
    lo = np.floor(phase).astype(int)
    return stem[lo] * (1-(phase-lo)) + stem[(lo+1) % len(stem)] * (phase-lo)


def _event_stem(stem, source, out, events, rate):
    result = np.zeros(len(out))
    for event in events:
        clock = out if event.get('clock', 'source') == 'output' else source
        age = clock - float(event['time'])
        phase = age * rate
        on = (phase >= 0) & (phase < len(stem)-1)
        result[on] += np.interp(phase[on], np.arange(len(stem)), stem)
    return result


def mix_audio(stems, timeline, telemetry=None, rate=RATE, *, return_tracks=False, include_dad_yell=True):
    """Mix decoded mono floats; Beat 2 has no low-pass, stretch or reverb tail."""
    data = {} if telemetry is None else telemetry
    out, source, warp, beat = sample_clock(timeline, rate)
    if any(not len(stems[name]) for name in STEMS):
        raise ValueError('All five stems must be non-empty')
    events = list(timeline.get('events', []))
    if data and include_dad_yell:
        yell = _stream(data, 'dad_yell', data['time_hi']) > .5
        if 'dad_state' in data and 'dad_state_names' in data:
            states = [i for i, name in enumerate(data['dad_state_names']) if str(name) in ('sprint', 'look_back')]
            yell |= np.isin(data['dad_state'], states)
        for i in np.flatnonzero(yell & ~np.r_[False, yell[:-1]]):
            events.append({'name': 'dad_yell', 'time': float(data['time_hi'][i])})
    ambient = _loop(stems['ambient_kids_street'], out, rate)
    # ASSUMPTION: why: -8 dB exterior attenuation follows the cabin brief;
    # drop when: an interior impulse-response recording supplies measured attenuation.
    ambient *= .22 * np.where(beat == 2, 10**(-8/20), 1.)
    speed = _stream(data, 'speed', source) if 'speed' in data else np.zeros(len(out))
    if 'ego_vel' in data:
        local = dict(data, speed=np.linalg.norm(data['ego_vel'][:, :3], axis=1))
        speed = _stream(local, 'speed', source)
    # ASSUMPTION: why: smooth bounded mix gain uses speed without clipping telemetry;
    # drop when: calibrated engine RPM/throttle recordings replace speed-only modulation.
    engine = _loop(stems['car_engine_passby'], source, rate) * (.13 + .17*np.tanh(speed/12))
    slip = np.maximum(_stream(data, 'ego_wheel_slip', source), _stream(data, 'skid_intensity', source))
    # ASSUMPTION: why: slip in m/s saturates smoothly while preserving onset;
    # drop when: recorded slip-to-loudness calibration is available.
    skid = _loop(stems['tire_screech'], source, rate) * .5*np.tanh(np.maximum(0, slip))
    horn_gate = _stream(data, 'horn_active', source)
    horn = _loop(stems['car_horn'], source, rate) * .5*horn_gate
    for event in events:
        name = event.get('name', event.get('type'))
        if name in ('horn_active', 'car_horn', 'near_miss'):
            horn += .5*_event_stem(stems['car_horn'], source, out, [event], rate)
        if name in ('skid_intensity', 'tire_screech'):
            skid += .5*_event_stem(stems['tire_screech'], source, out, [event], rate)
    dad = (.6*_event_stem(stems['dad_yell'], source, out,
                           [e for e in events if e.get('name', e.get('type')) == 'dad_yell'], rate)
           if include_dad_yell else np.zeros(len(out)))
    tracks = dict(ambient_kids_street=ambient, car_engine_passby=engine,
                  tire_screech=skid, car_horn=horn, dad_yell=dad)
    # Source-time resampling above changes pitch and duration continuously with warp.
    # Separate contiguous Beat 1 spans keep the filtered tail out of the hard cabin cut.
    slow = (beat == 1) & (warp < 1)
    starts = np.flatnonzero(slow & ~np.r_[False, slow[:-1]])
    ends = np.flatnonzero(slow & ~np.r_[slow[1:], False]) + 1
    for name in STEMS[1:]:
        for a, b in zip(starts, ends):
            tracks[name][a:b] = lowpass(tracks[name][a:b], rate)
        tracks[name][beat == 2] *= 1.25
    # Title resonance is explicitly a non-speech musical tone, not a vocal placeholder.
    title = beat == 4
    for track in tracks.values():
        track[title] = 0
    resonance = np.zeros(len(out))
    for a in np.flatnonzero(title & ~np.r_[False, title[:-1]]):
        age = out[title & (out >= out[a])] - out[a]
        resonance[title & (out >= out[a])] += .13*np.sin(2*np.pi*58*age)*np.exp(-3*age)
    tracks['title_resonance'] = resonance
    ghost = beat == 5
    if np.any(ghost):
        age = out[ghost]-out[ghost][0]
        # ASSUMPTION: why: restrained 2.4 s passby swells cue the ghost ensemble;
        # drop when: explicit per-ghost output-clock events are provided by the director.
        swell = .65+.35*np.sin(2*np.pi*age/2.4)**2
        tracks['car_engine_passby'][ghost] *= swell
        # Leave the last 0.4 s clean for the hero clear rather than adding a final hit.
        for name in ('tire_screech', 'car_horn', 'dad_yell'):
            tracks[name][ghost & (out > out[-1]-.4)] = 0
    # Editorial reset cue is synthetic sound design, never a recorded physics event.
    reset = np.zeros(len(out))
    for event in events:
        if event.get('name') == 'batch_reset':
            age = out - float(event['time'])
            # ASSUMPTION: why: a restrained 65 ms descending chirp marks the snap reset;
            # drop when: a licensed reset stem replaces the procedural cue.
            on = (out >= float(event['time'])) & (out < float(event['time']) + .065)
            a = age[on]
            reset[on] += .12 * np.sin(2*np.pi*(1700*a-9500*a*a)) * np.sin(np.pi*a/.065)**2 * np.exp(-35*a)
    tracks['batch_reset'] = reset
    mix = sum(tracks.values())
    # ASSUMPTION: why: 12 ms outer fades remove PCM boundary clicks;
    # drop when: a delivery-specific mastering envelope is supplied.
    fade = np.clip(np.minimum(out, len(out)/rate-out)/.012, 0, 1)
    mix *= fade
    peak = float(np.max(np.abs(mix))) if len(mix) else 0.
    # ASSUMPTION: why: 0.97 peak leaves PCM headroom without nonlinear clipping;
    # drop when: delivery mastering specifies a measured true-peak target.
    if peak > .97:
        mix *= .97/peak
    return (mix, tracks) if return_tracks else mix


def write_wav(path, audio, rate=RATE):
    audio = np.asarray(audio)
    if audio.ndim != 1 or not len(audio) or not np.all(np.isfinite(audio)):
        raise ValueError('Audio must be nonempty finite mono samples')
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), 'wb') as wav:
        wav.setparams((1, 2, rate, len(audio), 'NONE', 'not compressed'))
        wav.writeframes(np.rint(np.clip(audio, -1, 1)*32767).astype('<i2').tobytes())


def remux(video_in, audio, video_out):
    if Path(video_in).resolve() == Path(video_out).resolve():
        raise ValueError('video-out must differ from video-in')
    Path(video_out).parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([ffmpeg_path(), '-v', 'error', '-y', '-i', str(video_in), '-i', str(audio),
                    '-map', '0:v:0', '-map', '1:a:0', '-c:v', 'copy', '-c:a', 'aac',
                    '-b:a', '192k', '-shortest', '-movflags', '+faststart', str(video_out)], check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--npz', type=Path)
    parser.add_argument('--timeline', type=Path, help='Director timeline; overrides NPZ beat_timeline JSON')
    parser.add_argument('--stem-dir', type=Path, default=DEFAULT_STEM_DIR)
    parser.add_argument('--out-wav', type=Path, required=True)
    parser.add_argument('--video-in', type=Path)
    parser.add_argument('--video-out', type=Path)
    args = parser.parse_args(argv)
    if not args.npz and not args.timeline:
        parser.error('provide --npz or --timeline (or both)')
    if bool(args.video_in) != bool(args.video_out):
        parser.error('--video-in and --video-out must be provided together')
    data = load_telemetry(args.npz) if args.npz else {}
    if args.timeline:
        timeline = json.loads(args.timeline.read_text())
    elif 'beat_timeline' in data:
        timeline = json.loads(str(data['beat_timeline'].item()))
    else:
        timeline = default_timeline(float(data['time_hi'][-1]))
        print('No director timeline supplied: using five-beat preview timing.')
    stems = {name: decode_stem(path) for name, path in discover_stems(args.stem_dir).items()}
    audio = mix_audio(stems, timeline, data)
    write_wav(args.out_wav, audio)
    if args.video_in:
        remux(args.video_in, args.out_wav, args.video_out)
    print(json.dumps({'wav': str(args.out_wav), 'sample_rate': RATE,
                      'samples': len(audio), 'duration': len(audio)/RATE, 'stems': list(stems)}))


if __name__ == '__main__':
    main()
