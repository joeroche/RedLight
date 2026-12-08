# Cinema v2.1 sound sources

All five stems are recorded audio. ZERO TTS. Retrieved 2026-12-05.
License for each: CC0 1.0 Universal, https://creativecommons.org/publicdomain/zero/1.0/.
Source pages were fetched and verified to contain the CC0 license link. The publicly served HQ MP3 previews are used; these are lossy previews, not original WAV masters.
Conversion: ffmpeg, mono PCM signed 16-bit, 48000 Hz, loudnorm I=-20:TP=-2:LRA=7, 10 ms fade-in. Rubber squeal excerpt is 18 seconds. The human shout is trimmed to 0.56–4.48 s of the decoded preview to remove about 0.57 s leading silence (which would otherwise delay the slow-motion cue by 2.5 s). Its edges have 5/10 ms fades; other clips are complete.

## ambient_kids_street.wav
- Author: Ambientsoundapp
- Source page: https://freesound.org/people/Ambientsoundapp/sounds/536220/
- Exact downloaded URL: https://cdn.freesound.org/previews/536/536220_11926345-hq.mp3
- License: CC0 1.0 Universal
- Download SHA-256: `9c9039d5eff2d45989bf7e4aac05be903c9b2b70fc9bb7f70a63e07f94f30fb1`
- Normalized WAV SHA-256: `8d2d65bc1403e6bc5565e12af120b5b7c68358fae7a08f6ea7d6bc87585ac892`
- ffprobe: `{"channels": 1, "codec_name": "pcm_s16le", "duration": "30.000000", "sample_rate": "48000"}`

## dad_yell.wav
- Author: unfa
- Source page: https://freesound.org/people/unfa/sounds/258342/
- Exact downloaded URL: https://cdn.freesound.org/previews/258/258342_1038806-hq.mp3
- License: CC0 1.0 Universal
- Download SHA-256: `d547f2419d5b76f3f9b9011a118b49c000aafe92e8a987d08410090670eb6f05`
- Normalized WAV SHA-256: `1f2f3756ac877a8527fc5373a1cd49371fe04f7719ea245c3b705e4ed7817eab`
- ffprobe: `{"channels": 1, "codec_name": "pcm_s16le", "duration": "3.920000", "sample_rate": "48000"}`

## car_horn.wav
- Author: DeVern
- Source page: https://freesound.org/people/DeVern/sounds/349922/
- Exact downloaded URL: https://cdn.freesound.org/previews/349/349922_2866779-hq.mp3
- License: CC0 1.0 Universal
- Download SHA-256: `9c273b1dbabd7286e84ee3814c4219b3a36ad714714a1307371307a8eb56f5ba`
- Normalized WAV SHA-256: `75df6b3cf5fd35cb24b48ea1d91bdcb906a8fd8bc6f4c86d5d80236ee2d3ff75`
- ffprobe: `{"channels": 1, "codec_name": "pcm_s16le", "duration": "3.200667", "sample_rate": "48000"}`

## tire_screech.wav
- Author: johnnydekk
- Source page: https://freesound.org/people/johnnydekk/sounds/614627/
- Exact downloaded URL: https://cdn.freesound.org/previews/614/614627_5790048-hq.mp3
- License: CC0 1.0 Universal
- Download SHA-256: `0fefc459e1cced727e2228f43dbcc2f3ef5e8ed60297c435c1f3128c5af1c3d7`
- Normalized WAV SHA-256: `14b08465f2733f6128989d98b2d27fb0785edc3a0d137f1d56eb6eea304ce340`
- ffprobe: `{"channels": 1, "codec_name": "pcm_s16le", "duration": "18.000000", "sample_rate": "48000"}`

## car_engine_passby.wav
- Author: AMrdjan
- Source page: https://freesound.org/people/AMrdjan/sounds/635194/
- Exact downloaded URL: https://cdn.freesound.org/previews/635/635194_4887440-hq.mp3
- License: CC0 1.0 Universal
- Download SHA-256: `d32f95e7ec6b9bdd57ca6b3c0b3aa31d9c389cade075bbeda08f6afebfc35d35`
- Normalized WAV SHA-256: `5c067aa64f7664d8f4ef1fd408551af8ee8fd7c888d01bb808982b3559c450fc`
- ffprobe: `{"channels": 1, "codec_name": "pcm_s16le", "duration": "14.375000", "sample_rate": "48000"}`

## Content notes and hot swap

`dad_yell.wav` is unfa's real human recording “Are you readyyy?!” (source description: “It's me shouting”). This is an authentic human shout, but it does not say “HEY” or “STOP”; replace it for that exact dramatic intent. The author prohibits generative-model training; use here is post-hoc soundtrack only.
`tire_screech.wav` is recorded rubber dragged across tiles (hot water bottle), a practical Foley substitute for tire squeal; it is not a tire field recording.
No download blocks or synthetic placeholders were required. No synthetic human voice is present.

To replace the shout with your own real human take (keep its license receipt here):

```sh
cp /path/to/your_yell.wav assets/audio/cinema/dad_yell.wav && /opt/homebrew/bin/ffprobe -v error -show_entries stream=sample_rate,channels,duration assets/audio/cinema/dad_yell.wav
```

The mixer decodes supported formats through ffmpeg. A `.wav` wins over `.mp3`, `.ogg`, `.flac`, `.m4a` with the same basename. Remove the WAV to switch to another format. Source-rate conversion at load supports any valid sample rate.

## Standalone mixer use

From the experiment checkout:

```sh
/Users/joeroche/Developer/active/streetcraft/.venv/bin/python scripts/mix_cinema_audio.py --npz /path/to/public_rollout.npz --timeline /path/to/director_timeline.json --stem-dir assets/audio/cinema --out-wav /path/to/mix.wav --video-in /path/to/silent.mp4 --video-out /path/to/final.mp4
```

`--timeline` also works alone. With only `--npz`, its scalar JSON `beat_timeline` is used when present; otherwise the CLI explicitly announces approximate five-beat preview timing. Supply the renderer's authoritative timeline for exact cuts. Video is stream-copied and audio encoded to AAC; output stops at the shorter stream. Video input and output must differ.

Timeline schema (seconds):

```json
{
  "duration": 9,
  "time_map": {"output_times": [0, 4, 6, 7, 8, 9], "source_times": [0, 0.9, 2.9, 3.9, 3.9, 4.9]},
  "beats": [
    {"beat": 1, "start": 0, "end": 4},
    {"beat": 2, "start": 4, "end": 6},
    {"beat": 3, "start": 6, "end": 7},
    {"beat": 4, "start": 7, "end": 8},
    {"beat": 5, "start": 8, "end": 9}
  ],
  "source_overrides": [{"start": 8, "end": 9, "source_start": 0, "source_end": 1}],
  "events": [{"name": "dad_yell", "time": 0.2, "clock": "source"}, {"name": "car_horn", "time": 4, "clock": "output"}]
}
```

`source_overrides` enables immediate replay jumps at cuts. Source-clock event playback naturally stretches and lowers pitch with the remap; output-clock events remain at delivery speed. NPZ `event_flags` are resolved by `event_flag_names`, including `dad_state` indexes via `dad_state_names`. Direct `horn_active`, `dad_yell`, `skid_intensity`, `ego_wheel_slip`, and `ego_vel` arrays also work. Dad-state/yell rising edges are merged. Horn and skid telemetry gates are step-held at the high-rate source clock. The 1.2 kHz slow-beat FIR is causal with approximately 1.5 ms group delay; its tail is discarded at the Beat 2 cut. No reverb or speech generator is used.

This is a deterministic engineering mix, not a completed human listening/mastering review. Recorded-preview quality, exact dramatic words, and perceived cabin realism remain listening decisions for the final opener.
