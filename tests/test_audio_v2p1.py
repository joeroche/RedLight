"""Public synthetic clock/signal fixtures; no sealed seeds or simulator required."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
import wave

import numpy as np

from streetcraft import cinema_audio_v2p1 as audio


class AudioV2P1Tests(unittest.TestCase):
    rate = 8000

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def stems(self, frequency=600):
        t = np.arange(self.rate*2)/self.rate
        return {name: .2*np.sin(2*np.pi*frequency*t) for name in audio.STEMS}

    def timeline(self):
        return {'duration': 2., 'time_map': {'output_times': [0, 1, 2],
                'source_times': [0, .25, 1.25]},
                'beats': [{'beat': 1, 'start': 0, 'end': 1},
                          {'beat': 2, 'start': 1, 'end': 2}]}

    def telemetry(self):
        t = np.arange(1001)/500
        return {'time_hi': t, 'horn_active': np.ones(len(t)),
                'ego_wheel_slip': np.ones((len(t), 4)),
                'ego_vel': np.tile([10, 0, 0, 0, 0, 0], (len(t), 1))}

    def test_discovery_wav_priority_and_mp3_fallback(self):
        for name in audio.STEMS:
            audio.write_wav(self.root/f'{name}.wav', self.stems()[name], self.rate)
        wav = self.root/'dad_yell.wav'
        mp3 = self.root/'dad_yell.mp3'
        subprocess.run([audio.ffmpeg_path(), '-v', 'error', '-y', '-i', str(wav), str(mp3)], check=True)
        self.assertEqual(audio.discover_stems(self.root)['dad_yell'], wav)
        wav.unlink()
        self.assertEqual(audio.discover_stems(self.root)['dad_yell'], mp3)
        decoded = audio.decode_stem(mp3)
        self.assertEqual(len(decoded), audio.RATE*2)
        self.assertGreater(np.std(decoded), .05)
        mp3.unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'dad_yell'):
            audio.discover_stems(self.root)

    def test_corrupt_and_silent_stems_rejected(self):
        bad = self.root/'bad.wav'
        bad.write_text('not audio')
        with self.assertRaises(subprocess.CalledProcessError):
            audio.decode_stem(bad)
        audio.write_wav(bad, np.zeros(100))
        with self.assertRaisesRegex(ValueError, 'silent'):
            audio.decode_stem(bad)

    def test_time_remap_slow_then_exact_dry_cut(self):
        t, source, warp, beat = audio.sample_clock(self.timeline(), self.rate)
        cut = self.rate
        self.assertAlmostEqual(source[cut], .25)
        self.assertAlmostEqual(source[cut+self.rate//2], .75)
        self.assertTrue(np.all(warp[:cut] == .25))
        self.assertTrue(np.all(warp[cut:] == 1))
        self.assertEqual((beat[cut-1], beat[cut]), (1, 2))

    def test_warp_lowers_pitch_fourfold_and_beat2_restores_it(self):
        stems = self.stems(600)
        _, tracks = audio.mix_audio(stems, self.timeline(), self.telemetry(), self.rate, return_tracks=True)
        horn = tracks['car_horn']
        for samples, expected in [(horn[1000:7000], 150), (horn[9000:15000], 600)]:
            freq = np.fft.rfftfreq(len(samples), 1/self.rate)
            peak = freq[np.argmax(abs(np.fft.rfft(samples)))]
            self.assertAlmostEqual(peak, expected, delta=2)
        source = audio.sample_clock(self.timeline(), self.rate)[1]
        expected = audio._loop(stems['car_horn'], source, self.rate)*.5*1.25
        np.testing.assert_allclose(horn[self.rate:], expected[self.rate:], atol=1e-12)

    def test_slowmo_lowpass_rejects_high_band(self):
        t = np.arange(self.rate)/self.rate
        low = np.sin(2*np.pi*400*t)
        high = np.sin(2*np.pi*2800*t)
        filtered = audio.lowpass(low+high, self.rate)
        spectrum = abs(np.fft.rfft(filtered))
        self.assertLess(spectrum[2800]/spectrum[400], .04)
        self.assertGreater(spectrum[400]/(len(t)/2), .99)

    def test_cabin_ambience_attenuated_eight_db(self):
        _, tracks = audio.mix_audio(self.stems(), self.timeline(), rate=self.rate, return_tracks=True)
        ambient = tracks['ambient_kids_street']
        ratio = np.sqrt(np.mean(ambient[self.rate:]**2)/np.mean(ambient[:self.rate]**2))
        self.assertAlmostEqual(20*np.log10(ratio), -8, places=6)

    def test_npz_flags_and_dad_state_rising_edge_sync(self):
        t = np.arange(1001)/500
        active = ((t >= .1) & (t < .2)).astype(float)
        path = self.root/'public_fixture.npz'
        np.savez(path, time_hi=t, event_flag_names=np.array(['dad_yell', 'horn_active', 'dad_state']),
                 event_flags=np.column_stack([active, active, active]), dad_state_names=np.array(['idle', 'sprint']))
        data = audio.load_telemetry(path)
        self.assertIn('horn_active', data)
        _, tracks = audio.mix_audio(self.stems(), self.timeline(), data, self.rate, return_tracks=True)
        dad = tracks['dad_yell']
        # Both the mapped event and causal filter preserve silence before onset.
        out, source, _, _ = audio.sample_clock(self.timeline(), self.rate)
        event = audio._event_stem(self.stems()['dad_yell'], source, out, [{'time': .1}], self.rate)
        self.assertTrue(np.all(event[:3200] == 0))
        self.assertTrue(np.all(dad[:3200] == 0))
        self.assertGreater(np.std(dad[4000:6000]), .03)

    def test_five_beats_title_fade_and_replay_override(self):
        timeline = audio.default_timeline(2)
        t, source, warp, beat = audio.sample_clock(timeline, self.rate)
        self.assertEqual(set(beat), {1, 2, 3, 4, 5})
        self.assertAlmostEqual(source[beat == 5][0], 0, delta=1/self.rate)
        mix, tracks = audio.mix_audio(self.stems(), timeline, self.telemetry(), self.rate, return_tracks=True)
        self.assertTrue(np.any(tracks['title_resonance'][beat == 4]))
        self.assertTrue(np.all(tracks['car_horn'][beat == 4] == 0))
        self.assertTrue(np.all(tracks['car_horn'][-int(.3*self.rate):] == 0))
        self.assertLessEqual(np.max(np.abs(mix)), .97)

    def test_reset_tick_only_at_director_cuts(self):
        plan = self.timeline()
        plan['events'] = [dict(name='batch_reset',clock='output',time=1.)]
        _, tracks = audio.mix_audio(self.stems(),plan,rate=self.rate,return_tracks=True)
        tick = tracks['batch_reset']
        self.assertFalse(np.any(tick[:self.rate]))
        self.assertGreater(np.max(np.abs(tick[self.rate:self.rate+520])),.01)
        self.assertFalse(np.any(tick[self.rate+520:]))

    def test_bad_clock_rejected(self):
        timeline = self.timeline()
        timeline['time_map']['output_times'] = [0, 1, 1]
        with self.assertRaisesRegex(ValueError, 'increasing'):
            audio.sample_clock(timeline)

    def test_real_stems_zero_tts_valid_pcm_and_cli_remux(self):
        source_text = (audio.DEFAULT_STEM_DIR/'SOURCES.md').read_text()
        self.assertIn('ZERO TTS', source_text)
        self.assertIn('real human recording', source_text)
        paths = audio.discover_stems(audio.DEFAULT_STEM_DIR)
        for name, path in paths.items():
            decoded = audio.decode_stem(path)
            self.assertGreater(np.std(decoded), .001, name)
            with wave.open(str(path)) as wav:
                self.assertEqual(wav.getframerate(), 48000)
                self.assertEqual(wav.getsampwidth(), 2)
        # End-to-end delivery test: real stems + 5-beat timeline + video stream copy.
        timeline = audio.default_timeline(.2)
        timeline_path = self.root/'timeline.json'
        timeline_path.write_text(json.dumps(timeline))
        video = self.root/'silent.mp4'
        duration = timeline['duration']
        subprocess.run([audio.ffmpeg_path(), '-v', 'error', '-y', '-f', 'lavfi', '-i',
                        'color=c=blue:s=32x32:r=10', '-t', str(duration), '-c:v', 'libx264',
                        '-pix_fmt', 'yuv420p', str(video)], check=True)
        wav, mp4 = self.root/'mixed.wav', self.root/'mixed.mp4'
        audio.main(['--timeline', str(timeline_path), '--out-wav', str(wav),
                    '--video-in', str(video), '--video-out', str(mp4)])
        with wave.open(str(wav)) as result:
            self.assertEqual(result.getnframes(), round(duration*48000))
            self.assertTrue(np.any(np.frombuffer(result.readframes(result.getnframes()), dtype='<i2')))
        probe = subprocess.check_output([str(Path(audio.ffmpeg_path()).with_name('ffprobe')), '-v', 'error',
                '-show_entries', 'stream=codec_type', '-of', 'json', str(mp4)])
        self.assertEqual({s['codec_type'] for s in json.loads(probe)['streams']}, {'audio', 'video'})
        # Speech cannot be synthesized by this module: only decoding/remux uses subprocess.
        module = Path(audio.__file__).read_text().lower()
        for forbidden in ('pyttsx3', 'gtts', 'text_to_speech', 'speech.synthesize', "'say'"):
            self.assertNotIn(forbidden, module)


if __name__ == '__main__':
    unittest.main()
