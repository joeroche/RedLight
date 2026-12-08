#!/usr/bin/env python3
"""Local stage runner. Full bank: launch_live_demo.sh --prerender --no-open.

Cache entries are atomic MP4 + JSON pairs, keyed by request and source fingerprint.
No prerender runs on import. --smoke renders one 640x360 public preset at 8 fps;
smoke entries have a separate identity and cannot satisfy production requests.
"""
from __future__ import annotations
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import urlsplit
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT/'scripts') not in sys.path:
    sys.path.insert(0,str(ROOT/'scripts'))
DEFAULT_PYTHON = ROOT / '.venv/bin/python'
if not DEFAULT_PYTHON.is_file():
    DEFAULT_PYTHON = Path('/Users/joeroche/Developer/active/streetcraft/.venv/bin/python')
DEFAULT_GEOMETRY_SOURCE = ROOT/'.viz/cinema-opener/runtime'
DEFAULT_POLICY_RELEASE = ROOT/'.viz/cinema-opener/video_library/bc-initialized-200k/release/release.json'
RECORDED_BACKUP = ROOT/'.viz/cinema-opener/video_library/bc-initialized-25rollout-ensemble/sac_ensemble_1x_timelapse.mp4'
MODES = {'unified': 'Continuous difficulty', 'full_street': 'Full street with kids and traffic', 'forced_swerve': 'Selected forced-swerve comparison', 'gauntlet': 'Full Street Gauntlet', 'child': 'Darting Child + Occlusion',
         'cyclist': 'Tipping Cyclist', 'triage': 'High-Difficulty Triage'}
CAMERAS = {'driver': 'Driver Cockpit', 'dad': 'Dad Roadside',
           'technical': 'Technical Perception / Raycast', 'chase': '3rd-Person Chase'}
LEGAL_POLICIES = ('ppo','sac','sac_rain')
POLICIES = {'ppo':'PPO', 'sac':'SAC', 'sac_rain':'Rain SAC', 'reference': 'Sim v2.1 Scripted Reference',
            'classical': 'Classical',
            'geometry10k': 'BC + Classical', 'bc_full':'BC + Classical (full street)',
            'rl': 'RL', 'rl_classical': 'RL + Classical'}
PRESETS = [dict(seed=6000+i, difficulty=d, mode=m, camera=c, policy='reference')
           for i, (d, m, c) in enumerate(((.15, 'gauntlet', 'driver'), (.30, 'cyclist', 'chase'),
               (.50, 'child', 'dad'), (.65, 'child', 'technical'), (.80, 'gauntlet', 'chase'),
               (.95, 'triage', 'driver')))]


def validate_request(data, v21_release=False):
    if not isinstance(data, dict):
        raise ValueError('Expected a JSON object')
    seed = data.get('seed', 6000)
    # HARD LIMIT: why: NumPy seeds are nonnegative and JavaScript integers must be exact; drop when: requirement changes.
    if type(seed) is not int or not 0 <= seed <= 2**53-1:
        raise ValueError('Seed must be a nonnegative safe integer')
    # HARD LIMIT: why: protected Sim v2 confirmatory seeds; drop when: requirement changes.
    if 9000 <= seed <= 9023:
        raise ValueError(f'Seed {seed} is sealed; choose a public development seed')
    d = data.get('difficulty', .55)
    if isinstance(d, bool) or not isinstance(d, (int, float)) or not math.isfinite(d) or not 0 <= d <= 1:
        raise ValueError('Difficulty must be finite and in [0, 1]')
    result = dict(seed=seed, difficulty=float(d))
    for key, choices, default in (('mode', MODES, 'unified' if v21_release else 'gauntlet'), ('camera', CAMERAS, 'driver'),
                                   ('policy', POLICIES, 'sac' if v21_release else 'reference')):
        value = data.get(key, default)
        if not isinstance(value, str) or value not in choices:
            raise ValueError(f'Unsupported {key}: {value!r}')
        result[key] = value
    if result['policy'] in LEGAL_POLICIES:
        if not v21_release: raise ValueError('A verified legal-source release is required')
        if result['mode']!='unified': raise ValueError('Legal policies use one unified difficulty route')
    if result['policy']=='bc_full' and not v21_release:
        raise ValueError('Full-scene BC requires a verified v2.1 policy release')
    native_v21=v21_release and result['policy'] in ('classical','rl','rl_classical','bc_full')
    if native_v21 and result['mode'] not in ('unified','full_street','gauntlet','child','triage'):
        raise ValueError('Selected v2.1 controllers require a full-street scene')
    if result['policy'] in ('classical', 'geometry10k', 'rl', 'rl_classical') and not native_v21:
        if result['mode'] not in ('full_street','cyclist','forced_swerve'):
            raise ValueError('Matched controllers require mode full_street, cyclist or forced_swerve: full native street or isolated bicycle diagnostic')
        if not (1000 <= seed < 5000 or 6000 <= seed < 8000):
            raise ValueError('This native simulator supports public seeds 1000..4999 or 6000..7999')
    if result['mode'] == 'forced_swerve' and (result['policy'] not in ('classical','geometry10k','rl','rl_classical') or seed != 6000 or result['difficulty'] != .85):
        raise ValueError('Selected forced-swerve proof requires seed 6000, difficulty 0.85 and a matched controller; choose cyclist for other settings')
    return result


def fingerprint(checkpoint=None, policy_release=None):
    digest = hashlib.sha256()
    paths = sorted((ROOT/'src/streetcraft').glob('*.py')) + [Path(__file__), ROOT/'scripts/record_v2p1.py',
                                                               ROOT/'scripts/record_opener_rollouts.py', ROOT/'scripts/compare_classical_learned.py', ROOT/'scripts/live_rl_candidates.py', ROOT/'scripts/collect_full_street.py', ROOT/'scripts/showcase_controller.py', ROOT/'scripts/collect_showcase.py', ROOT/'scripts/render_showcase.py', ROOT/'scripts/legal_policy_release.py', ROOT/'scripts/collect_legal_policy.py']
    rl_base=ROOT/'.viz/cinema-opener/audit/live-rl-worker-notes'
    paths += sorted((rl_base/'architecture-sources').rglob('*.py'))
    paths += [rl_base/'architecture-manifest.json']
    for kind in ('direct-ppo','target-ppo'):
        paths += [rl_base/'models'/kind/'model.zip',rl_base/'models'/kind/'metadata.json']
    for path in paths:
        digest.update(path.name.encode())
        if path.is_file(): digest.update(path.read_bytes())
    if policy_release:
        from compare_classical_learned import public_path
        release_path=public_path(policy_release).resolve(strict=True)
        digest.update(release_path.read_bytes())
        release=json.loads(release_path.read_text())
        for item in release['policies'].values():
            for key in ('model','metadata'):
                file=(release_path.parent/item[key]).resolve(strict=True)
                if not file.is_relative_to(release_path.parent):raise ValueError('Invalid policy release path')
                digest.update(public_path(file).read_bytes())
        if release.get('format') in ('redlight-legal-policy-release-v1','redlight-legal-policy-release-v2'):
            from legal_policy_release import release_files
            for file in release_files(release_path,True):
                digest.update(str(file.relative_to(release_path.parent)).encode());digest.update(file.read_bytes())
    if checkpoint:
        path = Path(checkpoint).resolve()
        # Never traverse or inspect protected evidence paths.
        if any(x in str(path).lower() for x in ('sealed', 'holdout')) or any(x in path.parts for x in ('runs','checkpoints','pass4','pass5')):
            raise ValueError('Protected checkpoint path rejected')
        for item in ([path/'model.zip', path/'model.pt', path/'metadata.json', path/'manifest.json', path/'receipt.json'] if path.is_dir() else [path, path.with_suffix('.json')]):
            if item.is_file():
                digest.update(item.read_bytes())
    return digest.hexdigest()


class Runner:
    def __init__(self, cache_dir, python=DEFAULT_PYTHON, checkpoint=None, smoke=False, geometry_source=DEFAULT_GEOMETRY_SOURCE, policy_release=None, allow_intermediate=False):
        self.allow_intermediate=allow_intermediate
        self.release_data=None
        self.cache = Path(cache_dir).resolve()
        self.cache.mkdir(parents=True, exist_ok=True)
        self.python, self.checkpoint, self.smoke = str(python), checkpoint, smoke
        self.geometry_source = Path(geometry_source).resolve()
        self.policy_release=Path(policy_release).resolve(strict=True) if policy_release else None
        if self.policy_release:
            from legal_policy_release import release_contract
            self.release_data,_=release_contract(self.policy_release,allow_intermediate)
        from compare_classical_learned import public_path
        public_path(self.geometry_source)
        digest = hashlib.sha256(fingerprint(checkpoint,self.policy_release).encode())
        for path in sorted((self.geometry_source/'src/streetcraft').glob('*.py')):
            digest.update(path.name.encode()); digest.update(path.read_bytes())
        self.revision = digest.hexdigest()
        self.jobs, self.lock = {}, threading.Lock()
        self.worker = None
        self.checkpoint_verified = False

    def presets(self):
        if self.release_data:
            policy='sac' if 'sac' in self.release_data['policies'] else next(iter(self.release_data['policies']))
            return [dict(p,mode='unified',policy=policy) for p in PRESETS]
        return PRESETS

    def key(self, spec):
        return hashlib.sha256(json.dumps([spec, self.revision, self.smoke], sort_keys=True).encode()).hexdigest()[:24]

    def cached(self, key):
        video, receipt = self.cache/f'{key}.mp4', self.cache/f'{key}.json'
        if video.is_file() and video.stat().st_size and receipt.is_file():
            try:
                data = json.loads(receipt.read_text())
                if data['revision'] == self.revision:
                    return dict(data, status='ready', cached=True, video=f'/video/{key}.mp4', key=key)
            except (ValueError, KeyError):
                pass
        return None

    def roll(self, data):
        spec = validate_request(data,v21_release=bool(self.policy_release))
        if spec['policy'] in ('rl','rl_classical','bc_full') or (spec['policy']=='geometry10k' and self.checkpoint):
            raise ValueError('Legacy/prelegal learned policies are disabled; configure a verified legal PPO, SAC or Rain SAC release')
        if self.release_data and spec['policy'] not in (*LEGAL_POLICIES,'classical'):raise ValueError('Legacy policies are not accepted by the legal release')
        if self.release_data and spec['mode']!='unified':raise ValueError('Legal release uses one unified difficulty route')
        if self.release_data:
            from legal_policy_release import release_contract
            data,_=release_contract(self.policy_release,self.allow_intermediate)
            if data!=self.release_data:raise ValueError('Release changed while serving; restart with the reviewed release')
            if spec['policy']!='classical' and spec['policy'] not in data['policies']: raise ValueError('Selected algorithm is not released')
        key = self.key(spec)
        cached = self.cached(key)
        if cached:
            if spec['policy']=='geometry10k': self.checkpoint_verified=True
            return cached
        if spec['policy'] == 'geometry10k' and not self.checkpoint:
            raise ValueError('Learned geometry10k checkpoint is not configured. Sim v2 weights cannot be presented as Sim v2.1; use Scripted Reference or supply a compatible --checkpoint.')
        if spec['policy'] in ('classical', 'geometry10k', 'rl', 'rl_classical') and not self.policy_release and not (self.geometry_source/'src/streetcraft/bicycle_recovery.py').is_file():
            raise ValueError('Compatible Sim v2 bicycle source not found; configure --geometry-source')
        if not Path(self.python).is_file():
            raise ValueError(f'Python interpreter not found: {self.python}; set --python or REDLIGHT_PYTHON')
        with self.lock:
            if self.jobs.get(key, {}).get('status') == 'rendering':
                return self.jobs[key]
            # ASSUMPTION: why: one render protects stage responsiveness and the concurrent cinema job; drop when: measured resources support parallel rendering.
            if any(j['status'] == 'rendering' for j in self.jobs.values()):
                raise RuntimeError('A scene is rendering. Wait for it to finish; cached scenes remain available.')
            self.jobs[key] = dict(status='rendering', key=key, spec=spec, cached=False)
            self.worker = threading.Thread(target=self.run_job, args=(key, spec), daemon=True)
            self.worker.start()
            return dict(self.jobs[key])

    def run_job(self, key, spec):
        try:
            native_v21=bool(self.policy_release) and spec['policy'] in ('classical','rl','rl_classical','bc_full')
            env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       VECLIB_MAXIMUM_THREADS='1', PYTHONPATH=str((self.geometry_source if spec['policy'] in ('classical', 'geometry10k', 'rl', 'rl_classical') and not native_v21 else ROOT)/'src'))
            cmd = ['nice', '-n', '10', self.python, str(Path(__file__).resolve()), '--worker',
                   json.dumps(spec), '--cache-dir', str(self.cache), '--key', key, '--revision', self.revision, '--geometry-source', str(self.geometry_source)]
            if self.policy_release:
                cmd += ['--policy-release',str(self.policy_release)]
            if self.checkpoint:
                cmd += ['--checkpoint', str(self.checkpoint)]
            if self.allow_intermediate:cmd += ['--allow-intermediate']
            if self.smoke:
                cmd += ['--smoke']
            with (self.cache/f'{key}.log').open('w') as log:
                proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            if proc.returncode:
                error = (self.cache/f'{key}.log').read_text().strip()
                # Keep full diagnostics in the job log; show the actual exception on the console.
                raise RuntimeError(next((line for line in reversed(error.splitlines()) if line.startswith(('ValueError:','FileNotFoundError:','RuntimeError:'))), error.splitlines()[-1]) if error else f'Render subprocess exited {proc.returncode}')
            ready = self.cached(key)
            if not ready:
                raise RuntimeError('Render exited without an MP4 and receipt')
            self.jobs[key] = dict(ready, cached=False)
            if spec['policy']=='geometry10k': self.checkpoint_verified=True
        except Exception as exc:
            self.jobs[key] = dict(status='error', key=key, error=str(exc))


def render_worker(args):
    """Collect first, then replay; replay never steps the environment."""
    spec = validate_request(json.loads(args.worker),v21_release=bool(getattr(args,'policy_release',None)))
    if getattr(args,'policy_release',None) and spec['policy'] in (*LEGAL_POLICIES,'classical','rl','rl_classical','bc_full'):
        return render_showcase_worker(args,spec)
    if spec['policy'] in ('classical', 'geometry10k', 'rl', 'rl_classical'):
        return render_v2_worker(args, spec)
    import numpy as np
    from record_v2p1 import load_controller
    from record_opener_rollouts import parameterized_action
    from streetcraft.v2p1_env import UrbanStreetV2p1Env
    from streetcraft.cinema_v2p1 import Recording, Replay, audio
    spec = validate_request(json.loads(args.worker))
    model = None
    provenance = dict(kind='scripted_reference', name='privileged geometric reference:clean_swerve', checkpoint_sha256=None)
    scenario = {'gauntlet': 'parked_car_occlusion', 'child': 'parked_car_occlusion',
                'cyclist': 'living_street', 'triage': 'living_street'}[spec['mode']]
    cache = Path(args.cache_dir)
    with tempfile.TemporaryDirectory(dir=cache) as temporary:
        temp = Path(temporary)
        env = UrbanStreetV2p1Env()
        try:
            obs, info = env.reset(seed=spec['seed'], options=dict(scenario=scenario, difficulty=spec['difficulty'],
                capture_hz=250, record_trajectory=True, controller_provenance=provenance,
                gauntlet=spec['mode'] in ('gauntlet', 'triage')))
            while True:
                action = parameterized_action(env, kind='clean_swerve') if model is None else model.predict(obs, deterministic=True)[0]
                obs, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    break
            archive = env.save_trajectory(temp/'rollout.npz')
        finally:
            env.close()
        tr = Recording(archive)
        width, height, fps = (640, 360, 8) if args.smoke else (1280, 720, 24)
        rp = Replay(tr, width, height)
        beat = {'driver': 2, 'dad': 1, 'technical': 3, 'chase': 5}[spec['camera']]
        cmd = [audio.ffmpeg_path(), '-nostdin', '-loglevel', 'error', '-y', '-f', 'rawvideo',
               '-pixel_format', 'rgb24', '-video_size', f'{width}x{height}', '-framerate', str(fps),
               '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-threads', '1', '-preset', 'veryfast',
               '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(temp/'video.mp4')]
        try:
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
                try:
                    for t in np.arange(0, float(tr.time_hi[-1]), 1/fps):
                        # Chase is the current rollout only; no unrelated scripted ghost ensemble.
                        if beat == 5:
                            rp.pose(tr.index(t))
                            rp.r.update_scene(rp.d, camera=rp.camera(5, t))
                            frame = rp.r.render().tobytes()
                        else:
                            frame = rp.frame(beat, t).tobytes()
                        encoder.stdin.write(frame)
                finally:
                    encoder.stdin.close()
                if encoder.wait():
                    raise RuntimeError('H.264 encoder failed')
        finally:
            rp.r.close()
        receipt = dict(spec=spec, revision=args.revision, provenance=provenance, policy_label=POLICIES[spec['policy']],
            outcome=tr.meta['outcome'], min_clearance_m=float(info['min_clearance_m']),
            speed_mps=float(np.linalg.norm(tr.ego_vel[-1, 3:])), elapsed_s=float(info['time_s']),
            telemetry_scope='Episode summary; speed is final ego speed', smoke=args.smoke,
            scenario=scenario, width=width, height=height, fps=fps)
        # JSON has no NaN/Infinity, even when an empty scene has infinite clearance.
        if not math.isfinite(receipt['min_clearance_m']):
            receipt['min_clearance_m'] = None
        (temp/'receipt.json').write_text(json.dumps(receipt, allow_nan=False))
        os.replace(temp/'video.mp4', cache/f'{args.key}.mp4')
        os.replace(temp/'receipt.json', cache/f'{args.key}.json')


def render_showcase_worker(args,spec):
    from render_showcase import render
    cache=Path(args.cache_dir)
    with tempfile.TemporaryDirectory(dir=cache) as temporary:
        temp=Path(temporary)
        cmd=[sys.executable,str(ROOT/'scripts/collect_legal_policy.py'),'--release',str(args.policy_release),
             '--spec',json.dumps(spec),'--archive',str(temp/'rollout.npz'),'--result',str(temp/'result.json')]
        if getattr(args,'allow_intermediate',False):cmd.append('--allow-intermediate')
        collect_start=time.monotonic()
        subprocess.run(cmd,check=True)
        collect_seconds=time.monotonic()-collect_start
        result=json.loads((temp/'result.json').read_text())
        archive=cache/f'{args.key}.npz'
        os.replace(temp/'rollout.npz',archive)
        # HARD LIMIT: why: Joseph requires low-latency live replay; drop when: requirement changes.
        width,height,fps=480,270,10
        label=result['provenance'].get('initialization_provenance',{}).get('evidence_label',POLICIES[spec['policy']])
        if result['provenance'].get('release_stage')=='TEST/STAGING':label+=' · TEST/STAGING'
        render_start=time.monotonic()
        media=render([archive],temp/'video.mp4',[spec['policy']],pane_labels=[label],camera=spec['camera'],
                     fps=fps,width=width,height=height,live_fast=True)
        outcome=('VALID_CLEAR' if result.get('valid_clear') else 'ILLEGAL_GOAL' if result.get('physical_goal') else 'RECOVERED' if result['ego_valid_recovery'] else 'CONTACT' if result['harm']>0 else 'TIMEOUT' if result['timeout'] else 'UNRECOVERED')
        receipt=dict(spec=spec,revision=args.revision,provenance=result['provenance'],
            policy_label=label,outcome=outcome,elapsed_s=result['sim_seconds'],
            scene='Unified continuous difficulty' if spec['mode']=='unified' else 'Native v2.1 full street with all seeded actors',comparison=result,
            telemetry_scope='Native ego recovery and all scene contacts/casualties reported separately',
            rollout_wall_seconds=collect_seconds,render_encode_wall_seconds=time.monotonic()-render_start,
            smoke=args.smoke,**media)
        (temp/'receipt.json').write_text(json.dumps(receipt,allow_nan=False))
        os.replace(temp/'video.mp4',cache/f'{args.key}.mp4')
        os.replace(temp/'receipt.json',cache/f'{args.key}.json')


def render_v2_worker(args, spec):
    from compare_classical_learned import collect, render, install_source
    source = install_source(args.geometry_source)
    cache = Path(args.cache_dir)
    with tempfile.TemporaryDirectory(dir=cache) as temporary:
        temp = Path(temporary)
        if spec['mode']=='full_street':
            from collect_full_street import collect_full
            result=collect_full(spec['policy'],spec['seed'],spec['difficulty'],temp/'rollout.npz',args.checkpoint)
        else:
            result = collect(spec['policy'], spec['seed'], spec['difficulty'], temp/'rollout.npz', args.checkpoint, witness=spec['mode']=='forced_swerve')
        width,height,fps = (640,360,8) if args.smoke else (1280,720,24)
        label={'classical':'Classical','geometry10k':'BC + Classical','rl':'RL','rl_classical':'RL + Classical'}[spec['policy']]
        media = render([temp/'rollout.npz'], temp/'video.mp4', [label],
                       camera=spec['camera'], fps=fps, width=width,height=height)
        receipt = dict(spec=spec, revision=args.revision, provenance=result['provenance'],
            policy_label=POLICIES[spec['policy']], outcome='CLEAR' if result['clean_recovered'] else 'CONTACT' if result['contacts'] else 'UNRECOVERED',
            elapsed_s=result['sim_seconds'], scene=result['scene'], source=str(source),
            comparison=result, telemetry_scope='Complete actual requested-seed episode; recovery metric in comparison',
            smoke=args.smoke, **media)
        (temp/'receipt.json').write_text(json.dumps(receipt,allow_nan=False))
        os.replace(temp/'video.mp4',cache/f'{args.key}.mp4')
        os.replace(temp/'receipt.json',cache/f'{args.key}.json')


def handler_for(runner):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def json(self, status, data):
            body = json.dumps(data, allow_nan=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != '/api/roll':
                return self.json(404, {'error': 'Not found'})
            # HARD LIMIT: why: only this loopback UI may trigger computation; drop when: authenticated remote serving replaces loopback.
            origin = self.headers.get('Origin')
            if origin and origin != f'http://{self.headers.get("Host")}':
                return self.json(403, {'error': 'Cross-origin requests are blocked'})
            try:
                length = int(self.headers.get('Content-Length', 0))
                # ASSUMPTION: why: request is five scalar fields; drop when: API supports larger payloads.
                if not 0 < length <= 4096:
                    raise ValueError('Expected a JSON request of at most 4096 bytes')
                result = runner.roll(json.loads(self.rfile.read(length)))
                self.json(200 if result['status'] == 'ready' else 202, result)
            except (ValueError, TypeError) as exc:
                self.json(400, {'error': str(exc)})
            except RuntimeError as exc:
                self.json(409, {'error': str(exc)})

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == '/api/health':
                return self.json(200, dict(status='ok', python=runner.python, python_available=Path(runner.python).is_file(),
                    checkpoint_configured=bool(runner.checkpoint), checkpoint_verified=runner.checkpoint_verified, geometry_source=str(runner.geometry_source), revision=runner.revision,
                    release_stage=runner.release_data.get('stage') if runner.release_data else None,legal_policies=runner.release_data.get('policies',{}) if runner.release_data else {},
                    policy_release_verified_at_startup=bool(runner.release_data),
                    recorded_backup=dict(available=RECORDED_BACKUP.is_file(),label='SAC with demonstrations · 25 independent rollouts · 25k to 200k steps',path='/backup.mp4'),
                    smoke=runner.smoke,simulator_contract='v2.1' if runner.policy_release else 'native-v2',
                    full_street_policies=(['classical']+list(json.loads(runner.policy_release.read_text())['policies']) if runner.policy_release else ['classical','rl','rl_classical']),policy_release_configured=bool(runner.policy_release)))
            if path == '/api/presets':
                return self.json(200, dict(presets=[dict(p, cached=bool(runner.cached(runner.key(p)))) for p in runner.presets()],
                    modes=MODES, cameras=CAMERAS, policies=POLICIES, sealed_range=[9000, 9023]))
            if path.startswith('/api/jobs/'):
                key = path.rsplit('/', 1)[-1]
                result = runner.jobs.get(key) or (runner.cached(key) if re.fullmatch('[a-f0-9]{24}', key) else None)
                return self.json(200 if result else 404, result or {'error': 'Unknown job'})
            files = {'/': ROOT/'assets/ui/live_runner.html',
                     '/brand.svg': ROOT/'.viz/cinema-opener/branding/redlight_logo.svg',
                     '/backup.mp4': RECORDED_BACKUP}
            if re.fullmatch(r'/video/[a-f0-9]{24}\.mp4', path):
                target = runner.cache/path.rsplit('/', 1)[-1]
            else:
                target = files.get(path)
            if target is None or not target.is_file():
                return self.json(404, {'error': 'Not found'})
            size = target.stat().st_size
            start, end, status = 0, size-1, 200
            requested = self.headers.get('Range')
            if requested:
                match = re.fullmatch(r'bytes=(\d*)-(\d*)', requested)
                if not match or not any(match.groups()):
                    return self.json(416, {'error': 'Unsupported byte range'})
                a, b = match.groups()
                start, end = (int(a), min(int(b), size-1) if b else size-1) if a else (max(0, size-int(b)), size-1)
                if start > end or start >= size:
                    self.send_response(416)
                    self.send_header('Content-Range', f'bytes */{size}')
                    self.end_headers()
                    return
                status = 206
            self.send_response(status)
            self.send_header('Content-Type', {'.mp4': 'video/mp4', '.svg': 'image/svg+xml', '.html': 'text/html; charset=utf-8'}[target.suffix])
            self.send_header('Content-Length', str(end-start+1))
            self.send_header('Accept-Ranges', 'bytes')
            if status == 206:
                self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            self.end_headers()
            try:
                with target.open('rb') as stream:
                    stream.seek(start)
                    remaining = end-start+1
                    while remaining:
                        chunk = stream.read(min(1024*1024, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass
    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--cache-dir', type=Path, default=ROOT/'.viz/cinema-opener/live_cache')
    parser.add_argument('--python', default=os.environ.get('REDLIGHT_PYTHON', str(DEFAULT_PYTHON)))
    default_model = ROOT/'.viz/cinema-opener/audit/geometry10k/model.pt'
    parser.add_argument('--checkpoint', type=Path, default=default_model if default_model.is_file() else None, help='Frozen public geometry10k model.pt or its directory')
    parser.add_argument('--geometry-source', type=Path, default=DEFAULT_GEOMETRY_SOURCE)
    parser.add_argument('--policy-release',type=Path,default=DEFAULT_POLICY_RELEASE,help='Frozen checksum-verified v2.1 policy release')
    parser.add_argument('--allow-intermediate',action='store_true',help='Allow explicitly labeled TEST/STAGING releases')
    parser.add_argument('--prerender', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='One low-resolution preset; isolated smoke cache identity')
    parser.add_argument('--no-open', action='store_true')
    parser.add_argument('--worker', help=argparse.SUPPRESS)
    parser.add_argument('--key', help=argparse.SUPPRESS)
    parser.add_argument('--revision', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        render_worker(args)
        return
    if not args.policy_release.is_file():
        parser.error(f'Verified policy release not found: {args.policy_release}. Set --policy-release to a reviewed release.json.')
    runner = Runner(args.cache_dir, args.python, args.checkpoint, args.smoke, args.geometry_source,args.policy_release,args.allow_intermediate)
    if args.prerender:
        for spec in runner.presets()[:1] if args.smoke else runner.presets():
            result = runner.roll(spec)
            if result['status'] != 'ready':
                runner.worker.join()
                result = runner.jobs[result['key']]
            print(json.dumps(result), flush=True)
            if result['status'] == 'error':
                raise SystemExit(1)
        return
    try:
        server = ThreadingHTTPServer(('127.0.0.1', args.port), handler_for(runner))
    except OSError as exc:
        if exc.errno not in (48, 98):
            raise
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler_for(runner))
        print(f'Port {args.port} is occupied; selected a free port. Existing process preserved.', flush=True)
    # ASSUMPTION: why: one cached low-difficulty stage encounter avoids repeated generation; drop when: streaming replaces batch replay.
    threading.Thread(target=lambda: runner.roll(dict(seed=7000,difficulty=.15,mode='unified',camera='chase',policy='sac')),daemon=True).start()
    url = f'http://127.0.0.1:{server.server_port}'
    print(url, flush=True)
    if not args.no_open:
        if sys.platform == 'darwin':
            subprocess.run(['open', url], check=False)
        else:
            webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if runner.worker and runner.worker.is_alive():
            print('Finishing the active render before shutdown.', flush=True)
            runner.worker.join()


if __name__ == '__main__':
    main()
