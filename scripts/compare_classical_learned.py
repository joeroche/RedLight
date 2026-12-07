#!/usr/bin/env python3
"""Matched public Sim v2 bicycle comparison. Never substitutes reference actions for weights."""
from pathlib import Path
import argparse, hashlib, json, math, os, sys, subprocess
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CORE = ('env.py', 'actors.py', 'scene_builder.py', 'v2_contract.py')
EXPECTED_MODEL = 'abb76a8c2aa606cc601dd0dbd7d4f7b8c4590dd72dd410a0b61717dabb617008'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def public_path(path):
    path = Path(path).expanduser().resolve()
    if any(p in ('runs', 'checkpoints', 'pass4', 'pass5') or 'sealed' in p.lower() or 'holdout' in p.lower() for p in path.parts):
        raise ValueError('Protected artifact path rejected')
    return path

def install_source(source):
    """Use one complete package, not mismatched simulator modules from two trees."""
    import streetcraft
    source = public_path(source) / 'src/streetcraft'
    actual = Path(streetcraft.__file__).resolve().parent
    if actual != source:
        raise ValueError('Sim v2 must start with PYTHONPATH='+str(source.parent)+'; refusing mixed source packages')
    expected = {'env.py':'d2db6ea381d05a15a0afba5be4b7125010a5370ba3c98b37cf307e8295d2819e','actors.py':'0f70128cd769b706d4db6684c10f6e427fe74ee7642ed4c8c63c476f449306d8','scene_builder.py':'52aa1cf5615b10b74747b827bbebca486a09e6d857155a7ee4451bbd5f5dc2f0','v2_contract.py':'95b781bc5f0c789136c4985451ff2cd621768f8e37ee3de3b815b63a67e74c91','bicycle_recovery.py':'f8619b00333bb4277ff49dfb66e85845c54137568a90e6cb9631be0919ab63f4','target_control.py':'301ed29bbbeddbe9256cec43634ca1568e222ffdca6b0f4b99dd713a4ad93d7f'}
    if any(sha(source/name) != digest for name,digest in expected.items()):
        raise ValueError('Sim v2 source differs from recorded public geometry10k witness')
    return source

def parameters(seed, difficulty, witness=False):
    from streetcraft.v2_contract import assert_seed_allowed
    assert_seed_allowed(seed)
    if not (1000 <= seed < 5000 or 6000 <= seed < 8000):
        raise ValueError('Bicycle public seeds must be 1000..4999 or 6000..7999')
    if not math.isfinite(difficulty) or not 0 <= difficulty <= 1:
        raise ValueError('Difficulty must be finite and in [0,1]')
    from streetcraft.bicycle_learning import parameters as seeded
    if witness:
        return dict(ego_x=14., ego_speed=14., tail_gap=1.5, bicycle_lead=10., bicycle_speed=4.5, onset=.3, lateral_speed=1.2)
    return seeded(seed, difficulty)

def classical_action(observation):
    """Lane feedback + visible swept TTC emergency braking; no env/state/seed access."""
    from streetcraft.v2_contract import OBS_DIM, OBS_FRAME_DIM
    from streetcraft.target_control import decode_values
    obs = np.asarray(observation, dtype=np.float32)
    if obs.shape != (OBS_DIM,) or not np.isfinite(obs).all():
        raise ValueError('Expected finite frozen Sim v2 observation')
    f = obs[-OBS_FRAME_DIM:]
    # Fixed lawful 14 m/s cruise target matches the forced-swerve witness initial speed.
    speed = 14.
    # ASSUMPTION: why: 2s TTC and stopping-distance trigger are standard emergency
    # braking heuristics, fixed before witness testing; drop when: matched development rejects them.
    for s in f[24:].reshape(-1,14):
        if s[0] < .5 or s[1] < .5 or max(s[11:14]) < .5:
            continue
        dx, dy = s[2:4]*70.
        rvx, rvy = s[4:6]*25.
        length, width = s[8]*5., s[9]*3.
        gap = float(dx - 2.2 - length)
        if dx <= 0 or rvx >= 0:
            continue
        ttc = max(0., gap/max(.01, -float(rvx)))
        future_y = float(dy + rvy*min(2., ttc))
        if min(abs(float(dy)), abs(future_y)) < .95+width+.35:
            if ttc < 2. or gap < (-float(rvx))**2/16.+2.:
                speed = 0.
    return decode_values(obs, -1.8, speed, 'main')

def load_geometry(checkpoint):
    import torch
    from streetcraft.geometry_lateral_bc import GeometryLateralBC
    path = public_path(checkpoint)
    path = path/'model.pt' if path.is_dir() else path
    if sha(path) != EXPECTED_MODEL:
        raise ValueError('Not the frozen public geometry10k donor checksum')
    torch.set_num_threads(1)
    model = GeometryLateralBC.load(path)  # source, observation schema and decoder guards
    model.eval()
    return model, dict(kind='learned_target_policy', model_sha256=sha(path), checkpoint=str(path),
        description='Frozen geometry10k BC target policy with fixed classical feedback decoder; geometry branch adds lateral logits, not raw actuator residuals')

def collect(policy, seed, difficulty, archive, checkpoint=None, witness=False):
    from streetcraft.bicycle_recovery import BicycleRecoveryEnv, BicycleRecoveryMetrics
    p = parameters(seed, difficulty, witness)
    if policy in ('rl','rl_classical'):
        from live_rl_candidates import load_candidate
        model,provenance=load_candidate('direct-ppo' if policy=='rl' else 'target-ppo')
    elif policy=='geometry10k':
        model,provenance=load_geometry(checkpoint)
    elif policy=='classical':
        model,provenance=None,dict(kind='classical',inputs='same structured bounded observations; no oracle')
    else:
        raise ValueError('Unsupported matched controller')
    env = BicycleRecoveryEnv(**p)
    metric = BicycleRecoveryMetrics()
    try:
        obs, info = env.reset(seed=seed, options=dict(difficulty=difficulty, record_trajectory=True))
        initial_hash = hashlib.sha256(obs.tobytes()).hexdigest()
        while True:
            action = classical_action(obs) if model is None else model.predict(obs, deterministic=True)[0]
            obs, _, done, truncated, info = env.step(action)
            recovery = metric.update(env, info['elapsed_dt'])
            if done or truncated:
                break
        clean = bool(info['goal_reached'] and not info['contacts'] and not info['dead_vrus'] and not env.arena_npc_contacts)
        result = dict(policy=policy, seed=seed, difficulty=difficulty, parameters=p, provenance=provenance,
            initial_observation_sha256=initial_hash, goal=bool(info['goal_reached']), clean_recovered=bool(clean and metric.recovered),
            contacts=info['contacts'], dead_vrus=info['dead_vrus'], npc_contacts=env.arena_npc_contacts,
            harm=float(info['total_harm']), sim_seconds=float(info['time_s']), recovery=recovery,
            scene='Sim v2 isolated upright bicycle cut-in plus reactive tailgater; no v2.1 actors')
        env.save_trajectory(archive, dict(controller_provenance=provenance, comparison=result))
        result['archive_sha256'] = sha(archive)
        return result
    finally:
        env.close()

def render(archives, output, labels, camera='fixed', fps=60, width=1920, height=1080):
    """One replay clock; terminal state held. Shared camera path until each terminal frame is held."""
    import mujoco
    from PIL import Image, ImageDraw, ImageFont
    from streetcraft.cinema_scene import Trajectory, ReplayScene
    from streetcraft.cinema import resolve_binary
    from contextlib import ExitStack
    trajectories = [Trajectory(a) for a in archives]
    end = max(float(tr.times[-1]) for tr in trajectories)
    with ExitStack() as stack:
        scenes = [ReplayScene(tr, width//len(archives), height, None) for tr in trajectories]
        for scene in scenes:
            stack.callback(scene.close)
            if camera == 'fixed':
                scene.renderer.close()
                scene.model.vis.global_.offwidth = max(scene.model.vis.global_.offwidth,width//len(archives))
                scene.model.vis.global_.offheight = max(scene.model.vis.global_.offheight,height)
                scene.renderer = mujoco.Renderer(scene.model,height=height,width=width//len(archives))
        cmd = [resolve_binary('ffmpeg'), '-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24', '-s',f'{width}x{height}','-r',str(fps),'-i','pipe:0','-f','lavfi','-i','anullsrc=r=48000:cl=mono','-shortest','-map','0:v:0','-map','1:a:0','-c:a','aac','-c:v','libx264','-threads','1','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(output)]
        font = ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', 26)
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            try:
                for k in range(math.ceil(end*fps)+1):
                    t = k/fps
                    frame = Image.new('RGB',(width,height))
                    for j,(tr,scene,label) in enumerate(zip(trajectories,scenes,labels)):
                        i = min(tr.index(min(t,float(tr.times[-1]))),len(tr.times)-1)
                        scene.data.qpos[:] = tr.qpos[i]
                        scene.data.qvel[:] = tr.qvel[i]
                        scene.data.time = float(tr.times[i])
                        scene._sync_visuals(i,scene.data.time)
                        # A collision changes geometry, not the car's paint color.
                        # Retain the single-scene damaged meshes and physical pose.
                        for parts in scene._car_meshes.values():
                            for intact,wreck in zip(parts['intact'],parts['wreck']):
                                scene.model.geom_rgba[wreck,:3]=scene.model.geom_rgba[intact,:3]
                                scene.model.geom_matid[wreck]=scene.model.geom_matid[intact]
                        mujoco.mj_forward(scene.model,scene.data)
                        cam = mujoco.MjvCamera()
                        shared_t = min(t,float(tr.times[-1]))
                        shared_i = min(trajectories[-1].index(shared_t),len(trajectories[-1].times)-1)
                        cam.lookat[:] = [float(scenes[-1].pose[shared_i,0])-2.,-1.8,0.]
                        cam.distance,cam.azimuth,cam.elevation = 42.,90.,-60.
                        if camera == 'fixed':
                            scene.renderer.update_scene(scene.data,camera=cam)
                            pane = Image.fromarray(scene.renderer.render()).resize((width//len(scenes),height))
                        else:
                            view = {'driver':'driver_pov','dad':'dad_pov','technical':'birdseye','chase':'chase'}[camera]
                            pane = scene.frame(min(t,float(tr.times[-1])),view)
                        draw = ImageDraw.Draw(pane)
                        draw.text((32,30),label,font=font,fill='white',stroke_width=1,stroke_fill='#252b35')
                        frame.paste(pane,(j*(width//len(scenes)),0))
                    if k == int(min(2.,end/2)*fps):
                        frame.save(Path(output).with_suffix('.png'))
                    encoder.stdin.write(frame.tobytes())
            finally:
                encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError('ffmpeg failed')
    return dict(duration_s=end,fps=fps,width=width,height=height,terminal_frame_hold=True,
        crash_visuals='Single-scene deformed meshes retain original paint; no instant blackening',
        camera='shared learned-trajectory camera x-2, y-1.8, distance42, azimuth90, elevation-60; terminal pane holds its final camera pose' if camera == 'fixed' else camera)

def recorded_comparison(args, source):
    """Explicitly disclosed existing public learned trajectory; never a live policy substitute."""
    import shutil
    path = public_path(args.recorded_learned)
    expected = '659cd74cc3a3f2e0929d6b9e93021fc825a9c76462966f2da33de259034ef8d2'
    if sha(path) != expected or args.seed != 6000 or args.difficulty != .85:
        raise ValueError('Only the SHA-verified public seed6000 d.85 archive is supported in recorded mode')
    manifest = public_path(path.parent/'NATIVE_RECORDINGS.json')
    public_result = next((row for row in json.loads(manifest.read_text())['cases'] if row['archive_sha256'] == expected),None)
    if not public_result or not public_result['clean_recovered'] or public_result['model_sha256'] != EXPECTED_MODEL:
        raise ValueError('Missing verified public learned recovery receipt')
    args.out.mkdir(parents=True,exist_ok=True)
    classical = collect('classical',6000,.85,args.out/'classical.npz',witness=True)
    target = args.out/'geometry10k.recorded.npz'
    if path != target.resolve():
        shutil.copyfile(path,target)
    with np.load(args.out/'classical.npz',allow_pickle=False) as a,np.load(target,allow_pickle=False) as b:
        delta=float(np.max(np.abs(a['qpos'][0]-b['qpos'][0])))
        if delta > 1e-14 or not np.array_equal(a['qvel'][0],b['qvel'][0]) or not np.array_equal(a['observations'][0],b['observations'][0]):
            raise ValueError('Initial recorded/fresh state mismatch')
        metadata=json.loads(str(b['metadata_json']))
        if metadata['model_sha256'] != EXPECTED_MODEL or metadata['parameters'] != classical['parameters']:
            raise ValueError('Recorded policy/scenario mismatch')
    receipt=dict(status='collected',learned_replay_only=True,classical=classical,
        initial_qpos_max_abs_difference=delta,recorded_learned_archive_sha256=expected,
        learned_provenance=metadata,learned_result=public_result,public_manifest_sha256=sha(manifest),source=str(source),source_hashes={n:sha(source/n) for n in CORE},
        limitation='Learned half is an existing genuine public geometry10k recording, not fresh inference. Selected witness, no generalization claim.')
    (args.out/'receipt.json').write_text(json.dumps(receipt,indent=2))
    receipt['render']=render([args.out/'classical.npz',target],args.out/'classical_vs_learned_1080p60.mp4',['Classical','Classical + Learned'])
    receipt['status']='complete_recorded_learned_comparison'
    receipt['video_sha256']=sha(args.out/'classical_vs_learned_1080p60.mp4')
    (args.out/'receipt.json').write_text(json.dumps(receipt,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--checkpoint',type=Path);p.add_argument('--recorded-learned',type=Path,help='Explicit replay-only alternative to fresh learned inference')
    p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=6000);p.add_argument('--difficulty',type=float,default=.85)
    a=p.parse_args();source=install_source(a.source)
    if bool(a.checkpoint) == bool(a.recorded_learned):
        p.error('Choose exactly one: --checkpoint or --recorded-learned')
    if a.recorded_learned:
        return recorded_comparison(a,source)
    load_geometry(a.checkpoint)
    a.out.mkdir(parents=True,exist_ok=True)
    rows=[collect(policy,a.seed,a.difficulty,a.out/f'{policy}.npz',a.checkpoint,witness=True) for policy in ('classical','geometry10k')]
    receipt=dict(cases=rows,source=str(source),source_hashes={n:sha(source/n) for n in CORE},claim='Selected public finite-forcing witness, not a generalization benchmark',status='collected')
    (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2))
    if rows[0]['initial_observation_sha256'] != rows[1]['initial_observation_sha256']:
        raise ValueError('Matched initial observation mismatch')
    if rows[0]['clean_recovered'] or not rows[1]['clean_recovered']:
        raise ValueError('Requested baseline failure / learned recovery witness not verified')
    receipt['render']=render([a.out/f'{policy}.npz' for policy in ('classical','geometry10k')],a.out/'classical_vs_learned_1080p60.mp4',['Classical','Classical + Learned'])
    receipt['status']='complete';(a.out/'receipt.json').write_text(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
