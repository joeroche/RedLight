"""Post-hoc Sim v2 cinema. Both views use the same frozen physics trajectory."""
from pathlib import Path
import argparse
import math
import subprocess
import numpy as np
import mujoco
from PIL import Image, ImageDraw
from streetcraft.scene_builder import build_v2_scene_xml
from streetcraft import v2_contract as c


def validate_duration(duration_s):
    # HARD LIMIT: requested 60 s maximum, including explicit overrides; drop when: requirement changes.
    if not math.isfinite(duration_s) or not 0. < duration_s <= c.MAX_EPISODE_SECONDS:
        raise ValueError('duration_s must be finite and in (0, 60.0]')
    return duration_s


def hazard_peaks(archive):
    """Measure public rollout peaks, including absent hazards as explicit fake-outs."""
    with np.load(archive, allow_pickle=False) as z:
        model = mujoco.MjModel.from_xml_string(build_v2_scene_xml())
        def xy(name):
            q = model.jnt_qposadr[model.joint(name+'_free').id]
            return z['qpos'][:, q:q+2]
        ego = xy('ego')
        times = z['time_100hz']
        result = {}
        for label, names in (('intersection_runner', ('runner', 'runner2')),
                             ('van_blind_spot', ('kid_0', 'dad')),
                             ('cyclist_cut_in', ('cyc_0', 'cyc_1'))):
            candidates = []
            reveals = {}
            for name in names:
                p = xy(name)
                dx = p[:, 0]-ego[:, 0]-2.2
                if label == 'intersection_runner':
                    eligible = (ego[:, 0] < 40) & (abs(p[:, 1]+1.8) < 5)
                    score = abs(dx)+2*abs(p[:, 1]+1.8)
                    present = bool(eligible.any())
                elif label == 'van_blind_spot':
                    entry = np.flatnonzero(p[:, 1] > -3.3)
                    if len(entry):
                        i = int(entry[0])
                        reveals[name] = dict(time_s=float(times[i]), ahead_of_bumper_m=float(dx[i]),
                                             ego_x=float(ego[i, 0]))
                    eligible = (dx > 0) & (dx < 30) & (p[:, 1] > -4.5)
                    score = abs(dx)+2*abs(p[:, 1]+1.8)
                    present = bool(len(entry))
                else:
                    eligible = (dx > 0) & (dx < 35) & (ego[:, 0] > 59)
                    score = 4*abs(p[:, 1]+1.8)+.1*dx
                    present = bool(np.any(eligible & (p[:, 1] > -3.3)))
                ids = np.flatnonzero(eligible)
                if len(ids):
                    i = int(ids[np.argmin(score[ids])])
                    candidates.append((float(score[i]), i, name, present))
            if candidates:
                _, i, name, present = min(candidates)
            else:
                i = int(np.argmin(abs(ego[:, 0]-(45 if label=='van_blind_spot' else 72))))
                name, present = names[0], False
            if label == 'van_blind_spot' and 'dad' in reveals:
                i = int(np.searchsorted(times, reveals['dad']['time_s']))
                name, present = 'dad', True
            result[label] = dict(index=i, time_s=float(times[i]), actor=name,
                                 hazard_present=present, reveals=reveals)
        return result


class ReplayGait:
    """Visual limb motion from recorded speed; never runs during RL simulation."""
    def __init__(self, model):
        self.model = model
        self.base_pos, self.base_quat = model.geom_pos.copy(), model.geom_quat.copy()
        self.people = [s.name for s in c.ACTOR_SLOTS if s.actor_type == c.ActorType.VRU
                       and s.name not in ('cyc_0', 'cyc_1', 'cross_cyc')]

    def apply(self, data):
        self.model.geom_pos[:] = self.base_pos
        self.model.geom_quat[:] = self.base_quat
        for name in self.people:
            j = self.model.joint(name+'_free').id
            q, d = self.model.jnt_qposadr[j], self.model.jnt_dofadr[j]
            # ASSUMPTION: measured speed drives stride amplitude and cadence;
            # why: avoid sliding figures without changing physics; drop when: articulated human rigs replace replay gait.
            speed = float(np.linalg.norm(data.qvel[d:d+2]))
            upright = abs(data.qpos[q+4])+abs(data.qpos[q+5]) < .35
            angle = min(.65, .38*speed)*math.sin(data.time*(6.+min(speed, 5.))) if upright else 0.
            for side, sign in (('l', 1), ('r', -1)):
                leg = self.model.geom(name+'_leg_'+side+'_visual').id
                shoe = self.model.geom(name+'_shoe_'+side+'_visual').id
                theta = sign*angle
                half = self.model.geom_size[leg, 1]
                self.model.geom_pos[leg, 0] += half*math.sin(theta)
                self.model.geom_pos[leg, 2] += half*(1.-math.cos(theta))
                self.model.geom_quat[leg] = [math.cos(theta/2), 0., -math.sin(theta/2), 0.]
                self.model.geom_pos[shoe, 0] += 2*half*math.sin(theta)
                self.model.geom_pos[shoe, 2] += 2*half*(1.-math.cos(theta))


def _camera(renderer, model, data, camera):
    if camera == 'birdseye':
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [data.xpos[model.body('ego').id, 0]+10, -2, 0]
        cam.distance = 32
        cam.azimuth, cam.elevation = 90, -75
        renderer.update_scene(data, camera=cam)
    else:
        renderer.update_scene(data, camera=camera)


def render_archive(archive, output_prefix, duration_s=60., fps=10, width=640, height=360):
    """Replay numeric states and lights; zero policy or actor updates during cinema."""
    validate_duration(duration_s)
    output_prefix=Path(output_prefix)
    output_prefix.parent.mkdir(parents=True,exist_ok=True)
    with np.load(archive,allow_pickle=False) as z:
        if str(z['obs_schema_hash'])!=c.OBS_SCHEMA_HASH:
            raise ValueError('Archive observation schema mismatch')
        import json
        metadata=json.loads(str(z['metadata_json']))
        policy_label = 'RLPD / STRUCTURED OBS' if metadata.get('policy') == 'rlpd' else 'SCRIPTED / PRIVILEGED STATE'
        model=mujoco.MjModel.from_xml_string(build_v2_scene_xml(metadata.get('enable_potholes',False)))
        data=mujoco.MjData(model)
        gait=ReplayGait(model)
        peaks=hazard_peaks(archive)
        times=z['time_100hz']; indices=np.searchsorted(times,np.arange(0,min(duration_s,float(times[-1])),1/fps))
        indices=np.minimum(indices,len(times)-1)
        sheets=[];paths=[]
        renderer=mujoco.Renderer(model,width=width,height=height)
        try:
            for camera in ('birdseye','driver_pov'):
                path=Path(str(output_prefix)+'_'+camera+'.mp4')
                cmd=['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{width}x{height}',
                     '-r',str(fps),'-i','-','-an','-c:v','libx264','-preset','fast','-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
                proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=subprocess.PIPE)
                tiles=[];chosen=np.linspace(0,len(indices)-1,9).round().astype(int)
                try:
                    for j,i in enumerate(indices):
                        data.qpos[:]=z['qpos'][i];data.qvel[:]=z['qvel'][i];data.time=times[i]
                        model.geom_rgba[:]=z['geom_rgba'][i]
                        # Static mocap is episode geometry, stored outside qpos.
                        if model.nmocap and 'mocap_pos' in metadata:
                            data.mocap_pos[:]=metadata['mocap_pos']
                            data.mocap_quat[:]=metadata['mocap_quat']
                        if 'geom_contype' in metadata:
                            model.geom_contype[:]=metadata['geom_contype'];model.geom_conaffinity[:]=metadata['geom_conaffinity']
                        gait.apply(data)
                        mujoco.mj_forward(model,data)
                        _camera(renderer,model,data,camera)
                        frame=renderer.render()
                        label=Image.fromarray(frame)
                        ImageDraw.Draw(label).text((10,10),
                            f"{policy_label}   seed={int(z['seed'])}   difficulty={float(z['difficulty']):.2f}   t={times[i]:.2f}s",
                            fill='white',stroke_width=1,stroke_fill='black')
                        frame=np.asarray(label)
                        proc.stdin.write(frame.tobytes())
                        for _ in range(int(np.count_nonzero(chosen==j))):
                            tile=Image.fromarray(frame).resize((320,180))
                            ImageDraw.Draw(tile).text((6,6),f'{camera} t={times[i]:.2f} s',fill='white',stroke_width=1,stroke_fill='black')
                            tiles.append(tile)
                finally:
                    proc.stdin.close();err=proc.stderr.read().decode();ret=proc.wait()
                if ret:
                    raise RuntimeError(f'ffmpeg failed ({ret}): {err}')
                sheet=Image.new('RGB',(960,540))
                for k,tile in enumerate(tiles):sheet.paste(tile,((k%3)*320,(k//3)*180))
                sheet_path=Path(str(output_prefix)+'_'+camera+'_contact_sheet.jpg');sheet.save(sheet_path)
                sheets.append(str(sheet_path));paths.append(str(path))
        finally:
            renderer.close()
        frames=[]
        renderer=mujoco.Renderer(model,width=1920,height=1080)
        try:
            for label, peak in peaks.items():
                i=peak['index']
                data.qpos[:]=z['qpos'][i]; data.qvel[:]=z['qvel'][i]; data.time=times[i]
                model.geom_rgba[:]=z['geom_rgba'][i]
                gait.apply(data)
                mujoco.mj_forward(model,data)
                for camera in ('birdseye','driver_pov'):
                    _camera(renderer,model,data,camera)
                    path=Path(str(output_prefix)+'_'+label+'_'+camera+'.png')
                    Image.fromarray(renderer.render()).save(path)
                    frames.append(str(path))
        finally:
            renderer.close()
    return dict(mp4s=paths,contact_sheets=sheets,hazard_frames=frames,peaks=peaks)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('--out',type=Path,default=Path('.viz/v2-replay'))
    parser.add_argument('--duration-seconds',type=float,default=60.)
    args=parser.parse_args()
    print(render_archive(args.archive,args.out,args.duration_seconds))


if __name__=='__main__':main()
