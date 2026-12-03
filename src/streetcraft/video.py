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
        model=mujoco.MjModel.from_xml_string(build_v2_scene_xml(metadata.get('enable_potholes',False)))
        data=mujoco.MjData(model)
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
                        if 'mocap_pos' in metadata:
                            data.mocap_pos[:]=metadata['mocap_pos']
                            data.mocap_quat[:]=metadata['mocap_quat']
                        if 'geom_contype' in metadata:
                            model.geom_contype[:]=metadata['geom_contype'];model.geom_conaffinity[:]=metadata['geom_conaffinity']
                        mujoco.mj_forward(model,data)
                        if camera=='birdseye':
                            cam=mujoco.MjvCamera()
                            cam.lookat[:]=[data.xpos[model.body('ego').id,0]+10,-2,0]
                            cam.distance=32;cam.azimuth=90;cam.elevation=-75
                            renderer.update_scene(data,camera=cam)
                        else:
                            renderer.update_scene(data,camera=camera)
                        frame=renderer.render()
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
    return dict(mp4s=paths,contact_sheets=sheets)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('--out',type=Path,default=Path('.viz/v2-replay'))
    parser.add_argument('--duration-seconds',type=float,default=60.)
    args=parser.parse_args()
    print(render_archive(args.archive,args.out,args.duration_seconds))


if __name__=='__main__':main()
