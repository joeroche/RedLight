"""Export six evenly spaced replay samples to a lossless PNG contact sheet."""
import argparse
import json
import hashlib
from pathlib import Path
import subprocess


def export(video, output):
    facts=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','json',str(video)]))
    duration=float(facts['format']['duration'])
    output.parent.mkdir(parents=True,exist_ok=True)
    # HARD LIMIT: why: Joseph requires PNG contact sheets for each delivered MP4; drop when: requirement changes.
    graph=f'fps=6/{duration},scale=480:270,tile=3x2'
    # ASSUMPTION: one decode thread preserves Mac headroom alongside Cinema; drop when: measured resources permit more.
    subprocess.run(['nice','-n','10','ffmpeg','-nostdin','-v','error','-y','-threads','1','-i',str(video),'-vf',graph,'-frames:v','1','-threads','1',str(output)],check=True)
    return dict(video=str(video),video_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),contact_sheet=str(output),contact_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),duration_s=duration)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir',type=Path,required=True)
    parser.add_argument('videos',type=Path,nargs='+')
    args=parser.parse_args()
    rows=[export(video,args.out_dir/(video.stem+'-contact.png')) for video in args.videos]
    manifest=args.out_dir/'png-contact-manifest.json'
    previous=json.loads(manifest.read_text()) if manifest.exists() else []
    merged={row['video']:row for row in previous}
    merged.update({row['video']:row for row in rows})
    manifest.write_text(json.dumps(list(merged.values()),indent=2))
    print(json.dumps(rows,indent=2))
