#!/usr/bin/env python3
"""Probe, fully decode and sample an explicit list of MP4 exports."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
from PIL import Image,ImageDraw

def verify(path,out):
    probe=subprocess.run(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(path)],capture_output=True,text=True,check=True)
    meta=json.loads(probe.stdout)
    video=next(x for x in meta['streams'] if x['codec_type']=='video')
    audio=next((x for x in meta['streams'] if x['codec_type']=='audio'),{})
    duration=float(meta['format']['duration'])
    # HARD LIMIT: why: export verification must leave training CPU headroom; drop when: requirement changes.
    decode=subprocess.run(['ffmpeg','-v','error','-xerror','-threads','2','-filter_threads','2','-filter_complex_threads','2','-i',str(path),'-f','null','-'],capture_output=True,text=True)
    boxes=[]
    with path.open('rb') as f:
        while True:
            start=f.tell();header=f.read(8)
            if len(header)<8:break
            size,kind=struct.unpack('>I4s',header)
            if size==1:size=struct.unpack('>Q',f.read(8))[0]
            boxes.append((kind.decode('ascii','replace'),start))
            if size==0:break
            f.seek(start+size)
    moov=next((pos for kind,pos in boxes if kind=='moov'),None)
    mdat=next((pos for kind,pos in boxes if kind=='mdat'),None)
    contract=video.get('width')==1920 and video.get('height')==1080 and video.get('r_frame_rate')=='60/1' and video.get('codec_name')=='h264' and video.get('pix_fmt')=='yuv420p' and audio.get('codec_name')=='aac' and moov is not None and moov<mdat
    result=dict(path=str(path),sha256=hashlib.file_digest(path.open('rb'),'sha256').hexdigest(),duration_s=duration,
        width=video.get('width'),height=video.get('height'),fps=video.get('r_frame_rate'),
        video_codec=video.get('codec_name'),pixel_format=video.get('pix_fmt'),audio_codec=audio.get('codec_name'),
        faststart=moov is not None and moov<mdat,full_decode_exit=decode.returncode,full_decode_stderr=decode.stderr,
        delivery_contract_pass=contract and decode.returncode==0)
    sheet=Image.new('RGB',(1440,588),'#10151b');draw=ImageDraw.Draw(sheet)
    for k,fraction in enumerate((.04,.2,.38,.56,.74,.94)):
        t=duration*fraction
        frame=subprocess.run(['ffmpeg','-v','error','-threads','2','-filter_threads','2','-filter_complex_threads','2','-ss',str(t),'-i',str(path),'-frames:v','1','-vf','scale=480:270','-f','image2pipe','-vcodec','png','-threads','2','pipe:1'],capture_output=True,check=True)
        tile=Image.open(io.BytesIO(frame.stdout)).convert('RGB')
        x,y=(k%3)*480,(k//3)*294
        sheet.paste(tile,(x,y));draw.text((x+8,y+273),f'{t:.2f} s | {path.stem}',fill='#ffffff')
    sheet_path=out/(path.stem+'-contact.jpg');sheet.save(sheet_path,quality=92)
    result['contact_sheet']=str(sheet_path)
    (out/(path.stem+'-verification.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out-dir',type=Path,required=True);parser.add_argument('videos',nargs='+',type=Path)
    args=parser.parse_args();args.out_dir.mkdir(parents=True,exist_ok=True)
    for path in args.videos:verify(path,args.out_dir)
