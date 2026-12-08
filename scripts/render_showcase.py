"""Quiet full-scene v2.1 replay, after inference has completely finished."""
from pathlib import Path
import math
import time
import subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from streetcraft.cinema_v2p1 import (
    Recording, Replay, category, technical, draw_q_fan_overlay, score_v2p1_q_fan, Projection, audio, view_from, draw_rain_overlay, replay_facts, font as cinema_font,
)

LABELS={'sac':'SAC run','sac_rain':'Rain SAC run','classical':'Classical','rl':'RL run','rl_classical':'RL + Classical run','bc_full':'Classical + Learned','ppo':'PPO run'}

def outcome_label(metadata):
    facts=replay_facts(metadata)
    outcome=facts.get('outcome','unknown')
    if outcome=='valid_clear':
        return 'Valid ego clear (NPC incident)' if category(metadata)=='npc_incident' else 'Valid ego clear'
    return {'lawfulwaittimeout':'Time limit: waiting at end',
            'avoidabletimeout':'Time limit: stalled at end',
            'timeout':'Time limit', 'collision':'Contact', 'crash':'Contact',
            'illegal_goal':'Invalid goal: red entry'}.get(outcome,outcome.replace('_',' '))

def render(archives,output,policies,camera='chase',fps=60,width=1920,height=1080,release_label=None,max_seconds=None,comparison_labels=False,pane_labels=None,q_model=None,show_difficulty=False,live_fast=False):
    if len(archives)!=len(policies) or not 1<=len(archives)<=3:raise ValueError('One archive per controller required')
    if comparison_labels and tuple(policies)!=('classical','rl_classical'):
        raise ValueError('Matched learned labels require Classical and actual target SAC')
    display_labels=list(pane_labels) if pane_labels else (['Classical','Classical + Learned']if comparison_labels else[LABELS[p]for p in policies])
    trajectories=[Recording(path,require_opener=False)for path in archives]
    for tr,policy in zip(trajectories,policies):
        provenance=tr.meta['controller_provenance']
        if policy=='classical':
            if provenance.get('kind')!='classical':raise ValueError('Classical label requires actual classical provenance')
        elif policy=='bc_full':
            if provenance.get('kind')!='behavior_cloning' or provenance.get('algorithm')!='BC':
                raise ValueError('BC label requires BC-only provenance')
        elif policy=='ppo':
            if provenance.get('kind')!='checkpoint' or provenance.get('algorithm')!='PPO' or provenance.get('arm')!='direct' or not provenance.get('checkpoint_sha256') or provenance.get('steps',0)<=0 or provenance.get('optimizer_updates',0)<=0:
                raise ValueError('PPO label requires verified PPO provenance')
        elif (provenance.get('kind')!='checkpoint' or provenance.get('algorithm')!='SAC' or
                provenance.get('arm')!=('direct' if policy in ('rl','sac','sac_rain') else 'target') or not provenance.get('checkpoint_sha256') or
                provenance.get('steps',0)<=0 or provenance.get('optimizer_updates',0)<=0):
            raise ValueError('RL label requires a verified updated SAC trajectory')
        if policy=='sac_rain' and not provenance.get('wrapper_semantics',{}).get('config',{}).get('rain'):
            raise ValueError('Rain SAC label requires the verified physical rain wrapper')
    players=[Replay(tr,width//len(archives),height,live_fast=live_fast)for tr in trajectories]
    fan_data=[score_v2p1_q_fan(q_model,tr.observations) if q_model is not None else (None,None) for tr in trajectories]
    source_ends=[float(tr.time_hi[-1])for tr in trajectories]
    end=max(source_ends)
    if max_seconds is not None:
        if not math.isfinite(max_seconds) or max_seconds<=0:raise ValueError('Replay window must be positive and finite')
        end=min(end,max_seconds)
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    # HARD LIMIT: why: leave headroom for parallel training workers; drop when: requirement changes.
    encoder_threads=2
    # ASSUMPTION: why: bound the synthetic silent track to exported frames even on pipe failure;
    # drop when: a recorded soundtrack supplies its own finite duration.
    audio_end=end+1/fps
    cmd=[audio.ffmpeg_path(),'-nostdin','-loglevel','error','-y','-filter_threads','2','-filter_complex_threads','2','-f','rawvideo','-pix_fmt','rgb24',
        '-s',f'{width}x{height}','-r',str(fps),'-i','pipe:0','-f','lavfi','-i','anullsrc=r=48000:cl=mono',
        '-shortest','-map','0:v:0','-map','1:a:0','-c:v','libx264','-threads',str(encoder_threads),'-preset','veryfast',
        '-crf','18','-pix_fmt','yuv420p','-c:a','aac','-t',str(audio_end),'-movflags','+faststart',str(output)]
    if live_fast:
        # HARD LIMIT: why: Joseph requests live encoding speed over quality; drop when: requirement changes.
        cmd=[audio.ffmpeg_path(),'-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{width}x{height}','-r',str(fps),'-i','pipe:0','-an','-c:v','libx264','-preset','ultrafast','-tune','zerolatency','-crf','30','-pix_fmt','yuv420p','-movflags','+faststart',str(output)]
    generation_seconds=pipe_seconds=finalize_seconds=0.0
    font=cinema_font(max(18,round(height*.026)),face_pref='avenir')
    status_font=cinema_font(max(16,round(height*.016)),face_pref='avenir')
    frames=math.ceil(end*fps)+1
    try:
        with subprocess.Popen(cmd,stdin=subprocess.PIPE)as encoder:
            try:
                for k in range(frames):
                    frame_start=time.monotonic()
                    frame=Image.new('RGB',(width,height))
                    for j,(rp,tr,policy)in enumerate(zip(players,trajectories,policies)):
                        t=k/fps
                        if t>float(tr.time_hi[-1]):
                            picture=Image.new('RGB',(width//len(players),height),'#111922')
                            ImageDraw.Draw(picture).text((12,height//2),'Episode ended: '+outcome_label(tr.meta),font=status_font,fill='#F4F6FA')
                            frame.paste(picture,(j*(width//len(players)),0))
                            continue
                        i=tr.index(t)
                        beat={'driver':2,'dad':1,'technical':3,'overhead':3,'chase':5}[camera]
                        if beat in (1,2) and not live_fast:picture=rp.frame(beat,t)
                        else:
                            rp.pose(i);rp.m.vis.global_.fovy=48
                            # Live replay follows the ego even when it fails before the bicycle.
                            # ASSUMPTION: why: an oblique overhead sightline avoids the free-camera vertical pole;
                            # drop when: explicit fixed camera extrinsics replace free-camera elevation.
                            cam=(view_from(tr.ego_pos[i]+[-20.,-10.,14.],tr.ego_pos[i]+[9.,0.,.35])
                                 if beat==5 else view_from(tr.ego_pos[i]+[-12.,-8.,42.],tr.ego_pos[i]+[4.,0.,0.])
                                 if camera=='overhead' else view_from(tr.ego_pos[i]+[-15.,-14.,23.],tr.ego_pos[i]+[10.,0.,.35])
                                 if camera=='technical' and q_model is not None else rp.camera(beat,t))
                            rp.r.update_scene(rp.d,camera=cam)
                            if live_fast:
                                import mujoco as mj
                                for flag in (mj.mjtRndFlag.mjRND_SHADOW,mj.mjtRndFlag.mjRND_REFLECTION,mj.mjtRndFlag.mjRND_FOG):rp.r.scene.flags[flag]=False
                            else:
                                rp.puddle_fx()
                                rp.tyre_fx(i)
                            picture=Image.fromarray(rp.r.render())
                            if rp.rain and not live_fast:picture=draw_rain_overlay(picture,t)
                            proj=Projection(rp.r.scene,rp.width,rp.height)
                            # The Q fan already shows causal rays and value labels.
                            # Keep the separate occlusion-title pill out of that header.
                            if camera=='technical' and q_model is None and not live_fast:
                                technical(picture,rp,i,proj,stage=True)
                            scores,q_range=fan_data[j]
                            if scores is not None or show_difficulty:
                                draw_q_fan_overlay(picture,rp,i,proj,scores=scores,q_range=q_range,difficulty=tr.difficulty if show_difficulty else None,
                                                   show_rays=scores is not None)
                        draw=ImageDraw.Draw(picture)
                        label_pos=(round(picture.width*.035),round(height*.04))
                        bounds=draw.multiline_textbbox(label_pos,display_labels[j],font=font)
                        # HARD LIMIT: why: policy/provenance headers must fit their
                        # own pane; drop when: the renderer supports text reflow.
                        if bounds[2]>picture.width-12:raise ValueError('Replay header exceeds pane width')
                        draw.rounded_rectangle((bounds[0]-10,bounds[1]-8,bounds[2]+10,bounds[3]+8),radius=5,fill='#0B0D12')
                        draw.text(label_pos,display_labels[j],font=font,
                            fill='#F4F6FA',stroke_width=1,stroke_fill='#151922')
                        if len(players)>1 or category(tr.meta) in ('illegal_goal','npc_incident'):
                            status=f"Episode result: {outcome_label(tr.meta)} / ego harm {tr.meta.get('ego_harm',0):.2f}"
                            draw.rectangle((0,height-54,picture.width,height),fill='#111922')
                            draw.text((12,height-40),status,font=status_font,fill='#F4F6FA')
                        frame.paste(picture,(j*(width//len(players)),0))
                    if k==round(min(2.,end/2)*fps):frame.save(output.with_suffix('.png'))
                    generation_seconds+=time.monotonic()-frame_start
                    pipe_start=time.monotonic()
                    encoder.stdin.write(frame.tobytes())
                    pipe_seconds+=time.monotonic()-pipe_start
                    if k%240==0:print(f'{k}/{frames}',flush=True)
            finally:encoder.stdin.close()
            finalize_start=time.monotonic()
            if encoder.wait():raise RuntimeError('Video encoding failed')
            finalize_seconds=time.monotonic()-finalize_start
    finally:
        for rp in players:rp.r.close()
    return dict(width=width,height=height,fps=fps,duration_s=end,source_episode_durations_s=source_ends,
        presentation_window=max_seconds,terminal_frame_hold=False,
        camera=camera,source='Frozen replay of fresh full v2.1 episodes; presentation window disclosed separately; no simulation steps',
        labels=display_labels,controllers=list(policies),audio='none' if live_fast else 'Silent AAC compatibility track',live_fast=live_fast,frame_generation_wall_seconds=generation_seconds,encoder_pipe_wall_seconds=pipe_seconds,encoder_finalize_wall_seconds=finalize_seconds)
