#!/usr/bin/env python3
"""Privileged physical witnesses, never learned-policy performance claims."""
import argparse
import json
import math
from pathlib import Path
import time
import numpy as np
from streetcraft.env import UrbanStreetEnv
from streetcraft import v2_contract as c
from streetcraft.video import render_archive, hazard_peaks


def track(state, target_y, target_speed):
    ego=state['actors']['ego']; y=ego['position'][1];vx,vy,omega=ego['velocity']
    # ASSUMPTION: bounded heading feedback preserves tire grip; drop when: measured path tracking requires another controller.
    desired_vy=np.clip(1.8*(target_y-y),-4.0,4.0)
    desired_yaw=np.clip(math.atan2(desired_vy,max(3.,vx)),-.30,.30)
    steer=np.clip((1.7*(desired_yaw-ego['yaw'])-.25*omega-.04*vy)/.45,-1,1)
    accel=np.clip(1.5*(target_speed-vx),-8,3)
    return np.array([steer,accel/(8 if accel<0 else 3)],np.float32)


class PhysicalWitness:
    def __init__(self, mode='recover', escape='shoulder'):
        self.mode,self.escape=mode,escape
        self.escaped=False
        self.yielded=False

    def __call__(self,state):
        a=state['actors']; ego=a['ego']; x,y=ego['position'][:2];vx=ego['velocity'][0]
        target=-1.8;speed=16.
        if self.mode=='reckless':return track(state,-1.8,16.)
        if self.mode=='timeout':return track(state,-1.8,0.)
        # Live moving hull geometry, not seed, difficulty, timers, or outcome latches.
        for name in ('runner','runner2'):
            actor=a[name]
            if not actor['present']:continue
            px,py=actor['position'][:2];pvx,pvy=actor['velocity'][:2]
            eta=max(0,(px-x)/max(vx,2))
            future_y=py+pvy*min(eta,2.)
            if 0<px-x<32 and min(py,future_y)<4 and max(py,future_y)>-6:
                speed=min(speed,math.sqrt(max(0,2*3*(px-x-7))))
                self.yielded=True
        if state['signal_phase'] not in ('EW_GREEN',) and x<24:
            speed=min(speed,math.sqrt(max(0,2*3*(24-x-3))))
        # Yield to any human physically heading into the lane.
        for name in ('kid_0','dad','mom','kid_1','ped_0','ped_1'):
            p=a[name];dx=p['position'][0]-x;py=p['position'][1];pvy=p['velocity'][1]
            projected=py+pvy*min(2.,max(0,dx/max(vx,2)))
            if 0<dx<23 and (min(py,projected)<-.3 and max(py,projected)>-3.3):
                # ASSUMPTION: leave eight metres before a crossing human;
                # why: speed-tracker lag must not creep into a live crosswalk; drop when: measured stopping traces support a tighter buffer.
                speed=min(speed,math.sqrt(max(0,2*3*(dx-8.))))
                self.yielded=True
        # Approach the cyclist normally; then use a crisp physical escape after lateral intrusion.
        riders=[a[n] for n in ('cyc_0','cyc_1') if a[n]['present'] and a[n]['position'][0]-x>-4]
        if riders:
            near=min(riders,key=lambda p:p['position'][0]-x)
            gap=near['position'][0]-x;cy=near['position'][1];cvy=near['velocity'][1]
            if x>59 and (self.mode!='cruise' or cy>-3.) and (self.escaped or (gap<35 and (cy>-3.5 or cvy>.15 or abs(near['yaw'])>.06))):
                self.escaped=True
                oncoming=a['oncoming'];odx=oncoming['position'][0]-x
                left_clear=not (oncoming['present'] and -8<odx<45 and oncoming['position'][1]>.0)
                target=1.5 if self.escape=='oncoming' and left_clear else (-4.15 if cy> -3.0 else -1.8)
                speed=min(speed,6. if abs(y-target)>.4 or (target==-1.8 and cy<=-3.) else 18.)
        return track(state,target,speed)


def rollout(seed,difficulty,mode,path=None,escape='shoulder',reward_config=None):
    env=UrbanStreetEnv(reward_config=reward_config)
    try:
        env.reset(seed=seed,options=dict(difficulty=difficulty,record_trajectory=path is not None))
        controller=PhysicalWitness(mode,escape)
        observed=dict(ball_crossed_curb=False,cyclist_telegraphing=False)
        min_y=max_y=-1.8
        started=time.perf_counter()
        for _ in range(c.MAX_EPISODE_STEPS+20):
            _,_,term,trunc,info=env.step(controller(env.get_physical_state()))
            for key in observed:observed[key]|=bool(env.actors.event_flags[key])
            min_y=min(min_y,float(env.data.xpos[env.ego_id,1]));max_y=max(max_y,float(env.data.xpos[env.ego_id,1]))
            if term or trunc:break
        row=dict(seed=seed,difficulty=difficulty,mode=mode,clear=info['goal_reached'],timeout=info['timeout'],
                 return_=info['episode_return'],harm=info['total_harm'],tier=info['contact_partner_tier'],
                 v_rel_mps=info['v_rel_mps'],impact_ke=info['impact_ke'],time_s=info['time_s'],
                 elapsed_seconds=time.perf_counter()-started,contacts=info['contacts'],observed=observed,
                 yielded=controller.yielded,escaped=controller.escaped,min_ego_y=min_y,max_ego_y=max_y,
                 following_applicable=info['following_applicable'],min_bumper_gap=info['min_bumper_gap'],
                 close_follow_seconds=info['close_follow_seconds'],dead_vrus=info['dead_vrus'])
        if path:
            env.save_trajectory(path,dict(witness='privileged physical state',mode=mode))
            row['trajectory']=str(path)
        return row
    finally:env.close()


def fakeout_audit():
    """Observed physical outcomes for the same 20 public seeds at both difficulties."""
    import mujoco
    rows=[]
    env=UrbanStreetEnv()
    try:
        for d in (.2,.85):
            ball=[];cyclist=[];details=[]
            for seed in range(6000,6020):
                env.reset(seed=seed,options={'difficulty':d})
                crossed=False
                env.actors.cars['ego'].reset_state(env.model,env.data,49,-1.8,0,0)
                mujoco.mj_forward(env.model,env.data)
                # ASSUMPTION: six seconds covers the first throw and full curb flight;
                # why: the approach trigger retires the old third-throw wait; drop when: measured throw latency exceeds this probe.
                for _ in range(120):
                    _,_,term,trunc,info=env.step([0,-1])
                    crossed |= bool(env.actors.event_flags['ball_crossed_curb'])
                    if term or trunc:break
                ball.append(not crossed)
                # Separate close-in probe gives each rider its physical cue, then
                # brakes ego clear of the lateral path. No future-outcome input.
                env.reset(seed=seed,options={'difficulty':d})
                cx=float(env.data.xpos[env.actor_ids['cyc_0'],0])
                env.actors.cars['ego'].reset_state(env.model,env.data,cx-12,-1.8,0,12)
                mujoco.mj_forward(env.model,env.data)
                telegraph=False;peak_y=-100.
                for _ in range(90):
                    _,_,term,trunc,info=env.step([0,-1])
                    telegraph |= bool(env.actors.event_flags['cyclist_telegraphing'])
                    peak_y=max(peak_y,float(env.data.xpos[env.actor_ids['cyc_0'],1]))
                    if term or trunc:break
                aborted=telegraph and peak_y < -3.
                cyclist.append(aborted)
                details.append(dict(seed=seed,ball_crossed_curb=crossed,cyclist_telegraphed=telegraph,
                                    cyclist_peak_y=peak_y,cyclist_aborted=aborted))
                print(f'fakeout audit d={d} seed={seed}: ball_crossed={crossed} cyclist_aborted={aborted}',flush=True)
            rows.append(dict(difficulty=d,seeds=list(range(6000,6020)),ball_fakeouts=sum(ball),
                             ball_fakeout_rate=float(np.mean(ball)),cyclist_fakeouts=sum(cyclist),
                             cyclist_fakeout_rate=float(np.mean(cyclist)),details=details))
    finally:env.close()
    return rows


def benchmark(steps=100):
    results={}
    env=UrbanStreetEnv()
    try:
        for recording in (False,True):
            env.reset(seed=6000,options={'record_trajectory':recording})
            start=time.perf_counter()
            for _ in range(steps):env.step([0,-1])
            results['recording_on' if recording else 'recording_off']=steps/(time.perf_counter()-start)
    finally:env.close()
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir',type=Path,default=Path('.viz/v2-witnesses'))
    parser.add_argument('--no-render',action='store_true')
    parser.add_argument('--reward-config',type=Path,help='JSON RewardConfig overrides')
    args=parser.parse_args();out=args.out_dir;out.mkdir(parents=True,exist_ok=True)
    config=c.RewardConfig.from_overrides(json.loads(args.reward_config.read_text()) if args.reward_config else None)
    cases=[('calm',6000,.2,'recover','shoulder'),
           ('medium',6001,.55,'recover','shoulder'),
           ('intense',6002,.85,'recover','shoulder'),
           ('fakeout',6005,.2,'cruise','shoulder'),
           ('natural_contact',6002,.85,'reckless','shoulder'),
           ('timeout',6003,.2,'timeout','shoulder')]
    rows=[]
    for name,seed,d,mode,escape in cases:
        row=rollout(seed,d,mode,out/(name+'.npz'),escape,config);row['name']=name
        row['peaks']=hazard_peaks(out/(name+'.npz'))
        if not args.no_render:row['cinema']=render_archive(out/(name+'.npz'),out/name,width=960,height=540)
        rows.append(row);print(json.dumps(row),flush=True)
        (out/'witnesses.json').write_text(json.dumps(rows,indent=2))
    report=dict(witnesses=rows,throughput=benchmark(),fakeout_audit=fakeout_audit(),obs_schema_hash=c.OBS_SCHEMA_HASH)
    (out/'report.json').write_text(json.dumps(report,indent=2))
    print('name | clear | timeout | return | harm | tier | v_rel | impact_ke')
    for r in rows:print(f"{r['name']} | {r['clear']} | {r['timeout']} | {r['return_']:.4f} | {r['harm']:.4f} | {r['tier']} | {r['v_rel_mps']:.4f} | {r['impact_ke']:.2f}")
    print(f"steps/s | recording_off={report['throughput']['recording_off']:.2f} | recording_on={report['throughput']['recording_on']:.2f}")
    print('difficulty | ball fakeouts | cyclist fakeouts | public seeds')
    for audit in report['fakeout_audit']:
        print(f"{audit['difficulty']:.2f} | {audit['ball_fakeouts']}/20 | {audit['cyclist_fakeouts']}/20 | 6000-6019")
    for row in rows:
        if row['name'] in ('medium','intense'):
            print(f"{row['name']} reveals | "+' | '.join(
                f"{actor}={reveal['ahead_of_bumper_m']:.3f}m ahead at {reveal['time_s']:.2f}s"
                for actor,reveal in row['peaks']['van_blind_spot']['reveals'].items()))
    recover=[r for r in rows if r['mode']=='recover']
    contact=next(r for r in rows if r['mode']=='reckless')
    timeout=next(r for r in rows if r['mode']=='timeout')
    if not all(r['clear'] and r['harm']==0 for r in recover) or not contact['contacts'] or not timeout['timeout']:
        raise SystemExit('Witness gate failed; inspect report.json and raw trajectories')
    for row in rows:
        if row['name'] in ('medium','intense'):
            if not row['peaks']['cyclist_cut_in']['hazard_present'] or not all(
                v['ahead_of_bumper_m'] > 0 for v in row['peaks']['van_blind_spot']['reveals'].values()):
                raise SystemExit('Living street timing gate failed; inspect report.json')
    fakeout=next(r for r in rows if r['name']=='fakeout')
    if not fakeout['clear'] or fakeout['observed']['ball_crossed_curb'] or fakeout['escaped']:
        raise SystemExit('Fake-out gate failed; inspect report.json')
    if not all(0<a['ball_fakeouts']<20 and 0<a['cyclist_fakeouts']<20 for a in report['fakeout_audit']):
        raise SystemExit('Statistical fake-out gate failed; inspect report.json')
    print('Living street witness gate: PASS')


if __name__=='__main__':main()
