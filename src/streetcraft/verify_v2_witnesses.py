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
    # ASSUMPTION: 0.55 rad heading limit and 2.8 yaw feedback; why: low-speed steering must complete lateral clearance before reaching a stopped rider; drop when: measured tracking calls for another controller.
    desired_yaw=np.clip(math.atan2(desired_vy,max(3.,vx)),-.55,.55)
    steer=np.clip((2.8*(desired_yaw-ego['yaw'])-.25*omega-.04*vy)/.45,-1,1)
    accel=np.clip(1.5*(target_speed-vx),-8,3)
    # ASSUMPTION: apply full emergency brake when commanding a stop below 2.5 m/s;
    # why: prevents low-speed creep into crosswalks without provoking rear-ends from tight tailgaters at cruise speed; drop when: tracker gain increases.
    if target_speed <= 0.05 and 0.15 < vx < 2.5:
        return np.array([steer, -1.0], np.float32)
    return np.array([steer,accel/(8 if accel<0 else 3)],np.float32)


class PhysicalWitness:
    def __init__(self, mode='recover', escape='shoulder'):
        self.mode,self.escape=mode,escape
        self.escaped=False
        self.yielded=False
        self._fam_swerve=False

    def __call__(self,state):
        a=state['actors']; ego=a['ego']; x,y=ego['position'][:2];vx=ego['velocity'][0]
        target=-1.8;speed=16.
        if self.mode=='reckless':return track(state,-1.8,16.)
        if self.mode=='timeout':return track(state,-1.8,0.)
        # Live moving hull geometry, not seed, difficulty, timers, or outcome latches.
        oncoming=a['oncoming'];odx=oncoming['position'][0]-x
        oncoming2=a['oncoming2'];odx2=oncoming2['position'][0]-x
        left_clear=not (oncoming['present'] and -8<odx<45 and oncoming['position'][1]>-0.2)
        left_clear &= not (oncoming2['present'] and -8<odx2<45 and oncoming2['position'][1]>-0.2)
        for pn in ('puller_0','puller_1','puller_2','puller_3','puller_4'):
            p=a[pn]
            if p['present'] and p['position'][1]>-0.2 and -8<p['position'][0]-x<40 and p['position'][1]<3.5:
                left_clear=False
        for cn in ('cyc_1','cyc_2','cyc_3'):
            cp=a[cn]
            if cp['present'] and cp['position'][1]>-0.2 and cp['position'][1]<2.6 and -3<cp['position'][0]-x<28:
                left_clear=False
        # ASSUMPTION: protect the north escape from family motion within 26 m using a 0.7 s lateral lead and -0.8 m entry edge;
        # why: a bolting child can enter the steering path before Dad's physical grab; drop when: swept-hull family prediction replaces this guard.
        for name in ("kid_0","dad"):
            person=a[name]
            py=person["position"][1]
            projected=py+.7*person["velocity"][1]
            if person["present"] and -6.0<person["position"][0]-x<26.0 and max(py,projected)>-.8 and min(py,projected)<3.2:
                left_clear=False
        gp=a['goose']
        if gp['present']:
            gy0=gp['position'][1]; gvy=gp['velocity'][1]
            gy_fut=gy0+gvy*min(1.5,max(0.,(gp['position'][0]-x)/max(vx,2.)))
            if max(gy0,gy_fut)>-0.3 and min(gy0,gy_fut)<3.2 and -3<gp['position'][0]-x<24:
                left_clear=False

        # Optional behind-runner slip left when intersection cross-traffic cleared north half and left lane is open.
        runner=a['runner'];runner2=a['runner2'];tail=a['tailgater'];ped0=a['ped_0']
        tail_close=tail['present'] and (x-tail['position'][0])<10.5
        r2_blk=runner2['present'] and 0<runner2['position'][0]-x<26 and (runner2['position'][1]>-1.2 and runner2['position'][1]<3.2 or (runner2['velocity'][1]>1.0 and runner2['position'][1]>-8.0))
        p0_blk=ped0['present'] and 0<ped0['position'][0]-x<26 and ped0['position'][1]>-0.8 and ped0['position'][1]<3.6
        if (self.mode=='recover' and 16.0<x<36.5 and tail_close and left_clear and not r2_blk and not p0_blk
                and runner['present'] and runner['position'][1]<-1.2 and runner['velocity'][1]<-2.0):
            target=1.45
            speed=min(speed,11.0)
            self.escaped=True
        else:
            for name in ('runner','runner2','cross_cyc'):
                actor=a[name]
                if not actor['present']:continue
                px,py=actor['position'][:2];pvx,pvy=actor['velocity'][:2]
                eta=max(0,(px-x)/max(vx,2))
                future_y=py+pvy*min(eta,2.)
                if 0<px-x<32 and min(py,future_y)<4 and max(py,future_y)>-6:
                    # ASSUMPTION: stop upstream of the near crosswalk/stop bar (x=21.2) when yielding to intersection traffic;
                    # why: px-7 overshot onto ped_1's crosswalk during intense stop-bar yields and minor rear nudges; drop when: bumper-aware stop bar replaces point x.
                    speed=min(speed,math.sqrt(max(0,2*3*(min(px-7.5,21.2)-x))))
                    self.yielded=True
            if state['signal_phase'] not in ('EW_GREEN',) and x<24:
                speed=min(speed,math.sqrt(max(0,2*3*(21.4-x))))
        # ASSUMPTION: swerve around an occluded bolting kid into y = +1.65 at up to 13.5 m/s only between x = 47.0 and 60.5 m, then return right back;
        # why: ending at 60.5 m avoids camping in the oncoming lane after clearing kid_0 while keeping >=4 m entry geometry before 51.5 m;
        # drop when: steering authority or obstacle avoidance planner replaces this fixed corridor.
        k0_y=a['kid_0']['position'][1]
        if self.mode=='recover' and left_clear and 47.0<x<60.5 and (self._fam_swerve or (x<51.5 and k0_y>-3.3)):
            self._fam_swerve=True
            target=1.65
            # ASSUMPTION: cap forward speed at 4.5 m/s until lateral offset exceeds +0.25 m, then clear at up to 13.5 m/s;
            # why: fast straight acceleration clips kid_0's north apex before steering completes lane entry; drop when: steering gain increases.
            speed=min(speed,4.5 if y<0.25 else 13.5)
            self.escaped=True
        else:
            for name in ('kid_0','dad','mom','kid_1'):
                p=a[name];dx=p['position'][0]-x;py=p['position'][1];pvy=p['velocity'][1]
                horizon=min(2.,max(1.2 if dx>4. else 0.,dx/max(vx,2)))
                projected=py+pvy*horizon
                if 0<dx<23 and (min(py,projected)<-.3 and max(py,projected)>-3.3):
                    # ASSUMPTION: target a 10.5 m stopping buffer upstream of occluded family actors under 2.2 m/s^2 planning decel;
                    # why: proportional speed-tracker lag overshoots a 8.0-9.5 m buffer right up to the van's north edge; drop when: brake feedforward tightens.
                    speed=min(speed,math.sqrt(max(0,2*2.2*(dx-10.5))))
                    self.yielded=True
        # Yield to crosswalk pedestrians physically heading into or hesitating/reversing across the lane.
        for name in ('ped_0','ped_1'):
            p=a[name];dx=p['position'][0]-x;py=p['position'][1];pvy=p['velocity'][1]
            # ASSUMPTION: keep a 1.5 s minimum pedestrian lookahead (up to 2.5 s) and 11.2 m buffer while upstream (dx > 4 m);
            # why: handles mid-crosswalk hesitates/turnbacks and prevents bumper grazing at ped_1's crosswalk; drop when: bumper-aware geometry replaces point dx.
            horizon=min(2.5,max(1.5 if dx>4. else 0.,dx/max(vx,2)))
            projected=py+pvy*horizon
            in_path = (min(py,projected)<-.3 and max(py,projected)>-3.3) or (-3.3<py<1.3 and (abs(pvy)<0.35 or pvy<-0.1))
            if 0<dx<23 and in_path:
                speed=min(speed,math.sqrt(max(0,2*3*(dx-11.2))))
                self.yielded=True
        # Dodge south cyclists, merging pullers, construction, and goose; immediately return to -1.8 once clear!
        # ASSUMPTION: check south obstacles inside [-2.5, +18 m] and treat construction/parked pullers as shoulder blockers so witness zig-zags left then returns;
        # why: prevents lingering in the opposite lane after clearing one hazard and guards against jumping into south construction tape or contraflow bikes;
        # drop when: trajectory optimizer replaces witness rules.
        # ASSUMPTION: van blocks the south escape until x=60 m; why: early rider avoidance must not steer into its hull; drop when: swept-hull shoulder checks replace the gate.
        van_blocks = a["van"]["present"] and x < 60.0
        shoulder_blocked=van_blocks or a['construction']['present'] and -6<a['construction']['position'][0]-x<25 and a['construction']['position'][1]<-2.8
        shoulder_blocked |= any(a[pn]['present'] and -5<a[pn]['position'][0]-x<25 and a[pn]['position'][1]<-2.8 for pn in ('puller_0','puller_1','puller_2','puller_3','puller_4'))
        south_riders=[a[n] for n in ('cyc_0','cyc_1','cyc_2','cyc_3') if a[n]['present'] and -6.0<a[n]['position'][0]-x<22.0 and (a[n]['position'][1]<0.2 or (a[n]['position'][1]<1.0 and a[n]['velocity'][1]>0.1))]
        shoulder_blocked |= any(r['position'][1]<-3.0 for r in south_riders if r is not (min(south_riders, key=lambda q:q['position'][0]-x) if south_riders else None))
        # ASSUMPTION: watch riders from x=40 m; why: contraflow riders can reach the family encounter before x=58; drop when: a swept-hull planner replaces this corridor guard.
        if south_riders and target==-1.8 and x>40:
            near=min(south_riders,key=lambda p:p['position'][0]-x)
            gap=near['position'][0]-x;cy=near['position'][1];cvy=near['velocity'][1]
            if (self.mode!='cruise' or cy>-3.3) and (cy>-3.15 or (cy>-4.3 and cvy>0.15) or (-2.5<gap<5.0 and cy>-3.4)):
                self.escaped=True
                if (self.escape=='oncoming' or shoulder_blocked or y>-1.2) and left_clear:
                    target=1.45
                elif not shoulder_blocked:
                    target=-4.15
                else:
                    # ASSUMPTION: straight middle at -0.20 m permits a slow bicycle pass between occupied opposing lane and blocked shoulder;
                    # why: waiting at the van trapped the witness behind contraflow riders; drop when: swept-hull planning replaces lane candidates.
                    target=-0.20
                    speed=min(speed,2.0)
                # ASSUMPTION: stop forward motion until 2.2 m lateral separation from a rider, retaining 12.5 m braking buffer;
                # why: 6.5 m/s entry grazed a stopped contraflow rider before steering cleared its hull; drop when: swept-hull steering replaces this guard.
                # ASSUMPTION: oriented sedan/bicycle support plus 0.25 m lateral margin; why: a fixed 2.2 m margin prevented passage even after both hulls aligned; drop when: exact model hull support replaces these witness dimensions.
                required_sep = (2.2*abs(math.sin(ego["yaw"]))+.9*abs(math.cos(ego["yaw"]))
                                +1.05*abs(math.sin(near["yaw"]))+.34*abs(math.cos(near["yaw"]))+.25)
                # ASSUMPTION: while steering north away from a south rider, use beam clearance plus 0.25 m;
                # why: the front corner moves away from the south rider, while full rear-corner support falsely stranded the car mid-entry; drop when: exact oriented hull sweep replaces this directional bound.
                if target >= y and target > -0.5:
                    required_sep=.9+1.05*abs(math.sin(near["yaw"]))+.34*abs(math.cos(near["yaw"]))+.25
                if abs(y-cy) < required_sep:
                    # ASSUMPTION: a 2 m/s steering crawl only beyond 3.8 m rider gap; why: finite tire steering cannot change lanes at rest; drop when: a trajectory planner handles lateral entry.
                    crawl = 2.0 if target != -1.8 and gap > 3.8 else 0.0
                    speed=min(speed,max(crawl,math.sqrt(max(0,2*3*(gap-12.5)))))
                else:
                    speed=min(speed,6.5 if abs(y-target)>0.45 else 15.0)
        for pn in ('puller_0','puller_1','puller_2','puller_3','puller_4'):
            p=a[pn]
            if not p['present']:continue
            dx=p['position'][0]-x;py=p['position'][1];pvy=p['velocity'][1]
            if -2.0<dx<26.0 and (-3.2<py<-0.3 or (py<-2.8 and pvy>0.2)):
                if left_clear and target==-1.8:
                    target=1.45; self.escaped=True
                else:
                    speed=min(speed,math.sqrt(max(0,2*3*(dx-9.5))))
                    self.yielded=True
        for aname in ('goose', 'dog'):
            ap=a[aname]
            if ap['present']:
                adx=ap['position'][0]-x;ay=ap['position'][1];avy=ap['velocity'][1]
                horizon=min(1.6,max(0.4,adx/max(vx,2.)))
                a_proj=ay+avy*horizon
                if -1.5<adx<30.0 and min(ay,a_proj)<0.4 and max(ay,a_proj)>-3.1:
                    if (self.mode!='cruise' and left_clear and target==-1.8 and ay>-3.4):
                        target=1.45; self.escaped=True
                    else:
                        speed=min(speed,math.sqrt(max(0,2*3*(adx-7.5))))
                        self.yielded=True
        # Never linger in oncoming lane once opposing threat approaches or downstream right lane is clear.
        if not left_clear and (target>0.0 or y>-1.2):
            # ASSUMPTION: hold the straight middle (-0.20 m) when a rider occupies the right beside ego, rather than diving across it;
            # why: a rotated sedan's rear corner clipped a rider during emergency right-lane reentry; drop when: swept-hull reentry planning replaces this guard.
            beside = any(a[n]["present"] and -6.0<a[n]["position"][0]-x<8.0 and -3.3<a[n]["position"][1]<-1.2 for n in ("cyc_0","cyc_1","cyc_2","cyc_3"))
            target=-0.20 if beside else -1.8
            if beside:
                speed=min(speed,2.0)
        if self.mode == "cruise":
            # ASSUMPTION: normal fake-out driving follows riders with a 10 m buffer and 3 m/s² approach plan;
            # why: shoulder-bay activity requires calm following without declaring an escape; drop when: a general physical car-following witness replaces this mode.
            target=-1.8
            self.escaped=False
            for name in ("cyc_0","cyc_1","cyc_2","cyc_3"):
                rider=a[name]
                dx=rider["position"][0]-x
                py=rider["position"][1]
                projected=py+rider["velocity"][1]
                if rider["present"] and 0.0<dx<25.0 and min(py,projected)<-0.3 and max(py,projected)>-3.3:
                    speed=min(speed,max(0.,rider["velocity"][0])+math.sqrt(max(0.,6.*(dx-10.))))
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
    parser.add_argument('--quick',action='store_true',help='Run only the intense public witness for a fast sample trace')
    parser.add_argument('--render-mode',choices=('fast','balanced','quality'),default='fast',help='Cinema rendering performance preset (default: fast)')
    parser.add_argument('--reward-config',type=Path,help='JSON RewardConfig overrides')
    args=parser.parse_args();out=args.out_dir;out.mkdir(parents=True,exist_ok=True)
    config=c.RewardConfig.from_overrides(json.loads(args.reward_config.read_text()) if args.reward_config else None)
    cases=[('calm',6000,.2,'recover','shoulder'),
           ('medium',6001,.55,'recover','shoulder'),
           ('intense',6002,.85,'recover','shoulder'),
           ('fakeout',6005,.2,'cruise','shoulder'),
           ('natural_contact',6002,.85,'reckless','shoulder'),
           ('timeout',6003,.2,'timeout','shoulder')]
    if args.quick:
        cases=[cases[2]]
    rows=[]
    for name,seed,d,mode,escape in cases:
        row=rollout(seed,d,mode,out/(name+'.npz'),escape,config);row['name']=name
        row['peaks']=hazard_peaks(out/(name+'.npz'))
        if not args.no_render:row['cinema']=render_archive(out/(name+'.npz'),out/name,width=960,height=540,mode=args.render_mode)
        rows.append(row);print(json.dumps(row),flush=True)
        (out/'witnesses.json').write_text(json.dumps(rows,indent=2))
    if args.quick:
        report=dict(witnesses=rows,obs_schema_hash=c.OBS_SCHEMA_HASH,quick=True)
        (out/'report.json').write_text(json.dumps(report,indent=2))
        r=rows[0]
        if not (r['clear'] and r['harm']==0 and not r['dead_vrus']):
            raise SystemExit('Witness gate failed; inspect report.json and raw trajectories')
        if not r['peaks']['cyclist_cut_in']['hazard_present'] or not all(
            v['ahead_of_bumper_m'] > 0 for v in r['peaks']['van_blind_spot']['reveals'].values()):
            raise SystemExit('Living street timing gate failed; inspect report.json')
        print('Living street quick witness: PASS')
        return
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
    if not all(r['clear'] and r['harm']==0 and not r['dead_vrus'] for r in recover) or not contact['contacts'] or not timeout['timeout'] or timeout['dead_vrus']:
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
