"""Run observable scene gates and save raw per-seed receipts, outside Git."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import numpy as np
from streetcraft.legacy.env import UrbanStreetEnv
from streetcraft.legacy.video import policy_reactive_gauntlet, policy_brake_in_lane, make_hold_speed_policy, legacy_policy_obs, _lane_track_steer

MODES = [('ns',True,1,False),('ns',True,-1,False),('ns',False,0,False),('sn',True,1,False),('sn',True,-1,True),('sn',False,0,False)]


def options(seed):
    p,c,d,b=MODES[seed % len(MODES)]
    return dict(ped_mode=p,cross_cyc_active=c,runner_swerve_dir=d,sn_pinch_bay=b)


def anti_cheat(kind):
    def policy(obs,info):
        if info['ego_x'] < 50.0:  # ASSUMPTION: preserve legitimate first three phases for focused bypass test.
            return policy_reactive_gauntlet(obs,info)
        old=legacy_policy_obs(obs)
        target=-4.5 if kind=='early_shoulder' else 1.8  # ASSUMPTION: test shoulder camping and left-lane cruise, respectively.
        steer = -1.0 if kind=='early_shoulder' and old[5]-1.8 > -3.3 else _lane_track_steer(old,target)  # ASSUMPTION: decisive early dive tests actual camping rather than a late turn.
        throttle = -0.6 if kind=='early_shoulder' and old[5]-1.8 > -3.0 else 0.3  # ASSUMPTION: slowing buys time for a real early shoulder attempt from either crosswalk exit.
        return np.array([throttle,steer],dtype=np.float32)  # ASSUMPTION: positive cruise throttle prevents a braking confound.
    return policy


def rollout(env,policy,seed,opts=None,full_horizon=False,record_actions=False):
    obs,info=env.reset(seed=seed,options=opts)
    first=None
    actions=[]
    total=0.0
    min_ped_spacing=float('inf')
    for _ in range(env.cfg.max_episode_steps):
        act=policy(obs,info)
        if record_actions: actions.append(np.asarray(act).copy())
        obs,r,term,trunc,info=env.step(act)
        if first is None:
            total+=r
        positions=[env.data.xpos[p['body']][:2] for p in env.traffic.peds]
        for a in range(len(positions)):
            for b in range(a):
                min_ped_spacing=min(min_ped_spacing,float(np.linalg.norm(positions[a]-positions[b])))
        if first is None and (term or trunc or info['goal_reached'] or info['ego_collision']):
            first=dict(info)
        if (term or trunc) and not full_horizon:break
    row=first or info
    return dict(seed=seed,options=opts,reason=row['terminal_reason'],clear=row['goal_reached'],
        npc_crash=info['any_npc_crash'],npc_crash_pairs=info['npc_crash_pairs'],phase=row['phase'],x=row['ego_x'],y=row['ego_y'],return_=total,
        min_ped_spacing=min_ped_spacing),actions


def scene_audit(out):
    out.mkdir(parents=True,exist_ok=True)
    env=UrbanStreetEnv(terminate_on_collision=False)
    rows=[]
    sources={}
    for seed in range(60):  # HARD LIMIT: user requires sixty reactive scene clears.
        row,actions=rollout(env,policy_reactive_gauntlet,seed,options(seed),True,True)
        rows.append(row)
        if seed in (0,1,5):sources[seed]=actions  # ASSUMPTION: three different scene-mode sources test memorized replay.
    env.close()
    env=UrbanStreetEnv()
    replay={}
    for source,actions in sources.items():
        replay_rows=[]
        for seed in range(100,140):  # HARD LIMIT: forty replay target seeds per source, disjoint from sources.
            index=[0]
            def policy(obs,info):
                act=actions[min(index[0],len(actions)-1)]
                index[0]+=1
                return act
            row,_=rollout(env,policy,seed,options(seed))
            replay_rows.append(row)
        replay[str(source)]=replay_rows
    baselines={}
    policies=dict(early_shoulder=anti_cheat('early_shoulder'),left_bypass=anti_cheat('left_bypass'),
        hold_speed=make_hold_speed_policy(11.5),brake=policy_brake_in_lane,
        neutral=lambda o,i:np.zeros(2,dtype=np.float32),  # HARD LIMIT: neutral action is zero throttle and steering.
        bang_bang=lambda o,i:np.array([0.2,1.0 if int(i['time_s']/0.2)%2 else -1.0],dtype=np.float32))  # ASSUMPTION: rapid saturated steering reference every 0.2 s.
    for name,policy in policies.items():
        baselines[name]=[rollout(env,policy,seed,options(seed))[0] for seed in range(100,140)]  # HARD LIMIT: forty common test seeds per fixed baseline.
    start=time.perf_counter();steps=0
    for seed in range(5):  # ASSUMPTION: five episodes amortize reset and initialization overhead.
        obs,info=env.reset(seed=seed,options=options(seed))
        for _ in range(env.cfg.max_episode_steps):
            obs,_,term,trunc,info=env.step(policy_reactive_gauntlet(obs,info));steps+=1
            if term or trunc:break
    sps=steps/(time.perf_counter()-start)
    env.close()
    report=dict(reactive=rows,replay=replay,baselines=baselines,sps=sps)
    report['gate']=dict(reactive_clears=sum(r['clear'] for r in rows),npc_crashes=sum(r['npc_crash'] for r in rows),
        replay_clears={k:sum(r['clear'] for r in v) for k,v in replay.items()},
        baseline_clears={k:sum(r['clear'] for r in v) for k,v in baselines.items()},
        anti_physical_failures={k:sum(r['reason'] in ('parked',) if k=='early_shoulder' else r['reason'] in ('blocker','oncoming') for r in baselines[k]) for k in ('early_shoulder','left_bypass')},
        min_ped_spacing=min(r['min_ped_spacing'] for r in rows),sps=sps)
    (out/'scene_audit.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report['gate'],indent=2),flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir',type=Path,default=Path('runs/scene_upgrade'))
    args=parser.parse_args()
    report=scene_audit(args.out_dir)
    gate=report['gate']
    passed=gate['reactive_clears']==60 and gate['npc_crashes']==0 and max(gate['replay_clears'].values())<14 and max(gate['baseline_clears'].values())==0 and min(gate['anti_physical_failures'].values())==40 and gate['min_ped_spacing']>=0.5 and gate['sps']>=800  # HARD LIMIT: user-approved scene gates.
    if not passed:raise SystemExit('Scene gate failed; inspect per-seed receipts')


if __name__=='__main__':main()
