"""Fresh matched full native Sim v2 rollouts; never a cinematic or cached substitute."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / '.viz/cinema-opener/runtime/src/streetcraft'
PHYSICS_HASH = '5b189ba45ed1dc8abfbc0018287ce8eaac704c8289a7e2687b8c89c1b607a22b'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def _archive_path(path):
    from compare_classical_learned import public_path
    path = public_path(path)
    if not path.is_relative_to(ROOT.resolve()) or path.suffix != '.npz':
        raise ValueError('Archive must be a .npz inside the current worktree')
    return path

def collect_full(policy, seed, difficulty, archive, checkpoint=None, scene='living_street'):
    """Run native all-actor scene until its own termination; see worker contract.txt."""
    import streetcraft
    from streetcraft.env import UrbanStreetEnv
    from streetcraft import v2_contract as c
    from streetcraft.exp_graph import physics_hash
    from compare_classical_learned import classical_action, load_geometry
    if Path(streetcraft.__file__).resolve().parent != RUNTIME.resolve():
        raise ValueError('Require complete frozen runtime via PYTHONPATH='+str(RUNTIME.parent))
    if physics_hash() != PHYSICS_HASH:
        raise ValueError('Frozen physical core mismatch')
    if scene != 'living_street':
        raise ValueError('Frozen native UrbanStreetEnv supports living_street only; no parked_car_occlusion selector')
    c.assert_seed_allowed(seed)
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not (1000 <= seed < 5000 or 6000 <= seed < 8000):
        raise ValueError('Public development seeds only: 1000..4999 or 6000..7999')
    if not math.isfinite(difficulty) or not 0 <= difficulty <= 1:
        raise ValueError('difficulty must be finite in [0,1]')
    archive = _archive_path(archive)
    if policy in ('rl', 'rl_classical'):
        from live_rl_candidates import load_candidate
        model, provenance = load_candidate('direct-ppo' if policy == 'rl' else 'target-ppo')
    elif policy == 'geometry10k':
        model, provenance = load_geometry(checkpoint or ROOT/'.viz/cinema-opener/audit/geometry10k/model.pt')
        provenance.update(training='behavior cloning only; not RL')
    elif policy == 'classical':
        model, provenance = None, dict(kind='classical', inputs='same bounded structured observation; no env/state/seed access')
    else:
        raise ValueError('Expected classical, rl, rl_classical, or geometry10k')
    env = UrbanStreetEnv()
    try:
        obs, info = env.reset(seed=int(seed), options=dict(difficulty=float(difficulty), record_trajectory=True))
        initial_hash = hashlib.sha256(obs.tobytes()).hexdigest()
        initial_state_hash = hashlib.sha256(env.data.qpos.tobytes()+env.data.qvel.tobytes()).hexdigest()
        initial_presence = {k:bool(v) for k,v in env.actors.present.items()}
        ever_present = initial_presence.copy()
        kid_visible_steps = {k:0 for k in ('kid_0','kid_1')}
        while True:
            for name in kid_visible_steps:
                slot = env.slot_names.index(name)
                if obs[-c.OBS_FRAME_DIM:].reshape(-1)[24+slot*14+1] > .5:
                    kid_visible_steps[name] += 1
            action = classical_action(obs) if model is None else model.predict(obs, deterministic=True)[0]
            obs, _, done, truncated, info = env.step(action)
            for k,v in env.actors.present.items():
                ever_present[k] = bool(ever_present.get(k,False) or v)
            if done or truncated:
                break
        goal = bool(info['goal_reached'])
        clean = bool(goal and not info['contacts'] and not info['dead_vrus'])
        source = dict(package=str(RUNTIME), physics_hash=physics_hash(), obs_schema_hash=c.OBS_SCHEMA_HASH,
            source_hashes={n:sha(RUNTIME/n) for n in ('env.py','actors.py','scene_builder.py','v2_contract.py')},
            environment='streetcraft.env.UrbanStreetEnv', actor_filtering=False, actor_overrides=False,
            reset_options=dict(difficulty=float(difficulty),record_trajectory=True),
            native_max_steps=c.MAX_EPISODE_STEPS, physics_dt=c.PHYSICS_DT, control_substeps=c.SUBSTEPS)
        result = dict(policy=policy,seed=int(seed),difficulty=float(difficulty),parameters=dict(scene=scene),
            provenance=provenance,initial_observation_sha256=initial_hash, initial_state_sha256=initial_state_hash,
            goal=goal,clean_recovered=clean,contacts=info['contacts'],dead_vrus=info['dead_vrus'],npc_contacts=None,
            npc_contacts_limitation='Native full scene has no exhaustive NPC-contact ledger; dead_vrus includes native NPC impacts.',
            harm=float(info['total_harm']),sim_seconds=float(info['time_s']),recovery=None,
            scene='Native learned-compatible Sim v2 full living street; not scripted cinematic v2.1',full_scene=True,
            outcome='clear' if goal else 'contact' if info['contacts'] else 'timeout' if truncated else 'terminated',
            native_termination=dict(terminated=bool(done),truncated=bool(truncated),steps=env.steps),
            actor_presence=dict(initial=initial_presence,ever=ever_present,final={k:bool(v) for k,v in env.actors.present.items()}),
            kid_visible_policy_steps=kid_visible_steps,source_receipt=source)
        env.save_trajectory(archive,dict(controller_provenance=provenance,comparison=result,full_scene=True,
            policy=policy,source_receipt=source))
        result['archive_sha256'] = sha(archive)
        return result
    finally:
        env.close()
        # Break recorder->env cycle immediately in the long-lived live server.
        env.recorder = None

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'.viz/cinema-opener/audit/full-street')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for difficulty in (.55,.85):
        for policy in ('classical','rl','rl_classical','geometry10k'):
            row=collect_full(policy,6000,difficulty,a.out/f'{policy}-6000-d{difficulty:.2f}.npz')
            rows.append(row)
            (a.out/'smoke-results.json').write_text(json.dumps(dict(cases=rows,claim='Matched public seed6000 smoke only; no generalization claim'),indent=2))
            print(json.dumps({k:row[k] for k in ('policy','difficulty','outcome','sim_seconds','kid_visible_policy_steps')}),flush=True)
    for d in (.55,.85):
        batch=[r for r in rows if r['difficulty']==d]
        if len({r['initial_observation_sha256'] for r in batch}) != 1 or len({r['initial_state_sha256'] for r in batch}) != 1:
            raise RuntimeError('Matched reset mismatch')
    print('MATCHED INITIAL OBSERVATIONS AND PHYSICAL STATES VERIFIED',flush=True)
if __name__=='__main__':main()
