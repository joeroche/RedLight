#!/usr/bin/env python3
"""Verify actual legal-source milestones; stage public Cinema without training or remote changes.

plan writes an explicit pending manifest. stage collects only complete products.
render exports staged products. diagnostic uses an actual Linux 64-transition
RainSAC smoke; it is TEST/STAGING evidence, never a delivery movie.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from zipfile import ZipFile, BadZipFile

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import legal_policy_release as legal

BASE = Path('/tmp/streetcraft-exp-sim-v2p1-showcase/.viz/cinema-opener/overnight/adopted-training')
# HARD LIMIT: why: these are the frozen campaign's requested saved milestones;
# drop when: a reviewed campaign changes the checkpoint schedule.
MILESTONES = {'ppo': [25000, 50000, 100000, 150000, 200000, 300000, 400000],
              'sac': [25000, 50000, 100000, 150000, 200000], 'sac_rain': [200000]}
# HARD LIMIT: why: preserve Mac headroom for training; drop when: host allocation changes.
THREAD_ENV = {k: '1' for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')}


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def run(args, capture=False):
    return subprocess.run(['nice', '-n', '10', sys.executable, *map(str, args)],
                          cwd=ROOT, env=dict(os.environ, **THREAD_ENV, PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(ROOT / 'src')), check=True,
                          capture_output=capture, text=capture)


def public_seed(value):
    # HARD LIMIT: why: preserve NumPy's nonnegative seed domain and the sealed
    # confirmatory range; drop when: the simulator seed contract changes.
    if type(value) is not int or value < 0 or 9000 <= value <= 9023:
        raise ValueError('Use a nonnegative public seed outside the sealed range')
    return value


def candidates(root):
    root = legal.public(root)
    for folder, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = [d for d in dirs if not any(x in d.lower() for x in ('sealed', 'holdout', 'legacyseal'))
                   and d not in ('runs', 'checkpoints', 'pass4', 'pass5') and not (Path(folder)/d).is_symlink()]
        for name in sorted(files):
            if name.endswith('.zip') and not (Path(folder)/name).is_symlink():
                yield legal.public(Path(folder) / name)


def identify(path):
    with ZipFile(path) as archive:
        data = json.loads(archive.read('data'))
    # Names only select the expected loader. Actual policy class, source/reward,
    # shapes, SHA and counters are verified by inspect_model in a fresh process.
    if path.name.startswith('ppo'):
        return 'ppo'
    if path.name.startswith('sac'):
        return 'sac_rain' if data.get('wrapper_semantics', {}).get('config', {}).get('rain') else 'sac'
    raise ValueError('Unrecognized campaign checkpoint name')


def verify_one(path, source, policy, result):
    evidence = legal.checkpoint_evidence(path)
    model, env, facts = legal.inspect_model(path, policy, source, evidence['checkpoint_sha256'])
    try:
        if evidence.get('actual_transitions') != facts['steps'] or evidence.get('optimizer_updates') != facts['optimizer_updates']:
            raise ValueError('Checkpoint evidence counters mismatch')
        if evidence.get('algorithm', facts['algorithm']) != facts['algorithm']:
            raise ValueError('Checkpoint evidence algorithm mismatch')
        if 'source_manifest' in evidence and evidence['source_manifest'] != model.training_source_manifest:
            raise ValueError('Checkpoint evidence source mismatch')
        if 'wrapper_semantics' in evidence and evidence['wrapper_semantics'] != env.semantics:
            raise ValueError('Checkpoint evidence reward mismatch')
        write(result, facts)
    finally:
        env.close()


def enumerate_verified(source, inputs, out):
    legal.verify_source(source, legal.read(source / 'source-manifest.json'))
    entries, rejected = [], []
    for i, path in enumerate(candidates(inputs)):
        try:
            policy = identify(path)
            result = out / f'verify-{i}.json'
            run([__file__, '_verify', '--source', source, '--model', path, '--policy', policy, '--result', result], capture=True)
            facts = legal.read(result)
            step_name = re.search(r'_step_(\d+)\.zip$', path.name)
            nominal = int(step_name[1]) if step_name else None
            entries.append(dict(path=str(path), policy=policy, nominal_milestone=nominal, facts=facts,
                                smoke='smoke' in str(path.parent).lower()))
        except (ValueError, OSError, KeyError, BadZipFile, subprocess.CalledProcessError) as error:
            rejected.append(dict(path=str(path), reason=getattr(error, 'stderr', None) or str(error)))
    return entries, rejected


def select(entries, policy, milestone):
    later = [m for m in MILESTONES[policy] if m > milestone]
    upper = min(later) if later else float('inf')
    matches = [e for e in entries if e['policy'] == policy and not e['smoke'] and
               milestone <= e['facts']['steps'] < upper and
               (e['nominal_milestone'] == milestone or
                (milestone == MILESTONES[policy][-1] and Path(e['path']).name.endswith('_final.zip')))]
    return min(matches, key=lambda e: (e['facts']['steps'], e['path'])) if matches else None


def make_plan(source, inputs, entries, rejected, seed):
    selected, missing = {}, []
    for policy, milestones in MILESTONES.items():
        selected[policy] = []
        for milestone in milestones:
            entry = select(entries, policy, milestone)
            if entry:
                selected[policy].append(dict(entry, requested_milestone=milestone))
            else:
                arm = {'ppo':'ppo-unified', 'sac':'sac-unified', 'sac_rain':'sac-rain'}[policy]
                algo = 'ppo' if policy == 'ppo' else 'sac'
                missing.append(dict(policy=policy, milestone=milestone,
                                    expected_path=str(inputs / arm / f'{algo}_step_{milestone:07d}.zip'),
                                    status='pending_actual_checkpoint_and_semantics_evidence'))
    def product(name, policy, required, difficulties, kind):
        chosen = [e for e in selected[policy] if e['requested_milestone'] in required]
        pending = [m for m in required if m not in {e['requested_milestone'] for e in chosen}]
        return dict(name=name, policy=policy, kind=kind, status='pending' if pending else 'inputs_verified',
                    pending_milestones=pending, checkpoints=chosen, seed=seed, difficulties=difficulties)
    products = [product('ppo_ensemble', 'ppo', MILESTONES['ppo'], [.6], 'ensemble'),
                product('sac_ensemble', 'sac', MILESTONES['sac'], [.6], 'ensemble'),
                product('sac_q_fan', 'sac', [200000], [.6], 'q_fan'),
                product('butterfly', 'sac', [200000], [.2, .6, 1.], 'butterfly'),
                product('rain_sac_d1', 'sac_rain', [200000], [1.], 'rain')]
    return dict(format='redlight-legal-cinema-plan-v1', stage='TEST/STAGING', source=str(source), inputs=str(inputs),
                source_manifest_sha256=legal.sha(source/'source-manifest.json'), verified=entries, rejected=rejected,
                missing=missing, products=products,
                delivery=dict(width=1920, height=1080, fps=60, video='h264', pixel_format='yuv420p', audio='aac', faststart=True),
                claims=['Frozen native direct actions; structured perception, not pixels',
                        'Critic Q(s,a) is a value estimate, not calibrated probability',
                        'Selected public encounters; no formal inevitability or learned human-protection claim',
                        'Counterfactual ensemble cars do not collide with one another; coincident paths are visually culled'])


def collect(entry, source, folder, seed, difficulty):
    folder.mkdir(parents=True, exist_ok=False)
    release = legal.build(source, {entry['policy']:Path(entry['path'])}, folder/'release', intermediate=True)
    archive, result = folder/'rollout.npz', folder/'result.json'
    spec = dict(policy=entry['policy'], seed=seed, difficulty=difficulty, mode='unified')
    run([ROOT/'scripts/collect_legal_policy.py', '--release', release, '--spec', json.dumps(spec),
         '--archive', archive, '--result', result, '--allow-intermediate'])
    return dict(archive=str(archive), result=str(result), release=str(release), difficulty=difficulty,
                checkpoint_sha256=entry['facts']['checkpoint_sha256'], actual_steps=entry['facts']['steps'])


def stage(plan, out):
    # Release builder installs frozen modules: collection always runs separately.
    # Build each release in a separate process too, keeping renderer imports local.
    for product in plan['products']:
        if product['status'] != 'inputs_verified':
            continue
        folder = out/product['name']; folder.mkdir()
        product['rollouts'] = []
        for i, entry in enumerate(product['checkpoints']):
            for difficulty in product['difficulties']:
                destination = folder/f'checkpoint-{i}-d{difficulty:g}'
                run([__file__, '_collect', '--source', plan['source'], '--entry', json.dumps(entry),
                     '--out', destination, '--seed', product['seed'], '--difficulty', difficulty])
                product['rollouts'].append(legal.read(destination/'staged.json'))
        product['status'] = 'staged'
        write(out/'manifest.json', plan)


def render_product(product, out, diagnostic=False):
    # Recheck the native factory in a separate process, even for internal entry points.
    for row in product['rollouts']:
        data, sources = legal.release_contract(row['release'], True)
        source = legal.select_source(data, sources, product['policy'])
        item = data['policies'][product['policy']]
        run([__file__, '_verify', '--source', source, '--model', Path(row['release']).parent/item['model'],
             '--policy', product['policy'], '--result', out/'render-verified.json'], capture=True)
    import numpy as np
    from render_showcase import render
    from streetcraft.cinema_v2p1 import Recording
    archives = [Path(row['archive']) for row in product['rollouts']]
    for row in product['rollouts']:
        data, sources = legal.release_contract(row['release'], True)
        source = legal.select_source(data, sources, product['policy'])
        item = data['policies'][product['policy']]
        if item['checkpoint_sha256'] != row['checkpoint_sha256']:
            raise ValueError('Staged checkpoint identity changed')
        with np.load(row['archive'], allow_pickle=False) as z:
            meta = json.loads(str(z['metadata_json']))
            provenance = meta['controller_provenance']
            if any(provenance.get(k) != item['facts'][k] for k in item['facts']):
                raise ValueError('Trajectory provenance differs from verified release')
            if int(z['seed']) != product['seed'] or float(z['difficulty']) != row['difficulty']:
                raise ValueError('Trajectory seed/difficulty mismatch')
        if legal.sha(row['archive']) != legal.read(row['result'])['archive_sha256']:
            raise ValueError('Staged trajectory SHA mismatch')
    output = out/(product['name']+'.mp4')
    label = 'TEST/STAGING / 64-TRANSITION LINUX SMOKE / NOT DELIVERY' if diagnostic else None
    if product['kind'] == 'ensemble':
        import shutil
        from render_rl_ensemble import render_ensemble
        ghost_dir=out/(product['name']+'-ghosts'); ghost_dir.mkdir()
        for row in product['rollouts']:
            shutil.copyfile(row['archive'], ghost_dir/f"actual-{row['actual_steps']}.npz")
        hero=max(archives, key=lambda p: float(Recording(p,False).time_hi[-1]))
        result=render_ensemble(hero,ghost_dir,output,title_pill=product['policy'].upper()+' / ACTUAL CHECKPOINTS',
                               subtitle_pill=f"PUBLIC {product['seed']} / d=0.6 / NONCOLLIDING COUNTERFACTUAL REPLAYS")
    else:
        model=None
        if product['kind']=='q_fan' or diagnostic:
            from stable_baselines3 import SAC
            from stable_baselines3.common.buffers import ReplayBuffer
            data,_=legal.release_contract(product['rollouts'][0]['release'], True)
            item=data['policies'][product['policy']]
            path=Path(product['rollouts'][0]['release']).parent/item['model']
            model=SAC.load(path,device='cpu',custom_objects={'buffer_size':1,'replay_buffer_class':ReplayBuffer,'replay_buffer_kwargs':{}})
        labels=[label or (f"{product['policy'].upper()} {r['actual_steps']:,} ACTUAL STEPS\nPUBLIC {product['seed']} / d={r['difficulty']:g}"
                            if len(archives)>1 else f"{product['policy'].upper()} / {r['actual_steps']:,} ACTUAL STEPS / PUBLIC {product['seed']} / d={r['difficulty']:g}")
                for r in product['rollouts']]
        result=render(archives,output,[product['policy']]*len(archives),camera='technical' if product['kind']=='q_fan' else 'chase',
                      pane_labels=labels,q_model=model,show_difficulty=True,max_seconds=.4 if diagnostic else None)
    result.update(stage='TEST/STAGING' if diagnostic else 'rendered_pending_review',output=str(output))
    write(output.with_suffix('.json'),result)
    from export_cinema_contact_pngs import export
    write(output.with_suffix('.contact.json'), export(output, output.with_suffix('.contact.png')))
    from verify_cinema_exports import verify
    verified = verify(output, out)
    if not verified['delivery_contract_pass']:
        raise ValueError('Rendered movie fails delivery stream/decode contract')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['plan','stage','render','diagnostic','_verify','_collect','_render'])
    p.add_argument('--source',type=Path,default=BASE/'legal-source-v4')
    p.add_argument('--inputs',type=Path,default=BASE/'legal-v4')
    p.add_argument('--out',type=Path)
    p.add_argument('--seed',type=int,default=6001)
    p.add_argument('--model',type=Path);p.add_argument('--policy',choices=list(MILESTONES));p.add_argument('--result',type=Path)
    p.add_argument('--entry');p.add_argument('--difficulty',type=float);p.add_argument('--product')
    args=p.parse_args(); public_seed(args.seed)
    args.source=legal.public(args.source); args.inputs=legal.public(args.inputs)
    if args.action=='_verify':
        verify_one(args.model,args.source,args.policy,args.result);return
    if args.out is None:p.error('--out required')
    args.out=legal.public(args.out)
    if args.action=='_collect':
        row=collect(json.loads(args.entry),args.source,args.out,args.seed,args.difficulty)
        write(args.out/'staged.json',row);return
    if args.action=='_render':
        import fcntl
        lock_path=ROOT/'.viz/cinema-legal/renderer.lock';lock_path.parent.mkdir(parents=True,exist_ok=True)
        with lock_path.open('a') as lock:
            # HARD LIMIT: why: this Mac is allocated one renderer; drop when: host allocation changes.
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:raise ValueError('Another legal Cinema renderer is active')
            render_product(json.loads(args.product),args.out,diagnostic=args.difficulty== -1)
        return
    if args.action=='render':
        plan=legal.read(args.out/'manifest.json')
        if legal.sha(Path(plan['source'])/'source-manifest.json')!=plan['source_manifest_sha256']:
            raise ValueError('Source manifest changed')
        for product in plan['products']:
            if product['status']=='staged':
                run([__file__,'_render','--out',args.out,'--product',json.dumps(product)])
                product['status']='rendered_pending_review';write(args.out/'manifest.json',plan)
        return
    args.out.mkdir(parents=True,exist_ok=False)
    if args.action=='diagnostic':
        model=args.inputs/'remote-smoke-triage-sac/sac.zip';result=args.out/'verified-smoke.json'
        run([__file__,'_verify','--source',args.source,'--model',model,'--policy','sac_rain','--result',result])
        facts=legal.read(result)
        if facts['steps']!=64:raise ValueError('Diagnostic requires the actual 64-transition Linux smoke')
        entry=dict(path=str(model),policy='sac_rain',facts=facts)
        destination=args.out/'actual-smoke'
        run([__file__,'_collect','--source',args.source,'--entry',json.dumps(entry),'--out',destination,'--seed',args.seed,'--difficulty','1'])
        product=dict(name='diagnostic_linux64_rain',policy='sac_rain',kind='rain',seed=args.seed,
                     rollouts=[legal.read(destination/'staged.json')])
        run([__file__,'_render','--out',args.out,'--product',json.dumps(product),'--difficulty','-1'])
        write(args.out/'diagnostic.json',dict(stage='TEST/STAGING',not_delivery=True,product=product));return
    entries,rejected=enumerate_verified(args.source,args.inputs,args.out)
    plan=make_plan(args.source,args.inputs,entries,rejected,args.seed);write(args.out/'manifest.json',plan)
    if args.action=='stage':stage(plan,args.out)
    print(json.dumps(dict(manifest=str(args.out/'manifest.json'),verified=len(entries),rejected=len(rejected),pending=len(plan['missing']))))

if __name__=='__main__':main()
