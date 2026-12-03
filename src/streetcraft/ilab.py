"""Remote Slurm submission and reconciliation under the graph's writer lock."""
import json
import os
from pathlib import Path
import subprocess
import sys
from streetcraft.exp_graph import edit, file_hash, read_graph


def command(*args, **kwargs):
    return subprocess.check_output(args, text=True, **kwargs).strip()


def submit(root, opts):
    store = root/'graph'
    accepted = {}
    for arm in opts['arms']:
        with edit(store) as nodes:
            row = nodes[arm]
            if row['slurm_job_id']:
                accepted[arm] = row['slurm_job_id']
                continue
            if row['status'] != 'ready_for_ilab':
                raise ValueError(f'{arm} status={row["status"]}; reconcile before retry')
            if row['bank_hash'] != file_hash(store/'demo_bank.npz'):
                raise ValueError('Remote bank fingerprint mismatch')
            # Reserve one task for each environment worker and one for SAC on a single node.
            args = ['sbatch','--partition',opts['partition'],'--gres',f'gpu:{opts["gpu"]}:1',
                    '--ntasks',str(row['config']['n_envs']+1),'--mem',opts['memory'],'--time',opts['walltime'],
                    '--job-name',arm,'--output',str(root/(arm+'-%j.log'))]
            env = dict(os.environ, STAGE3_ROOT=str(root), STAGE3_PYTHON=opts['python'], STAGE3_REVISION=row['git_sha'] or '')
            template = [str(root/'rlpd.sbatch'),arm]
            command(*(args+['--test-only']+template),env=env)
            row.update(status='submitting', resource_request=args, source_sha256=file_hash(root/'source.tar'),
                       preflight=str(root/'preflight.json'))
        # Persist intent before talking to Slurm. An ambiguous acknowledgement cannot auto-submit twice.
        with edit(store) as nodes:
            row = nodes[arm]
            raw = command(*(args+['--parsable']+template),env=env)
            job = raw.split(';')[0]
            if not job.isdecimal():
                raise RuntimeError(f'Ambiguous sbatch acknowledgement: {raw}')
            row.update(slurm_job_id=job,status='queued')
            accepted[arm] = job
    return accepted


def refresh(root, opts):
    store = root/'graph'
    with edit(store) as nodes:
        jobs = {k:nodes[k]['slurm_job_id'] for k in opts['arms'] if nodes[k]['slurm_job_id']}
        states = {}
        if jobs:
            for line in command('squeue','-h','-u',os.environ['USER'],'-o','%i|%T|%N').splitlines():
                key, state, hosts = line.split('|')
                if key in jobs.values():
                    states[key] = dict(state=state,hosts=hosts)
            missing = set(jobs.values()) - states.keys()
            if missing:
                for line in command('sacct','-n','-X','-P','-j',','.join(sorted(missing)),
                                    '-o','JobIDRaw,State,NodeList').splitlines():
                    key,state,hosts = line.split('|')[:3]
                    states[key] = dict(state=state,hosts=hosts)
        for arm, job in jobs.items():
            evidence = states.get(job, {'state':'unverified','hosts':''})
            row = nodes[arm]
            row['scheduler'] = evidence
            if row['status'] != 'complete' and evidence['state'].split()[0] in (
                    'FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED','COMPLETED'):
                row.update(status='failed', error='Job ended without a verified final checkpoint')
    return dict(nodes=read_graph(store), jobs=states, root=str(root), disk_usage=command('du','-sk',str(root)))


if __name__ == '__main__':
    mode, root, options = sys.argv[1:]
    print(json.dumps({'submit':submit,'refresh':refresh}[mode](Path(root),json.loads(options))))
