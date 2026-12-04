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
    gpu_count=opts.get('gpus_per_job',1)
    width=opts.get('arms_per_gpu',1)*gpu_count
    if gpu_count < 1 or width < 1:
        raise ValueError('GPU count and packing width must be positive')
    for offset in range(0,len(opts['arms']),width):
        group=opts['arms'][offset:offset+width]
        with edit(store) as nodes:
            pending=[]
            for arm in group:
                row=nodes[arm]
                if row['slurm_job_id']:
                    accepted[arm]=row['slurm_job_id']
                    continue
                if row['status'] != 'ready_for_ilab':
                    raise ValueError(f'{arm} status={row["status"]}; reconcile before retry')
                if row['bank_hash'] != file_hash(store/'demo_bank.npz'):
                    raise ValueError('Remote bank fingerprint mismatch')
                pending.append(arm)
            if not pending:
                continue
            row=nodes[pending[0]]
            # HARD LIMIT: why: iLab rejects explicit CPU/task requests; drop when: site policy changes.
            args=['sbatch','--partition',opts['partition'],'--gres',f'gpu:{opts["gpu"]}:{gpu_count}',
                  '--mem',opts['memory'],'--time',opts['walltime'],'--job-name',pending[0],
                  '--output',str(root/(pending[0]+'-%j.log'))]
            env=dict(os.environ,STAGE3_ROOT=str(root),STAGE3_PYTHON=opts['python'],STAGE3_REVISION=row['git_sha'] or '')
            template=[str(root/'rlpd.sbatch'),*pending]
            command(*(args+['--test-only']+template),env=env)
            for arm in pending:
                nodes[arm].update(status='submitting',resource_request=args,source_sha256=file_hash(root/'source.tar'),preflight=str(root/'preflight.json'))
        # Persist intent before submission; ambiguous acknowledgements require reconciliation.
        with edit(store) as nodes:
            raw=command(*(args+['--parsable']+template),env=env)
            job=raw.split(';')[0]
            if not job.isdecimal():
                raise RuntimeError(f'Ambiguous sbatch acknowledgement: {raw}')
            for slot,arm in enumerate(pending):
                nodes[arm].update(slurm_job_id=job,status='queued',packed_slot=slot,
                                  gpu_slot=slot%gpu_count,packed_arms=pending)
                accepted[arm]=job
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
            if row['status'] != 'complete' and not row['status'].startswith('stopped_') and evidence['state'].split()[0] in (
                    'FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED','COMPLETED'):
                row.update(status='failed', error='Job ended without a verified final checkpoint')
    return dict(nodes=read_graph(store), jobs=states, root=str(root), disk_usage=command('du','-sk',str(root)))


if __name__ == '__main__':
    mode, root, options = sys.argv[1:]
    print(json.dumps({'submit':submit,'refresh':refresh}[mode](Path(root),json.loads(options))))
