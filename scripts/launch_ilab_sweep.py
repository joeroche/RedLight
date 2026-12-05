#!/usr/bin/env python3
"""Quota-first freeze and submission. Invoke with the project venv on the Mac."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile

STORE = Path('runs/exp_graph')
SELF = Path(globals().get('__file__', 'launch_ilab_sweep.py')).resolve()
REMOTE = Path('streetcraft-stage3')
TEMPLATE = 'scripts/rlpd.sbatch'


def output(*args, **kw):
    return subprocess.check_output(args, text=True, **kw).strip()


def capacity(quota, filesystem):
    """Read GNU quota -w block columns (KiB); reject unrecognized or unlimited-only reports."""
    for line in quota.splitlines():
        cols = line.split()
        if len(cols) < 4 or cols[0] != filesystem:
            continue
        used, soft, hard = [int(s.rstrip('*')) for s in cols[1:4]]
        limits = [v for v in (soft, hard) if v > 0]
        if limits:
            return used * 1024, min(limits) * 1024
    raise ValueError(f'No finite block quota found for destination filesystem {filesystem}')


def preflight(required, partition, python, gpu=None):
    quota = output('quota', '-w')  # First remote operation, before staging or allocation.
    home = Path.home()
    df = output('df', '-Pk', str(home)).splitlines()[-1].split()
    used, limit = capacity(quota, df[0])
    available = min(limit-used, int(df[3])*1024)
    if available < required:
        raise ValueError(f'Insufficient quota: {available} bytes available, {required} requested')
    inventory = output('sinfo','-N','-h','-o','%P|%N|%G|%t|%c|%m|%l')
    matches = []
    for line in inventory.splitlines():
        part, host, gres, state, cpus, memory, wall = line.split('|')
        for model in re.findall(r'gpu:([\w.-]+):\d+', gres, re.I):
            if (not gpu or gpu.lower() == model.lower()) and (not partition or partition == part.rstrip('*')):
                matches.append((state != 'idle', part.rstrip('*'), model, host))
    if not matches:
        raise ValueError('No matching typed GPU/partition in sinfo')
    _, part, gpu, _ = min(matches)
    nodes = [output('scontrol','show','node','-o',h) for h in sorted({r[3] for r in matches if r[1] == part})]
    queue = output('squeue','-u',os.environ['USER'],'-o','%i|%P|%j|%T|%R')
    candidates = [python] if python else [str(p/'bin/python') for parent in (home/'.venvs',home/'venvs',
        home/'miniconda3/envs',home/'miniforge3/envs') if parent.is_dir() for p in sorted(parent.iterdir())]
    candidates += [] if python else [sys.executable]
    runtime = None
    inspect = ("import sys,json,torch,numpy,gymnasium,mujoco,stable_baselines3 as sb; "
               "assert sys.version_info >= (3,11) and torch.version.cuda; "
               "print(json.dumps([sb.__version__,mujoco.__version__,gymnasium.__version__,torch.__version__]))")
    for exe in candidates:
        if not Path(exe).is_file():
            continue
        proc = subprocess.run([exe,'-c',inspect], capture_output=True,text=True)
        if proc.returncode == 0:
            runtime = json.loads(proc.stdout)
            break
    if runtime is None:
        raise RuntimeError('No compatible CUDA Torch/SB3/MuJoCo Python found. Supply --python /absolute/venv/bin/python.')
    gpu_usage = output('sinfo','-N','-h','-p',part,'-O','NodeList:80,Gres:150,GresUsed:150')
    return dict(host=socket.gethostname(),gpu_usage=gpu_usage,quota=quota,quota_used=used,quota_limit=limit,available=available,
                required=required,partition=part,gpu=gpu,sinfo=inventory,scontrol=nodes,existing_jobs=queue,
                python=exe,runtime=runtime)


def remote(mode, options):
    if mode == 'preflight':
        return preflight(**options)
    root = Path(options['remote_root']) if options.get('remote_root') else Path.home()/REMOTE/options['release']
    graph = root/'graph'
    if mode == 'install':
        # Inputs are immutable once published. Never replace an existing campaign graph.
        import tarfile
        import fcntl
        root.mkdir(parents=True, exist_ok=True)
        with (root/'.install-lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if (root/'installed').exists():
                return {'root':str(root)}
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                tmp = Path(tmp)
                expected = {'source.tar','source.sha256','demo_bank.npz','nodes.json','rlpd.sbatch','preflight.json'}
                with tarfile.open(fileobj=sys.stdin.buffer, mode='r|') as tar:
                    for member in tar:
                        if member.name not in expected or not member.isfile():
                            raise ValueError('Unexpected staging member')
                        expected.remove(member.name)
                        with (tmp/member.name).open('wb') as dest:
                            shutil.copyfileobj(tar.extractfile(member),dest)
                if expected:
                    raise ValueError('Incomplete staging bundle')
                for name, digest in options['hashes'].items():
                    if hashlib.sha256((tmp/name).read_bytes()).hexdigest() != digest:
                        raise ValueError(f'Staging checksum mismatch: {name}')
                graph.mkdir(exist_ok=True)
                for path in tmp.iterdir():
                    path.replace((graph if path.name in ('nodes.json','demo_bank.npz') else root)/path.name)
                (root/'installed').touch()
        return {'root':str(root)}
    # Execute campaign management with the verified project environment and frozen sources.
    if mode in ('submit','refresh'):
        import tarfile
        with tempfile.TemporaryDirectory() as tmp:
            with tarfile.open(root/'source.tar') as tar:
                for m in tar.getmembers():
                    if m.isfile() and m.name.startswith('src/streetcraft/') and m.name.endswith('.py'):
                        dest = Path(tmp)/m.name
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(tar.extractfile(m).read())
            env = dict(os.environ, PYTHONPATH=str(Path(tmp)/'src'))
            cmd = [options['python'],'-m','streetcraft.ilab',mode,str(root),json.dumps(options)]
            return json.loads(output(*cmd,env=env))
    raise ValueError(mode)


def ssh(mode, options, stream=None):
    # Use the site's normal SSH flow. Never read a credential file or supply a password.
    args = json.dumps(options)
    if stream is None:
        return json.loads(output('ssh','-o','BatchMode=yes','ilab',shlex.join(['python3','-',mode,args]),input=SELF.read_text()))
    # Stream the bundle separately from the trusted bootstrap code.
    code = SELF.read_text()
    return json.loads(output('ssh','-o','BatchMode=yes','ilab',shlex.join(['python3','-c',code,mode,args]),stdin=stream))


def main():
    import tarfile
    from streetcraft.exp_graph import edit, file_hash, read_graph
    from streetcraft.sweep import ARMS
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--partition')
    p.add_argument('--gpu', help='Exact Slurm GPU type; omit to discover available types')
    p.add_argument('--arms-per-gpu', type=int, default=1)
    p.add_argument('--gpus-per-job', type=int, default=1, help='Pack multiple GPUs into one node allocation')
    p.add_argument('--python', help='Existing absolute iLab Python with CUDA Torch and project dependencies')
    p.add_argument('--walltime', default='1-00:00:00')
    p.add_argument('--memory', default='16G')
    p.add_argument('--nodes', '--arms', dest='nodes', nargs='+', default=list(ARMS), help='Prepared graph run IDs')
    p.add_argument('--refresh', action='store_true', help='Pull live lineage and Slurm state without submitting')
    p.add_argument('--remote-root', help='Existing absolute campaign root for read-only refresh')
    p.add_argument('--dry-run', action='store_true', help='Validate the local release without SSH')
    args = p.parse_args()
    if args.remote_root:
        if not args.refresh or not args.python or not Path(args.remote_root).is_absolute():
            p.error('--remote-root requires --refresh, --python, and an absolute path')
        receipt = ssh('refresh', dict(remote_root=args.remote_root, arms=args.nodes, python=args.python))
        STORE.mkdir(parents=True, exist_ok=True)
        (STORE/'overnight-refresh.json').write_text(json.dumps(receipt, indent=2))
        print(json.dumps(receipt['jobs'], indent=2))
        return
    graph = read_graph(STORE)
    arms = list(dict.fromkeys(args.nodes))
    sha = graph[arms[0]]['git_sha']
    bank = graph['demo_96']['bank_hash']
    if file_hash(STORE/'demo_bank.npz') != bank:
        raise ValueError('Frozen bank checksum mismatch')
    release = f'{sha[:12]}-{bank[:12]}-' + hashlib.sha256(json.dumps(
        {k:graph[k]['config'] for k in sorted(arms)},sort_keys=True).encode()).hexdigest()[:10]
    # Include ancestors for new branches; never bundle local smoke weights or historical run directories.
    selection = {}
    for arm in arms:
        row = graph[arm]
        if row['git_sha'] != sha or row['bank_hash'] != bank or row['kind'] not in ('baseline_run','threshold_swap_run'):
            raise ValueError(f'Incompatible sweep arm {arm}')
        key = arm
        while key:
            selection[key] = graph[key]
            key = graph[key]['parent_id']
    if args.arms_per_gpu < 1 or args.gpus_per_job < 1:
        p.error('--arms-per-gpu and --gpus-per-job must be positive')
    opts = dict(release=release, arms=arms, memory=args.memory, walltime=args.walltime,
                arms_per_gpu=args.arms_per_gpu, gpus_per_job=args.gpus_per_job)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        paths = ['pyproject.toml', TEMPLATE, 'scripts/exp_graph.py', 'scripts/build_v2_bank.py',
                 'scripts/verify_v2_witnesses.py', 'scripts/launch_ilab_sweep.py']
        paths += output('git','ls-tree','-r','--name-only',sha,'src/streetcraft').splitlines()
        if any(not re.fullmatch(r'src/streetcraft/(legacy/)?[a-zA-Z_0-9]+\.py', path) or
               re.search('holdout|sealed',path,re.I) for path in paths[6:]):
            raise ValueError('Review new package files before freezing source')
        subprocess.run(['git','archive','--format=tar','-o',str(tmp/'source.tar'),sha,'--',*paths],check=True)
        (tmp/'source.sha256').write_text(file_hash(tmp/'source.tar')+'  source.tar\n')
        (tmp/'rlpd.sbatch').write_bytes(subprocess.check_output(['git','show',f'{sha}:{TEMPLATE}']))
        subprocess.run(['bash','-n',str(tmp/'rlpd.sbatch')],check=True)
        (tmp/'nodes.json').write_text(json.dumps(selection))
        # ASSUMPTION: why: reserve three retained models plus atomic staging and logs per arm;
        # drop when: a larger policy or measured receipt growth changes the estimate.
        measured = max((p.stat().st_size for p in STORE.glob('checkpoints/*/*/model.zip')),default=16*1024**2)
        required = 2*(tmp/'source.tar').stat().st_size + 2*(STORE/'demo_bank.npz').stat().st_size + len(arms)*(4*measured+16*1024**2)
        if args.dry_run:
            print(json.dumps(dict(commit=sha, bank_hash=bank, source_hash=file_hash(tmp/'source.tar'),
                                  arms=arms, reserve_bytes=required, release=release), indent=2))
            return
        pre = ssh('preflight',dict(required=0 if args.refresh else required, partition=args.partition, python=args.python, gpu=args.gpu))
        from importlib.metadata import version
        compatible = [version(pkg) for pkg in ('stable_baselines3', 'mujoco', 'gymnasium')]
        if not args.refresh and pre['runtime'][:3] != compatible:
            raise ValueError(f"Remote SB3/MuJoCo/Gymnasium {pre['runtime'][:3]} differs from frozen {compatible}")
        opts.update(python=pre['python'], partition=pre['partition'], gpu=pre['gpu'])
        if not args.refresh:
            (tmp/'preflight.json').write_text(json.dumps(pre))
            files = list(tmp.iterdir()) + [STORE/'demo_bank.npz']
            bundle = tmp/'bundle.tar'
            with tarfile.open(bundle,'w') as tar:
                for path in files:
                    tar.add(path, arcname=path.name)
            with bundle.open('rb') as stream:
                ssh('install',opts | {'hashes':{p.name:file_hash(p) for p in files}},stream)
        # Always pull any accepted job IDs, including after a partial submission failure.
        try:
            if not args.refresh:
                result = ssh('submit',opts)
                print(json.dumps(result))
        finally:
            receipt = ssh('refresh',opts)
            with edit(STORE) as local:
                for key,row in receipt['nodes'].items():
                    if key in arms or any(key.startswith(arm+'.') for arm in arms):
                        local[key] = row
                        local[key]['ilab'] = dict(host=pre['host'],root=receipt['root'],quota_used=pre['quota_used'],
                                                  quota_limit=pre['quota_limit'],disk_usage=receipt['disk_usage'])
            print(json.dumps(receipt['jobs'],indent=2))


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] in ('install','submit','refresh','preflight'):
        print(json.dumps(remote(sys.argv[1],json.loads(sys.argv[2]))))
    else:
        main()
