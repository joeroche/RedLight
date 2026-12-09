"""Local POSIX experiment graph. One atomic JSON snapshot is authoritative."""
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

DEFAULT_STORE = Path('runs/exp_graph')
AXES = ('architecture', 'legality', 'harm', 'exploration', 'sim', 'data')
MILESTONES = {400_000: '400k', 750_000: '750k', 1_000_000: '1M'}


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def physics_hash():
    digest = hashlib.sha256()
    for name in ('v2_contract.py', 'config.py', 'scene_builder.py', 'actors.py', 'env.py'):
        digest.update(name.encode())
        digest.update(bytes.fromhex(file_hash(Path(__file__).with_name(name))))
    return digest.hexdigest()


def write_atomic(path, content):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
        try:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(stream.name, path)
        finally:
            Path(stream.name).unlink(missing_ok=True)


def read_graph(root):
    path = Path(root) / 'nodes.json'
    return json.loads(path.read_text()) if path.exists() else {}


def node(nodes, key, parent, kind, axis, hypothesis, config=None, **fields):
    if key in nodes or not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', key):
        raise ValueError(f'Duplicate or invalid node ID: {key}')
    prev = nodes[parent] if parent is not None else {}
    config = deepcopy(prev.get('config', {}) if config is None else config)
    result = dict(node_id=key, parent_id=parent, kind=kind, axis=axis, hypothesis=hypothesis,
                  config=config, delta_from_parent=diff(prev.get('config', {}), config),
                  status='planned', slurm_job_id=None, eval_metrics={}, q_probe={}, checkpoints={},
                  mp4_paths=[], trajectory_paths=[])
    for name in ('git_sha', 'obs_schema_hash', 'inference_hash', 'bank_hash'):
        result[name] = prev.get(name)
    result.update(fields)
    nodes[key] = result
    return result


def diff(before, after):
    return {k: {'before': before.get(k), 'after': after.get(k)} for k in sorted(before.keys() | after.keys())
            if k not in before or k not in after or before[k] != after[k]}


def validate(nodes):
    required = {'axis','hypothesis','delta_from_parent','git_sha','obs_schema_hash','inference_hash',
                'bank_hash','slurm_job_id','status','eval_metrics','q_probe','checkpoints','mp4_paths','trajectory_paths'}
    for key, row in nodes.items():
        if row['node_id'] != key or row['axis'] not in AXES or required - row.keys():
            raise ValueError(f'Invalid node {key}')
        seen = set()
        while key is not None:
            if key in seen or key not in nodes:
                raise ValueError(f'Cycle or unknown parent {key}')
            seen.add(key)
            key = nodes[key]['parent_id']


def markdown(nodes):
    ids = {key: f'n{i}' for i, key in enumerate(sorted(nodes))}
    lines = ['# RedLight experiment lineage', '', '```mermaid', 'flowchart LR']
    for key, row in sorted(nodes.items()):
        lines.append(f'  {ids[key]}["{key}"]')
        if row['parent_id']:
            lines.append(f'  {ids[row["parent_id"]]} --> {ids[key]}')
    lines += ['```', '', 'Clear counts appear in difficulty order. Each fraction includes all evaluated seeds.',
              '', '| Experiment | Status | Step | Difficulty | Val clears | Dev clears | Q mean [min, max] |',
              '|---|---|---|---|---|---|---|']
    for key, row in sorted(nodes.items()):
        if row['kind'] not in ('baseline_run', 'threshold_swap_run', 'smoke_run'):
            continue
        for step, metric in row['eval_metrics'].items() or [('—', {})]:
            bands = sorted(metric.get('val', {}), key=float)
            def counts(split):
                return ', '.join(f'{v["clears"]}/{v["episodes"]}' for b in bands for v in [metric[split][b]]) or '—'
            q = row['q_probe'].get(step)
            probe = f'{q["mean"]:.3f} [{q["min"]:.3f}, {q["max"]:.3f}]' if q else '—'
            lines.append(f'| {key} | {row["status"]} | {step} | {", ".join(bands) or "—"} | '
                         f'{counts("val")} | {counts("dev")} | {probe} |')
    return '\n'.join(lines) + '\n'


@contextmanager
def edit(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        nodes = read_graph(root)
        yield nodes
        validate(nodes)
        payload = json.dumps(nodes, sort_keys=True, indent=2, allow_nan=False)
        report = markdown(nodes)
        write_atomic(root / 'nodes.json', payload + '\n')
        write_atomic(root / 'GRAPH.md', report)
