"""Authenticated fixed-input supervision derived from a historical teacher collection."""
from pathlib import Path
import ast
import json
import os
import numpy as np
from streetcraft.bicycle_learning import identity
from streetcraft.bicycle_recovery import observable_bicycle_targets
from streetcraft.exp_graph import file_hash
from streetcraft.target_control import encode_targets

FORMAT = 'bicycle-fixed-state-relabel-v1'
# HARD LIMIT: why: this bounded experiment derives only from the immutable original96 training collection; drop when: a separately reviewed source collection is declared.
SOURCE_SUMMARY_SHA = 'afec4af762d1ea3c9485d57c3d0a8909b765410791faa9764c8d6c8607afcc51'
PRESERVED_ARRAYS = ('observations', 'actions', 'phase')

def old_teacher(source_release):
    source = Path(source_release)/'src/streetcraft/bicycle_recovery.py'
    tree = ast.parse(source.read_text())
    node = next(z for z in tree.body if isinstance(z, ast.FunctionDef) and z.name == 'observable_bicycle_targets')
    namespace = dict(np=np)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), namespace)
    return namespace['observable_bicycle_targets']

def source_contract(source, source_release):
    source, source_release = Path(source), Path(source_release)
    assert file_hash(source/'summary.json') == SOURCE_SUMMARY_SHA
    original = json.loads((source/'summary.json').read_text())
    assert original['status'] == 'complete' and len(original['cases']) == 96
    old, current = original['identity'], identity()
    assert old['collector_sha256'] == current['collector_sha256']
    for key in ['nominal_core', 'obs_schema_hash', 'decoder_contract']:
        assert old[key] == current[key], key
    for name, sha in old['sources'].items():
        assert file_hash(source_release/'src/streetcraft'/name) == sha
        if name not in ['bicycle_learning.py', 'bicycle_recovery.py']:
            assert sha == current['sources'][name], name
    old_text = (source_release/'src/streetcraft/bicycle_recovery.py').read_text()
    new_text = (Path(__file__).parent/'bicycle_recovery.py').read_text()
    assert old_text.split('def observable_bicycle_targets')[0] == new_text.split('def observable_bicycle_targets')[0]
    return original, current

def validate_episode(original, derived, meta, mode='corrected'):
    if mode not in ['original','corrected']:raise ValueError('Unknown authenticated supervision mode')
    assert set(original.files) == set(derived.files)
    assert str(original['metadata_json']) == str(derived['metadata_json'])
    assert json.loads(str(original['metadata_json'])) == meta
    for key in PRESERVED_ARRAYS:
        assert original[key].dtype == derived[key].dtype and np.array_equal(original[key], derived[key]), key
    expected = original['target_actions'] if mode=='original' else np.asarray([encode_targets(*observable_bicycle_targets(x)) for x in original['observations']])
    assert derived['target_actions'].dtype == expected.dtype
    assert np.array_equal(derived['target_actions'], expected), 'Corrected target recomputation failed'
    assert derived['target_actions'].shape == original['target_actions'].shape
    return int(np.any(original['target_actions'] != derived['target_actions'], axis=1).sum())

def create(source, source_release, out, mode='corrected'):
    if mode not in ['original','corrected']:raise ValueError('Unknown authenticated supervision mode')
    source, source_release, out = map(Path, [source, source_release, out])
    assert not out.exists()
    original, current = source_contract(source, source_release)
    previous_teacher = old_teacher(source_release)
    out.mkdir(); (out/'episodes').mkdir()
    (out/'ORIGINAL_COLLECTION_SUMMARY.json').write_bytes((source/'summary.json').read_bytes())
    records = []
    for i, meta in enumerate(original['cases']):
        assert meta['seed'] == 2200+i and meta['difficulty'] == (i+.5)/96.
        path = source/'episodes'/f'{i:03d}.npz'
        target = out/'episodes'/path.name
        with np.load(path, allow_pickle=False) as z:
            assert json.loads(str(z['metadata_json'])) == meta
            assert meta['config']['identity'] == original['identity']
            old_targets = np.asarray([encode_targets(*previous_teacher(x)) for x in z['observations']])
            assert np.array_equal(old_targets, z['target_actions'])
            arrays = {k:z[k].copy() for k in z.files}
            arrays['target_actions'] = z['target_actions'].copy() if mode=='original' else np.asarray([encode_targets(*observable_bicycle_targets(x)) for x in z['observations']])
            pending = target.with_suffix('.pending')
            with pending.open('xb') as f:
                np.savez_compressed(f, **arrays)
            os.replace(pending, target)
            with np.load(target, allow_pickle=False) as derived:
                changed = validate_episode(z, derived, meta, mode)
            records.append(dict(index=i, original_sha256=file_hash(path), derived_sha256=file_hash(target), changed_frames=changed, frames=len(z['observations'])))
    record = dict(format=FORMAT, status='complete', supervision_mode=mode, runtime_identity=current,
                  original_collection_identity=original['identity'], original_summary_sha256=SOURCE_SUMMARY_SHA,
                  producer_script_sha256=file_hash(Path(__file__).parents[2]/'scripts/relabel_bicycle_targets.py'),
                  transformation_module_sha256=file_hash(Path(__file__)), cases=original['cases'], episodes=records,
                  eligibility='Historically clean ORIGINAL executed trajectory; corrected supervision was NOT executed.',
                  phase_semantics='Original sampling strata preserved exactly; not recomputed from corrected supervision.',
                  actions_semantics='Original executed controls preserved exactly; only target_actions is replaced.',
                  supervision_semantics=('Original historical teacher targets retained as matched control.' if mode=='original' else 'Corrected observation-only teacher evaluated on fixed historical inputs; not a newly collected corrected-teacher rollout.'))
    (out/'summary.json').write_text(json.dumps(record, indent=2))
    return record

def load(source, source_release, data):
    source, source_release, data = map(Path, [source, source_release, data])
    original, current = source_contract(source, source_release)
    record = json.loads((data/'summary.json').read_text())
    assert record['format'] == FORMAT and record['status'] == 'complete'
    assert record['supervision_mode'] in ['original','corrected']
    assert record['runtime_identity'] == current
    assert record['original_collection_identity'] == original['identity']
    assert record['original_summary_sha256'] == file_hash(data/'ORIGINAL_COLLECTION_SUMMARY.json') == SOURCE_SUMMARY_SHA
    assert (data/'ORIGINAL_COLLECTION_SUMMARY.json').read_bytes() == (source/'summary.json').read_bytes()
    assert record['cases'] == original['cases'] and len(record['episodes']) == 96
    assert record['producer_script_sha256'] == file_hash(Path(__file__).parents[2]/'scripts/relabel_bicycle_targets.py')
    assert record['transformation_module_sha256'] == file_hash(Path(__file__))
    episodes, provenance = [], []
    for i, (meta, stored) in enumerate(zip(original['cases'], record['episodes'])):
        a, c = source/'episodes'/f'{i:03d}.npz', data/'episodes'/f'{i:03d}.npz'
        assert stored['index'] == i and stored['original_sha256'] == file_hash(a) and stored['derived_sha256'] == file_hash(c)
        with np.load(a, allow_pickle=False) as first, np.load(c, allow_pickle=False) as second:
            changed = validate_episode(first, second, meta, record['supervision_mode'])
            assert changed == stored['changed_frames'] and len(first['observations']) == stored['frames']
            provenance.append(dict(index=i, sha256=file_hash(c), original_sha256=file_hash(a), eligible=meta['clean_recovered'], eligibility='historical_original_rollout'))
            if meta['clean_recovered']:
                episodes.append(dict(x=second['observations'].copy(), y=second['target_actions'].copy(), phase=second['phase'].copy(),
                                     count=['stay','abort','cutin'].index(meta['parameters']['maneuver']), band=min(2,int(3*meta['difficulty']))))
    return episodes, provenance, record
