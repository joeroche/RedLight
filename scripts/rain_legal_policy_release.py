"""Inspectable legal-source release builder and fail-closed native policy loader.

Run in a fresh process: install_source precedes all streetcraft imports. SB3 files
are trusted training artifacts; hashes are checked before deserialization.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import shutil
import os
import subprocess
import tempfile
import sys
from zipfile import ZipFile, BadZipFile

FORMAT = 'redlight-legal-policy-release-v1'
FORMAT_V2 = 'redlight-legal-policy-release-v2'
FORMATS = (FORMAT, FORMAT_V2)
# Actual saved attributes only; BC/transfer updates never count as RL transitions.
INIT_ATTRIBUTES = ('policy_initialization', 'evidence_label', 'actor_initialization', 'actor_transfer_provenance', 'initialization_provenance')
# HARD LIMIT: why: Joseph requires at least PPO400k and SAC/rain200k training; actual counters must stay explicit, including normal rollout rounding; drop when: requirement changes.
BUDGETS = {'ppo':400000, 'sac':200000, 'sac_rain':200000}
TRAINER = 'scripts/train_corrected_v2p1.py'
REVIEW_REGISTRY = Path(__file__).resolve().with_name('rain_legal_source_reviews.json')
# HARD LIMIT: why: factory routing is authorized by exact reviewed bytes; drop when: a new source review replaces this registry.
REVIEW_REGISTRY_SHA256 = '15da56accd0c169d2783247962e736aff767d0ca7980e6ba73e4def60e7a06a0'

def public(path):
    path=Path(path).resolve()
    if any(word in str(path).lower() for word in ('sealed','holdout','legacyseal')) or any(p.isdecimal() and 9000<=int(p)<=9023 for p in path.parts) or any(p in ('runs','checkpoints','pass4','pass5') for p in path.parts):
        raise ValueError('Protected source path rejected')
    return path

def sha(path):
    try:return hashlib.sha256(public(path).read_bytes()).hexdigest()
    except OSError as exc:raise ValueError(f'Missing release artifact: {path}') from exc
def read(path):
    try:return json.loads(public(path).read_text())
    except (OSError,json.JSONDecodeError) as exc:raise ValueError(f'Missing or invalid manifest/metadata: {path}') from exc
def child(root,name):
    target=public(root/name)
    if not target.is_relative_to(root): raise ValueError('Release path escapes root')
    return target

def json_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def registered_source(manifest):
    """Only the explicitly reviewed full manifest can select an alternate factory."""
    if manifest.get('version') != 'legal-stall-source-v1':
        # Alternate-factory code must not fall back to baseline after a version swap.
        if any(n in manifest.get('files',{}) for n in ('scripts/legal_stall_variants.py','scripts/train_legal_stall.py')):
            raise ValueError('Unregistered source manifest for alternate factory')
        return None
    if sha(REVIEW_REGISTRY)!=REVIEW_REGISTRY_SHA256:
        raise ValueError('Reviewed source registry SHA mismatch')
    entries=read(REVIEW_REGISTRY)['sources']
    matches=[(digest,item) for digest,item in entries.items() if item['manifest_json_sha256']==json_sha(manifest)]
    if len(matches)!=1:raise ValueError('Unregistered source manifest for alternate factory')
    digest,item=matches[0]
    if manifest.get('parent_manifest_sha256')!=item['parent_manifest_sha256']:
        raise ValueError('Reviewed source parent SHA mismatch')
    lineage={n:v for n,v in manifest['files'].items() if n.startswith(('src/','assets/'))}
    if len(lineage)!=item['simulation_assets_count'] or json_sha(lineage)!=item['simulation_assets_sha256']:
        raise ValueError('Simulation or asset differs from registered reviewed parent')
    for path,key in ((item['factory']['module'],'module_sha256'),(item['factory']['trainer'],'trainer_sha256')):
        if manifest['files'].get(path)!=item['factory'][key]:raise ValueError('Registered factory/trainer SHA mismatch')
    return digest,item

def factory_binding(manifest,policy):
    if policy not in BUDGETS:raise ValueError('Unknown legal policy')
    registered=registered_source(manifest)
    if registered:
        binding=registered[1]['factory']
        if policy not in binding['policies']:raise ValueError('Policy not authorized for reviewed source factory')
        return binding
    return dict(module=TRAINER,function='factory',policies={'ppo':'unified','sac':'unified','sac_rain':'triage'})

def reviewed_contract(manifest):
    """Accept a reviewed contract directly or through a byte-bound parent.

    A training-only variant must retain every reviewed simulator/asset digest.
    Its new trainer, initialization, and complete manifest remain model-bound.
    """
    registered = registered_source(manifest)
    review = registered[1]['legal_ready'] if registered else manifest.get('legal_ready', {})
    if not review.get('ready'):
        parent = manifest.get('base_source_manifest', {})
        review = parent.get('legal_ready', {})
        if not review.get('ready'):
            raise ValueError('Missing reviewed legal source contract')
        digest = hashlib.sha256(json.dumps(parent, indent=2).encode()).hexdigest()
        if manifest.get('parent_v4_manifest_sha256') != digest:
            raise ValueError('Reviewed parent manifest SHA mismatch')
        for name, expected in parent.get('files', {}).items():
            if name.startswith(('src/', 'assets/')) and manifest.get('files', {}).get(name) != expected:
                raise ValueError('Simulation or asset differs from reviewed parent: '+name)
    # HARD LIMIT: why: the reviewed legality/reward wrappers must match their
    # actual source hashes; drop when: a new reviewed contract replaces these files.
    for name in ('v2p1_unified.py', 'v2p2_triage.py', 'v2p1_legality.py'):
        path = 'src/streetcraft/'+name
        expected = review.get('source_hashes', {}).get(path)
        if not expected or manifest.get('files', {}).get(path) != expected:
            raise ValueError('Reviewed legal wrapper SHA mismatch: '+path)
    return review


def verify_source(root, manifest):
    reviewed_contract(manifest)
    registered=registered_source(manifest)
    if registered and sha(root/'source-manifest.json')!=registered[0]:raise ValueError('Registered source manifest SHA mismatch')
    files=manifest.get('files',{})
    required=['src/streetcraft/'+n for n in ('v2p1_unified.py','v2p2_triage.py','v2p1_legality.py')]+[TRAINER]
    for name in required:
        if name not in files: raise ValueError('Missing source hash: '+name)
    # Verify every shipped source against the original frozen manifest.
    names=[n for n in files if n.startswith('src/') and n.endswith('.py')]+[TRAINER,'scripts/benchmark_ppo_sac_v2p1.py']
    # Include frozen trainer dependencies (for example actor transfer), never the caller's modules.
    names += [n for n in files if n.startswith('scripts/') and n.endswith('.py') and n not in names and n not in ('scripts/check_corrected_training.py','scripts/probe_corrected_v2p1.py')]
    for area in ('src','scripts'):
        for file in (root/area).rglob('*.py'):
            name=file.relative_to(root).as_posix()
            if name not in files:raise ValueError('Unknown training source file: '+name)
            if name not in names:names.append(name)
    for name in names:
        if name not in files or sha(child(root,name))!=files[name]: raise ValueError('Training source hash mismatch: '+name)
    return names

def install_source(root):
    root=public(root); manifest=read(root/'source-manifest.json')
    verify_source(root,manifest)
    for name,module in list(sys.modules.items()):
        if name=='streetcraft' or name.startswith('streetcraft.'):
            location=getattr(module,'__file__',None)
            if location and not Path(location).resolve().is_relative_to(root/'src'):
                raise ValueError('Legal source must load before simulator imports')
    sys.path[:0]=[str(root/'src'),str(root/'scripts')]
    return manifest

def factory(root,policy,record=False):
    root=public(root)
    manifest=install_source(root)
    binding=factory_binding(manifest,policy)
    # Verify before executing the source-bound module, even for direct callers.
    path=child(root,binding['module'])
    if sha(path)!=manifest['files'][binding['module']]:raise ValueError('Training factory source hash mismatch')
    spec=importlib.util.spec_from_file_location('_verified_legal_trainer',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return getattr(module,binding['function'])(binding['policies'][policy],record=record)

def embedded_data(path):
    try:
        with ZipFile(public(path)) as archive:return json.loads(archive.read('data'))
    except (BadZipFile,KeyError,ValueError) as exc:raise ValueError('Invalid SB3 checkpoint data') from exc

def initialization(data):
    result={key:data[key] for key in INIT_ATTRIBUTES if key in data}
    # Saved initialization must be inspectable JSON, not cloudpickle execution.
    if any(isinstance(value,dict) and ':serialized:' in value for value in result.values()):
        raise ValueError('Initialization provenance must be inspectable JSON')
    return result

def inspect_model(path,policy,source,expected_sha,record=False):
    if policy not in BUDGETS:raise ValueError('Unknown legal policy')
    manifest=read(public(source)/'source-manifest.json');verify_source(public(source),manifest)
    if sha(path)!=expected_sha: raise ValueError('Checkpoint SHA mismatch')
    embedded=embedded_data(path)
    # Reject a foreign association before importing simulator code or unpickling.
    if embedded.get('training_source_manifest')!=manifest:raise ValueError('Training source manifest mismatch')
    factory_binding(manifest,policy)
    init=initialization(embedded)
    manifest=install_source(source)
    if sha(path)!=expected_sha: raise ValueError('Checkpoint SHA mismatch')
    from stable_baselines3 import PPO,SAC
    from stable_baselines3.common.buffers import ReplayBuffer
    cls=PPO if policy=='ppo' else SAC
    kwargs={} if policy=='ppo' else dict(custom_objects={'buffer_size':1,'replay_buffer_class':ReplayBuffer,'replay_buffer_kwargs':{}})
    model=cls.load(public(path),device='cpu',**kwargs)
    env=factory(source,policy,record)
    try:
        from stable_baselines3.common.policies import ActorCriticPolicy
        from stable_baselines3.sac.policies import SACPolicy
        if not isinstance(model.policy,ActorCriticPolicy if policy=='ppo' else SACPolicy):raise ValueError('Actual checkpoint algorithm mismatch')
        if getattr(model,'training_source_manifest',None)!=manifest: raise ValueError('Training source manifest mismatch')
        env.assert_compatible(getattr(model,'wrapper_semantics',None))
        if env.observation_space!=model.observation_space or env.action_space!=model.action_space:
            raise ValueError('Observation/action shape mismatch')
        steps=int(model.num_timesteps);updates=int(model._n_updates)
        # HARD LIMIT: why: an RL label requires measured transitions and optimizer updates; drop when: requirement changes.
        if steps<=0 or updates<=0: raise ValueError('Checkpoint lacks actual training updates')
        facts=dict(algorithm='PPO' if policy=='ppo' else 'SAC',arm='direct',steps=steps,actual_transitions=steps,
                   optimizer_updates=updates,optimizer_updates_note='SB3 _n_updates counter',checkpoint_sha256=expected_sha,
                   wrapper_semantics=env.semantics,source_manifest_sha256=sha(Path(source)/'source-manifest.json'))
        if registered_source(manifest):
            facts.update(source_factory_binding=factory_binding(manifest,policy),source_review_registry_sha256=REVIEW_REGISTRY_SHA256)
        for key,value in init.items():
            if getattr(model,key,None)!=value:raise ValueError('Actual initialization provenance mismatch')
        if init:facts['initialization_provenance']=init
        return model,env,facts
    except Exception:
        env.close();raise

def checkpoint_evidence(path):
    path=public(path)
    side=Path(str(path)+'.semantics.json')
    if not side.is_file():side=path.parent/'SMOKE_READY.json'
    evidence=read(side)
    if evidence.get('checkpoint_sha256')!=sha(path):raise ValueError('Checkpoint evidence SHA mismatch')
    return evidence

def verify_embedded(path,facts,manifest):
    # SB3 scalar/source data is JSON: verify without executing pickle at startup.
    data=embedded_data(path)
    if data.get('num_timesteps')!=facts['steps'] or data.get('_n_updates')!=facts['optimizer_updates']:
        raise ValueError('Actual checkpoint counters differ from release metadata')
    if data.get('wrapper_semantics')!=facts['wrapper_semantics']:raise ValueError('Checkpoint reward/wrapper metadata mismatch')
    if data.get('training_source_manifest')!=manifest:raise ValueError('Training source manifest mismatch')
    if initialization(data)!=facts.get('initialization_provenance',{}):raise ValueError('Checkpoint initialization provenance mismatch')


def release_contract(path,allow_intermediate=False):
    path=public(path);data=read(path)
    if data.get('format') not in FORMATS: raise ValueError('A legal-source policy release is required')
    if data.get('stage') not in ('final','TEST/STAGING'): raise ValueError('Invalid release stage')
    if data['stage']!='final' and not allow_intermediate: raise ValueError('TEST/STAGING release requires explicit --allow-intermediate')
    sources={}
    if not data.get('policies'): raise ValueError('Release has no policies')
    if data['stage']=='final' and set(data['policies'])!=set(BUDGETS):raise ValueError('Final release requires PPO, SAC and Rain SAC')
    for key,item in data['policies'].items():
        if key not in BUDGETS: raise ValueError('Unknown legal policy')
        binding=data if data['format']==FORMAT else item
        if not binding.get('source') or not binding.get('source_manifest_sha256'):raise ValueError('Missing policy source association')
        source=child(path.parent,binding['source'])
        manifest=read(source/'source-manifest.json')
        if sha(source/'source-manifest.json')!=binding['source_manifest_sha256']:raise ValueError('Source manifest SHA mismatch')
        verify_source(source,manifest);sources[key]=source
        registered=registered_source(manifest)
        if registered:
            if data.get('source_review_registry_sha256')!=REVIEW_REGISTRY_SHA256 or sha(child(path.parent,'source-review-registry.json'))!=REVIEW_REGISTRY_SHA256:
                raise ValueError('Release source review registry SHA mismatch')
            if item['facts'].get('source_factory_binding')!=factory_binding(manifest,key) or item['facts'].get('source_review_registry_sha256')!=REVIEW_REGISTRY_SHA256:
                raise ValueError('Metadata reviewed source factory mismatch')
        if sha(child(path.parent,item['model']))!=item['checkpoint_sha256']: raise ValueError('Checkpoint SHA mismatch')
        facts=read(child(path.parent,item['metadata']))
        if facts!=item['facts']: raise ValueError('Policy metadata mismatch')
        if facts.get('algorithm')!=('PPO' if key=='ppo' else 'SAC') or facts.get('arm')!='direct':raise ValueError('Policy algorithm/arm mismatch')
        if type(facts.get('steps')) is not int or type(facts.get('optimizer_updates')) is not int or min(facts['steps'],facts['optimizer_updates'])<=0 or facts.get('actual_transitions')!=facts['steps']:raise ValueError('Invalid actual training counters')
        if facts['checkpoint_sha256']!=item['checkpoint_sha256']: raise ValueError('Metadata checkpoint SHA mismatch')
        evidence=read(child(path.parent,item['evidence']))
        if sha(child(path.parent,item['evidence']))!=item['checkpoint_evidence_sha256']:raise ValueError('Checkpoint evidence SHA mismatch')
        if evidence.get('checkpoint_sha256')!=item['checkpoint_sha256']:raise ValueError('Checkpoint evidence SHA mismatch')
        if evidence.get('actual_transitions')!=facts['steps'] or evidence.get('optimizer_updates')!=facts['optimizer_updates']:raise ValueError('Checkpoint evidence counters mismatch')
        if evidence.get('algorithm',facts['algorithm'])!=facts['algorithm']:raise ValueError('Checkpoint evidence algorithm mismatch')
        if 'source_manifest' in evidence and evidence['source_manifest']!=manifest:raise ValueError('Checkpoint evidence source mismatch')
        if 'wrapper_semantics' in evidence and evidence['wrapper_semantics']!=facts['wrapper_semantics']:raise ValueError('Checkpoint evidence reward mismatch')
        verify_embedded(child(path.parent,item['model']),facts,manifest)
        if facts.get('source_manifest_sha256')!=binding['source_manifest_sha256']:raise ValueError('Metadata source manifest SHA mismatch')
        if data['stage']=='final' and facts['steps']<BUDGETS[key]: raise ValueError('Final release budget not reached')
    if data['format']==FORMAT_V2 and data.get('primary_policy') not in sources:raise ValueError('Unknown primary source policy')
    return data,sources

def select_source(data,sources,policy):
    """Classical is an explicit diagnostic on the reviewed primary policy source."""
    key=data.get('primary_policy',next(iter(sources))) if policy=='classical' else policy
    if key not in sources:raise ValueError('Selected algorithm is not released')
    return sources[key]

def release_files(path,allow_intermediate=False):
    """All shipped files, including evidence and initialization facts, bind caches."""
    path=public(path);data,sources=release_contract(path,allow_intermediate)
    files={path}
    if data.get('source_review_registry_sha256'):
        files.add(child(path.parent,'source-review-registry.json'))
    for source in set(sources.values()):
        files.add(source/'source-manifest.json')
        files.update(child(source,n) for n in verify_source(source,read(source/'source-manifest.json')))
    for item in data['policies'].values():
        files.update(child(path.parent,item[k]) for k in ('model','metadata','evidence'))
    return sorted(files)

def load_policy(path,policy,allow_intermediate=False,record=False):
    data,sources=release_contract(path,allow_intermediate)
    source=select_source(data,sources,policy)
    if policy not in data['policies']: raise ValueError('Selected algorithm is not released')
    item=data['policies'][policy]
    model,env,facts=inspect_model(child(public(path).parent,item['model']),policy,source,item['checkpoint_sha256'],record)
    if facts!=item['facts']:
        env.close();raise ValueError('Actual checkpoint counters/source/reward differ from release metadata')
    provenance=dict(facts,kind='checkpoint',release_stage=data['stage'],policy=policy,
                    training_source_manifest=getattr(model,'training_source_manifest'))
    return model,env,provenance

def inspect_fresh(path,policy,source,expected_sha):
    # HARD LIMIT: why: Python caches streetcraft modules globally; drop when: packages gain isolated namespaces.
    with tempfile.TemporaryDirectory(prefix='legal-inspect-') as tmp:
        result=Path(tmp)/'facts.json'
        command=[sys.executable,str(Path(__file__).resolve()),'_inspect',str(public(path)),policy,str(public(source)),expected_sha,str(result)]
        env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        proc=subprocess.run(command,env=env,text=True,capture_output=True)
        if proc.returncode:raise ValueError('Isolated policy inspection failed: '+proc.stderr.strip())
        return read(result)

def build(source,models,out,intermediate=False,sources=None):
    source=public(source);out=public(out)
    if out.exists(): raise ValueError('Release destination already exists; use a new immutable directory')
    overrides=sources or {}
    if set(overrides)-set(models):raise ValueError('Source override requires a selected policy')
    verified={};trees={}
    for policy,path in models.items():
        if policy not in BUDGETS:raise ValueError('Unknown legal policy')
        own=public(overrides.get(policy,source));manifest=read(own/'source-manifest.json')
        names=verify_source(own,manifest);digest=sha(own/'source-manifest.json')
        evidence=checkpoint_evidence(path)
        if evidence.get('algorithm', 'PPO' if policy=='ppo' else 'SAC')!=('PPO' if policy=='ppo' else 'SAC'):raise ValueError('Checkpoint evidence algorithm mismatch')
        # JSON source guard runs before the child can deserialize a checkpoint.
        if embedded_data(path).get('training_source_manifest')!=manifest:raise ValueError('Training source manifest mismatch')
        facts=inspect_fresh(path,policy,own,evidence['checkpoint_sha256'])
        verify_embedded(path,facts,manifest)
        if facts['source_manifest_sha256']!=digest:raise ValueError('Inspected source changed')
        if evidence.get('actual_transitions')!=facts['steps'] or evidence.get('optimizer_updates')!=facts['optimizer_updates']:raise ValueError('Checkpoint evidence counters mismatch')
        if 'source_manifest' in evidence and evidence['source_manifest']!=manifest:raise ValueError('Checkpoint evidence source mismatch')
        if 'wrapper_semantics' in evidence and evidence['wrapper_semantics']!=facts['wrapper_semantics']:raise ValueError('Checkpoint evidence reward mismatch')
        if not intermediate and facts['steps']<BUDGETS[policy]: raise ValueError(f'{policy}: final requires {BUDGETS[policy]} actual transitions; got {facts["steps"]}')
        verified[policy]=(path,facts,evidence,digest)
        trees[digest]=(own,names)
    if not intermediate and set(models)!=set(BUDGETS): raise ValueError('Final release requires PPO, SAC and Rain SAC')
    out.mkdir(parents=True)
    for digest,(own,names) in trees.items():
        prefix=Path('sources')/digest if overrides else Path('source')
        for name in names+['source-manifest.json']:
            target=out/prefix/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(child(own,name),target)
    data=dict(format=FORMAT_V2 if overrides else FORMAT,stage='TEST/STAGING' if intermediate else 'final',policies={})
    if overrides:data['primary_policy']='ppo' if 'ppo' in models else next(iter(models))
    else:data.update(source='source',source_manifest_sha256=next(iter(trees)))
    for policy,(path,facts,evidence,digest) in verified.items():
        destination=out/policy;destination.mkdir();shutil.copyfile(path,destination/'model.zip')
        (destination/'metadata.json').write_text(json.dumps(facts,indent=2))
        (destination/'checkpoint-evidence.json').write_text(json.dumps(evidence,indent=2))
        data['policies'][policy]=dict(evidence=f'{policy}/checkpoint-evidence.json',checkpoint_evidence_sha256=sha(destination/'checkpoint-evidence.json'),model=f'{policy}/model.zip',metadata=f'{policy}/metadata.json',checkpoint_sha256=facts['checkpoint_sha256'],facts=facts)
        if overrides:data['policies'][policy].update(source=f'sources/{digest}',source_manifest_sha256=digest)
    if any(registered_source(read(own/'source-manifest.json')) for own,names in trees.values()):
        shutil.copyfile(REVIEW_REGISTRY,out/'source-review-registry.json')
        data['source_review_registry_sha256']=REVIEW_REGISTRY_SHA256
    (out/'release.json').write_text(json.dumps(data,indent=2))
    release_contract(out/'release.json',intermediate)
    return out/'release.json'

def main():
    if len(sys.argv)>1 and sys.argv[1]=='_inspect':
        _,_,path,policy,source,digest,result=sys.argv
        model,env,facts=inspect_model(path,policy,source,digest)
        env.close();Path(result).write_text(json.dumps(facts,allow_nan=False));return
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    for policy in BUDGETS:
        parser.add_argument('--'+policy.replace('_','-'),type=Path)
        parser.add_argument('--'+policy.replace('_','-')+'-source',type=Path,help='Exact frozen source for this policy; selects v2 release format')
    parser.add_argument('--intermediate',action='store_true',help='Explicit TEST/STAGING; never claims final budgets')
    args=parser.parse_args();models={p:getattr(args,p) for p in BUDGETS if getattr(args,p)}
    if not models:parser.error('At least one actual checkpoint required')
    print(build(args.source,models,args.out,args.intermediate,{p:getattr(args,p+'_source') for p in BUDGETS if getattr(args,p+'_source')}))
if __name__=='__main__':main()
