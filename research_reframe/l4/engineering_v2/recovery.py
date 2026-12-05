"""Immutable recovery artifacts and explicitly approved source-only migrations."""
import json
from pathlib import Path
from ..common import CODE,write_json,sha256
from .identity import RunManifest,verify,digest

def immutable_json(path,value):
    path=Path(path)
    if path.exists():
        if json.loads(path.read_text(encoding='utf8'))!=value: raise ValueError('Existing artifact content differs: '+str(path))
    else: write_json(path,value)
    return value

def immutable_text(path,value):
    path=Path(path)
    if path.exists():
        if path.read_text(encoding='utf8')!=value: raise ValueError('Existing report content differs: '+str(path))
    else:
        with path.open('x',encoding='utf8') as stream: stream.write(value)

def resolve_manifest(current,folder,approval=None):
    path=Path(folder)/'run_manifest.json'
    if not path.exists(): return current
    saved=json.loads(path.read_text());verify(saved,saved['manifest_sha256'])
    if saved['manifest_sha256']==current.digest(): return current
    if approval is None: approval=json.loads((CODE/'stage_F/APPROVED_RECOVERY.json').read_text())
    old=saved['manifest'];new=current.to_dict();job=new['job']
    if approval['resume_manifests'].get(job)!=saved['manifest_sha256']: raise ValueError('Unapproved historical manifest')
    if digest(new['code'])!=approval['source_sha256']: raise ValueError('Recovery source identity mismatch')
    changed={p for p in set(old['code'])|set(new['code']) if old['code'].get(p)!=new['code'].get(p)}
    if not changed.issubset(set(approval['changed_paths'])): raise ValueError('Unapproved code change')
    if {k:v for k,v in old.items() if k!='code'}!={k:v for k,v in new.items() if k!='code'}: raise ValueError('Scientific/data identity changed')
    immutable_json(Path(folder)/'recovery_binding.json',dict(original_manifest_sha256=saved['manifest_sha256'],executing_source_sha256=approval['source_sha256'],changed_paths=sorted(changed),authorization='architect: repair recovery and resume unchanged Stage F'))
    return RunManifest(old)

def completed(spec,mapping,root):
    from .identity import build
    folder=Path(root)/spec['job']
    if not (folder/'done.json').exists(): return False
    pre=spec.get('external_pretrained')
    if spec.get('pretrained'): pre=Path(root)/spec['pretrained']/'best.pt'
    expected=resolve_manifest(build(spec['config'],spec['job'],pre),folder)
    verify(json.loads((folder/'done.json').read_text()),expected)
    # Both checkpoints are part of completion; validate canonical provenance.
    import torch
    for name in ['last.pt','best.pt']:
        state=torch.load(folder/name,map_location='cpu',weights_only=False);verify(state,expected);del state
    return True

def cuda_failure(path):
    text=Path(path).read_text(encoding='utf8',errors='replace')
    return any(s in text for s in ['CUDA error:','torch.AcceleratorError:','device-side assert'])

def reserve_cuda_retry(folder,error):
    folder=Path(folder);path=folder/'cuda_retry_01.json'
    if path.exists() or not (folder/'last.pt').exists(): return False
    write_json(path,dict(error_file=str(error),error_sha256=sha256(error),checkpoint_sha256=sha256(folder/'last.pt'),maximum_automatic_retries=1))
    return True

def check_prior_cuda_failure(folder):
    """A queue restart must not reset the retry budget after a second failure."""
    folder=Path(folder);sessions=sorted(folder.glob('session_*.json'),key=lambda p:p.stat().st_mtime_ns)
    if not sessions: return
    session=json.loads(sessions[-1].read_text());error=Path(session['stderr'])
    if not session['returncode'] or not error.exists() or not cuda_failure(error): return
    retry=folder/'cuda_retry_01.json'
    if retry.exists():
        if json.loads(retry.read_text())['error_file']!=str(error): raise RuntimeError('CUDA failed again after the one permitted checkpoint retry; queue stopped')
    elif not reserve_cuda_retry(folder,error): raise RuntimeError('CUDA recovery requires a committed checkpoint')
