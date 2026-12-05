"""Drive desktop sync or manual transfer; this module never makes network requests."""
import argparse
import json
import os
import re
import shutil
import uuid
from datetime import datetime,timezone
from pathlib import Path

def identifier(job):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}',job): raise ValueError('Unsafe job identifier')
    return job

def atomic_json(path,value):
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temp.open('x',encoding='utf8') as f: json.dump(value,f,indent=2); f.flush(); os.fsync(f.fileno())
    os.replace(temp,path)

def enqueue(root,spec):
    root=Path(root); job=identifier(spec['job'])
    if not isinstance(spec.get('argv'),list) or not all(isinstance(x,str) for x in spec['argv']): raise ValueError('argv must be string list')
    queue=root/'queue'; queue.mkdir(parents=True,exist_ok=True)
    if list(queue.glob(job+'.*.json')): raise FileExistsError(job)
    # Exclusive creation of a complete task followed by publication via rename.
    pending=queue/(job+'.pending.json'); staging=queue/(job+'.staging')
    with staging.open('x',encoding='utf8') as f: json.dump(dict(spec,status='pending'),f,indent=2); f.flush(); os.fsync(f.fileno())
    staging.rename(pending); return pending

def claim(root):
    for path in sorted((Path(root)/'queue').glob('*.pending.json')):
        locked=path.with_name(path.name.replace('.pending.json','.running.json'))
        try: path.rename(locked)
        except (FileNotFoundError,FileExistsError): continue
        spec=json.loads(locked.read_text(encoding='utf8')); identifier(spec['job'])
        spec.update(status='running',claimed_at=datetime.now(timezone.utc).isoformat())
        atomic_json(locked,spec); return locked,spec
    return None

def status(root):
    result=[]
    for path in sorted((Path(root)/'queue').glob('*.json')):
        obj=json.loads(path.read_text(encoding='utf8')); result.append(dict(job=obj['job'],status=path.name.split('.')[-2]))
    return result

def collect(root,dest):
    root=Path(root); dest=Path(dest); dest.mkdir(parents=True,exist_ok=True)
    for item in (root/'results').iterdir():
        target=dest/item.name
        if target.exists(): raise FileExistsError(target)
        if item.is_dir(): shutil.copytree(item,target)
        else: shutil.copy2(item,target)

def main():
    a=argparse.ArgumentParser(); a.add_argument('--root',type=Path,default=Path('G:/我的云端硬盘/quant_l4')); sub=a.add_subparsers(dest='cmd',required=True)
    e=sub.add_parser('enqueue'); e.add_argument('json',type=Path)
    sub.add_parser('status'); c=sub.add_parser('collect'); c.add_argument('--dest',type=Path,required=True)
    z=a.parse_args()
    if z.cmd=='enqueue': print(enqueue(z.root,json.loads(z.json.read_text(encoding='utf8'))))
    elif z.cmd=='status': print(json.dumps(status(z.root),indent=2))
    else: collect(z.root,z.dest)

if __name__=='__main__': main()
