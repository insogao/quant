"""Colab worker, launched only by runner.ipynb. Never connects to Colab locally."""
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from .queue_tool import claim,atomic_json

def run(root,workspace):
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('L4 v1 requires a BF16-capable CUDA runtime (A100/L4); no silent precision fallback')
    root=Path(root); workspace=Path(workspace)
    for folder in ['queue','ckpt','results']: (root/folder).mkdir(parents=True,exist_ok=True)
    # Running locks are retained after a runtime crash. User explicitly requeues
    # after verifying no other worker owns them; never steal a live lease.
    while True:
        task=claim(root)
        if task is None: break
        lock,spec=task; job=spec['job']; ckpt=root/'ckpt'/job; result=root/'results'/job
        ckpt.mkdir(parents=True,exist_ok=True); result.mkdir(parents=True,exist_ok=True)
        interrupted=False
        try:
            argv=[x.replace('{ckpt}',str(ckpt)).replace('{results}',str(result)).replace('{workspace}',str(workspace)) for x in spec['argv']]
            # Training writes its atomic last checkpoint directly to Drive every
            # 1200 seconds, including RNG and sampler state; same path resumes.
            with (result/'stdout.log').open('a',encoding='utf8') as log:
                proc=subprocess.run([sys.executable,'-X','utf8',*argv],cwd=workspace,stdout=log,stderr=subprocess.STDOUT,check=False)
            state='done' if proc.returncode==0 else 'failed'
            spec.update(status=state,returncode=proc.returncode,finished_at=time.time())
        except BaseException as exc:
            interrupted=isinstance(exc,(KeyboardInterrupt,SystemExit))
            state='failed'; spec.update(status=state,error=traceback.format_exc())
            (result/'error.log').write_text(spec['error'],encoding='utf8')
        atomic_json(result/'status.json',spec)
        atomic_json(lock,spec); lock.rename(lock.with_name(job+f'.{state}.json'))
        if interrupted: raise KeyboardInterrupt('Worker stopped after recording interrupted task')

