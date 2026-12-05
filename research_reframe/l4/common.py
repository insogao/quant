import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from ..dataset import OUT, disk_check

ROOT = OUT.parent
DATA = OUT / 'data/l4'
CODE = OUT / 'l4'
VERSION = 'l4_v1.0'

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''): h.update(b)
    return h.hexdigest()

def budget(required=0):
    disk_check()
    free = shutil.disk_usage(ROOT).free
    if free - required < 20 * 2**30:
        raise RuntimeError('Cannot retain 20 GiB disk reserve')
    # Windows working set, checked without an optional dependency.
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        class PMC(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('faults', wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in ['peak_ws','ws','peak_paged','paged','peak_nonpaged','nonpaged','pagefile','peak_pagefile']]
        p = PMC(); p.cb = ctypes.sizeof(p)
        ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(p), p.cb): raise ctypes.WinError()
        rss = p.ws
        if rss > 16 * 2**30: raise MemoryError('RSS exceeded 16 GiB')
    else:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return {'free_gib': free / 2**30, 'rss_gib': rss / 2**30}

def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists(): raise FileExistsError(path)
    temp=path.with_name(path.name+'.uncommitted')
    if temp.exists():
        import time
        temp.rename(temp.with_name(temp.name+f'.abandoned.{time.time_ns()}'))
    with temp.open('x', encoding='utf8') as f:
        json.dump(value, f, indent=2, default=str, allow_nan=False); f.flush(); os.fsync(f.fileno())
    temp.rename(path)

def attempt(status, job, **fields):
    import sys
    scope=fields.pop('scope','engineering_pilot')
    code_hash=hashlib.sha256(''.join(sha256(p) for p in sorted(CODE.rglob('*.py'))).encode()).hexdigest()
    fold=fields.pop('fold',2025)
    seed=fields.pop('seed',20261128)
    precision=fields.pop('precision','BF16 autocast; FP32 parameters/optimizer')
    row = dict(trial_family='l4_v1', scope=scope, status=status,
               job=job, timestamp=datetime.now(timezone.utc).isoformat(),seed=seed,fold=fold,
               code_sha256=code_hash,design_sha256=sha256(OUT/'l4_design/L4_DESIGN_REVIEW.md'),
               data_manifest_sha256=sha256(DATA/'store/manifest.json') if (DATA/'store/manifest.json').exists() else None,
               normalization_sha256=sha256(DATA/f'normalization_{fold}.json') if (DATA/f'normalization_{fold}.json').exists() else None,
               torch_version=str(sys.modules['torch'].__version__) if 'torch' in sys.modules else None,
               gpu=sys.modules['torch'].cuda.get_device_name() if 'torch' in sys.modules and sys.modules['torch'].cuda.is_available() else None,
               precision=precision, **fields)
    with (OUT / 'research_log/attempts.jsonl').open('a', encoding='utf8') as f:
        f.write(json.dumps(row, default=str, allow_nan=False) + '\n')
