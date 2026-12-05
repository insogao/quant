"""Ordered bounded CPU prefetch; workers never touch RNG or CUDA tensors."""
import contextlib,ctypes,os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

def worker_initialize():
    # OpenMP ICVs are thread-local: new Python workers otherwise get 32 threads
    # each despite torch.set_num_threads(4) in the training thread. Pin/copy has
    # no reductions and is bitwise unchanged with one OpenMP thread per worker.
    torch.set_num_threads(1)
    if os.name=='nt':
        from pathlib import Path
        path=Path(torch.__file__).parent/'lib/libiomp5md.dll'
        if path.exists():
            lib=ctypes.CDLL(str(path)); lib.omp_set_num_threads.argtypes=[ctypes.c_int]
            lib.omp_set_num_threads(1)

def available_memory():
    if os.name=='nt':
        class Status(ctypes.Structure):
            _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ['total','available','page_total','page_available','virtual_total','virtual_available','extended']]
        s=Status(); s.length=ctypes.sizeof(s)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)): raise ctypes.WinError()
        return s.available
    from pathlib import Path
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'): return int(line.split()[1])*1024
    raise RuntimeError('Cannot read available memory')

def tensors(arrays,pin):
    out=tuple(torch.from_numpy(np.ascontiguousarray(a)) for a in arrays)
    return tuple(t.pin_memory() for t in out) if pin else out

def sorted_indices(flat):
    order=np.argsort(flat,kind='stable')
    inverse=np.empty_like(order); inverse[order]=np.arange(len(order))
    return order,inverse

@contextlib.contextmanager
def prefetch(requests,read,enabled=True,device='cuda',pin=True,workers=4,depth=3):
    """At most depth futures; iterator order is sampler order, not completion order."""
    def transfer(value): return tuple(t.to(device,non_blocking=pin and device=='cuda') for t in value)
    if not enabled:
        yield (transfer(read(r,pin)) for r in requests); return
    executor=ThreadPoolExecutor(max_workers=workers,thread_name_prefix='l4-read',initializer=worker_initialize)
    pending=deque(); source=iter(requests); exhausted=False
    def stream():
        nonlocal exhausted
        while pending or not exhausted:
            limit=1 if available_memory()<3*2**30 else depth
            while len(pending)<limit and not exhausted:
                try: request=next(source)
                except StopIteration: exhausted=True; break
                pending.append(executor.submit(read,request,pin))
            if pending: yield pending.popleft().result()
    def asynchronous():
        source_cpu=stream(); copy_stream=torch.cuda.Stream()
        def preload():
            value=next(source_cpu,None)
            if value is None: return None
            with torch.cuda.stream(copy_stream): return transfer(value)
        upcoming=preload()
        while upcoming is not None:
            current=torch.cuda.current_stream(); current.wait_stream(copy_stream)
            ready=upcoming
            for tensor in ready: tensor.record_stream(current)
            upcoming=preload()
            yield ready
    try:
        yield asynchronous() if device=='cuda' and pin else (transfer(v) for v in stream())
    finally:
        for future in pending: future.cancel()
        executor.shutdown(wait=True,cancel_futures=True)

def cpu_batch(store,rows,window=True,k=20,pin=True):
    rows=np.asarray(rows); ids=store.windows(rows,k) if window else rows
    ok=ids>=0; take=ids.clip(0); flat=take.ravel(); order,inverse=sorted_indices(flat)
    n=len(store.index)
    # Independent maps per read prevent Store.remap from invalidating worker views.
    xm=np.memmap(getattr(store,'token_path',store.path/'tokens.f32'),dtype=getattr(store,'token_dtype','float32'),mode='r',shape=(n,17,15,8))
    mm=np.memmap(store.path/'masks.u8',dtype='uint8',mode='r',shape=(n,17,15))
    try:
        x=np.array(xm[flat[order]],dtype=np.float32)[inverse].reshape(*ids.shape,17,15,8)
        packed=np.array(mm[flat[order]])[inverse].reshape(*ids.shape,17,15)
    finally: xm._mmap.close(); mm._mmap.close()
    mask=(packed[...,None]&(1<<np.arange(6,dtype=np.uint8)))!=0; mask &= ok[...,None,None,None]
    x[...,:6]=np.where(mask,(x[...,:6]-store.mean)/store.scale,0); x[...,6:]*=ok[...,None,None,None]
    meta=np.where(ok[...,None],store.metadata[take],0); own=store.boards[store.sid[rows]]
    board=np.broadcast_to(own[:,None],ids.shape).copy() if window else own
    return tensors((x,mask,meta,board),pin)

def cpu_cached(store,cache,observed,rows,k=20,pin=True):
    ids=store.windows(rows,k); ok=ids>=0; take=ids.clip(0); flat=take.ravel(); order,inverse=sorted_indices(flat)
    mapping=np.memmap(cache.filename,dtype='float32',mode='r',shape=cache.shape)
    try: z=np.array(mapping[flat[order]])[inverse].reshape(*ids.shape,cache.shape[-1])
    finally: mapping._mmap.close()
    return tensors((z,observed[take]&ok,ok),pin)
