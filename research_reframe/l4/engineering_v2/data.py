import contextlib,gc,json,os,time,hashlib
from pathlib import Path
import numpy as np
import torch
import psutil
from torch.utils.data import Dataset,DataLoader,Sampler,get_worker_info
from ..common import CODE,DATA,sha256,write_json
from ..loading import available_memory,sorted_indices

SHARED=DATA/'engineering_v2/index_arrays'

def array_fingerprint(value):
    value=np.ascontiguousarray(value); h=hashlib.sha256()
    h.update(str(value.dtype).encode()); h.update(str(value.shape).encode()); h.update(memoryview(value).cast('B'))
    return h.hexdigest()

def prepare_arrays(store,root=None):
    root=Path(root or SHARED); root.mkdir(parents=True,exist_ok=True); files={}; content={}; schema={}
    index_sha=sha256(store.path/'index.parquet')
    old=json.loads((root/'manifest.json').read_text()) if (root/'manifest.json').exists() else None
    if old is not None and old['index_sha256']!=index_sha: raise ValueError('Index array source identity mismatch')
    for name,value in [('sid',store.sid.astype(np.int32)),('days',store.days.astype(np.int32)),('lookup',store.lookup),('metadata',store.metadata),('boards',store.boards)]:
        path=root/(name+'.npy'); expected=array_fingerprint(value)
        if not path.exists():
            temp=path.with_name(path.name+'.uncommitted')
            if temp.exists(): temp.rename(temp.with_name(temp.name+f'.retained.{time.time_ns()}'))
            with temp.open('xb') as f: np.save(f,value); f.flush(); os.fsync(f.fileno())
            temp.rename(path)
        actual=np.load(path,mmap_mode='r'); actual_hash=array_fingerprint(actual); actual._mmap.close()
        if actual_hash!=expected: raise ValueError('Index array differs from panel-aligned source: '+name)
        files[path.name]=sha256(path); content[name]=expected; schema[name]=dict(dtype=str(value.dtype),shape=list(value.shape))
    document=dict(version='l4-index-arrays-v1',index_sha256=index_sha,rows=len(store.index),sorting='symbol,date; panel-aligned stock-major rows',files=files,content=content,schema=schema)
    if old is None: write_json(root/'manifest.json',document)
    elif old!=document: raise ValueError('Index array manifest/content mismatch')
    return sha256(root/'manifest.json')

class PackedDataset(Dataset):
    def __init__(self,mean,scale,dtype=None,root=None,arrays_root=None,mask_path=None,nrows=8071541):
        if dtype is None:
            gate=CODE/'engineering_v2/storage_gate.json'
            dtype='float16' if gate.exists() and json.loads(gate.read_text()).get('passed') else 'float32'
        self.mean=np.asarray(mean,np.float32); self.scale=np.asarray(scale,np.float32); self.dtype=dtype
        self.arrays_root=Path(arrays_root or SHARED); self.mask_path=Path(mask_path or DATA/'store/masks.u8'); self.nrows=nrows
        self.root=Path(root or DATA/('store' if dtype=='float32' else 'engineering_v2/store16'))
        manifest=self.arrays_root/'manifest.json'; self.array_manifest_sha256=sha256(manifest) if manifest.exists() else None
        self.opened=False
    def __len__(self): return self.nrows
    def open(self):
        if self.opened: return
        if getattr(self,'array_manifest_sha256',None) is not None:
            if sha256(self.arrays_root/'manifest.json')!=self.array_manifest_sha256: raise ValueError('Worker index manifest changed since dispatch')
        for name in ['sid','days','lookup','metadata','boards']: setattr(self,name,np.load(self.arrays_root/(name+'.npy'),mmap_mode='r'))
        n=len(self.sid); self.x=np.memmap(self.root/('tokens.f32' if self.dtype=='float32' else 'tokens.f16'),dtype=self.dtype,mode='r',shape=(n,17,15,8))
        self.mask=np.memmap(self.mask_path,dtype='uint8',mode='r',shape=(n,17,15)); self.opened=True
        self.read_count=0
    def release_pages(self):
        # Returned tensors own copies. Periodically unmap read-only files so a
        # long epoch cannot turn the worker's working set into the whole store.
        self.read_count+=1
        if self.read_count%32: return
        self.x._mmap.close(); self.mask._mmap.close()
        self.x=np.memmap(self.root/('tokens.f32' if self.dtype=='float32' else 'tokens.f16'),dtype=self.dtype,mode='r',shape=(len(self.sid),17,15,8))
        self.mask=np.memmap(self.mask_path,dtype='uint8',mode='r',shape=(len(self.sid),17,15))
        if getattr(self,'cache_path',None) is not None:
            for name in ['cz','co','cl']: getattr(self,name)._mmap.close()
            self.cache_path=None
    def __getstate__(self):
        return dict(mean=self.mean,scale=self.scale,dtype=self.dtype,root=self.root,arrays_root=self.arrays_root,mask_path=self.mask_path,nrows=self.nrows,array_manifest_sha256=getattr(self,'array_manifest_sha256',None),opened=False)
    def windows(self,rows,k):
        self.open(); days=self.days[rows,None].astype(np.int64)+np.arange(1-k,1)
        ids=self.lookup[self.sid[rows,None],days.clip(0,self.lookup.shape[1]-1)]
        return np.where(days>=0,ids,-1)
    def read(self,rows,k=0):
        self.open(); rows=np.asarray(rows,dtype=np.int64); ids=self.windows(rows,k) if k else rows
        ok=ids>=0; take=ids.clip(0); flat=take.ravel(); order,inverse=sorted_indices(flat)
        x=np.array(self.x[flat[order]],dtype=np.float32)[inverse].reshape(*ids.shape,17,15,8)
        packed=np.array(self.mask[flat[order]])[inverse].reshape(*ids.shape,17,15)
        mask=(packed[...,None]&(1<<np.arange(6,dtype=np.uint8)))!=0; mask &= ok[...,None,None,None]
        x[...,:6]=np.where(mask,(x[...,:6]-self.mean)/self.scale,0); x[...,6:]*=ok[...,None,None,None]
        meta=np.where(ok[...,None],self.metadata[take],0); board=self.boards[self.sid[rows]]
        if k: board=np.broadcast_to(board[:,None],ids.shape).copy()
        result=tuple(torch.from_numpy(np.ascontiguousarray(a)) for a in (x,mask,meta,board))
        self.release_pages(); return result
    def __getitem__(self,request): return self.__getitems__([request])
    def __getitems__(self,requests):
        # PyTorch's vectorized map-style fetch: one sampler item describes a
        # complete logical batch, avoiding per-stock Python __getitem__ loops.
        assert len(requests)==1
        request=requests[0]; start=time.perf_counter()
        if request['kind']=='latent':
            value=self.read_cache(request['rows'],request['cache'],request.get('k',20),request.get('cache_manifest_sha256'))
            return dict(value=value,extra={'target':torch.from_numpy(np.ascontiguousarray(request['target']))},read_seconds=time.perf_counter()-start,worker_pid=os.getpid())
        elif request['kind']=='shared':
            value=self.read(request['rows'])
            extra={name:torch.from_numpy(np.ascontiguousarray(request[name])) for name in ['windows','core','ends','target'] if name in request}
            return dict(value=value,extra=extra,read_seconds=time.perf_counter()-start,worker_pid=os.getpid())
        elif request['kind']=='cache': value=self.read_cache(request['rows'],request['cache'],request.get('k',20),request.get('cache_manifest_sha256'))
        elif request['kind']=='paired': value=self.read(request['daily'])+self.read(request['windows'],20)
        else: value=self.read(request['rows'],request.get('k',0))
        return dict(value=value,read_seconds=time.perf_counter()-start,worker_pid=os.getpid())
    def read_cache(self,rows,path,k=20,expected_manifest=None):
        self.open(); path=Path(path)
        if getattr(self,'cache_path',None)!=path or getattr(self,'cache_identity',None)!=expected_manifest:
            if expected_manifest is not None:
                from .identity import verify
                verify(json.loads((path/'identity.json').read_text()),expected_manifest)
            for name in ['cz','co','cl']:
                if hasattr(self,name): getattr(self,name)._mmap.close()
            self.cz=np.load(path/'z.npy',mmap_mode='r'); self.co=np.load(path/'observed.npy',mmap_mode='r'); self.cl=np.load(path/'lookup.npy',mmap_mode='r'); self.cache_path=path; self.cache_identity=expected_manifest
        ids=self.windows(np.asarray(rows),k); ok=ids>=0; index=self.cl[ids.clip(0)]
        assert np.all(index[ok]>=0), 'Valid row absent from daily cache'
        index=index.clip(0)
        order,inverse=sorted_indices(index.ravel())
        z=np.array(self.cz[index.ravel()[order]],dtype=np.float32)[inverse].reshape(*ids.shape,self.cz.shape[-1])
        result=tuple(torch.from_numpy(np.ascontiguousarray(x)) for x in (z,np.asarray(self.co[index])&ok,ok))
        self.release_pages(); return result

class OrderedBatches(Sampler):
    def __init__(self,requests,start=0): self.requests=requests; self.start=start
    def __iter__(self):
        for request in self.requests[self.start:]: yield [request]
    def __len__(self): return len(self.requests)-self.start

def identity(value): return value
def worker_init(worker_id):
    torch.set_num_threads(1); get_worker_info().dataset.open()

class Reader:
    def __init__(self,dataset,workers=6,prefetch_factor=2,pin_memory=True):
        self.dataset=dataset; self.workers=workers; self.max_active=workers; self.factor=prefetch_factor; self.loader=None; self.iterator=None; self.selected=None; self.adaptations=[]; self.pin_memory=pin_memory
    def worker_memory(self):
        if self.iterator is None: return 0
        total=0
        for worker in getattr(self.iterator,'_workers',[]):
            try: total+=psutil.Process(worker.pid).memory_info().rss
            except psutil.NoSuchProcess: pass
        return total
    def desired_workers(self,requests,cursor):
        if available_memory()<3*2**30: return 0
        from .resources import tree_memory
        memory=tree_memory(); parent_rss=memory['tree_rss']-self.worker_memory()
        selected=0
        active=max(self.selected or 0,1); rss_per_worker=max(self.worker_memory()/active,650*2**20)
        upcoming=requests[cursor:cursor+max(self.workers*self.factor,1)]
        # Bound both worker resident mappings and the parent's prefetched pinned
        # copies. Include room for temporary normalization/collation arrays.
        maximum=max((len(r['rows']) for r in upcoming),default=0)
        latent=bool(upcoming and upcoming[0]['kind'] in ['latent','cache'])
        per_sample=(20*256*4+20*2) if latent else (17*15*38+64)
        queued_per_worker=self.factor*maximum*per_sample
        for candidate in sorted(set([0,2,4,self.workers]),reverse=True):
            projected=candidate*(rss_per_worker+queued_per_worker)
            limit=min(float(os.environ.get('L4_TREE_LIMIT_GIB','12')),12)-1
            if candidate<=self.max_active and projected<=3.75*2**30 and parent_rss+projected<limit*2**30:
                selected=candidate; break
        return selected
    def __enter__(self): return self
    def close(self):
        self.iterator=None; self.loader=None; gc.collect()
    def __exit__(self,*args): self.close()
    def iter(self,requests,start=0):
        cursor=start
        while cursor<len(requests):
            selected=self.desired_workers(requests,cursor)
            if self.loader is None or selected!=self.selected:
                self.close(); generator=torch.Generator().manual_seed(20261128)
                self.sampler=OrderedBatches(requests,cursor)
                kwargs=dict(dataset=self.dataset,batch_sampler=self.sampler,collate_fn=identity,num_workers=selected,pin_memory=self.pin_memory,generator=generator)
                if selected: kwargs.update(worker_init_fn=worker_init,persistent_workers=True,prefetch_factor=self.factor,multiprocessing_context='spawn')
                self.loader=DataLoader(**kwargs); self.selected=selected
            else: self.sampler.requests=requests; self.sampler.start=cursor
            self.iterator=iter(self.loader); rebuild=False
            while cursor<len(requests):
                if selected and (available_memory()<3*2**30 or (cursor%16==0 and self.desired_workers(requests,cursor)<selected)):
                    lowered=self.desired_workers(requests,cursor); self.max_active=min(self.max_active,lowered)
                    self.adaptations.append(dict(cursor=cursor,from_workers=selected,to_workers=lowered,available_bytes=available_memory(),worker_rss=self.worker_memory()))
                    print('LOADER_MEMORY_ADAPT',self.adaptations[-1],flush=True); rebuild=True; break
                if cursor%16==0:
                    from .resources import enforce_tree_limit
                    enforce_tree_limit()
                result=next(self.iterator); cursor+=1; yield result
            if not rebuild: break
            self.close()

@contextlib.contextmanager
def batches(dataset,requests,start=0,workers=6,prefetch_factor=2):
    with Reader(dataset,workers,prefetch_factor) as reader: yield reader.iter(requests,start)

def to_device(batch,device='cuda'): return tuple(t.to(device,non_blocking=True) for t in batch['value'])
