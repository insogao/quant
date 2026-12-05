# REBUILD/ARCHIVED PRECISION AUDIT ONLY: requires the deleted FP32 store; not used by Stage F.
import hashlib,json,os,time
import numpy as np
from ..common import DATA,CODE,budget,write_json,sha256

def atomic(path,value):
    temp=path.with_suffix('.atomic')
    with temp.open('w',encoding='utf8') as f: json.dump(value,f); f.flush(); os.fsync(f.fileno())
    os.replace(temp,path)

def main():
    dest=DATA/'engineering_v2/store16'; dest.mkdir(parents=True,exist_ok=True)
    if (dest/'manifest.json').exists(): return
    n=8071541; source=DATA/'store/tokens.f32'; pending=dest/'tokens.f16.incomplete'; progress=dest/'progress.json'
    state=json.loads(progress.read_text()) if progress.exists() else dict(rows=0,max_absolute=[0.]*8,max_relative=[0.]*8,underflow=[0]*8)
    if (dest/'tokens.f16').exists():
        assert state['rows']==n and sha256(dest/'tokens.f16')==state['output_prefix_sha256']
        write_json(dest/'manifest.json',dict(version='engineering_v2',dtype='<f2',rows=n,shape=[n,17,120],source_sha256=state['source_prefix_sha256'],output_sha256=state['output_prefix_sha256'],errors=state,default_training_enabled=False,gate='full validation IC delta <1e-3 required before default switch'))
        return
    budget((n-state['rows'])*17*15*8*2)
    h32=hashlib.sha256(); h16=hashlib.sha256(); start=time.perf_counter()
    # Reconstruct and verify hash state for committed bytes, never trust a partial tail.
    with source.open('rb') as f32,pending.open('r+b' if pending.exists() else 'w+b') as f16:
        committed=state['rows']; remaining=committed*17*15*8*2
        while remaining:
            amount=min(remaining,16<<20); a=f32.read(amount*2); b=f16.read(amount)
            assert len(b)==amount; h32.update(a); h16.update(b); remaining-=amount
        if committed:
            assert h32.hexdigest()==state['source_prefix_sha256'] and h16.hexdigest()==state['output_prefix_sha256']
        f32.seek(committed*17*15*8*4); f16.seek(committed*17*15*8*2)
        for row in range(committed,n,4096):
            size=min(4096,n-row); raw=f32.read(size*17*15*8*4); h32.update(raw)
            x=np.frombuffer(raw,np.float32).reshape(-1,8); y=x.astype(np.float16); z=y.astype(np.float32)
            assert np.isfinite(y).all()
            diff=np.abs(x-z); relative=np.divide(diff,np.abs(x),out=np.zeros_like(diff),where=x!=0)
            state['max_absolute']=np.maximum(state['max_absolute'],diff.max(0)).tolist()
            state['max_relative']=np.maximum(state['max_relative'],relative.max(0)).tolist()
            state['underflow']=(np.array(state['underflow'])+((x!=0)&(y==0)).sum(0)).tolist()
            out=y.tobytes(); f16.write(out); h16.update(out); state['rows']=row+size
            if row%(4096*50)==0 or state['rows']==n:
                f16.flush(); os.fsync(f16.fileno()); state.update(source_prefix_sha256=h32.hexdigest(),output_prefix_sha256=h16.hexdigest())
                atomic(progress,state); print('FLOAT16',state['rows'],n,budget(),flush=True)
    assert pending.stat().st_size==n*17*15*8*2
    pending.rename(dest/'tokens.f16')
    write_json(dest/'manifest.json',dict(version='engineering_v2',dtype='<f2',rows=n,shape=[n,17,120],source_sha256=h32.hexdigest(),output_sha256=h16.hexdigest(),mask_source=str(DATA/'store/masks.u8'),index_source=str(DATA/'store/index.parquet'),errors=state,seconds=time.perf_counter()-start,default_training_enabled=False,gate='full validation IC delta <1e-3 required before default switch'))

if __name__=='__main__': main()
