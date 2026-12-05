# REBUILD/ARCHIVED PRECISION AUDIT ONLY: requires the deleted FP32 store; not used by Stage F.
"""Validate committed ranges, discard only uncommitted rows, then resume."""
import hashlib,json
import numpy as np
import polars as pl
from .common import DATA,CODE,ROOT,budget,sha256,write_json
from .etl import contexts

def main():
    dest=DATA/'store'; p=contexts(); n=len(p)
    assert pl.read_parquet(dest/'index.parquet').equals(p.select('row','symbol','date','day_id','reference','adv','advvol','action'))
    months=p['date'].dt.strftime('%Y-%m').to_numpy()
    committed={f.stem[6:]:json.loads(f.read_text()) for f in dest.glob('audit_*.json')}
    assert committed and len(committed)<=81
    for ym,a in committed.items():
        assert int((months==ym).sum())==a['stock_days']
        assert max(a['price_relative_error'].values())<1e-6 and a['amount64_vs_panel32_relative']<1e-6
    for fingerprint in dest.glob('input_*.json'):
        record=json.loads(fingerprint.read_text())
        assert sha256(ROOT/(fingerprint.stem[6:]+'.parquet'))==record['sha256']
    x=np.memmap(dest/'tokens.f32',dtype='float32',mode='r+',shape=(n,17,15,8))
    m=np.memmap(dest/'masks.u8',dtype='uint8',mode='r+',shape=(n,17,15))
    digest=hashlib.sha256(); checked=0; discarded=0
    for start in range(0,n,2048):
        end=min(start+2048,n); good=np.isin(months[start:end],list(committed)); ids=np.arange(start,end)
        if good.any():
            v=np.array(x[ids[good]]); mask=np.array(m[ids[good]])
            assert np.isfinite(v).all() and (mask<=63).all()
            assert (v[:,0,1:]==0).all() and (mask[:,0,1:]==0).all()
            # Inverse transformed daily OHLC and amount audit wherever denominators exist.
            local=p[ids[good]]; ref=local['reference'].to_numpy(); adv=local['adv'].to_numpy()
            z=v.reshape(-1,255,8); slots=np.r_[0,np.arange(15,255)]
            for c,j,fun in [('open',0,'first'),('high',1,'max'),('low',2,'min'),('close',3,'last')]:
                a=z[:,slots,j].astype(float); values=ref[:,None]*np.exp(a)
                pred=values[:,0] if fun=='first' else values[:,-1] if fun=='last' else values.max(1) if fun=='max' else values.min(1)
                eligible=np.isfinite(ref)&(ref>0)&(local['bars'].to_numpy()==241)
                assert np.all(np.abs(pred[eligible]/local[c].to_numpy()[eligible]-1)<2e-6)
            amount=np.expm1(z[:,slots,4].astype(float)).sum(1)*adv/240
            eligible=np.isfinite(adv)&(adv>0)
            truth=local['amount'].to_numpy().astype(float)
            assert np.all(np.abs(amount[eligible]-truth[eligible])/np.maximum(truth[eligible],1)<2e-6)
            digest.update(v.tobytes()); digest.update(mask.tobytes()); checked+=len(v)
        dirty=ids[~good]
        if len(dirty): x[dirty]=0; m[dirty]=0; discarded+=len(dirty)
        if start%(2048*100)==0:
            x.flush(); m.flush(); x._mmap.close(); m._mmap.close()
            x=np.memmap(dest/'tokens.f32',dtype='float32',mode='r+',shape=(n,17,15,8)); m=np.memmap(dest/'masks.u8',dtype='uint8',mode='r+',shape=(n,17,15))
            print('RECOVERY',start,n,budget(),flush=True)
    x.flush(); m.flush()
    evidence=CODE/'recovery_evidence.json'
    if evidence.exists():
        import time
        evidence=CODE/f'recovery_evidence_{time.time_ns()}.json'
    write_json(evidence,dict(committed_months=len(committed),validated_rows=checked,uncommitted_rows_zeroed=discarded,committed_token_mask_sha256=digest.hexdigest(),policy='discard uncommitted logical ranges, retain committed ranges; rebuild from original sources'))
    from .stream_etl import main as resume
    resume()

if __name__=='__main__': main()
