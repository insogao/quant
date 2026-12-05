"""Content identity, verified at entry; hashes never evaluate test targets."""
import json,hashlib
import pyarrow as pa
import pyarrow.parquet as pq
import polars as pl
from ..common import CODE,DATA,OUT,sha256,write_json
from ..access import public_scan

def projection(path,columns,fold):
    frame=public_scan(path).filter(pl.col('date').dt.year()<fold).select(columns).sort(['symbol','date']).collect(engine='streaming')
    h=hashlib.sha256()
    for batch in frame.to_arrow().combine_chunks().to_batches(max_chunksize=65536):
        h.update(batch.serialize().to_pybytes())
    return dict(sha256=h.hexdigest(),rows=len(frame),columns=columns,cutoff_year=fold)

def verify_file(path,expected=None):
    actual=sha256(path)
    if expected is not None and actual!=expected: raise ValueError('Content identity mismatch: '+str(path))
    return actual

def audit(fold=2025,horizon=5):
    panel=OUT/'data/panel.parquet'; base=CODE/('engineering_v2/results/l3_audit' if fold==2025 else f'engineering_v2/results/l3_audit_{fold}')
    if public_scan(panel).select(pl.len()).collect().item()!=pq.ParquetFile(panel).metadata.num_rows:
        raise ValueError('Panel contains sealed dates; refuse whole-file hashing before authorized extraction')
    store=json.loads((DATA/'engineering_v2/store16/manifest.json').read_text())
    files={str(panel):verify_file(panel),str(DATA/'engineering_v2/store16/tokens.f16'):verify_file(DATA/'engineering_v2/store16/tokens.f16',store['output_sha256']),str(DATA/'store/masks.u8'):verify_file(DATA/'store/masks.u8')}
    for path in [base/f'H{horizon}_daily_validation_ic.parquet',base/f'H{horizon}_validation_predictions.parquet',base/f'{fold}_L3Rank_hold_resid{horizon}.txt',base/f'H{horizon}.json',DATA/f'protocol/{fold}_H{horizon}_train.parquet',DATA/f'protocol/{fold}_H{horizon}_valid.parquet']:
        files[str(path)]=verify_file(path)
    baseline=json.loads((base/f'H{horizon}.json').read_text())
    if baseline['frozen_train_sha256']!=files[str(DATA/f'protocol/{fold}_H{horizon}_train.parquet')]: raise ValueError('L3 training key identity mismatch')
    if baseline['horizon']!=horizon or baseline['tree_sha256']!=files[str(base/f'{fold}_L3Rank_hold_resid{horizon}.txt')]: raise ValueError('L3 model/fold provenance mismatch')
    result=dict(version='v1.2',fold=fold,horizon=horizon,files=files,labels=projection(panel,['symbol','date',f'hold_resid{horizon}','bars','amount'],fold),execution=projection(panel,['symbol','date','day_id','open','close','factor'],fold),baseline_key=projection(base/f'H{horizon}_validation_predictions.parquet',['symbol','date'],fold))
    expected_keys=projection(DATA/f'protocol/{fold}_H{horizon}_valid.parquet',['symbol','date'],fold)
    if result['baseline_key']!=expected_keys: raise ValueError('L3 validation keys/fold mismatch')
    path=CODE/f'engineering_v2/results/content_v12_{fold}_H{horizon}.json'
    if path.exists():
        if json.loads(path.read_text())!=result: raise ValueError('Frozen content manifest changed; refusing entry')
    else: write_json(path,result)
    return result

if __name__=='__main__':
    audit(); print('CONTENT_AUDIT_VERIFIED',flush=True)
