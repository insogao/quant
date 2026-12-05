"""D10: deterministic local L3 retraining; never materializes test targets."""
import gc,itertools,json,os,time,traceback
os.environ.setdefault('POLARS_MAX_THREADS','4')
import numpy as np
import polars as pl
import psutil
from lightgbm import LGBMRegressor,early_stopping,log_evaluation
from ...dataset import CLASSIC,FILTERS,add_filters
from ...ranking_v2 import SEED,sample_rows,cross_rank,daily_ic,impute,matrix
from ...benchmark import split_masks
from ..common import OUT,DATA,CODE,write_json,sha256,attempt
from ..access import public_scan

DEST=CODE/'engineering_v2/results/l3_audit'

def memory_gate():
    while psutil.virtual_memory().available<7*2**30:
        print('L3 waiting for >=7 GiB available',flush=True); time.sleep(15)

def main():
    DEST.mkdir(parents=True,exist_ok=True)
    memory_gate(); start=time.perf_counter()
    cols=list(dict.fromkeys(CLASSIC+['log_amount','rv','date','symbol','day_id','label_end','bars','amount','hold_resid1','hold_resid5']))
    # Only keys cross the 2025 boundary, for split_masks' year-start date.
    boundary=public_scan(OUT/'data/panel.parquet').select('date','day_id','label_end').collect()
    tr,va,_=split_masks(boundary,2025)
    allowed=boundary.filter(pl.col('date').dt.year()<2025)
    tr=tr[:len(allowed)]; va=va[:len(allowed)]
    # Panel is date-major? Do not assume a prefix: map predicates through keys.
    flags=boundary.with_columns(pl.Series('_train',split_masks(boundary,2025)[0]),pl.Series('_valid',split_masks(boundary,2025)[1])).filter(pl.col('date').dt.year()<2025)
    source=public_scan(OUT/'data/panel.parquet').filter(pl.col('date').dt.year()<2025).select(cols).collect()
    assert source.select('date','day_id','label_end').equals(flags.select('date','day_id','label_end'))
    tr=flags['_train'].to_numpy(); va=flags['_valid'].to_numpy(); del boundary,allowed,flags
    days=source['day_id'].to_numpy(); quality=(source['bars'].to_numpy()>=200)&(source['amount'].to_numpy()>0)
    hashes=source.select(pl.struct('date','symbol').hash(seed=SEED)).to_series().to_numpy()
    f=add_filters(source.select('date','symbol','ret1','log_amount','rv'))
    frame=pl.concat([source.select(CLASSIC),f.select(FILTERS)],how='horizontal'); del f
    all_results=[]
    for h in [1,5]:
        done=DEST/f'H{h}.json'
        if done.exists(): all_results.append(json.loads(done.read_text())); continue
        job=f'engineering_v2_D10_H{h}'; attempt('started',job,scope='engineering_hardening',test_access=False,precision='LightGBM CPU native floating point',actual_device='cpu',n_jobs=4)
        raw=source[f'hold_resid{h}'].to_numpy(); eligible=quality&np.isfinite(raw)
        local=sample_rows(days,hashes,tr&(days%2==0)&eligible)
        iv=np.flatnonzero(va&eligible); iv=iv[np.argsort(days[iv],kind='stable')]
        frozen=pl.read_parquet(DATA/f'protocol/2025_H{h}_train.parquet')
        frozen_v=pl.read_parquet(DATA/f'protocol/2025_H{h}_valid.parquet')
        selected=source.select('symbol','date','day_id')[local]; same=selected.equals(frozen)
        assert source.select('symbol','date','day_id')[iv].equals(frozen_v)
        # Train on FROZEN keys even if the platform's original hash differs.
        it=frozen.join(source.select('symbol','date').with_row_index('_i'),on=['symbol','date'],maintain_order='left')['_i'].to_numpy()
        assert len(it)==len(frozen) and np.unique(it).size==len(it)
        target=cross_rank(days,raw,quality)
        xtr=matrix(frame,it); xv=matrix(frame,iv); med=impute(xtr,xv,np.empty((0,xtr.shape[1]),np.float32)); best=None; trials=[]
        for leaves,child in itertools.product([15,63],[200,2000]):
            memory_gate(); t=time.perf_counter()
            model=LGBMRegressor(num_leaves=leaves,min_child_samples=child,n_estimators=300,learning_rate=.05,colsample_bytree=.7,reg_lambda=10.,verbosity=-1,n_jobs=4,random_state=SEED,device_type='cpu',deterministic=True,force_col_wise=True,objective='regression')
            model.fit(xtr,target[it],eval_set=[(xv,target[iv])],eval_metric='l2',callbacks=[early_stopping(30,first_metric_only=True,verbose=False),log_evaluation(0)])
            pred=model.predict(xv); daily=daily_ic(days[iv],pred,raw[iv]); score=float(daily['ic'].mean())
            trials.append(dict(num_leaves=leaves,min_child_samples=child,ic=score,best_iteration=model.best_iteration_,seconds=time.perf_counter()-t))
            if best is None or score>best[0]: best=(score,model,pred,daily)
            print('L3',h,trials[-1],flush=True)
        score,model,pred,daily=best; tree=DEST/f'2025_L3Rank_hold_resid{h}.txt'
        model.booster_.save_model(str(tree)); daily.write_parquet(DEST/f'H{h}_daily_validation_ic.parquet')
        source.select('symbol','date','day_id')[iv].with_columns(pl.Series('prediction',pred.astype(np.float32))).write_parquet(DEST/f'H{h}_validation_predictions.parquet')
        original=OUT/f'models_v2/2025_L3Rank_hold_resid{h}.txt'; recorded={1:.07353,5:.10560}[h]
        result=dict(horizon=h,train_rows=len(it),validation_rows=len(iv),local_hash_keys_equal_frozen=same,frozen_train_sha256=sha256(DATA/f'protocol/2025_H{h}_train.parquet'),validation_ic=score,recorded_validation_ic=recorded,ic_difference=score-recorded,tree_sha256=sha256(tree),original_tree_sha256=sha256(original),tree_identical=sha256(tree)==sha256(original),trials=trials,baseline='local frozen-key retrain',test_access=False)
        write_json(done,result); attempt('completed',job,scope='engineering_hardening',precision='LightGBM CPU native floating point',actual_device='cpu',n_jobs=4,**result); all_results.append(result)
        del xtr,xv,model,best; gc.collect()
    write_json(DEST/'summary.json',dict(results=all_results,seconds=time.perf_counter()-start,polars_version=pl.__version__))

if __name__=='__main__':
    try: main()
    except Exception:
        attempt('failed','engineering_v2_D10',scope='engineering_hardening',error=traceback.format_exc()); raise
