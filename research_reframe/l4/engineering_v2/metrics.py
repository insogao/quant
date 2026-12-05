"""Validation-only all/ex-open-limit daily IC and paired HAC against frozen L3."""
import hashlib
from pathlib import Path
import numpy as np
import polars as pl
from ...ranking_v2 import daily_ic
from ...benchmark import hac
from ..grid_metrics import execution_eligibility
from ..common import CODE,write_json,sha256
from .identity import bind,verify,identifier

def summarize(frame):
    x=frame['ic'].drop_nulls().to_numpy(); x=x[np.isfinite(x)]
    if not len(x): raise ValueError('No finite validation daily IC')
    mean=float(x.mean()); t=hac(x,6)
    se=abs(mean/t) if abs(t)>1e-15 else float(x.std()/np.sqrt(len(x)))
    return dict(ic=mean,hac6_t=t,se=se,days=len(x),rows=int(frame['n'].sum()))

class ValidationScorer:
    def __init__(self,store,va,folder,manifest,baseline_dir,fold=2025,horizon=5):
        self.store=store; self.va=va; self.folder=Path(folder); self.manifest=manifest; self.fold=fold; self.horizon=horizon
        self.folder.mkdir(parents=True,exist_ok=True); self.mask=execution_eligibility(va,store,fold)
        base=Path(baseline_dir)
        self.baseline=pl.read_parquet(base/f'H{horizon}_daily_validation_ic.parquet')
        predictions=pl.read_parquet(base/f'H{horizon}_validation_predictions.parquet')
        z=va.select('symbol','date','day_id').join(predictions.select('symbol','date','prediction'),on=['symbol','date'],how='left',maintain_order='left')
        if z['prediction'].null_count(): raise ValueError('L3 validation key alignment mismatch')
        self.baseline_ex=daily_ic(va['day_id'].to_numpy()[self.mask],z['prediction'].to_numpy()[self.mask],va['truth'].to_numpy()[self.mask])
    def committed(self,epoch):
        path=self.folder/f'epoch_{epoch:02d}_daily_ic.parquet'; signature=self.folder/f'epoch_{epoch:02d}_daily_ic.json'
        if not signature.exists(): return None
        import json
        doc=json.loads(signature.read_text()); verify(doc,self.manifest)
        if sha256(path)!=doc['daily_sha256']: raise ValueError('Committed daily IC file is corrupt')
        return doc['metrics']
    def __call__(self,epoch,predictions,metadata=None):
        existing=self.committed(epoch)
        if existing is not None: return existing
        predictions=np.asarray(predictions,np.float32)
        if predictions.shape!=(len(self.va),) or not np.isfinite(predictions).all(): raise ValueError('Missing or nonfinite validation predictions')
        day=self.va['day_id'].to_numpy(); truth=self.va['truth'].to_numpy()
        all_frame=daily_ic(day,predictions,truth); ex_frame=daily_ic(day[self.mask],predictions[self.mask],truth[self.mask])
        path=self.folder/f'epoch_{epoch:02d}_daily_ic.parquet'; signature=self.folder/f'epoch_{epoch:02d}_daily_ic.json'
        combined=pl.concat([all_frame.with_columns(pl.lit('all').alias('scope')),ex_frame.with_columns(pl.lit('ex_open_limit').alias('scope'))])
        if path.exists():
            import time
            path.rename(path.with_name(path.name+f'.uncommitted.{time.time_ns()}'))
        temp=path.with_name(path.name+'.uncommitted')
        if temp.exists():
            import time
            temp.rename(temp.with_name(temp.name+f'.retained.{time.time_ns()}'))
        combined.write_parquet(temp); temp.rename(path)
        result=dict(all=summarize(all_frame),ex_open_limit=summarize(ex_frame),daily_file=str(path),daily_sha256=sha256(path),score=float(all_frame['ic'].mean()))
        for name,new,base in [('all',all_frame,self.baseline),('ex_open_limit',ex_frame,self.baseline_ex)]:
            joined=new.select('day','ic').join(base.select('day',pl.col('ic').alias('baseline_ic')),on='day',how='inner').sort('day')
            if len(joined)!=len(new): raise ValueError('Paired L3 daily calendar mismatch')
            delta=(joined['ic']-joined['baseline_ic']).to_numpy()
            result[name].update(l3_ic=float(joined['baseline_ic'].mean()),delta_ic=float(np.nanmean(delta)),paired_hac6_t=hac(delta,6))
        if metadata: result.update(metadata)
        bind(signature,self.manifest,daily_sha256=sha256(path),epoch=epoch,metrics=result)
        return result
