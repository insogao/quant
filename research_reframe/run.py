"""Usage: python -m research_reframe.run [--smoke] [--stage build|fit|report|all]."""
import argparse,json,time
import polars as pl
from .dataset import panel,OUT,disk_check,CLASSIC,FILTERS,TARGETS
from .benchmark import run as fit,summarize,validate_predictions
from .decision import run as decisions
from .reporting import write_report

def main():
    a=argparse.ArgumentParser();a.add_argument('--smoke',action='store_true');a.add_argument('--stage',default='all',choices=['all','build','fit','report']);args=a.parse_args()
    runtime={};path=OUT/'data'/('sample_panel.parquet' if args.smoke else 'panel.parquet')
    if args.stage=='all' and path.exists():
        d=pl.read_parquet(path);runtime['build_cache_reused']=True
    elif args.stage in ['all','build']:
        t=time.perf_counter();d=panel('2026-01' if args.smoke else '2020-01','2026-02' if args.smoke else '2026-09',path);runtime['build_seconds']=time.perf_counter()-t
    else:
        cols=list(dict.fromkeys(CLASSIC+TARGETS+['date','symbol','day_id','label_end','bars','amount','size_group','market_vol','market_amount','log_amount','rv'])) if args.stage=='fit' else None
        d=pl.read_parquet(path,columns=cols)
    pred=OUT/'data'/('smoke_predictions' if args.smoke else 'predictions')
    if args.stage in ['all','fit']:
        t=time.perf_counter();pred=fit(d,smoke=args.smoke)
        if not args.smoke:
            from .ablation import run as control
            control(d)
        runtime['fit_seconds']=time.perf_counter()-t
    if args.stage in ['all','report']:
        t=time.perf_counter()
        rep=OUT/'reports/smoke' if args.smoke else None
        validate_predictions(pred,years=[2026] if args.smoke else None,scope='smoke' if args.smoke else 'full')
        summarize(pred,d,report_dir=rep,ic_path=OUT/'data/smoke_daily_ic.parquet' if args.smoke else None)
        decisions(d,pred,report_dir=rep,daily_path=OUT/'data/smoke_strategy_daily.parquet' if args.smoke else None)
        runtime['evaluation_decision_seconds']=time.perf_counter()-t
        if not args.smoke:
            rp=OUT/'research_log/runtime.json'
            old=json.loads(rp.read_text()) if rp.exists() else {};old.update(runtime);runtime=old
            print(write_report(d,pred,runtime),flush=True)
    rp=OUT/'research_log'/('smoke_runtime.json' if args.smoke else 'runtime.json')
    old=json.loads(rp.read_text()) if rp.exists() else {};old.update(runtime);rp.write_text(json.dumps(old,indent=2));print('RUNTIME',old,'FREE_GIB',disk_check(),flush=True)
if __name__=='__main__':main()
