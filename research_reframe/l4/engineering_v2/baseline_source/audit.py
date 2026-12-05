"""Read-only engineering evidence. No test outcomes, targets, or losses."""
import json
import numpy as np
import polars as pl
import duckdb
from .common import DATA,ROOT,CODE,budget,write_json
from .store import Store

def main():
    sample=Store(DATA/'sample'); idx=sample.index
    con=duckdb.connect(); con.execute("SET memory_limit='1GB'")
    # Select known delisted examples documented by DATA_AUDIT, plus a B-share.
    q=con.execute(f"SELECT symbol,count(*),sum(CASE WHEN volume=0 THEN 1 ELSE 0 END) FROM read_parquet('{(ROOT/'2020.parquet').as_posix()}') WHERE symbol IN ('600297.XSHG','002002.XSHE','002503.XSHE','200002.XSHE') GROUP BY symbol").fetchall()
    report=dict(sample_days=len(idx),cross_year=idx['date'].dt.year().unique().sort().to_list(),
        action_days=idx.filter(pl.col('action')).height,
        sample_zero_volume_valid_bars=int(np.count_nonzero((sample.x[...,7]==0)&(sample.mask[:]!=0))),
        retained_delisted_symbols=idx.filter(pl.col('symbol').is_in(['600297.XSHG','002002.XSHE','002503.XSHE']))['symbol'].unique().sort().to_list(),
        raw_delisted_b_share_zero_trade_examples=q,
        b_share_days_stored=idx.filter(pl.col('symbol').str.starts_with('200')|pl.col('symbol').str.starts_with('900')).height,
        **budget())
    evidence=CODE/'sample_evidence.json'
    if evidence.exists(): assert json.loads(evidence.read_text())['sample_days']==report['sample_days']
    else: write_json(evidence,report)
    print(json.dumps(report),flush=True)
    if (DATA/'store/manifest.json').exists():
        store=Store(); manifests=json.loads((DATA/'store/manifest.json').read_text())
        assert sum(x['stock_days'] for x in manifests['audit'])==8071541
        coverage=[]
        for year in range(2022,2027):
            for h in [1,5]:
                keys=pl.read_parquet(DATA/f'protocol/{year}_H{h}_test.parquet')
                z=keys.join(store.index.select('symbol','date','row'),on=['symbol','date'],how='left')
                assert z['row'].null_count()==0
                for start in range(0,len(z),8192):
                    rows=z['row'].to_numpy()[start:start+8192]; windows=store.windows(rows)
                    assert (windows[:,-1]==rows).all()
                    seen=windows>=0; assert (store.days[windows.clip(0)][seen]<=store.days[rows,None].repeat(20,axis=1)[seen]).all()
                coverage.append(dict(year=year,horizon=h,candidates=len(z),aligned=len(z),missing=0))
        write_json(CODE/'coverage_evidence.json',dict(rows=len(store.index),test_keys_only=coverage,**budget()))

if __name__=='__main__': main()
