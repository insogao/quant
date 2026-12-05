"""Freeze keys without loading test targets or test predictions."""
import json
import numpy as np
import polars as pl
from .common import DATA, OUT, CODE, sha256, write_json, budget
from ..benchmark import split_masks
from ..ranking_v2 import sample_rows, SEED

def main():
    dest = DATA / 'protocol'; dest.mkdir(parents=True, exist_ok=True)
    keys = pl.read_parquet(OUT/'data/panel.parquet', columns=['symbol','date','day_id','label_end','bars','amount'])
    rows = []; hashes = {}; missing = []
    for year in range(2022, 2027):
        fold = keys.filter(pl.col('date').dt.year() <= year)
        day = fold['day_id'].to_numpy(); tr, va, te = split_masks(fold, year)
        quality = (fold['bars'].to_numpy() >= 200) & (fold['amount'].to_numpy() > 0)
        kh = fold.select(pl.struct('date','symbol').hash(seed=SEED)).to_series().to_numpy()
        for h in [1,5]:
            # Predicate pushdown ensures no test-year target values are read.
            eligible_keys = (pl.scan_parquet(OUT/'data/panel.parquet')
                .filter(pl.col('date').dt.year() < year)
                .select('symbol','date',pl.col(f'hold_resid{h}').is_finite().fill_null(False).alias('eligible')).collect())
            eligible = fold.select('symbol','date').join(eligible_keys,on=['symbol','date'],how='left',maintain_order='left')['eligible'].fill_null(False).to_numpy() & quality
            it = sample_rows(day, kh, tr & (day%2 == 0) & eligible)
            iv = np.flatnonzero(va & eligible); iv = iv[np.argsort(day[iv],kind='stable')]
            ix = np.flatnonzero(te & quality)
            counts = [len(it),len(iv),len(ix)]
            if (year,h)==(2025,5): assert counts == [490496,1196923,1281647], counts
            for name, idx in [('train',it),('valid',iv),('test',ix)]:
                file = dest/f'{year}_H{h}_{name}.parquet'
                expected = fold.select('symbol','date','day_id')[idx]
                if file.exists(): assert pl.read_parquet(file).equals(expected)
                else: expected.write_parquet(file)
                hashes[file.name] = sha256(file)
            pred = OUT/f'data/v2/predictions/{year}_L3Rank_hold_resid{h}.parquet'
            if pred.exists():
                pk = pl.read_parquet(pred,columns=['symbol','date'])
                assert len(pk)==len(ix) and pk.join(fold.select('symbol','date')[ix],on=['symbol','date'],how='anti').is_empty()
                hashes[str(pred.relative_to(OUT))] = sha256(pred)
            else: missing.append(str(pred.relative_to(OUT)))
            rows.append(dict(year=year,horizon=h,train=counts[0],valid=counts[1],test=counts[2]))
    for p in sorted((OUT/'models_v2').glob('*_L3Rank_*')): hashes[str(p.relative_to(OUT))] = sha256(p)
    write_json(dest/'manifest.json',dict(version='l4_v1',rows=rows,sha256=hashes,missing_baseline_predictions=missing,resources=budget(),test_access='keys/counts only; prediction files hashed as opaque bytes'))
    # Copy prior smoke records verbatim in a nested object; do not inspect metrics.
    src = OUT/'l4_smoke/out/attempts_smoke.jsonl'
    source_hash = sha256(src)
    with (OUT/'research_log/attempts.jsonl').open('a',encoding='utf8') as f:
        for line in src.read_text(encoding='utf8').splitlines():
            f.write(json.dumps(dict(trial_family='l4_v1',scope='smoke',backfilled=True,
                source_sha256=source_hash,read_2025_test_year=True,original=json.loads(line)))+'\n')
    print(json.dumps(rows),flush=True)

if __name__=='__main__': main()
