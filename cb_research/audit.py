"""Verify frozen source bytes and export actionable local missing-data ranges."""
import hashlib,json
import pandas as pd
from cb_research.config import DATA,OUT

def verify_inputs():
    manifest=json.loads((OUT/'input_manifest.json').read_text())
    for row in manifest['files']:
        f=DATA/row['path'];h=hashlib.sha256()
        if not f.exists() or f.stat().st_size!=row['bytes']:raise RuntimeError(f'Frozen input changed: {f}; rebuild panel')
        with f.open('rb') as stream:
            for chunk in iter(lambda:stream.read(4*1024**2),b''):h.update(chunk)
        if h.hexdigest()!=row['sha256']:raise RuntimeError(f'Frozen input SHA256 changed: {f}; rebuild panel')
    (OUT/'input_verification.json').write_text(json.dumps(dict(version=manifest['version'],verified_files=len(manifest['files']),all_hashes_match=True),indent=2))

def export_gaps():
    p=pd.read_parquet(OUT/'panel.parquet');idx=pd.read_parquet(OUT/'index.parquet')
    p[p.has_quote&p.amount_missing].groupby('bond_code').agg(first_date=('trading_date','min'),last_date=('trading_date','max'),missing_days=('trading_date','size')).to_csv(OUT/'data_requests_missing_amount.csv')
    date_order=pd.Series(range(len(idx)),index=idx.trading_date)
    missing=p[~p.has_quote].copy().sort_values(['bond_code','trading_date']);missing['ord']=missing.trading_date.map(date_order)
    missing['block']=missing.groupby('bond_code').ord.diff().ne(1).cumsum()
    spans=missing.groupby(['bond_code','block']).agg(first_date=('trading_date','min'),last_date=('trading_date','max'),missing_days=('trading_date','size')).reset_index().drop(columns='block')
    spans.to_csv(OUT/'missing_quote_spans.csv',index=False)

if __name__=='__main__':
    verify_inputs();export_gaps()
