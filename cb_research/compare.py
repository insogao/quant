"""Compare archived batches or unambiguous input SHA prefixes; never use live mixed data."""
import argparse,json
from pathlib import Path
import pandas as pd
from cb_research.config import OUT


def resolve(value):
    p=Path(value)
    if p.is_dir():return p
    p=OUT/'runs'/value
    if p.is_dir():return p
    matches=[]
    for f in (OUT/'runs').glob('*/metadata.json'):
        info=json.loads(f.read_text())
        if info.get('input_version','').startswith(value): matches.append(f.parent)
    log=OUT.parent/'research_log/attempts.jsonl'
    if log.exists():
        for line in log.read_text().splitlines():
            row=json.loads(line)
            if row.get('input_version','').startswith(value) and row.get('batch'):
                candidate=OUT/'runs'/row['batch']
                if candidate.is_dir() and candidate not in matches:matches.append(candidate)
    if len(matches)!=1: raise ValueError(f'{value}: input version matches {len(matches)} batches; pass exact batch ID')
    return matches[0]


def load(path):
    f=path/'metrics.csv'
    if f.exists():m=pd.read_csv(f)
    else:
        from cb_research.experiments import metrics
        from cb_research.config import SEGMENTS
        rows=[]
        for f in path.glob('*.parquet'):
            d=pd.read_parquet(f)
            if not {'date','ret','turnover','requested','unfilled','cost','nav','stale_value'}.issubset(d):continue
            for seg,(start,end) in SEGMENTS.items():rows.append(dict(strategy=f.stem,segment=seg,**metrics(d[d.date.between(start,end)])))
        m=pd.DataFrame(rows)
    cols=[c for c in ['strategy','segment','annual_return','volatility','sharpe','max_drawdown','turnover','unfilled_ratio'] if c in m]
    cols += [c for c in ['total_return'] if c in m and c not in cols]
    m=m[cols];m=m[m.segment.isin(['ALL','S1','S2','S3'])]
    f=path/'attribution_summary.csv'
    if f.exists():
        a=pd.read_csv(f);a=a[a.method.eq('bs')]
        shares=[c for c in a if c.endswith('_signed_share') or c.endswith('_absolute_share')]
        m=m.merge(a[['strategy','segment',*shares]],on=['strategy','segment'],how='outer')
    for filename in ['premium_split_summary.csv','credit_tail.csv']:
        f=path/filename
        if f.exists():
            extra=pd.read_csv(f);extra=extra[extra.segment.isin(['ALL','S1','S2','S3'])]
            columns=[c for c in extra.select_dtypes(include=['number']).columns if c not in m and c not in ['worst_bond']]
            m=m.merge(extra[['strategy','segment',*columns]],on=['strategy','segment'],how='outer')
    f=path/'revised_dsr.csv'
    if f.exists():
        extra=pd.read_csv(f)
        # DSR is computed for the whole path, so only attach to ALL.
        extra['segment']='ALL'
        columns=['DSR_effective_iid','N_selection','N_eff','DSR_legacy_1876']
        m=m.merge(extra[['strategy','segment',*columns]],on=['strategy','segment'],how='outer')
    f=path/'credit_revision_comparison.csv'
    if f.exists():
        extra=pd.read_csv(f)
        m=m.merge(extra[['strategy','segment','annual_cost','drawdown_improvement']],on=['strategy','segment'],how='outer')
    return m


def compare(old,new):
    a,b=load(old),load(new)
    value_columns=set(a.columns).union(b.columns)-{'strategy','segment'}
    for col in sorted(value_columns):
        if col not in a:a[col]=float('nan')
        if col not in b:b[col]=float('nan')
    z=a.merge(b,on=['strategy','segment'],how='outer',suffixes=('_old','_new'))
    for c in a.columns.intersection(b.columns).difference(['strategy','segment']): z[c+'_difference']=z[c+'_new']-z[c+'_old']
    return z.sort_values(['strategy','segment'])


def compare_diagnostics(old,new):
    """Long-form differences for new non-strategy research diagnostics.

    Never invent zeros when an older batch lacks an event/IC/PBO table.
    """
    tables = {'revised_pbo.csv':['family'], 'a_partial_ic.csv':['segment','horizon'],
              'a_dl_jaccard_summary.csv':['strategy','reference','segment'],
              'median_exclusion.csv':['strategy','reference','sample'],
              'median_cycles.csv':['indicator'],
              'sector_event_summary.csv':['rule','horizon','bucket','segment'],
              'b_ic.csv':['signal','horizon','bucket','segment'],
              'b_partial_ic.csv':['signal','horizon','segment'],
              'd_partial_ic.csv':['signal','horizon','segment'],
              'd_ic.csv':['signal','horizon','bucket','segment'],
              'incremental_metrics.csv':['strategy','reference','segment'],
              'extended_coverage.csv':['segment'],
              'extended_cluster_sensitivity.csv':['sample','strategy'],
              'd_vwap_year.csv':['year'],
              'd_supported_era_metrics.csv':['strategy','sample'],
              'new_dl_comparison.csv':['strategy','reference','segment'],
              'b_quintiles.csv':['signal','horizon','bucket','segment','group'],
              'd_quintiles.csv':['signal','horizon','bucket','segment','group'],
              'new_dl_credit_exposure.csv':['strategy','segment','bond_code','credit_name']}
    rows=[]
    for filename,keys in tables.items():
        frames=[]
        for path in [old,new]:
            f=path/filename
            if f.exists():
                d=pd.read_csv(f)
                values=[c for c in d.select_dtypes(include=['number','bool']) if c not in keys]
                frames.append(d[keys+values].melt(id_vars=keys,var_name='metric',value_name='value'))
            else:frames.append(pd.DataFrame(columns=[*keys,'metric','value']))
        a,b=frames
        if a.empty and b.empty:continue
        z=a.merge(b,on=[*keys,'metric'],how='outer',suffixes=('_old','_new'))
        for row in z.to_dict('records'):
            ov=float(pd.to_numeric(row['value_old'],errors='coerce'));nv=float(pd.to_numeric(row['value_new'],errors='coerce'))
            rows.append(dict(table=filename,key=json.dumps({k:row[k] for k in keys},ensure_ascii=False),
                             metric=row['metric'],old=ov,new=nv,difference=nv-ov))
    return pd.DataFrame(rows,columns=['table','key','metric','old','new','difference'])


def main():
    p=argparse.ArgumentParser();p.add_argument('old');p.add_argument('new');p.add_argument('--output',default=str(OUT/'version_comparison.csv'));a=p.parse_args()
    old,new=resolve(a.old),resolve(a.new);z=compare(old,new);z.to_csv(a.output,index=False)
    diagnostics=compare_diagnostics(old,new)
    diagnostic_path=Path(a.output).with_name(Path(a.output).stem+'_diagnostics.csv')
    diagnostics.to_csv(diagnostic_path,index=False)
    print(z.to_string(index=False));print('Saved',a.output,'and',diagnostic_path)
if __name__=='__main__':main()
