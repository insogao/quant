"""Refresh prose/calculated report diagnostics from a completed batch, no new backtest."""
import hashlib,json
from types import SimpleNamespace
import numpy as np
import pandas as pd
from cb_research.config import OUT,ROOT
from cb_research.engine.core import Market
from cb_research.experiments import calibrate
from cb_research.costs import calibrate_costs
from cb_research.reporting import reports
from cb_research.audit import verify_inputs

def main():
    verify_inputs()
    latest=json.loads((OUT/'latest_run.json').read_text());directory=OUT/'runs'/latest['batch']
    p=pd.read_parquet(OUT/'panel.parquet');t=pd.read_parquet(OUT/'terms.parquet');idx=pd.read_parquet(OUT/'index.parquet');v=pd.read_parquet(OUT/'vwap15.parquet')
    dates=pd.DatetimeIndex(idx.trading_date);codes=np.array(sorted(p.bond_code.unique()));slip,cal=calibrate(p,dates,codes,v);costs,cost_table=calibrate_costs(p,dates,codes,v)
    results={}
    for f in directory.glob('*.parquet'):
        name=f.stem
        if name.endswith(('_trades','_positions')):continue
        tr=directory/(name+'_trades.parquet');pos=directory/(name+'_positions.parquet')
        results[name]=(pd.read_parquet(f),pd.read_parquet(tr) if tr.exists() else pd.DataFrame(),pd.read_parquet(pos) if pos.exists() else pd.DataFrame())
    reg=SimpleNamespace(version=latest['input_version'],batch=latest['batch'],code_hash=latest['code_sha256'],dir=directory,result=results,log=ROOT/'research_log'/'attempts.jsonl',market=Market(p,dates,t,v,slip,costs))
    summary=pd.read_csv(OUT/'metrics.csv')
    reports(p,t,idx,v,reg,summary,cost_table)
    from cb_research.revision import revision_report
    revision_report(p,t,idx,v,reg,summary,cal,cost_table)
    (OUT/'report_refresh.json').write_text(json.dumps(dict(batch=latest['batch'],reporting_sha256=hashlib.sha256((ROOT/'reporting.py').read_bytes()).hexdigest(),revision_sha256=hashlib.sha256((ROOT/'revision.py').read_bytes()).hexdigest(),new_backtests=0),indent=2))
if __name__=='__main__':main()
