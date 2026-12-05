"""Explicitly invoked confirmation. Never run as part of tests or registration."""
import argparse, json, sys, threading, time
from .core import *

def source_files():
    local=list(Path(__file__).parent.glob('*.py'))+[Path(__file__).parent/'PREREG_CONFIRM.md']
    inherited=[OUT/p for p in ['dataset.py','s5/s5a_daily.py','decision.py','decision_v2.py','benchmark.py','s4/s4o_overlay.py','s1/s1_common.py','s1/s1_daily.py','p0/common.py']]
    return sorted(local+inherited)

def fingerprint(): return {str(p.relative_to(ROOT)):digest(p) for p in source_files()}

def claim(path,metadata):
    with path.open('x',encoding='utf8') as f: json.dump(metadata,f,ensure_ascii=False,indent=2,default=str)

def limits():
    import psutil
    proc=psutil.Process()
    def check():
        while True:
            if proc.memory_info().rss>3.7*2**30: os._exit(90)
            total=sum(p.stat().st_size for p in Path(__file__).parent.rglob('*') if p.is_file())
            if total>1.8*2**30: os._exit(91)
            time.sleep(.5)
    threading.Thread(target=check,daemon=True).start()

def portfolios(t,cal,h):
    from research_reframe.decision import performance
    coh=daily(t); navs=np.ones((h,len(cal)))
    for j in range(h):
        v=1.
        for i in range(len(cal)):
            if i>=h and (i-h)%h==j and cal[i-h] in coh.index: v*=1+coh[cal[i-h]]
            navs[j,i]=v
    nav=navs.mean(0); r=np.r_[nav[0]-1,nav[1:]/nav[:-1]-1]
    return performance(r)

def evaluate(x,panel,s4_daily=None):
    t1=s1_select(x.to_pandas()); ev=s5_events(x,panel); t5=trades(ev,3)
    sys5=t5[t5['split']=='systematic']; idi=t5[t5['split']=='idiosyncratic']
    r1=stats(daily(t1)); r5=stats((daily(sys5)-daily(idi)).dropna())
    r4=stats(s4_daily) if s4_daily is not None else stats([])
    rows=[dict(rule='S1-L',**r1),dict(rule='S4-O',**r4),dict(rule='S5 systematic-minus-idiosyncratic',**r5)]
    adj=holm([r['p'] for r in rows])
    for r,p in zip(rows,adj): r.update(holm_p=float(p),confirmed=bool(r['mean'] is not None and r['mean']>0 and p<.05))
    cal=pd.DatetimeIndex(panel['date'].unique().sort().to_list())
    returns=[]
    for name,t,h in [('S1-L',t1,1),('S1 unconditional CB benchmark',trades(x.to_pandas(),1),1),('S5 systematic',sys5,3),('S5 idiosyncratic',idi,3)]:
        returns.append(dict(rule=name,trades=int(np.isfinite(t.net).sum()),trade_mean=float(t.net.mean()) if len(t) else None,daily_mean=stats(daily(t))['mean'],**portfolios(t,cal,h)))
    return rows,returns

def report(rows,returns,sample):
    lines=['# 确认结果','', '| 收益组 | 笔数 | 每笔净均值 | 日均净值 | 年化 | 最大回撤 | 夏普 |','|---|---:|---:|---:|---:|---:|---:|']
    def pct(v): return 'NA' if v is None else f'{v:.4%}'
    for r in returns: lines.append(f"| {r['rule']} | {r['trades']} | {pct(r['trade_mean'])} | {pct(r['daily_mean'])} | {pct(r['annual_return'])} | {pct(r['max_drawdown'])} | {r['sharpe']:.3f} |")
    lines += ['',f'样本：{sample}。成本、阈值和检验均按冻结预登记。','', '| 主检验 | 日数 | 效应 | 95% HAC CI | t | 单侧 p | Holm p | 通过 |','|---|---:|---:|---|---:|---:|---:|---|']
    for r in rows: lines.append(f"| {r['rule']} | {r['days']} | {pct(r['mean'])} | [{pct(r['ci_low'])}, {pct(r['ci_high'])}] | {r['t']} | {r['p']:.6f} | {r['holm_p']:.6f} | {r['confirmed']} |")
    if sample=='historical': lines+=['','S4-O 在 2011–2019 年无法确认，p=1 保留家族位置。日内字段缺失；日频质量代理替代 bars≥200，因此与分钟聚合发现样本存在测量差异。']
    lines+=['','S5 的通过仅确认系统性相对特异性的优势，不代表系统性策略净收益为正。置信区间为未校正双侧95%区间，显著性以 Holm 为准。2015 年停牌和跌停须结合完整性摘要解释，不对缺失收益插值。']
    return '\n'.join(lines)+'\n'

def main():
    p=argparse.ArgumentParser(); p.add_argument('--sample',choices=['historical','holdout'],required=True); a=p.parse_args()
    home=Path(__file__).parent; frozen=json.loads((home/'FREEZE.json').read_text(encoding='utf8'))
    if frozen['sources']!=fingerprint(): raise RuntimeError('Frozen code/protocol changed; confirmation refused')
    audit_path=home/'MODEL_AUDIT.json'
    if digest(audit_path)!=frozen['model_audit_sha256'] or audit_models()!=json.loads(audit_path.read_text(encoding='utf8')):
        raise RuntimeError('Frozen model artifacts changed')
    if a.sample=='holdout':
        from .sealed_interface import read_guarded_bundle
        bundle=read_guarded_bundle(frozen)
        # Adapter intentionally absent until the independent guardian authorizes it.
        x,panel,s4=bundle
    else:
        from .historical import validate_files,build_panel,bond_stock
        source=ROOT/'qdc_daily'; paths=validate_files(source)
        factors=ROOT/'复权因子/all.parquet'
        if not factors.is_file(): raise FileNotFoundError(factors)
    output=OUT/'ideas/CONFIRM_RESULTS.md'
    if output.exists(): raise FileExistsError('Never overwrite existing confirmation report')
    protocol=digest(home/'FREEZE.json')
    claim(home/f'{a.sample}.lock',dict(protocol_sha256=protocol,status='consumed',created_utc=dt.datetime.now(dt.timezone.utc).isoformat()))
    limits()
    run_dir=home/f'run_{a.sample}'; run_dir.mkdir()
    if a.sample=='historical':
        claim(run_dir/'input_hashes.json',{str(f):digest(f) for f in paths+[factors]})
        panel_path,audit=build_panel(source,run_dir/'daily',factors)
        claim(run_dir/'integrity.json',audit)
        x=bond_stock(panel_path)
        panel=pl.scan_parquet(panel_path/'*.parquet').select('date','symbol','ret1','market_ret').collect()
        s4=None
    rows,returns=evaluate(x,panel,s4)
    claim(run_dir/'results.json',dict(tests=rows,returns=returns))
    with output.open('x',encoding='utf8') as f: f.write(report(rows,returns,a.sample))
    print(output)

if __name__=='__main__': main()
