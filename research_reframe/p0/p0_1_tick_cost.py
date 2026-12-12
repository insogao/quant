"""P0-1: half-spread = max(5bp, 0.5 tick / price) re-accounting of the V2 L3Rank H5 main strategy."""
from common import *
import types, gc
import numpy as np, pandas as pd
from research_reframe import decision_v2 as orig
from research_reframe.decision_v2 import Policy, prepare_market, segment_summary
from research_reframe.benchmark import hac
from research_reframe.ranking_v2 import daily_ic

# watchdog() moved under __main__ (L8 2026-12-11): importers (decision_v3.load_tick_engine) must not inherit a 3.9 GiB process killer.
TICK = 0.01
BUCKETS = [(0, 3, '<3'), (3, 5, '3-5'), (5, 10, '5-10'), (10, 20, '10-20'), (20, 1e12, '>=20')]


def tick_engine():
    src = (OUT / 'decision_v2.py').read_text(encoding='utf-8')
    reps = [
        ('from .dataset import OUT,disk_check', 'from research_reframe.dataset import OUT,disk_check', 1),
        ('from .decision import performance', 'from research_reframe.decision import performance', 1),
        ('def fees(value,sigma,amount,sell,date):', 'def fees(value,sigma,amount,sell,date,price=None):', 1),
        ('spread=value*.0005', 'spread=value*_spread_rate(price)', 1),
        ('def buy_value(budget,sigma,amount,costfree=False):', 'def buy_value(budget,sigma,amount,costfree=False,price=None):', 1),
        ('    x=budget-5\n', '    x=budget-5;_s=_spread_rate(price)\n', 1),
        ('derivative=1+c+.0005+imp', 'derivative=1+c+_s+imp', 1),
        ('residual=x*(1+c+.0005+imp)', 'residual=x*(1+c+_s+imp)', 1),
        ('fees(value,sigma,amount,True,date)', 'fees(value,sigma,amount,True,date,op)', 2),
        ('fees(value,sigma,amount,False,date)', 'fees(value,sigma,amount,False,date,op)', 1),
        ("buy_value(min(ticket,float(sleeve['cash'])),sigma,amount,policy.costfree)", "buy_value(min(ticket,float(sleeve['cash'])),sigma,amount,policy.costfree,op)", 1),
    ]
    for a, b, n in reps:
        assert src.count(a) == n, (a, src.count(a)); src = src.replace(a, b)
    header = ("SPREAD_MODE='tick'\n"
              "def _spread_rate(price):\n"
              "    if SPREAD_MODE=='flat' or price is None:return .0005\n"
              f"    return max(.0005,.5*{TICK}/float(price))\n")
    mod = types.ModuleType('p0_decision_tick'); mod.__file__ = 'p0_decision_tick(generated)'
    sys.modules['p0_decision_tick'] = mod
    exec(compile(header + src, 'p0_decision_tick', 'exec'), mod.__dict__)
    return mod


def tick_check(panel):
    t = panel.filter(pl.col('date') >= datetime.date(2022, 1, 1)).filter(pl.col('amount') > 0)
    rows = {}
    for c in ['open', 'close']:
        cents = t[c].cast(pl.Float64) * 100
        off = (cents - cents.round(0)).abs()
        rows[c] = dict(n=len(t), off_grid=int((off > 0.025).sum()), max_off_cents=float(off.max()))
    for board, expr in [('main', ~(pl.col('symbol').str.starts_with('300') | pl.col('symbol').str.starts_with('301') | pl.col('symbol').str.starts_with('688') | pl.col('symbol').str.starts_with('689') | pl.col('symbol').str.contains('XBSE'))),
                        ('chinext', pl.col('symbol').str.starts_with('300') | pl.col('symbol').str.starts_with('301')),
                        ('star', pl.col('symbol').str.starts_with('688') | pl.col('symbol').str.starts_with('689')),
                        ('bse', pl.col('symbol').str.contains('XBSE'))]:
        z = t.filter(expr); cents = z['open'].cast(pl.Float64) * 100
        rows['open_' + board] = dict(n=len(z), off_grid=int(((cents - cents.round(0)).abs() > 0.025).sum()), min_price=float(z['open'].min()))
    return rows


def bucket_of(p):
    for lo, hi, name in BUCKETS:
        if lo <= p < hi: return name
    return 'nan'


def trade_buckets(trades, label):
    t = trades
    buys = t[t.event == 'buy'].set_index('trade_id')
    buys = buys.assign(price=buys.entry_value / (buys.qty_adjusted * buys.entry_factor))
    buys['bucket'] = buys.price.map(bucket_of)
    close = t[t.event.isin(['sell', 'writeoff', 'terminal'])].set_index('trade_id')
    assert close.index.is_unique and set(close.index) == set(buys.index)
    j = buys[['price', 'bucket', 'fee', 'entry_value', 'spread']].rename(columns={'fee': 'buy_fee', 'spread': 'buy_spread'}).join(close[['gross_pnl', 'fee', 'spread', 'event']].rename(columns={'fee': 'sell_fee', 'spread': 'sell_spread'}))
    j['net_pnl'] = j.gross_pnl - j.buy_fee - j.sell_fee
    total = j.net_pnl.sum()
    g = j.groupby('bucket').agg(buys=('net_pnl', 'size'), notional=('entry_value', 'sum'), gross_pnl=('gross_pnl', 'sum'), fees=('buy_fee', 'sum'), sell_fees=('sell_fee', 'sum'), spread=('buy_spread', 'sum'), sell_spread=('sell_spread', 'sum'), net_pnl=('net_pnl', 'sum'))
    g['fees'] += g.pop('sell_fees'); g['spread'] += g.pop('sell_spread')
    g['net_share'] = g.net_pnl / total; g['buy_share'] = g.buys / g.buys.sum()
    g['mean_net_ret_per_trade'] = j.groupby('bucket').apply(lambda z: (z.net_pnl / z.entry_value).mean(), include_groups=False)
    g['gross_ret_weighted'] = g.gross_pnl / g.notional; g['fee_bps_roundtrip'] = g.fees / g.notional * 1e4
    g = g.reindex([b[2] for b in BUCKETS]); g['scenario'] = label
    return g.reset_index(), total


def ic_buckets(panel):
    rows = []
    px = panel.select('date', 'symbol', pl.col('close').alias('close_raw'), 'hold_resid1', 'hold_resid5')
    for h in [1, 5]:
        p = pl.concat([pl.read_parquet(f) for f in sorted((DP0 / 'l3_predictions').glob(f'*_L3Rank_hold_resid{h}.parquet'))]).join(px, on=['date', 'symbol'], how='left')
        p = p.with_columns(pl.col('close_raw').cut([3, 5, 10, 20], labels=[b[2] for b in BUCKETS], left_closed=True).alias('bucket'))
        for name in [b[2] for b in BUCKETS] + ['ALL']:
            z = p if name == 'ALL' else p.filter(pl.col('bucket') == name)
            di = daily_ic(z['date'].cast(pl.Int32).to_numpy(), z['prediction'].to_numpy(), z[f'hold_resid{h}'].to_numpy()).filter(pl.col('n') >= 20).to_pandas()
            di['date'] = pd.to_datetime(di.day, unit='D')
            for seg, q in [('ALL', di), ('S2', di[di.date < '2024-01-01']), ('S3', di[di.date >= '2024-01-01'])]:
                a = q.ic.dropna()
                rows.append(dict(h=h, bucket=name, segment=seg, days=len(a), mean_n=float(q.n.mean()) if len(q) else np.nan, rankic=a.mean(), hac_t=hac(a), stock_days_share=len(z) / len(p)))
    return pd.DataFrame(rows)


def main():
    cols = ['date', 'symbol', 'day_id', 'open', 'high', 'low', 'close', 'factor', 'vol20', 'size_proxy', 'amount', 'prev_close', 'suspect_action', 'hold_resid1', 'hold_resid5']
    panel = read_panel(cols, start=datetime.date(2021, 11, 1))
    checks = tick_check(panel); print('TICK_CHECK', checks, flush=True)
    ics = ic_buckets(panel); ics.to_csv(DP0 / 'p0_1_ic_by_price.csv', index=False); print(ics[ics.segment == 'ALL'].to_string(), flush=True)
    mkt = panel.select(cols[:13])
    del panel; gc.collect()
    pred = pl.concat([pl.read_parquet(f) for f in sorted((DP0 / 'l3_predictions').glob('*_L3Rank_hold_resid5.parquet'))])
    prepared = prepare_market(mkt); print('prepared, peak GiB', round(peak_gib(), 2), flush=True)
    tick = tick_engine()
    runs = {}
    specs = [('old', 'carry', orig), ('old', 'stale20', orig), ('tick', 'carry', tick), ('tick', 'stale20', tick), ('gross', 'carry', orig)]
    returns, buckets, summary, daily = [], [], [], []
    for cost, val, eng in specs:
        policy = Policy(n=50, h=5, structure='single', buffer=True, costfree=(cost == 'gross'), stale_days=None if val == 'carry' else 20, lots=True, block_opening_limit=True)
        d, t, stats = eng.run_ledger(mkt, pred, policy, prepared)
        name = f'L3Rank_H5_buffer_open_limit_N50_{val}_{cost}'
        d['strategy'] = name; daily.append(d); returns.extend(segment_summary(d, name))
        t.to_parquet(DP0 / f'p0_1_ledger_{cost}_{val}.parquet', index=False, compression='zstd')
        g, total = trade_buckets(t, name); buckets.append(g)
        bt = t[t.event.isin(['buy', 'sell'])]
        summary.append(dict(strategy=name, terminal_nav=stats['terminal_nav'], trades=stats['trades'], total_net_pnl=total, total_fee=float(bt.fee.sum()), spread=float(bt.spread.sum()), notional=float(bt.notional.sum()), weighted_fee_bps=float(bt.fee.sum() / bt.notional.sum() * 1e4), weighted_spread_bps=float(bt.spread.sum() / bt.notional.sum() * 1e4)))
        print('RUN', name, 'NAV', round(stats['terminal_nav'], 2), 'trades', stats['trades'], 'peak GiB', round(peak_gib(), 2), flush=True)
        del t; gc.collect()
    ret = pd.DataFrame(returns); ret = ret[ret.segment != 'S1']
    ret.to_csv(DP0 / 'p0_1_returns.csv', index=False)
    pd.concat(buckets).to_csv(DP0 / 'p0_1_trade_buckets.csv', index=False)
    summ = pd.DataFrame(summary); summ.to_csv(DP0 / 'p0_1_summary.csv', index=False)
    pd.concat(daily).to_parquet(DP0 / 'p0_1_daily.parquet', index=False, compression='zstd')
    ref = 1790624.6442034226
    old = summ.set_index('strategy').loc['L3Rank_H5_buffer_open_limit_N50_carry_old', 'terminal_nav']
    repro = abs(old / ref - 1)
    print(ret.to_string()); print(pd.concat(buckets).to_string()); print(summ.to_string())
    a_old = ret[(ret.strategy.str.endswith('carry_old')) & (ret.segment == 'ALL')].annual_return.iloc[0]
    a_new = ret[(ret.strategy.str.endswith('carry_tick')) & (ret.segment == 'ALL')].annual_return.iloc[0]
    gb = pd.concat(buckets); nb = gb[gb.scenario.str.endswith('carry_tick')]
    low_share = float(nb[nb.bucket.isin(['<3', '3-5'])].net_pnl.sum() / nb.net_pnl.sum())
    c1 = a_new < 0.5 * a_old; c2 = low_share > 0.5
    verdict = dict(reproduction_rel_err=repro, annual_old=a_old, annual_tick=a_new, ratio=a_new / a_old, low_price_net_share_tick=low_share, cond1_half=bool(c1), cond2_low_price=bool(c2), flagged=bool(c1 or c2), tick_check=checks, peak_rss_gib=peak_gib())
    (DP0 / 'p0_1_verdict.json').write_text(json.dumps(verdict, indent=2, default=str))
    print('VERDICT', verdict)
    log_attempt(dict(status='completed', item='P0-1', job='p0_1_tick_cost', code_sha256=sha256(__file__), prereg_sha256=sha256(P0 / 'PREREG_P0.md'), **{k: v for k, v in verdict.items() if k != 'tick_check'}))


if __name__ == '__main__':
    watchdog()
    main()
