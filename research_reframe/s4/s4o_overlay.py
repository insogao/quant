"""S4-O: avoid recent up-shock (U) stocks in L3Rank buy candidates. Pre-registered in s4/PREREG_S4O.md."""
import sys, os
os.environ.setdefault('MIMALLOC_PURGE_DELAY', '0'); os.environ.setdefault('MIMALLOC_ARENA_EAGER_COMMIT', '0')
sys.path.insert(0, r'D:\quant\research_reframe\p0')
from common import *  # noqa
import types, gc
import numpy as np, pandas as pd
from scipy.stats import norm
from research_reframe.decision_v2 import Policy, prepare_market, segment_summary
from research_reframe.benchmark import hac

watchdog()
C_U = 0.05922377109527588
DS = OUT / 'data/s4o'; DS.mkdir(exist_ok=True)
SEED = 20261201
BANDS = [(1, 50), (51, 100), (101, 200), (201, 10**9)]


def log_(row):
    row = {'trial_family': 's4_attention', 'scope': 's4o', 'item': 'S4-O', 'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(), **row}
    with ATTEMPTS.open('a', encoding='utf-8') as f: f.write(json.dumps(row, default=str, ensure_ascii=False) + '\n')


def u_events():
    med = scan_panel().group_by('date').agg(pl.col('ret1').median().alias('med')).collect()
    q = (scan_panel().select('date', 'symbol', 'day_id', 'ret1', 'amount', 'bars', 'suspect_action', 'vol20', 'ret20', 'prev_close', 'factor')
         .join(med.lazy(), on='date', how='left').sort(['symbol', 'date'])
         .with_columns((pl.col('prev_close').cast(pl.Float64) * pl.col('factor').shift(1).over('symbol').cast(pl.Float64) / pl.col('factor').cast(pl.Float64)).alias('ref'),
                       pl.col('amount').cast(pl.Float64).rolling_mean(20, min_samples=10).shift(1).over('symbol').alias('adv'),
                       pl.col('vol20').shift(1).over('symbol').alias('v20l'), pl.col('ret20').shift(1).over('symbol').alias('r20l'),
                       pl.col('date').min().over('symbol').alias('fd'), pl.col('date').cum_count().over('symbol').alias('age'))
         .filter(~pl.col('suspect_action') & (pl.col('bars') >= 200) & (pl.col('amount') > 0) & pl.col('ref').is_not_null() & (pl.col('adv') > 0)
                 & pl.col('v20l').is_not_null() & pl.col('r20l').is_not_null() & ((pl.col('fd') == datetime.date(2020, 1, 2)) | (pl.col('age') >= 20))
                 & ((pl.col('ret1') - pl.col('med')) >= C_U))
         .select('symbol', 'date', 'day_id'))
    U = q.collect()
    assert U['date'].max() < CUTOFF
    return U


def engine():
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
        # S4-O hook: blocked symbols removed from buy candidates only (retention still uses the full ranking)
        ('candidates=ranking[:effective_n]', 'candidates=[s for s in ranking if s not in BLOCK.get(prior,())][:effective_n]', 1),
    ]
    for a, b, n in reps:
        assert src.count(a) == n, (a, src.count(a)); src = src.replace(a, b)
    header = ("BLOCK={}\n"
              "def _spread_rate(price):\n"
              "    if price is None:return .0005\n"
              "    return max(.0005,.005/float(price))\n")
    mod = types.ModuleType('s4o_engine'); mod.__file__ = 's4o_engine(generated)'; sys.modules['s4o_engine'] = mod
    exec(compile(header + src, 's4o_engine', 'exec'), mod.__dict__)
    return mod


def main():
    U = u_events(); U.write_parquet(DS / 'u_events.parquet'); print('U stock-days', len(U), 'peak', round(peak_gib(), 2), flush=True)
    s4ev = pl.read_parquet(OUT / 'data/s4/run/events.parquet', columns=['symbol', 'date', 'grp']).filter(pl.col('grp') == 'U').with_columns(pl.col('date').cast(pl.Date))
    missing = s4ev.join(U, on=['symbol', 'date'], how='anti')
    print('S4 U events', len(s4ev), 'not in recomputed U set', len(missing), flush=True)
    assert len(missing) == 0, 'U replication failed'
    cols = ['date', 'symbol', 'day_id', 'open', 'high', 'low', 'close', 'factor', 'vol20', 'size_proxy', 'amount', 'prev_close', 'suspect_action']
    mkt = read_panel(cols, start=datetime.date(2021, 11, 1))
    pred = pl.concat([pl.read_parquet(f) for f in sorted((DP0 / 'l3_predictions').glob('*_L3Rank_hold_resid5.parquet'))])
    prepared = prepare_market(mkt); dates, sid, _ = prepared; print('prepared, peak', round(peak_gib(), 2), flush=True)
    cal = mkt.select('date', 'day_id').unique().sort('date'); did = dict(zip(cal['date'].to_list(), cal['day_id'].to_list()))
    # rankings per signal date (same ordering as run_ledger)
    ranks = {}
    for z in pred.filter(pl.col('prediction').is_finite()).partition_by('date'):
        o = z.sort(['prediction', 'symbol'], descending=[True, False])['symbol'].to_list(); ranks[z['date'][0]] = [sid[s] for s in o]
    Ud = U.filter(pl.col('date') >= datetime.date(2021, 11, 1)).with_columns(pl.col('symbol').replace_strict(sid, default=None).alias('k')).drop_nulls('k')
    u_by_day = {}
    for (dd,), g in Ud.group_by(['day_id']): u_by_day[int(dd)] = set(g['k'].to_list())
    blocks = {}
    for K in [5, 20]:
        B = {}
        for d, r in ranks.items():
            x = did[d]; s = set()
            for j in range(x - K + 1, x + 1): s |= u_by_day.get(j, set())
            B[pd.Timestamp(d)] = s
        blocks[K] = B
    mod = engine()
    stats_rows, daily = [], {}

    def run(name, B, stale):
        mod.BLOCK = B
        pol = Policy(n=50, h=5, structure='single', buffer=True, costfree=False, stale_days=stale, lots=True, block_opening_limit=True)
        d, t, st = mod.run_ledger(mkt, pred, pol, prepared, record=False)
        d['strategy'] = name; daily[name] = d.set_index('date').return_
        to = float((.5 * d.turnover_notional / d.nav.shift(1, fill_value=1e6)).mean())
        return d, st, to
    out = []
    for val, stale in [('carry', None), ('stale20', 20)]:
        d, st, to = run(f'control_{val}', {}, stale); out += [dict(**r, turnover=to, terminal_nav=st['terminal_nav']) for r in segment_summary(d, f'control_{val}')]
        print('control', val, round(st['terminal_nav'], 2), flush=True)
        for K in [5, 20]:
            d, st, to = run(f'K{K}_{val}', blocks[K], stale); out += [dict(**r, turnover=to, terminal_nav=st['terminal_nav']) for r in segment_summary(d, f'K{K}_{val}')]
            print('K', K, val, round(st['terminal_nav'], 2), 'peak', round(peak_gib(), 2), flush=True)
    R = pd.DataFrame(out); R = R[R.segment != 'S1']; R.to_csv(DS / 'returns.csv', index=False)
    p01 = pd.read_csv(DP0 / 'p0_1_summary.csv').set_index('strategy').terminal_nav
    ref = {'carry': float(p01['L3Rank_H5_buffer_open_limit_N50_carry_tick']), 'stale20': float(p01['L3Rank_H5_buffer_open_limit_N50_stale20_tick'])}
    ctrl_ok = {v: abs(R[(R.strategy == f'control_{v}') & (R.segment == 'ALL')].terminal_nav.iloc[0] / ref[v] - 1) < 1e-6 for v in ref}
    # paired excess tests
    tests = []
    for K in [5, 20]:
        for val in ['carry', 'stale20']:
            ex = (daily[f'K{K}_{val}'] - daily[f'control_{val}']).dropna(); t = hac(ex.to_numpy())
            tests.append(dict(K=K, valuation=val, days=len(ex), mean_daily_excess=float(ex.mean()), annualised_excess=float(ex.mean() * 252), hac_t=t, p_one=float(1 - norm.cdf(t))))
    T = pd.DataFrame(tests)
    p = T.p_one.to_numpy(); o = np.argsort(p); m = len(p); adj = np.empty(m); run_ = 0
    for r, j in enumerate(o): run_ = max(run_, (m - r) * p[j]); adj[j] = min(1, run_)
    T['p_holm'] = adj
    # blocked-candidate statistics
    bstat = []
    for K in [5, 20]:
        n50 = [len([s for s in r[:50] if s in blocks[K][pd.Timestamp(d)]]) for d, r in ranks.items()]
        bstat.append(dict(K=K, mean_blocked_in_top50=float(np.mean(n50)), mean_blocked_total=float(np.mean([len(v) for v in blocks[K].values()]))))
    # placebo (carry only)
    rng_base = SEED; plc = []
    for K in [5, 20]:
        real = float(T[(T.K == K) & (T.valuation == 'carry')].mean_daily_excess.iloc[0])
        for draw in range(20):
            rng = np.random.default_rng(rng_base + draw + 1000 * K); PB = {}
            for d, r in ranks.items():
                ts = pd.Timestamp(d); real_b = blocks[K][ts]; ra = np.array(r); chosen = []
                isb = np.fromiter((x in real_b for x in r), bool, len(r))
                for lo, hi in BANDS:
                    seg = slice(lo - 1, min(hi, len(r)))
                    need = int(isb[seg].sum())
                    if need == 0: continue
                    pool = ra[seg][~isb[seg]]
                    if len(pool): chosen.extend(rng.choice(pool, size=min(need, len(pool)), replace=False).tolist())
                PB[ts] = set(chosen)
            d_, st_, to_ = run(f'placebo_K{K}_{draw}', PB, None)
            ex = (daily[f'placebo_K{K}_{draw}'] - daily['control_carry']).dropna()
            plc.append(dict(K=K, draw=draw, mean_daily_excess=float(ex.mean()), terminal_nav=st_['terminal_nav']))
            print('placebo', K, draw, round(st_['terminal_nav'], 2), flush=True)
    PL = pd.DataFrame(plc); PL.to_csv(DS / 'placebo.csv', index=False)
    T['placebo_p'] = np.nan
    for K in [5, 20]:
        real = float(T[(T.K == K) & (T.valuation == 'carry')].mean_daily_excess.iloc[0]); q = PL[PL.K == K].mean_daily_excess
        T.loc[T.K == K, 'placebo_p'] = float((1 + (q >= real).sum()) / (1 + len(q)))
        T.loc[T.K == K, 'placebo_mean'] = float(q.mean()); T.loc[T.K == K, 'placebo_max'] = float(q.max())
    T.to_csv(DS / 'tests.csv', index=False)
    passK = [K for K in [5, 20] if (T[(T.K == K)].p_holm < .05).any() and float(T[(T.K == K) & (T.valuation == 'carry')].placebo_p.iloc[0]) < .05]
    pd.DataFrame(bstat).to_csv(DS / 'blocked.csv', index=False)
    pd.concat([s.rename(k) for k, s in daily.items() if not k.startswith('placebo')], axis=1).to_parquet(DS / 'daily_returns.parquet')
    pd.set_option('display.width', 250); print(R.round(4).to_string()); print(T.round(5).to_string()); print(pd.DataFrame(bstat))
    verdict = dict(control_reproduces_P0_1=ctrl_ok, passed_K=passK, S4O_holds=bool(passK), peak_rss_gib=peak_gib())
    (DS / 'verdict.json').write_text(json.dumps(verdict, indent=2, default=str)); print('VERDICT', verdict)
    log_(dict(status='completed', job='s4o_overlay', code_sha256=sha256(__file__), prereg_sha256=sha256(OUT / 's4/PREREG_S4O.md'), **verdict, tests=T.round(6).to_dict('records')))


if __name__ == '__main__':
    main()
