"""S5b: minute screen (2024-11-14..2026-09-30, surviving bonds). Replicate wait3_n10 (+17bp vs random) and test 4 improvements. Pre-registered in s5/PREREG_S5.md."""
import sys, os, hashlib
os.environ.setdefault('MIMALLOC_PURGE_DELAY', '0')
sys.path.insert(0, r'D:\quant\research_reframe\s1')
from s1_common import *  # noqa
import duckdb, gc

DS5 = OUT / 'data/s5'; ROOTQ = Path(r'D:\quant'); START = D(2024, 11, 14)
TMP = DS5 / 'duckdb_tmp'; TMP.mkdir(exist_ok=True)
SEED = 20261201


def log5(row):
    row = {'trial_family': 's5_dipbuy', 'scope': 's5', 'item': 'S5b', 'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(), **row}
    with ATTEMPTS.open('a', encoding='utf-8') as f: f.write(json.dumps(row, default=str, ensure_ascii=False) + '\n')


def idx_of(mi):
    mi = np.asarray(mi); return np.where(mi <= 690, mi - 571, mi - 781 + 120)


def clock_of(ix):
    ix = np.asarray(ix); return np.where(ix <= 119, ix + 571, ix - 120 + 781)


def con_():
    return duckdb.connect(config={'memory_limit': '3.5GB', 'threads': 4, 'temp_directory': str(TMP), 'preserve_insertion_order': False})


def month_iter(dates):
    for y, m in sorted({(d.year, d.month) for d in dates}):
        a = np.datetime64(f'{y}-{m:02d}-01T00:00') - np.timedelta64(8, 'h'); ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
        b = np.datetime64(f'{ny}-{nm:02d}-01T00:00') - np.timedelta64(8, 'h')
        yield y, m, ROOTQ / (f'{y}.parquet' if y < 2026 else f'{y}-{m:02d}.parquet'), int(a.astype('datetime64[ms]').astype('int64')), int(b.astype('datetime64[ms]').astype('int64'))


def minutes(con, req, exact_minute=False):
    """req: polars (stock, date[, mi]) -> minute rows 571..900 for those stock-days (or the exact minute)."""
    out = []
    for y, m, path, lo, hi in month_iter(req['date'].to_list()):
        cm = req.filter((pl.col('date').dt.year() == y) & (pl.col('date').dt.month() == m))
        con.register('cm', cm.to_arrow())
        on = 'x.symbol = cm.stock and x.d = cm.date' + (' and x.mi = cm.mi' if exact_minute else '')
        q = f"""with x as (select symbol, cast(epoch_ms(ts + 28800000) as date) as d, cast(((ts // 60000) + 480) % 1440 as integer) as mi, high, low, close, volume
                         from read_parquet('{path.as_posix()}') where ts >= {lo} and ts < {hi})
                select x.symbol as stock, x.d as date, x.mi, x.high, x.low, x.close, x.volume from x join cm on {on} where x.mi >= 571"""
        out.append(con.sql(q).pl()); con.unregister('cm')
        print('minutes', y, m, len(out[-1]), 'peak', round(peak_gib(), 2), flush=True)
    return pl.concat(out)


def wait_signal(lo, vol, prev, drop=.03, n=10):
    idx = np.arange(len(lo)); running = np.minimum.accumulate(lo)
    last = np.maximum.accumulate(np.where(lo < np.r_[np.inf, running[:-1]] - 1e-10, idx, 0)); age = idx - last
    ix = np.flatnonzero((running / prev - 1 <= -drop) & (age >= n) & (vol > 0))
    return int(ix[0]) if len(ix) else None


def rand_min(code, day):
    return int.from_bytes(hashlib.sha256(f'20261128|{code}|{day}|wait3_n10'.encode()).digest()[:8], 'big') % 220


def main():
    watchdog(); con = con_()
    bd = pl.read_parquet(DS1 / 'bond_stock_days.parquet').filter(pl.col('date') >= START)
    files = (CB / 'supplement/5m').as_posix() + '/*.parquet'
    b5 = con.sql(f"""select symbol, make_date(year::bigint, month::bigint, day::bigint) as date, (hour*60+minute)::integer as e, open, high, low, close, vol, amount
                     from read_parquet('{files}', union_by_name=1) where make_date(year::bigint, month::bigint, day::bigint) < date '2026-10-01'""").pl().unique(['symbol', 'date', 'e']).sort(['symbol', 'date', 'e'])
    assert b5['date'].max() < CUTOFF
    bd = bd.filter(pl.col('symbol').is_in(b5['symbol'].unique().to_list()))
    print('bond-days in sample', len(bd), 'bonds', bd['symbol'].n_unique(), flush=True)
    # ---- CB own signal for every bond-day (dual detector + null)
    b5 = b5.join(bd.select('symbol', 'date', 'prev_close'), on=['symbol', 'date'], how='inner')
    cbsig = {}
    for (sym, d), g in b5.group_by(['symbol', 'date'], maintain_order=True):
        k = wait_signal(g['low'].to_numpy(), g['vol'].to_numpy(), float(g['prev_close'][0]), .03, 2)
        if k is not None: cbsig[(sym, d)] = int(idx_of(g['e'][k]))
    print('CB own signals', len(cbsig), flush=True)
    bars = {k: (idx_of(g['e'].to_numpy()), g['open'].to_numpy(), g['low'].to_numpy(), g['close'].to_numpy(), g['vol'].to_numpy(), g['amount'].to_numpy()) for k, g in b5.group_by(['symbol', 'date'], maintain_order=True)}
    del b5; gc.collect()
    # ---- candidate stock-days (low <= -3%) and their minutes
    pan = scan_panel().filter((pl.col('date') >= START) & pl.col('symbol').is_in(bd['stock'].unique().to_list())).select(pl.col('symbol').alias('stock'), 'date', 'low').collect()
    sd = bd.select('stock', 'date', 'ref').unique(['stock', 'date']).join(pan, on=['stock', 'date'], how='inner').filter(pl.col('low').cast(pl.Float64) <= pl.col('ref') * .97 + 1e-9)
    print('candidate stock-days', len(sd), flush=True)
    sm = minutes(con, sd.select('stock', 'date')).sort(['stock', 'date', 'mi'])
    sigs = {}
    refmap = dict(zip(zip(sd['stock'].to_list(), sd['date'].to_list()), sd['ref'].to_list()))
    for (st, d), g in sm.group_by(['stock', 'date'], maintain_order=True):
        g = g.filter(pl.col('mi') <= 900)
        k = wait_signal(g['low'].to_numpy().astype(float), g['volume'].to_numpy(), refmap[(st, d)])
        if k is not None: sigs[(st, d)] = int(idx_of(g['mi'][k]))
    del sm; gc.collect(); print('stock signals', len(sigs), flush=True)
    # ---- peers (monthly, 60 days, top 20 by residual corr) for signal stocks; peer minute closes at signal minute
    q = scan_panel().select('date', 'symbol', 'ret1', 'market_ret').collect().with_columns((pl.col('ret1') - pl.col('market_ret')).cast(pl.Float32).alias('e'))
    dates = q['date'].unique().sort().to_list(); syms = q['symbol'].unique().sort().to_list(); di = {d: i for i, d in enumerate(dates)}; si = {s: i for i, s in enumerate(syms)}
    M = np.full((len(dates), len(syms)), np.nan, np.float32); R1 = np.full_like(M, np.nan)
    rr = np.array([di[d] for d in q['date'].to_list()]); cc = np.array([si[s] for s in q['symbol'].to_list()])
    M[rr, cc] = q['e'].to_numpy(); R1[rr, cc] = q['ret1'].to_numpy(); del q, rr, cc; gc.collect()
    dts = pd.DatetimeIndex(dates); peers = {}
    for (y, m) in sorted({(d.year, d.month) for (_, d) in sigs}):
        first = np.flatnonzero((dts.year == y) & (dts.month == m))[0]; W = M[max(0, first - 60):first]; okc = np.isfinite(W).sum(0) >= 40
        cols = np.flatnonzero(okc); Wz = W[:, okc]; Wz = np.nan_to_num((Wz - np.nanmean(Wz, 0)) / np.nanstd(Wz, 0)).astype(np.float32)
        for st in {s for (s, d) in sigs if d.year == y and d.month == m}:
            j = si.get(st)
            if j is None or not okc[j]: continue
            jj = np.searchsorted(cols, j); c = (Wz[:, jj] @ Wz) / max(len(Wz) - 1, 1); c[jj] = -np.inf
            peers[(st, y, m)] = cols[np.argsort(-c)[:20]]
    req = []
    for (st, d), ix in sigs.items():
        pr = peers.get((st, d.year, d.month))
        if pr is None: continue
        for j in pr: req.append((syms[j], d, int(clock_of(ix))))
    reqdf = pl.DataFrame(req, schema=['stock', 'date', 'mi'], orient='row').unique()
    pm = minutes(con, reqdf, exact_minute=True)
    # adjusted reference close for peers
    allref = scan_panel().select(pl.col('symbol').alias('stock'), 'date', 'prev_close', 'factor').collect().sort(['stock', 'date']).with_columns(
        (pl.col('prev_close').cast(pl.Float64) * pl.col('factor').shift(1).over('stock').cast(pl.Float64) / pl.col('factor').cast(pl.Float64)).alias('ref')).filter(pl.col('date') >= START).select('stock', 'date', 'ref')
    pm = pm.join(allref, on=['stock', 'date'], how='left').with_columns((pl.col('close') / pl.col('ref') - 1).alias('pr'))
    pmd = {(a, b_, c): v for a, b_, c, v in zip(pm['stock'].to_list(), pm['date'].to_list(), pm['mi'].to_list(), pm['pr'].to_list())}
    zpeer = {}
    for (st, d), ix in sigs.items():
        pr = peers.get((st, d.year, d.month))
        if pr is None: continue
        t = di[d]; zs = []
        for j in pr:
            v = pmd.get((syms[j], d, int(clock_of(ix))))
            w = R1[max(0, t - 60):t, j]; w = w[np.isfinite(w)]
            if v is not None and np.isfinite(v) and len(w) >= 40: zs.append(v / w.std(ddof=1))
        if len(zs) >= 10: zpeer[(st, d)] = float(np.mean(zs))
    del M, R1; gc.collect(); print('peer z for', len(zpeer), 'signals', flush=True)
    # ---- trades
    look = bd.select('symbol', 'date', 'stock', 'open1', 'close1', 'sig', 'adv', 'sig1', 'adv1', 'prev_close').to_pandas(); look['date'] = look.date.dt.date
    rows = []
    for r in look.itertuples(index=False):
        key = (r.stock, r.date); bk = (r.symbol, r.date)
        if key not in sigs or bk not in bars: continue
        bi, bo, bl, bc, bv, ba = bars[bk]; starts = bi - 4; s_ix = sigs[key]
        f = np.flatnonzero(starts >= 235)
        if not len(f): continue
        fexit = float(bo[f[0]])
        def entry_after(t):
            k = np.flatnonzero((starts > t) & (starts < 234) & (bv > 0))
            return int(k[0]) if len(k) else None
        base = dict(symbol=r.symbol, stock=r.stock, date=r.date, close_exit=fexit, open1=r.open1, close1=r.close1, sig=r.sig, adv=r.adv, sig1=r.sig1, adv1=r.adv1, zpeer=zpeer.get(key, np.nan), prev_close=r.prev_close)
        k = entry_after(s_ix)
        if k is not None:
            rows.append(dict(kind='signal', entry=float(bo[k]), **base))
            # limit orders
            known = np.flatnonzero(bi <= s_ix)
            if len(known):
                psig = float(bc[known[-1]])
                for kk in (1, 3):
                    L = round(psig - kk * .001, 3); cand = np.flatnonzero((starts > s_ix) & (starts < 235) & (bl < L - 1e-9))
                    rows.append(dict(kind=f'limit{kk}', entry=L if len(cand) else np.nan, filled=bool(len(cand)), market_entry=float(bo[k]), **base))
        rm = rand_min(r.symbol[2:], str(r.date)); k2 = entry_after(rm)
        if k2 is not None: rows.append(dict(kind='random', entry=float(bo[k2]), **base))
        if bk in cbsig:
            kj = entry_after(max(s_ix, cbsig[bk]))
            if kj is not None: rows.append(dict(kind='joint', entry=float(bo[kj]), **base))
    T = pd.DataFrame(rows); T['date'] = pd.to_datetime(T.date)
    lim_ok = ~((T.date >= REFORM) & (T.entry >= np.round(T.prev_close.astype(float) * 1.2, 3) - .0005))
    T = T[lim_ok | T.entry.isna()].copy()
    for ex, px, sg, ad in [('close', 'close_exit', 'sig', 'adv'), ('T1open', 'open1', 'sig1', 'adv1'), ('T1close', 'close1', 'sig1', 'adv1')]:
        g_, n_ = net_return(T.entry.to_numpy(float), T[px].to_numpy(float), T.sig.to_numpy(float), T.adv.to_numpy(float), T[sg].to_numpy(float), T[ad].to_numpy(float))
        T[f'gross_{ex}'] = g_; T[f'net_{ex}'] = n_
        lim = T.kind.str.startswith('limit')
        if lim.any():  # passive entry: commission only on entry, exit pays full costs
            pin = T.loc[lim, 'entry'].to_numpy(float); pout = T.loc[lim, px].to_numpy(float); gross = pout / pin - 1
            fb = np.maximum(5., V * .0001); vs = V * (1 + gross); fs = cb_fee(vs, pout, T.loc[lim, sg].to_numpy(float), T.loc[lim, ad].to_numpy(float))
            T.loc[lim, f'net_{ex}'] = (vs - fs) / (V + fb) - 1
            mg, mn = net_return(T.loc[lim, 'market_entry'].to_numpy(float), pout, T.loc[lim, 'sig'].to_numpy(float), T.loc[lim, 'adv'].to_numpy(float), T.loc[lim, sg].to_numpy(float), T.loc[lim, ad].to_numpy(float))
            T.loc[lim, f'mkt_net_{ex}'] = mn
    T['split'] = np.where(T.zpeer.isna(), 'unknown', np.where(T.zpeer <= -1, 'systematic', 'idiosyncratic'))
    T.to_parquet(DS5 / 's5b_trades.parquet')
    # ---- replication: signal - random paired by (bond, day)
    sgn = T[T.kind == 'signal'].set_index(['symbol', 'date']); rnd = T[T.kind == 'random'].set_index(['symbol', 'date'])
    pair = sgn.join(rnd[['net_close', 'gross_close', 'net_T1open', 'net_T1close']], rsuffix='_r', how='inner')
    rep = []
    for ex in ['close', 'T1open', 'T1close']:
        dd = (pair[f'net_{ex}'] - pair[f'net_{ex}_r']).rename('d').reset_index()
        daily = dd.groupby('date').d.mean(); rep.append(dict(exit=ex, pairs=len(dd), days=len(daily), mean_bp=float(dd.d.mean() * 1e4), hac_t=hac(daily.to_numpy()),
                                                              signal_mean_bp=float(pair[f'net_{ex}'].mean() * 1e4), random_mean_bp=float(pair[f'net_{ex}_r'].mean() * 1e4)))
    REP = pd.DataFrame(rep)
    # ---- family (main exit T+1 close)
    sets = {'signal_all': T[T.kind == 'signal'], 'joint': T[T.kind == 'joint'], 'systematic': T[(T.kind == 'signal') & (T.split == 'systematic')], 'idiosyncratic': T[(T.kind == 'signal') & (T.split == 'idiosyncratic')],
            'limit1_filled': T[(T.kind == 'limit1') & T.filled.fillna(False).astype(bool)], 'limit3_filled': T[(T.kind == 'limit3') & T.filled.fillna(False).astype(bool)]}
    fam = []
    for nm, q in sets.items():
        for ex in ['close', 'T1open', 'T1close']:
            r_ = tstats(q, f'net_{ex}'); fam.append(dict(set=nm, exit=ex, **r_, gross_mean=float(q[f'gross_{ex}'].mean()) if len(q) else np.nan))
    F = pd.DataFrame(fam); mf = F.exit == 'T1close'; F['p_holm'] = np.nan; F.loc[mf, 'p_holm'] = holm(F.loc[mf, 'p_one'].fillna(1).to_numpy())
    # limit order diagnostics
    lim = []
    for kk in (1, 3):
        q = T[T.kind == f'limit{kk}']; fl = q.filled.astype(bool)
        lim.append(dict(k=kk, orders=len(q), fill_rate=float(fl.mean()), filled_net_T1close=float(q[fl].net_T1close.mean()), filled_mkt_net_T1close=float(q[fl].mkt_net_T1close.mean()),
                        unfilled_mkt_net_T1close=float(q[~fl].mkt_net_T1close.mean()), filled_net_close=float(q[fl].net_close.mean()), unfilled_mkt_net_close=float(q[~fl].mkt_net_close.mean())))
    LIM = pd.DataFrame(lim)
    # dual-detector chance co-trigger null: circular shift of CB-signal days within bond
    bdays = bd.select('symbol', 'date', 'stock').to_pandas().sort_values(['symbol', 'date']); bdays['date'] = bdays.date.dt.date
    obs = 0; rng = np.random.default_rng(SEED); nulls = np.zeros(200)
    per = []
    for sym, g in bdays.groupby('symbol'):
        s_ = np.array([(st, d) in sigs for st, d in zip(g.stock, g.date)]); c_ = np.array([(sym, d) in cbsig for d in g.date])
        if len(g) < 3: continue
        per.append((s_, c_)); obs += int((s_ & c_).sum())
    for k in range(200):
        tot = 0
        for s_, c_ in per: tot += int((s_ & np.roll(c_, int(rng.integers(1, len(c_))))).sum())
        nulls[k] = tot
    CO = dict(observed_cotrigger_days=obs, null_mean=float(nulls.mean()), null_q95=float(np.quantile(nulls, .95)), p=float((1 + (nulls >= obs).sum()) / 201), stock_signal_days=int(sum(s.sum() for s, _ in per)), cb_signal_days=int(sum(c.sum() for _, c in per)))
    for nm, df in [('s5b_replication', REP), ('s5b_family', F), ('s5b_limit', LIM)]: df.to_csv(DS5 / f'{nm}.csv', index=False)
    (DS5 / 's5b_cotrigger.json').write_text(json.dumps(CO, indent=2))
    # portfolio for return table: signal_all, T close-> T+1 close ... entry intraday, exit T+1 close: 1-day hold (2 sleeves alternating)
    cal = pd.DatetimeIndex(sorted(bd['date'].unique().to_list()))
    def two_sleeve(q, col):
        coh = q[np.isfinite(q[col])].groupby('date')[col].mean(); navs = np.ones((2, len(cal)))
        for j in range(2):
            v = 1.0
            for i in range(len(cal)):
                if i >= 1 and (i - 1) % 2 == j and cal[i - 1] in coh.index: v *= 1 + coh[cal[i - 1]]
                navs[j, i] = v
        nav = navs.mean(0); return pd.Series(np.r_[nav[0] - 1, nav[1:] / nav[:-1] - 1], index=cal)
    port = []
    for nm in ['signal_all', 'joint', 'systematic', 'limit3_filled']:
        r_ = two_sleeve(sets[nm], 'net_T1close'); port.append(dict(set=nm, exit='T1close', **performance(r_.to_numpy())))
    rq = T[T.kind == 'random']; r_ = two_sleeve(rq, 'net_T1close'); port.append(dict(set='random', exit='T1close', **performance(r_.to_numpy())))
    PT = pd.DataFrame(port); PT.to_csv(DS5 / 's5b_portfolios.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    for df in [REP, F, LIM, PT]: print(df.round(5).to_string(), flush=True)
    print('COTRIGGER', CO, flush=True)
    passed = F[mf & (F.p_holm < .05) & (F['mean'] > 0)].set.tolist()
    verdict = dict(replication=REP.round(4).to_dict('records'), screen_passed=passed, cotrigger=CO, peak_rss_gib=peak_gib())
    (DS5 / 's5b_verdict.json').write_text(json.dumps(verdict, indent=2, default=str)); print('VERDICT', verdict)
    log5(dict(status='completed', job='s5b_minute', code_sha256=sha256(__file__), prereg_sha256=sha256(OUT / 's5/PREREG_S5.md'), **verdict))


if __name__ == '__main__':
    main()
