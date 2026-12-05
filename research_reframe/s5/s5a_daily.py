"""S5a: stock residual crash (z<=-2) -> buy CB at T close, hold 1/3/5 rows. Pre-registered in s5/PREREG_S5.md."""
import sys, os
os.environ.setdefault('MIMALLOC_PURGE_DELAY', '0')
sys.path.insert(0, r'D:\quant\research_reframe\s1')
from s1_common import *  # noqa  (watchdog, net_return, tstats, holm, portfolio, ...)
import s1_daily

DS5 = OUT / 'data/s5'; DS5.mkdir(exist_ok=True)
SEED = 20261201


def log5(row):
    row = {'trial_family': 's5_dipbuy', 'scope': 's5', 'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(), **row}
    with ATTEMPTS.open('a', encoding='utf-8') as f: f.write(json.dumps(row, default=str, ensure_ascii=False) + '\n')


def residual_matrix():
    q = scan_panel().select('date', 'symbol', 'ret1', 'market_ret').collect()
    q = q.with_columns((pl.col('ret1') - pl.col('market_ret')).cast(pl.Float32).alias('e'))
    dates = q['date'].unique().sort().to_list(); syms = q['symbol'].unique().sort().to_list()
    di = {d: i for i, d in enumerate(dates)}; si = {s: i for i, s in enumerate(syms)}
    M = np.full((len(dates), len(syms)), np.nan, np.float32)
    M[np.array([di[d] for d in q['date'].to_list()]), np.array([si[s] for s in q['symbol'].to_list()])] = q['e'].to_numpy()
    return M, dates, syms, di, si


def main():
    watchdog()
    b, _, _ = s1_daily.bond_panel()
    b = b.sort(['symbol', 'date'])
    nx = lambda c, k: pl.col(c).shift(-k).over('symbol')
    b = b.with_columns(nx('close', 3).alias('close3'), nx('close', 5).alias('close5'), nx('sig', 3).alias('sig3'), nx('adv', 3).alias('adv3'), nx('sig', 5).alias('sig5'), nx('adv', 5).alias('adv5'))
    s = s1_daily.stock_days(b['stock'].drop_nulls().unique().to_list())
    mc = s1_daily.mapping_check(b, s); bad = mc.filter(pl.col('consistent') < .9)['symbol'].to_list()
    x = b.join(s, on=['stock', 'date'], how='inner').filter(pl.col('bond_ok') & pl.col('s_elig') & ~pl.col('symbol').is_in(bad))
    print('bond-days', len(x), 'peak', round(peak_gib(), 2), flush=True)
    M, dates, syms, di, si = residual_matrix(); print('residual matrix', M.shape, 'peak', round(peak_gib(), 2), flush=True)
    # sigma60 of own residual, prior data only
    xp = x.to_pandas(); xp['date'] = pd.to_datetime(xp.date)
    ti = np.array([di[d.date()] for d in xp.date]); sj = np.array([si.get(st, -1) for st in xp.stock])
    ok = sj >= 0; xp = xp[ok].reset_index(drop=True); ti = ti[ok]; sj = sj[ok]
    e_T = M[ti, sj]
    sig60 = np.full(len(xp), np.nan)
    for i, (t, j) in enumerate(zip(ti, sj)):
        w = M[max(0, t - 60):t, j]; w = w[np.isfinite(w)]
        if len(w) >= 40: sig60[i] = w.std(ddof=1)
    xp['e'] = e_T; xp['sig60'] = sig60; xp['z'] = e_T / sig60
    xp['event'] = (xp.z <= -2) & (xp.stock_close > xp.Dn + .005)
    print('events', int(xp.event.sum()), flush=True)
    # peers: monthly, 60 prior days, top 20 by residual correlation (among stocks with >= 40 obs)
    ev = xp[xp.event].copy(); ev['ym'] = ev.date.dt.year * 100 + ev.date.dt.month
    zp = np.full(len(ev), np.nan); npeer = np.zeros(len(ev), int)
    dts = pd.DatetimeIndex(dates)
    for ym, g in ev.groupby('ym'):
        y, m = divmod(ym, 100); first = np.flatnonzero((dts.year == y) & (dts.month == m))[0]
        W = M[max(0, first - 60):first]; okc = np.isfinite(W).sum(0) >= 40
        Wz = W[:, okc]; Wz = (Wz - np.nanmean(Wz, 0)) / np.nanstd(Wz, 0); Wz = np.nan_to_num(Wz).astype(np.float32); cols = np.flatnonzero(okc)
        for st in g.stock.unique():
            j = si[st]
            if not okc[j]: continue
            c = (Wz[:, np.searchsorted(cols, j)] @ Wz) / max(len(Wz) - 1, 1); c[np.searchsorted(cols, j)] = -np.inf
            peers = cols[np.argsort(-c)[:20]]
            for idx in g.index[g.stock == st]:
                t = di[ev.at[idx, 'date'].date()]
                P = M[max(0, t - 60):t + 1][:, peers]; pm = np.nanmean(np.where(np.isfinite(P), P, np.nan), axis=1)
                cnt = np.isfinite(P).sum(1)
                if cnt[-1] < 10: continue
                hist = pm[:-1][np.isfinite(pm[:-1])]
                if len(hist) < 40: continue
                k = ev.index.get_loc(idx); zp[k] = pm[-1] / hist.std(ddof=1); npeer[k] = cnt[-1]
    ev['zp'] = zp; ev['split'] = np.where(np.isnan(zp), 'unknown', np.where(zp <= -1, 'systematic', 'idiosyncratic'))
    print('split', ev.split.value_counts().to_dict(), flush=True)

    def trades(z):
        out = pd.DataFrame({'date': z.date.to_numpy(), 'symbol': z.symbol.to_numpy(), 'p_in': z.close.to_numpy(float)})
        post = (out.date >= REFORM).to_numpy(); lim = np.round(z.prev_close.to_numpy(float) * 1.2, 3); okb = ~(post & (out.p_in.to_numpy() >= lim - .0005))
        for h, px, sg, ad in [(1, 'close1', 'sig1', 'adv1'), (3, 'close3', 'sig3', 'adv3'), (5, 'close5', 'sig5', 'adv5')]:
            g_, n_ = net_return(out.p_in.to_numpy(), z[px].to_numpy(float), z.sig.to_numpy(float), z.adv.to_numpy(float), z[sg].to_numpy(float), z[ad].to_numpy(float))
            out[f'gross{h}'] = g_; out[f'net{h}'] = n_
        out['regime'] = np.where(post, 'post', 'pre')
        out['pbucket'] = pd.cut(out.p_in, [0, 110, 130, 1e9], labels=['<110', '110-130', '>130'], right=False)
        for c in ['split', 'zp']:
            if c in z: out[c] = z[c].to_numpy()
        return out[okb].reset_index(drop=True)
    E = trades(ev); E.to_parquet(DS5 / 's5a_event_trades.parquet')
    # control (a): same-day same price-bucket random CB whose stock has no event
    rng = np.random.default_rng(SEED)
    pool = xp[~xp.event].copy(); pool['pb'] = pd.cut(pool.close, [0, 110, 130, 1e9], labels=['<110', '110-130', '>130'], right=False)
    pidx = {k: g.index.to_numpy() for k, g in pool.groupby(['date', 'pb'], observed=True)}
    evb = ev.copy(); evb['pb'] = pd.cut(evb.close, [0, 110, 130, 1e9], labels=['<110', '110-130', '>130'], right=False)
    pick = [rng.choice(pidx[k]) if k in pidx else -1 for k in zip(evb.date, evb.pb)]
    C = trades(pool.loc[[i for i in pick if i >= 0]]); C.to_parquet(DS5 / 's5a_random_trades.parquet')
    rows = []
    for nm, T in [('event', E), ('random_same_day_bucket', C), ('systematic', E[E.split == 'systematic']), ('idiosyncratic', E[E.split == 'idiosyncratic'])]:
        for reg in ['pre', 'post', 'ALL']:
            q = T if reg == 'ALL' else T[T.regime == reg]
            for h in [1, 3, 5]: rows.append(dict(set=nm, regime=reg, h=h, **tstats(q, f'net{h}'), gross_mean=float(q[f'gross{h}'].mean()) if len(q) else np.nan))
    R = pd.DataFrame(rows)
    fam1 = (R.set == 'event') & (R.regime != 'ALL'); R['p_holm'] = np.nan; R.loc[fam1, 'p_holm'] = holm(R.loc[fam1, 'p_one'].fillna(1).to_numpy())
    pair = []
    for reg in ['pre', 'post', 'ALL']:
        for h in [1, 3, 5]:
            e = (E if reg == 'ALL' else E[E.regime == reg]).groupby('date')[f'net{h}'].mean(); c = (C if reg == 'ALL' else C[C.regime == reg]).groupby('date')[f'net{h}'].mean()
            d = (e - c).dropna(); pair.append(dict(comparison='event_minus_random', regime=reg, h=h, days=len(d), mean=float(d.mean()), hac_t=hac(d.to_numpy())))
            sy = E[(E.split == 'systematic') & ((E.regime == reg) | (reg == 'ALL'))].groupby('date')[f'net{h}'].mean(); idi = E[(E.split == 'idiosyncratic') & ((E.regime == reg) | (reg == 'ALL'))].groupby('date')[f'net{h}'].mean()
            d2 = (sy - idi).dropna(); t2 = hac(d2.to_numpy()) if len(d2) > 3 else np.nan
            pair.append(dict(comparison='systematic_minus_idiosyncratic', regime=reg, h=h, days=len(d2), mean=float(d2.mean()) if len(d2) else np.nan, hac_t=t2, p_one=float(1 - norm.cdf(t2)) if np.isfinite(t2) else np.nan))
    PR = pd.DataFrame(pair); f2 = (PR.comparison == 'systematic_minus_idiosyncratic') & (PR.regime == 'ALL'); PR['p_holm'] = np.nan; PR.loc[f2, 'p_holm'] = holm(PR.loc[f2, 'p_one'].fillna(1).to_numpy())
    # placebo (b): time shift within bond
    xs = xp.sort_values(['symbol', 'date']).reset_index(drop=True); xs['pos'] = xs.groupby('symbol').cumcount()
    evpos = xs[xs.event][['symbol', 'pos']]
    forbid = {sym: set(np.concatenate([np.arange(q - 5, q + 6) for q in g.pos])) for sym, g in evpos.groupby('symbol')}
    poolp = {sym: g.index[~g.pos.isin(forbid.get(sym, set()))].to_numpy() for sym, g in xs.groupby('symbol')}
    ev_syms = xs.loc[xs.event, 'symbol'].to_numpy(); prng = np.random.default_rng(SEED + 7); PL = []
    for d_ in range(20):
        idx = [prng.choice(poolp[sm]) for sm in ev_syms if len(poolp[sm])]
        P = trades(xs.loc[idx]); PL.append(dict(draw=d_, **{f'net{h}': float(P[f'net{h}'].mean()) for h in [1, 3, 5]}))
    PL = pd.DataFrame(PL); PL.to_csv(DS5 / 's5a_placebo.csv', index=False)
    # strata
    st = []
    for (reg, pb), q in E.groupby(['regime', 'pbucket'], observed=True): st.append(dict(dim='regime x price', value=f'{reg} {pb}', **tstats(q, 'net3')))
    for y, q in E.groupby(E.date.dt.year): st.append(dict(dim='year', value=str(y), **tstats(q, 'net3')))
    ST = pd.DataFrame(st)
    # portfolios: 3 sleeves, T close -> T+3 close
    cal = pd.DatetimeIndex(sorted(xp.date.unique()))
    def sleeves(T, col, H=3):
        coh = T[np.isfinite(T[col])].groupby('date')[col].mean(); navs = np.ones((H, len(cal)))
        for j in range(H):
            v = 1.0
            for i in range(len(cal)):
                if i >= H and (i - H) % H == j and cal[i - H] in coh.index: v *= 1 + coh[cal[i - H]]
                navs[j, i] = v
        nav = navs.mean(0); return pd.Series(np.r_[nav[0] - 1, nav[1:] / nav[:-1] - 1], index=cal)
    port = []
    for nm, T in [('event', E), ('random_same_day_bucket', C), ('systematic', E[E.split == 'systematic']), ('idiosyncratic', E[E.split == 'idiosyncratic'])]:
        r = sleeves(T, 'net3')
        for seg, m in [('ALL', np.ones(len(cal), bool)), ('S1', cal < '2022-01-01'), ('S2', (cal >= '2022-01-01') & (cal < '2024-01-01')), ('S3', cal >= '2024-01-01'), ('pre', cal < REFORM), ('post', cal >= REFORM)]:
            port.append(dict(set=nm, segment=seg, **performance(r[m].to_numpy())))
    PT = pd.DataFrame(port)
    for nm, df in [('s5a_tests', R), ('s5a_pairs', PR), ('s5a_strata', ST), ('s5a_portfolios', PT)]: df.to_csv(DS5 / f'{nm}.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    for df in [R, PR, PL.describe(), ST, PT]: print(df.round(5).to_string(), flush=True)
    m = R[fam1 & (R.h == 3)].set_index('regime')
    holds = bool(((m.p_holm < .05) & (m['mean'] > 0)).any() and (m['mean'] > 0).all())
    verdict = dict(events=len(E), random=len(C), split=ev.split.value_counts().to_dict(), main=m[['trades', 'days', 'mean', 'daily_mean', 'hac_t', 'p_holm']].to_dict('index'), S5a_holds=holds,
                   family2=PR[f2][['h', 'mean', 'hac_t', 'p_holm']].to_dict('records'), placebo_net3_mean=float(PL.net3.mean()), peak_rss_gib=peak_gib())
    (DS5 / 's5a_verdict.json').write_text(json.dumps(verdict, indent=2, default=str)); print('VERDICT', verdict)
    log5(dict(status='completed', item='S5a', job='s5a_daily', code_sha256=sha256(__file__), prereg_sha256=sha256(OUT / 's5/PREREG_S5.md'), **verdict))


if __name__ == '__main__':
    main()
