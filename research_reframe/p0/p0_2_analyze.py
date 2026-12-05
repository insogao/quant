"""P0-2 stage 2: A (descriptive buyability), B (ex-ante entry grid, tick costs, Holm), C (decomposition)."""
from common import *
import numpy as np, pandas as pd
from scipy.stats import norm
from research_reframe.benchmark import hac
from research_reframe.decision import performance

watchdog()
TP = {'1330': 810, '1400': 840, '1430': 870, '1450': 890, '1457': 897}
KS = [0.7, 0.8, 0.9]; V = 20000.
BUCKETS = [(0, 3, '<3'), (3, 5, '3-5'), (5, 10, '5-10'), (10, 20, '10-20'), (20, 1e12, '>=20')]
TOL = .005


def load():
    c = pl.read_parquet(DP0 / 'p0_2_stockdays.parquet')
    a = pl.read_parquet(sorted((DP0 / 'p0_2_minute_agg').glob('*.parquet')))
    m = pl.read_parquet(DP0 / 'p0_2_market_rows.parquet')
    assert a['date'].max() < CUTOFF and m['date'].max() < CUTOFF
    x = a.join(c, on=['symbol', 'date'], how='inner').with_columns(pl.when(pl.col('variant') == 'st5').then(pl.col('U5')).otherwise(pl.col('U')).alias('Uv'),
                                                                 pl.when(pl.col('variant') == 'st5').then(.05).otherwise(pl.col('rate')).alias('ratev'))
    mk = m.sort('row'); assert (mk['row'].to_numpy() == np.arange(len(mk))).all()
    arr = {k: mk[k].to_numpy().astype(float) for k in ['open', 'close', 'factor', 'vol20', 'size_proxy']}
    arr['date'] = mk['date'].to_numpy()
    return x.to_pandas(), arr


def exits(x, arr, k):
    col = x[f'exit{k}_row'].to_numpy(dtype=float); carry = np.isnan(col)
    er = np.where(carry, x.last_row.to_numpy(dtype=float), col).astype(int)
    raw = np.where(carry, arr['close'][er], arr['open'][er]); px = raw * arr['factor'][er]
    return px, raw, arr['vol20'][er - 1], arr['size_proxy'][er - 1], pd.to_datetime(arr['date'][er]), carry


def fees_buy(P, sig, adv):
    sig = np.where(np.isfinite(sig), sig, .02); adv = np.where(np.isfinite(adv), adv, 1e7)
    return np.maximum(5., V * .0002) + V * np.maximum(.0005, .005 / P) + V * np.minimum(.1, np.maximum(sig, 0) * np.sqrt(V / np.maximum(adv, 1)))


def fees_sell(value, Praw, sig, adv, date, sig0, adv0):
    sig = np.where(np.isfinite(sig), sig, sig0); adv = np.where(np.isfinite(adv), adv, adv0)
    sig = np.where(np.isfinite(sig), sig, .02); adv = np.where(np.isfinite(adv), adv, 1e7)
    stamp = np.where(date >= pd.Timestamp('2023-08-28'), .0005, .001)
    return np.maximum(5., value * .0002) + value * np.maximum(.0005, .005 / Praw) + value * np.minimum(.1, np.maximum(sig, 0) * np.sqrt(value / np.maximum(adv, 1))) + value * stamp


def trade_returns(z, P, arr):
    """z: candidate rows (pandas), P: raw entry price. Returns DataFrame with net/gross for exits 1,2."""
    out = pd.DataFrame({'date': pd.to_datetime(z.date.to_numpy()), 'symbol': z.symbol.to_numpy(), 'board': z.board.to_numpy(), 'P': P, 'close_T': z.close.to_numpy().astype(float), 'factor_T': z.factor.to_numpy().astype(float), 'U': z.Uv.to_numpy(), 'sealed_close': (z.close_1500.to_numpy() >= z.Uv.to_numpy() - TOL)})
    fb = fees_buy(P, z.sigma_buy.to_numpy().astype(float), z.adv_buy.to_numpy().astype(float))
    for k in [1, 2]:
        px, praw, sig, adv, dts, carry = exits(z, arr, k)
        gross = px / (P * out.factor_T.to_numpy()) - 1
        vs = V * (1 + gross)
        fs = fees_sell(vs, praw, sig, adv, dts, z.sigma_buy.to_numpy().astype(float), z.adv_buy.to_numpy().astype(float))
        out[f'gross{k}'] = gross; out[f'net{k}'] = (vs - fs) / (V + fb) - 1; out[f'carry{k}'] = carry; out[f'exitpx{k}'] = px
    out['bucket'] = pd.cut(out.P, [b[0] for b in BUCKETS] + [1e12], labels=[b[2] for b in BUCKETS], right=False)
    out['year'] = out.date.dt.year
    return out


def stats(tr, col):
    t = tr[np.isfinite(tr[col])]
    if not len(t): return dict(trades=0)
    daily = t.groupby('date')[col].mean()
    ht = hac(daily.to_numpy())
    return dict(trades=len(t), days=len(daily), mean_net=float(t[col].mean()), median=float(t[col].median()), win=float((t[col] > 0).mean()), hac_t=ht, p_one=float(1 - norm.cdf(ht)) if np.isfinite(ht) else np.nan)


def select(x, t, lo, hi):
    tt = TP[t]; r = x[f'close_{t}'] / x.ref - 1
    untouched = x[f'hh_{t}'] < x.Uv - TOL
    fill = (x[f'voln_{t}'] > 0) & (x[f'lown_{t}'] < x.Uv - TOL)
    cond = (r >= lo * x.ratev - 1e-9) & untouched
    if hi is not None: cond = cond & (r < hi * x.ratev - 1e-9)
    return cond, fill


def portfolio(tr, col, cal):
    s = tr[np.isfinite(tr[col])].groupby('date')[col].mean().reindex(cal).fillna(0.)
    rows = []
    for seg, mask in [('ALL', np.ones(len(cal), bool)), ('S1', cal < '2022-01-01'), ('S2', (cal >= '2022-01-01') & (cal < '2024-01-01')), ('S3', cal >= '2024-01-01')]:
        rows.append(dict(segment=seg, active_days=int((s[mask] != 0).sum()), **performance(s[mask].to_numpy())))
    return rows


def part_A(x):
    a = x[(x.variant == 'board') & x.A_event].copy()
    U = a.Uv.to_numpy(); never = a.close_1500.to_numpy() < U - TOL
    lb = a.last_below.to_numpy(dtype=float); clb = a.close_last_below.to_numpy(dtype=float)
    nxt = np.where(lb == 690, 781, lb + 1)
    mstar = np.where(never, np.inf, np.where(np.isnan(lb), 570, np.where(clb >= U - TOL, lb, nxt)))
    a['mstar'] = mstar
    a['stratum'] = np.where(a.close_1500 >= U - TOL, 'T收盘封板', np.where(a.first_touch.notna(), 'T盘中触及未封', 'T从未触及'))
    rows = []
    for st, q in [('全样本', a)] + list(a.groupby('stratum')):
        for t, tt in TP.items():
            buy = (q[f'voln_{t}'] > 0) & (q[f'lown_{t}'] < q.Uv - TOL)
            rows.append(dict(stratum=st, t=t, n=len(q), sealed_share=float((q.mstar <= tt).mean()), buyable_share=float(buy.mean())))
    by_year = []
    for y, q in a.groupby(pd.to_datetime(a.date).dt.year):
        buy = (q['voln_1430'] > 0) & (q['lown_1430'] < q.Uv - TOL)
        by_year.append(dict(year=y, n=len(q), sealed_1430=float((q.mstar <= 870).mean()), buyable_1430=float(buy.mean()), closed_sealed=float((q.close_1500 >= q.Uv - TOL).mean())))
    return pd.DataFrame(rows), pd.DataFrame(by_year)


def grid(x, arr, label, exclude_st=False):
    base = x[x.variant == ('st5' if label == 'st5' else 'board')]
    if exclude_st: base = base[~base.susp_st]
    res, trades = [], {}
    for t in TP:
        groups = {f'k{k}': (k, None) for k in KS}; groups['ctrl_50_70'] = (0.5, 0.7)
        for g, (lo, hi) in groups.items():
            cond, fill = select(base, t, lo, hi)
            z = base[cond & fill]; P = (z[f'amtn_{t}'] / z[f'voln_{t}']).to_numpy()
            tr = trade_returns(z, P, arr); trades[(t, g)] = tr
            for k in [1, 2]:
                res.append(dict(variant=label, t=t, group=g, exit=f'T+{k}', candidates=int(cond.sum()), fill_rate=float(fill[cond].mean()) if cond.sum() else np.nan, sealed_close_share=float(tr.sealed_close.mean()) if len(tr) else np.nan, carry=int(tr[f'carry{k}'].sum()), **stats(tr, f'net{k}'), mean_gross=float(tr[f'gross{k}'].mean()) if len(tr) else np.nan))
        if label == 'board':
            z = base[base.random_pick]; cond, fill = select(z, t, -10, None); zz = z[fill]
            tr = trade_returns(zz, (zz[f'amtn_{t}'] / zz[f'voln_{t}']).to_numpy(), arr); trades[(t, 'random')] = tr
            for k in [1, 2]: res.append(dict(variant=label, t=t, group='random', exit=f'T+{k}', candidates=len(z), fill_rate=float(fill.mean()), sealed_close_share=float(tr.sealed_close.mean()), carry=int(tr[f'carry{k}'].sum()), **stats(tr, f'net{k}'), mean_gross=float(tr[f'gross{k}'].mean())))
    for k in KS:  # closing-auction optimistic group
        cond, _ = select(base, '1457', k, None); z = base[cond & base.close_1500.notna()]
        tr = trade_returns(z, z.close_1500.to_numpy().astype(float), arr); trades[('close', f'k{k}')] = tr
        for e in [1, 2]: res.append(dict(variant=label, t='1500close', group=f'k{k}_optimistic', exit=f'T+{e}', candidates=int(cond.sum()), fill_rate=1., sealed_close_share=float(tr.sealed_close.mean()), carry=int(tr[f'carry{e}'].sum()), **stats(tr, f'net{e}'), mean_gross=float(tr[f'gross{e}'].mean())))
    return pd.DataFrame(res), trades


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, j in enumerate(o): run = max(run, (m - r) * p[j]); adj[j] = min(1, run)
    return adj


def main():
    x, arr = load(); print('loaded', x.shape, 'peak GiB', round(peak_gib(), 2), flush=True)
    A, Ay = part_A(x); A.to_csv(DP0 / 'p0_2_A.csv', index=False); Ay.to_csv(DP0 / 'p0_2_A_by_year.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); print(A.to_string()); print(Ay.to_string(), flush=True)
    a_pass = float(A[(A.stratum == '全样本') & (A.t == '1430')].buyable_share.iloc[0]) >= 0.10
    G, trades = grid(x, arr, 'board')
    fam = (G.group.isin([f'k{k}' for k in KS])) & G.t.isin(list(TP))
    G['p_holm'] = np.nan; G.loc[fam, 'p_holm'] = holm(G.loc[fam, 'p_one'].fillna(1).to_numpy())
    # year sign
    yrs = []
    for (t, g), tr in trades.items():
        for k in [1, 2]:
            col = f'net{k}'
            ym = tr.groupby('year')[col].mean() if len(tr) else pd.Series(dtype=float)
            yrs.append(dict(t=t if t != 'close' else '1500close', group=g if t != 'close' else g + '_optimistic', exit=f'T+{k}', years_pos=int((ym > 0).sum()), years_neg=int((ym < 0).sum()), **{f'y{y}': ym.get(y, np.nan) for y in range(2020, 2027)}))
    Y = pd.DataFrame(yrs); G = G.merge(Y, on=['t', 'group', 'exit'], how='left')
    G.to_csv(DP0 / 'p0_2_B_grid.csv', index=False); print(G.drop(columns=[f'y{y}' for y in range(2020, 2027)]).to_string(), flush=True)
    famG = G[fam]
    ok = famG[(famG.p_holm < 0.05) & (famG.mean_net > 0) & (famG.years_pos >= 3)]
    b_pass = len(ok) > 0
    best = famG.sort_values('mean_net', ascending=False).iloc[0]
    bt, bg, bk = best.t, best.group, int(best.exit[-1])
    print('BEST', bt, bg, best.exit, best.mean_net, best.hac_t, best.p_holm, flush=True)
    # sensitivities
    G_ex, _ = grid(x, arr, 'board_exclST', exclude_st=True); G_ex.to_csv(DP0 / 'p0_2_B_grid_excl_suspST.csv', index=False)
    G_st5, _ = grid(x, arr, 'st5'); G_st5.to_csv(DP0 / 'p0_2_B_grid_st5.csv', index=False)
    # breakdowns for best group and its controls
    cal = pd.DatetimeIndex(sorted(pd.to_datetime(np.unique(arr['date'][arr['date'] >= np.datetime64('2020-01-02')]))))
    port, brk = [], []
    best1 = famG[famG.exit == 'T+1'].sort_values('mean_net', ascending=False).iloc[0]
    sets = {f'best_T+{bk} {bt} {bg}': (trades[(bt, bg)], f'net{bk}'), f'best_T+1 {best1.t} {best1.group}': (trades[(best1.t, best1.group)], 'net1'),
            f'ctrl_50_70 {best1.t}': (trades[(best1.t, 'ctrl_50_70')], 'net1'), f'random {best1.t}': (trades[(best1.t, 'random')], 'net1'),
            f'close_optimistic {best1.group}': (trades[('close', best1.group)], 'net1')}
    for name, (tr, col) in sets.items():
        for r in portfolio(tr, col, cal): port.append(dict(set=name, **r))
        for dim in ['year', 'board', 'bucket']:
            for v, q in tr.groupby(dim, observed=True): brk.append(dict(set=name, dim=dim, value=str(v), **stats(q, col)))
    port = pd.DataFrame(port); brk = pd.DataFrame(brk); port.to_csv(DP0 / 'p0_2_portfolios.csv', index=False); brk.to_csv(DP0 / 'p0_2_breakdowns.csv', index=False)
    print(port.to_string()); print(brk.to_string(), flush=True)
    # C decomposition (always computed; interpreted only if A passes)
    tr = trades[(bt, bg)]; col = f'net{bk}'
    intr = np.log(tr.close_T / tr.P); tot = np.log1p(tr[f'gross{bk}']); ov = tot - intr
    C = [dict(subset='all', n=len(tr), mean_log_total=tot.mean(), mean_log_intraday=intr.mean(), mean_log_after_close=ov.mean(), after_close_share=ov.mean() / tot.mean())]
    for s, q in tr.groupby('sealed_close'):
        i2 = np.log(q.close_T / q.P); t2 = np.log1p(q[f'gross{bk}'])
        C.append(dict(subset='T收盘封板' if s else 'T收盘未封', n=len(q), mean_log_total=t2.mean(), mean_log_intraday=i2.mean(), mean_log_after_close=(t2 - i2).mean(), after_close_share=(t2 - i2).mean() / t2.mean(), mean_net=q[col].mean()))
    C = pd.DataFrame(C); C.to_csv(DP0 / 'p0_2_C.csv', index=False); print(C.to_string())
    verdict = dict(A_buyable_1430=float(A[(A.stratum == '全样本') & (A.t == '1430')].buyable_share.iloc[0]), A_pass=a_pass, B_pass=b_pass, n_holm_sig=int((famG.p_holm < 0.05).sum()), n_holm_sig_pos_years=len(ok),
                   best=dict(t=bt, group=bg, exit=best.exit, mean_net=best.mean_net, hac_t=best.hac_t, p_holm=best.p_holm, years_pos=int(best.years_pos), trades=int(best.trades)),
                   C_after_close_share=float(C.iloc[0].after_close_share), peak_rss_gib=peak_gib())
    (DP0 / 'p0_2_verdict.json').write_text(json.dumps(verdict, indent=2, default=str)); print('VERDICT', verdict)
    log_attempt(dict(status='completed', item='P0-2', job='p0_2_analysis', code_sha256=sha256(__file__), prereg_sha256=sha256(P0 / 'PREREG_P0_2.md'), **verdict))


if __name__ == '__main__':
    main()
