"""S6: screen-neighbour (code-adjacent) attention spillover, replication and post-publication decay. Pre-registered in s6/PREREG_S6.md."""
import sys, os
os.environ.setdefault('MIMALLOC_PURGE_DELAY', '0')
sys.path.insert(0, r'D:\quant\research_reframe\p0')
from common import *  # noqa
import gc
import numpy as np, pandas as pd
from scipy.stats import norm
from research_reframe.benchmark import hac
from research_reframe.decision import performance

DS6 = OUT / 'data/s6'; DS6.mkdir(exist_ok=True)
SEED = 20261201
B1 = pd.Timestamp('2020-12-04'); B2 = pd.Timestamp('2023-10-13')


def log6(row):
    row = {'trial_family': 's6_neighbors', 'scope': 's6', 'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(), **row}
    with ATTEMPTS.open('a', encoding='utf-8') as f: f.write(json.dumps(row, default=str, ensure_ascii=False) + '\n')


def lp(ref, rate, up=True):
    return ((ref * (1 + rate if up else 1 - rate)) * 100 + .500000001).floor() / 100


def build():
    cols = ['date', 'symbol', 'ret1', 'ret5', 'ret20', 'size_proxy', 'close', 'bars', 'amount', 'hold_resid1', 'hold_resid5', 'open', 'high', 'low', 'prev_close', 'factor', 'suspect_action', 'vol20', 'market_ret']
    p = read_panel(cols).filter(pl.col('symbol').str.ends_with('XSHG') | pl.col('symbol').str.ends_with('XSHE')).sort(['symbol', 'date'])
    code = pl.col('symbol').str.slice(0, 3)
    p = p.with_columns(
        pl.when(code.is_in(['688', '689']) | (code.is_in(['300', '301']) & (pl.col('date') >= datetime.date(2020, 8, 24)))).then(.20).otherwise(.10).alias('rate'),
        (pl.col('prev_close').cast(pl.Float64) * pl.col('factor').shift(1).over('symbol').cast(pl.Float64) / pl.col('factor').cast(pl.Float64)).alias('ref'),
        pl.col('date').min().over('symbol').alias('fd'), pl.col('date').cum_count().over('symbol').alias('age'),
        (pl.col('ret1').fill_null(0).log1p().rolling_sum(10, min_samples=1).over('symbol').exp() - 1).alias('R10'),
        pl.col('ret1').is_not_null().cast(pl.Int32).rolling_sum(10, min_samples=1).over('symbol').alias('n10'),
        (pl.col('amount') > 0).cast(pl.Int32).rolling_sum(20, min_samples=1).over('symbol').alias('tr20'))
    c = pl.col('close').cast(pl.Float64); near = lambda x, y: (x - y).abs() < .0051; one = pl.col('high') == pl.col('low')
    main = ~(code.is_in(['300', '301', '688', '689']))
    ev5 = main & (pl.col('amount') > 0) & one & (near(c, lp(pl.col('ref'), .05)) | near(c, lp(pl.col('ref'), .05, False))) & ~(near(c, lp(pl.col('ref'), .10)) | near(c, lp(pl.col('ref'), .10, False)))
    p = p.with_columns(ev5.fill_null(False).cum_max().over('symbol').alias('susp_st'),
                       pl.when(pl.col('n10') >= 8).then(pl.col('R10')).otherwise(None).alias('R10'))
    ao = pl.col('open').cast(pl.Float64) * pl.col('factor').cast(pl.Float64)
    p = p.with_columns(ao.alias('ao'), lp(pl.col('ref'), pl.col('rate')).shift(-1).over('symbol').alias('Un'), pl.col('open').shift(-1).over('symbol').alias('praw1'),
                       pl.col('open').shift(-6).over('symbol').alias('praw6'), pl.col('vol20').shift(5).over('symbol').alias('sig_x'), pl.col('size_proxy').shift(5).over('symbol').alias('adv_x'),
                       pl.col('date').shift(-6).over('symbol').alias('date6'))
    p = p.with_columns((ao.shift(-6).over('symbol') / ao.shift(-1).over('symbol') - 1).alias('R5x'), ((pl.col('praw1').cast(pl.Float64) - pl.col('Un')).abs() < .0051).fill_null(True).alias('olim'))
    elig = (pl.col('bars') >= 200) & (pl.col('amount') > 0) & (pl.col('close') >= 2) & (pl.col('tr20') >= 10) & ~pl.col('susp_st') & ~pl.col('suspect_action') & ((pl.col('fd') == datetime.date(2020, 1, 2)) | (pl.col('age') >= 250))
    p = p.with_columns(elig.alias('elig'), (pl.col('ret1') - pl.col('market_ret')).alias('e'))
    dates = p['date'].unique().sort().to_list(); syms = p['symbol'].unique().sort().to_list()
    di = {d: i for i, d in enumerate(dates)}; si = {s: i for i, s in enumerate(syms)}
    r = np.array([di[d] for d in p['date'].to_list()]); s = np.array([si[x] for x in p['symbol'].to_list()]); shp = (len(dates), len(syms))
    def mat(col, dtype=np.float32, fill=np.nan):
        a = np.full(shp, fill, dtype); a[r, s] = p[col].to_numpy().astype(dtype); return a
    M = {k: mat(k) for k in ['R10', 'ret1', 'ret5', 'ret20', 'size_proxy', 'hold_resid5', 'hold_resid1', 'e', 'R5x', 'praw1', 'praw6', 'sig_x', 'adv_x', 'vol20']}
    M['exist'] = np.zeros(shp, bool); M['exist'][r, s] = True
    M['elig'] = np.zeros(shp, bool); M['elig'][r, s] = p['elig'].to_numpy()
    M['olim'] = np.ones(shp, bool); M['olim'][r, s] = p['olim'].to_numpy()
    d6 = p['date6'].to_numpy(); D6 = np.full(shp, np.datetime64('NaT'), 'datetime64[ms]'); D6[r, s] = d6; M['date6'] = D6
    exch = np.array([0 if x.endswith('XSHG') else 1 for x in syms]); num = np.array([int(x[:6]) for x in syms])
    del p, r, s; gc.collect()
    return M, pd.DatetimeIndex(dates), syms, exch, num


def shift_mean(vals, offsets):
    n = len(vals); out = np.full((n, len(offsets)), np.nan, np.float32)
    for j, k in enumerate(offsets):
        if k > 0: out[:n - k, j] = vals[k:]
        else: out[-k:, j] = vals[:n + k]
    with np.errstate(all='ignore'):
        return np.nanmean(out, axis=1)


def wmean_shift(vals, w, offsets):
    n = len(vals); num_ = np.zeros(n); den = np.zeros(n)
    for k in offsets:
        v = np.full(n, np.nan); ww = np.full(n, np.nan)
        if k > 0: v[:n - k] = vals[k:]; ww[:n - k] = w[k:]
        else: v[-k:] = vals[:n + k]; ww[-k:] = w[:n + k]
        ok = np.isfinite(v) & np.isfinite(ww) & (ww > 0); num_[ok] += v[ok] * ww[ok]; den[ok] += ww[ok]
    with np.errstate(all='ignore'): return np.where(den > 0, num_ / den, np.nan)


def rank(x):
    o = np.argsort(x, kind='stable'); r = np.empty(len(x)); r[o] = np.arange(len(x)); return r


def wins(x):
    lo, hi = np.nanpercentile(x, [1, 99]); return np.clip(x, lo, hi)


def main():
    watchdog()
    M, dates, syms, exch, num = build(); D_, S_ = M['R10'].shape
    print('matrices', M['R10'].shape, 'peak', round(peak_gib(), 2), flush=True)
    near = [-5, -4, -3, -2, -1, 1, 2, 3, 4, 5]; far = [-55, -54, -53, -52, -51, 51, 52, 53, 54, 55]
    order = {x: np.flatnonzero(exch == x)[np.argsort(num[exch == x])] for x in (0, 1)}
    LOC = {k: np.full((D_, S_), np.nan, np.float32) for k in ['code', 'code_vw', 'far', 'corr']}
    for d in range(D_):
        for x in (0, 1):
            idx = order[x][M['exist'][d, order[x]]]
            v = M['R10'][d, idx]
            LOC['code'][d, idx] = shift_mean(v, near); LOC['far'][d, idx] = shift_mean(v, far)
            LOC['code_vw'][d, idx] = wmean_shift(v, M['size_proxy'][d, idx], near)
    # correlation neighbours, monthly, 60 prior days of residual returns
    months = sorted({(t.year, t.month) for t in dates})
    for (y, m) in months:
        rows = np.flatnonzero((dates.year == y) & (dates.month == m)); first = rows[0]
        if first < 40: continue
        W = M['e'][max(0, first - 60):first]; okc = np.isfinite(W).sum(0) >= 40; cols = np.flatnonzero(okc)
        Z = W[:, okc]; Z = np.nan_to_num((Z - np.nanmean(Z, 0)) / np.nanstd(Z, 0)).astype(np.float32)
        C = (Z.T @ Z) / max(len(Z) - 1, 1); np.fill_diagonal(C, -np.inf)
        top = cols[np.argpartition(-C, 10, axis=1)[:, :10]]
        for d in rows:
            with np.errstate(all='ignore'):
                LOC['corr'][d, cols] = np.nanmean(M['R10'][d][top], axis=1)
        del C, Z
    print('neighbour returns built, peak', round(peak_gib(), 2), flush=True)

    def day_ic(d, loc, extra=None, controls='full', keep=None):
        y5 = M['hold_resid5'][d]; y1 = M['hold_resid1'][d]
        Xc = [M['R10'][d]] if controls == 'paper' else [M['R10'][d], M['ret1'][d], M['ret5'][d], M['ret20'][d], np.log(M['size_proxy'][d])]
        if extra is not None: Xc = Xc + [extra]
        ok = M['elig'][d] & np.isfinite(loc) & np.all([np.isfinite(c) for c in Xc], axis=0)
        if ok.sum() < 100: return np.nan, np.nan, None
        X = np.column_stack([np.ones(ok.sum())] + [wins(c[ok].astype(float)) for c in Xc]); yv = wins(loc[ok].astype(float))
        res = yv - X @ np.linalg.lstsq(X, yv, rcond=None)[0]
        out = []
        for y in (y5, y1):
            g = np.isfinite(y[ok])
            out.append(np.corrcoef(rank(res[g]), rank(y[ok][g]))[0, 1] if g.sum() >= 100 else np.nan)
        if keep is not None: keep[d, np.flatnonzero(ok)] = res
        return out[0], out[1], None
    RL = np.full((D_, S_), np.nan, np.float32)
    variants = {'main': (LOC['code'], None, 'full'), 'paper': (LOC['code'], None, 'paper'), 'vw': (LOC['code_vw'], None, 'full'), 'far': (LOC['far'], None, 'full'),
                'corr': (LOC['corr'], None, 'full'), 'main_beyond_corr': (LOC['code'], 'corr', 'full')}
    ic = {}
    for nm, (loc, extra, ctl) in variants.items():
        a5 = np.full(D_, np.nan); a1 = np.full(D_, np.nan)
        for d in range(D_):
            a5[d], a1[d], _ = day_ic(d, loc[d], LOC['corr'][d] if extra == 'corr' else None, ctl, RL if nm == 'main' else None)
        ic[nm + '_h5'] = a5; ic[nm + '_h1'] = a1
        print('IC', nm, round(np.nanmean(a5), 5), round(np.nanmean(a1), 5), flush=True)
    # random neighbours (20 draws)
    rnd = []
    for k in range(20):
        rng = np.random.default_rng(SEED + k); a5 = np.full(D_, np.nan); a1 = np.full(D_, np.nan)
        for d in range(D_):
            loc = np.full(S_, np.nan, np.float32)
            for x in (0, 1):
                idx = order[x][M['exist'][d, order[x]]]; n = len(idx)
                pk = rng.integers(0, n, size=(n, 10)); self_ = pk == np.arange(n)[:, None]; pk[self_] = (pk[self_] + 1) % n
                with np.errstate(all='ignore'): loc[idx] = np.nanmean(M['R10'][d, idx[pk]], axis=1)
            a5[d], a1[d], _ = day_ic(d, loc)
        rnd.append(dict(draw=k, ic_h5=float(np.nanmean(a5)), ic_h1=float(np.nanmean(a1)))); print('random', k, rnd[-1], flush=True)
    RND = pd.DataFrame(rnd); RND.to_csv(DS6 / 'random_placebo.csv', index=False)
    IC = pd.DataFrame(ic, index=dates); IC.to_parquet(DS6 / 'daily_ic.parquet')
    # ---- summaries
    def seg_stats(s):
        a = s.dropna(); t = hac(a.to_numpy()) if len(a) > 10 else np.nan
        return dict(days=len(a), mean_ic=float(a.mean()) if len(a) else np.nan, hac_t=t, p_one=float(1 - norm.cdf(t)) if np.isfinite(t) else np.nan)
    rows = []
    segs = [('ALL', np.ones(D_, bool)), ('pre_B1', dates < B1), ('post_B1', dates >= B1), ('B1_B2', (dates >= B1) & (dates < B2)), ('post_B2', dates >= B2),
            ('S1', dates < '2022-01-01'), ('S2', (dates >= '2022-01-01') & (dates < '2024-01-01')), ('S3', dates >= '2024-01-01')] + [(str(y), dates.year == y) for y in range(2020, 2027)]
    for col in IC.columns:
        for sg, m in segs: rows.append(dict(variant=col, segment=sg, **seg_stats(IC[col][m])))
    SUM = pd.DataFrame(rows); SUM.to_csv(DS6 / 'ic_summary.csv', index=False)
    A = SUM[(SUM.segment == 'ALL') & SUM.variant.isin(['main_h5', 'main_h1'])].copy()
    p = A.p_one.to_numpy(); o = np.argsort(p); adj = np.empty(2); run_ = 0
    for r_, j in enumerate(o): run_ = max(run_, (2 - r_) * p[j]); adj[j] = min(1, run_)
    A['p_holm'] = adj
    rep_ok = bool((A.set_index('variant').loc['main_h5', 'p_holm'] < .05 or A.set_index('variant').loc['main_h1', 'p_holm'] < .05)
                  and A.set_index('variant').loc['main_h5', 'mean_ic'] > RND.ic_h5.max())
    # ---- decay tests (main h5, also h1 and paper)
    def nw_post(s, brk, start=None, end=None):
        a = s.copy()
        if start is not None: a = a[a.index >= start]
        if end is not None: a = a[a.index < end]
        a = a.dropna(); X = np.column_stack([np.ones(len(a)), (a.index >= brk).astype(float)]); y = a.to_numpy()
        b = np.linalg.lstsq(X, y, rcond=None)[0]; u = y - X @ b; Xu = X * u[:, None]; S = Xu.T @ Xu
        for L in range(1, 7): G = Xu[L:].T @ Xu[:-L]; S += (1 - L / 7) * (G + G.T)
        inv = np.linalg.inv(X.T @ X); V = inv @ S @ inv; t = b[1] / np.sqrt(V[1, 1])
        return float(b[0]), float(b[1]), float(t), float(norm.cdf(t))
    dec = []
    for col in ['main_h5', 'main_h1', 'paper_h5', 'paper_h1', 'vw_h5']:
        s = IC[col]; pre = s[s.index < B1].dropna(); W = len(pre)
        a, b, t, p1 = nw_post(s, B1)
        post_w = s[s.index >= B1].dropna().iloc[:W]; Dreal = float(pre.mean() - post_w.mean())
        brks = [dates[np.flatnonzero((dates.year == y) & (dates.month == m))[0]] for y in range(2021, 2026) for m in range(1, 13) if pd.Timestamp(y, m, 1) >= pd.Timestamp('2021-06-01') and pd.Timestamp(y, m, 1) <= pd.Timestamp('2025-08-01')]
        Dpl = []
        for bk in brks:
            prev = s[s.index < bk].dropna().iloc[-W:]; nxt = s[s.index >= bk].dropna().iloc[:W]
            if len(prev) == W and len(nxt) == W: Dpl.append(prev.mean() - nxt.mean())
        Dpl = np.array(Dpl); pp = float((1 + (Dpl >= Dreal).sum()) / (1 + len(Dpl)))
        a2, b2, t2, p2 = nw_post(s, B2, start=B1)
        pre_t = hac(pre.to_numpy())
        dec.append(dict(variant=col, pre_days=W, pre_mean=float(pre.mean()), pre_hac_t=pre_t, pre_p_one=float(1 - norm.cdf(pre_t)), post_mean=float(s[s.index >= B1].mean()), post_hac_t=hac(s[s.index >= B1].dropna().to_numpy()),
                        b_post_B1=b, t_post_B1=t, p_one_decline_B1=p1, D_symmetric=Dreal, placebo_n=len(Dpl), placebo_D_mean=float(Dpl.mean()), placebo_D_q95=float(np.quantile(Dpl, .95)), placebo_p=pp,
                        b_post_B2=b2, t_post_B2=t2, p_one_decline_B2=p2))
    DEC = pd.DataFrame(dec); DEC.to_csv(DS6 / 'decay_tests.csv', index=False)
    m5 = DEC.set_index('variant').loc['main_h5']
    pre_sig = m5.pre_p_one < .05; decline = (m5.b_post_B1 < 0) and (m5.p_one_decline_B1 < .05) and (m5.placebo_p < .05)
    post_sig = (m5.post_mean > 0) and (1 - norm.cdf(m5.post_hac_t) < .05)
    decay_verdict = 'supports' if (pre_sig and decline) else ('does_not_support' if pre_sig else 'inconclusive')
    # ---- quintile portfolios on RLOCAL main (T+1 open -> T+6 open, exclude open-limit)
    V = 20000.
    def net(gross, pin, pout, sig, adv, sigx, advx, d6):
        def f(val, P, s, a, sell, dd):
            s = np.where(np.isfinite(s), s, .02); a = np.where(np.isfinite(a) & (a > 0), a, 1e7)
            stamp = np.where(pd.to_datetime(dd) >= pd.Timestamp('2023-08-28'), .0005, .001) if sell else 0.
            return np.maximum(5., val * .0002) + val * np.maximum(.0005, .005 / P) + val * np.minimum(.1, np.maximum(s, 0) * np.sqrt(val / a)) + val * stamp
        fb = f(V, pin, sig, adv, False, None); vs = V * (1 + gross); fs = f(vs, pout, sigx, advx, True, d6); return (vs - fs) / (V + fb) - 1
    cohorts = {k: {} for k in ['Q5', 'Q1', 'spread']}
    for d in range(D_):
        r = RL[d]; ok = np.isfinite(r) & np.isfinite(M['R5x'][d]) & ~M['olim'][d]
        if ok.sum() < 100: continue
        ix = np.flatnonzero(ok); q = np.floor(rank(r[ix]) * 5 / len(ix)).astype(int)
        g = M['R5x'][d, ix].astype(float)
        n_ = net(g, M['praw1'][d, ix], M['praw6'][d, ix], M['vol20'][d, ix], M['size_proxy'][d, ix], M['sig_x'][d, ix], M['adv_x'][d, ix], M['date6'][d, ix])
        cohorts['Q5'][dates[d]] = float(np.nanmean(n_[q == 4])); cohorts['Q1'][dates[d]] = float(np.nanmean(n_[q == 0]))
        cohorts['spread'][dates[d]] = float(np.nanmean(g[q == 4]) - np.nanmean(g[q == 0]))
    def sleeves(coh, H=5):
        navs = np.ones((H, D_))
        for j in range(H):
            v = 1.0
            for i in range(D_):
                if i >= H and (i - H) % H == j and dates[i - H] in coh and np.isfinite(coh[dates[i - H]]): v *= 1 + coh[dates[i - H]]
                navs[j, i] = v
        nav = navs.mean(0); return pd.Series(np.r_[nav[0] - 1, nav[1:] / nav[:-1] - 1], index=dates)
    port = []
    for nm, coh in [('Q5_long_net', cohorts['Q5']), ('Q1_long_net', cohorts['Q1']), ('Q5_minus_Q1_gross', cohorts['spread'])]:
        rr = sleeves(coh)
        for sg, m in [('ALL', np.ones(D_, bool)), ('S1', dates < '2022-01-01'), ('S2', (dates >= '2022-01-01') & (dates < '2024-01-01')), ('S3', dates >= '2024-01-01'), ('pre_B1', dates < B1), ('post_B1', dates >= B1)]:
            port.append(dict(set=nm, segment=sg, **performance(rr[m].to_numpy())))
    PT = pd.DataFrame(port); PT.to_csv(DS6 / 'quintile_portfolios.csv', index=False)
    np.save(DS6 / 'rlocal_main.npy', RL); pd.Series(syms).to_csv(DS6 / 'symbols.csv', index=False); pd.Series(dates).to_csv(DS6 / 'dates.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    print(A.round(5).to_string()); print(SUM[SUM.segment.isin(['ALL', 'pre_B1', 'post_B1', 'post_B2'])].round(5).to_string()); print(DEC.round(5).to_string()); print(RND.describe().round(5)); print(PT.round(4).to_string())
    print(SUM[(SUM.variant.isin(['main_h5', 'paper_h5'])) & SUM.segment.str.match(r'^\d{4}$')].round(5).to_string())
    verdict = dict(replication_holds=rep_ok, replication=A[['variant', 'mean_ic', 'hac_t', 'p_holm']].to_dict('records'), random_ic_h5_max=float(RND.ic_h5.max()),
                   decay_verdict=decay_verdict, post_B1_still_significant=bool(post_sig), decay_main_h5=m5.to_dict(), peak_rss_gib=peak_gib())
    (DS6 / 'verdict.json').write_text(json.dumps(verdict, indent=2, default=str)); print('VERDICT', verdict)
    log6(dict(status='completed', item='S6', job='s6_neighbors', code_sha256=sha256(__file__), prereg_sha256=sha256(OUT / 's6/PREREG_S6.md'), **verdict))


if __name__ == '__main__':
    main()
