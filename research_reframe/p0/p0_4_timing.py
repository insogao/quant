"""P0-4: information-value bound of style timing/gating + S-map state-dependence test."""
from common import *
import numpy as np, pandas as pd

watchdog()
D = datetime.date
TRAIN_END = pd.Timestamp('2021-12-31'); TEST_START = pd.Timestamp('2022-01-01')
STATES = ['mvol', 'amt', 'n_up', 'n_dn', 'micro_rs', 'rev_disp']
BASKETS = ['micro', 'loser', 'EW', 'CSI1000']
COST = 0.0015
RNG = np.random.default_rng(20261201)
THETAS = [0, 0.1, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8]


def limit_price_hits(d):
    code = pl.col('symbol').str.slice(0, 3)
    ref = (pl.col('prev_close').cast(pl.Float64) * pl.col('factor').shift(1).over('symbol').cast(pl.Float64) / pl.col('factor').cast(pl.Float64))
    d = d.with_columns(ref.alias('ref'))
    cn20 = code.is_in(['300', '301']) & (pl.col('date') >= D(2020, 8, 24))
    star = code.is_in(['688', '689']); bse = pl.col('symbol').str.contains('XBSE')
    def hit(rate, up):
        p = ((pl.col('ref') * (1 + (rate if up else -rate)) * 100 + .500000001).floor() / 100)
        return (pl.col('close').cast(pl.Float64) - p).abs() < .0051
    up = pl.when(bse).then(hit(.30, True)).when(star | cn20).then(hit(.20, True)).otherwise(hit(.05, True) | hit(.10, True))
    dn = pl.when(bse).then(hit(.30, False)).when(star | cn20).then(hit(.20, False)).otherwise(hit(.05, False) | hit(.10, False))
    d = d.with_columns(up.fill_null(False).alias('lu'), dn.fill_null(False).alias('ld'))
    return d.filter(pl.col('amount') > 0).group_by('date').agg(pl.col('lu').mean().alias('n_up'), pl.col('ld').mean().alias('n_dn')).sort('date')


def build():
    cols = ['date', 'symbol', 'day_id', 'close', 'factor', 'bars', 'amount', 'size_proxy', 'ret5', 'prev_close', 'market_vol', 'market_amount']
    p = read_panel(cols).sort(['symbol', 'date'])
    lim = limit_price_hits(p).to_pandas().set_index('date')
    mk = p.group_by('date').agg(pl.col('market_vol').first(), pl.col('market_amount').first()).sort('date').to_pandas().set_index('date')
    dates = pd.DatetimeIndex(p['date'].unique().sort().to_list()); symbols = p['symbol'].unique().sort().to_list(); sid = {s: i for i, s in enumerate(symbols)}
    di = p['day_id'].to_numpy().astype(int); si = p['symbol'].replace_strict(sid, return_dtype=pl.Int32).to_numpy(); shape = (len(dates), len(symbols))
    assert di.max() == len(dates) - 1
    marks = np.full(shape, np.nan); marks[di, si] = p['close'].to_numpy().astype(float) * p['factor'].to_numpy().astype(float)
    for i in range(1, len(dates)):
        bad = ~np.isfinite(marks[i]); marks[i, bad] = marks[i - 1, bad]
    size = np.full(shape, np.nan, np.float32); size[di, si] = p['size_proxy'].to_numpy()
    r5 = np.full(shape, np.nan, np.float32); r5[di, si] = p['ret5'].to_numpy()
    elig = np.zeros(shape, bool); elig[di, si] = (p['bars'].to_numpy() >= 200) & (p['amount'].to_numpy() > 0)
    del p
    rows = []
    for i in range(1, len(dates)):
        valid = elig[i - 1] & np.isfinite(marks[i - 1]) & (marks[i - 1] > 0); ids = np.flatnonzero(valid); ret = marks[i] / marks[i - 1] - 1
        row = {'date': dates[i], 'EW': float(np.mean(ret[ids]))}
        v = ids[np.isfinite(size[i - 1, ids])]; o = v[np.argsort(size[i - 1, v], kind='stable')]; k = max(1, len(o) // 5)
        row.update(micro=float(ret[o[:k]].mean()), size_LS=float(ret[o[:k]].mean() - ret[o[-k:]].mean()))
        v = ids[np.isfinite(r5[i - 1, ids])]; o = v[np.argsort(r5[i - 1, v], kind='stable')]; k = max(1, len(o) // 5)
        row.update(loser=float(ret[o[:k]].mean()), reversal_LS=float(ret[o[:k]].mean() - ret[o[-k:]].mean()), rev_disp=float(np.std(ret[o[:k]], ddof=1)))
        rows.append(row)
    f = pd.DataFrame(rows).set_index('date')
    ix = pl.read_parquet(OUT.parent / 'cb_quant_db/data/parquet/index_daily/source=pytdxdata/year=2018/month=08/part-0000.parquet').filter(pl.col('symbol') == 'sh000852')
    ix = ix.with_columns(pl.col('trading_date').cast(pl.Date)).filter(pl.col('trading_date') < CUTOFF).sort('trading_date').unique('trading_date', keep='first').sort('trading_date').to_pandas()
    ix = ix.set_index(pd.to_datetime(ix.trading_date)).close.pct_change(fill_method=None)
    f['CSI1000'] = ix.reindex(f.index)
    f['mvol'] = mk.market_vol.reindex(f.index).to_numpy()
    la = np.log(mk.market_amount.astype(float)); f['amt'] = (la - la.shift(1).rolling(60, min_periods=60).mean()).reindex(f.index).to_numpy()
    f['n_up'] = lim.n_up.reindex(f.index).to_numpy(); f['n_dn'] = lim.n_dn.reindex(f.index).to_numpy()
    f['micro_rs'] = (f.micro - f.EW).rolling(20, min_periods=20).sum()
    assert f.index.max() < pd.Timestamp(CUTOFF)
    f.to_parquet(DP0 / 'p0_4_daily_factors_states.parquet')
    return f


def periods(f, L):
    """Blocks of L consecutive return days; state = value at close of day before block start."""
    r = f[BASKETS].copy(); s = f[STATES].shift(1)  # state known at previous close
    n = (len(f) // L) * L; idx = np.arange(n) // L
    br = (1 + r.iloc[:n]).groupby(idx).prod() - 1
    bs = s.iloc[:n].groupby(idx).first(); start = pd.Series(f.index[:n]).groupby(idx).first()
    br.index = start.values; bs.index = start.values
    ok = bs.notna().all(axis=1) & br.notna().all(axis=1)
    return br[ok], bs[ok]


def tercile_bins(f, s):
    tr = f.loc[:TRAIN_END, STATES]
    cuts = {c: tr[c].dropna().quantile([1 / 3, 2 / 3]).to_numpy() for c in STATES}
    return pd.DataFrame({c: np.digitize(s[c].to_numpy(), cuts[c]) for c in STATES}, index=s.index), cuts


def ent(counts):
    n = counts.sum(); p = counts[counts > 0] / n
    return float(-(p * np.log(p)).sum() + (len(p) - 1) / (2 * n))


def mi_mm(x, y):
    xy = x * 100 + y
    return (ent(np.unique(x, return_counts=True)[1]) + ent(np.unique(y, return_counts=True)[1]) - ent(np.unique(xy, return_counts=True)[1])) / np.log(2)


def mi_test(x, y, nperm=1000):
    obs = mi_mm(x, y); n = len(x); null = np.empty(nperm)
    for k in range(nperm): null[k] = mi_mm(np.roll(x, int(RNG.integers(10, n - 10))), y)
    return obs, float((1 + (null >= obs).sum()) / (1 + nperm)), float(np.quantile(null, .95))


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, j in enumerate(o): run = max(run, (m - r) * p[j]); adj[j] = min(1, run)
    return adj


def log_growth(net, L):
    return float(np.mean(np.log1p(net)) * 252 / L)


def simulate_gate(r, hold):
    hold = np.asarray(hold, float); prev = np.r_[0., hold[:-1]]; switch = np.abs(hold - prev)
    return hold * r - switch * COST


def simulate_rot(R, choice):
    choice = np.asarray(choice); g = R[np.arange(len(R)), choice]; sw = np.r_[1, (choice[1:] != choice[:-1]).astype(int)]
    sw[0] = 0  # initial entry free, same as benchmark
    return g - sw * 2 * COST


def timing(f, L, tag):
    br, bs = periods(f, L); bins, cuts = tercile_bins(f, bs)
    test = br.index >= TEST_START; R = br[BASKETS].to_numpy(); n_all = len(br); ti = np.flatnonzero(test)
    problems = {'gate_micro': 'micro', 'gate_loser': 'loser', 'rotation': None}
    rows, mi_rows = [], []
    for pname, b in problems.items():
        if b is not None:
            r = br[b].to_numpy(); bench = r[ti]; cheat = simulate_gate(r[ti], r[ti] > COST)
            target = (r > 0).astype(int)
        else:
            bench = R[ti].mean(axis=1); cheat = simulate_rot(R[ti], R[ti].argmax(axis=1)); target = R.argmax(axis=1)
        g_b, g_c = log_growth(bench, L), log_growth(cheat, L)
        for s in STATES:
            x = bins[s].to_numpy()
            dec = []
            for k in ti:
                hist = np.flatnonzero((np.arange(n_all) < k) & (x == x[k]))
                if b is not None:
                    hm = r[hist].mean() if len(hist) >= 30 else np.inf
                    dec.append(1. if hm > 0 else 0.)
                else:
                    use = hist if len(hist) >= 30 else np.arange(k)
                    dec.append(int(R[use].mean(axis=0).argmax()))
            rule = simulate_gate(r[ti], dec) if b is not None else simulate_rot(R[ti], dec)
            g_r = log_growth(rule, L)
            obs, p, q95 = mi_test(x[ti], target[ti])
            rows.append(dict(period=tag, problem=pname, state=s, n_test=len(ti), bench_loggrowth=g_b, cheat_loggrowth=g_c, upper_bound=g_c - g_b, rule_loggrowth=g_r, rule_minus_bench=g_r - g_b, realized_fraction=(g_r - g_b) / (g_c - g_b), hold_or_switch_share=float(np.mean(dec)) if b is not None else float(np.mean(np.r_[0, np.diff(dec) != 0])), mi_bits=obs, mi_null95=q95, mi_p=p))
    out = pd.DataFrame(rows); out['mi_p_holm'] = holm(out.mi_p.to_numpy())
    # buy-and-hold table for each basket
    bh = [dict(period=tag, basket=c, loggrowth=log_growth(br.loc[test, c].to_numpy(), L), cheat_gate=log_growth(simulate_gate(br.loc[test, c].to_numpy(), br.loc[test, c].to_numpy() > COST), L)) for c in BASKETS]
    bh.append(dict(period=tag, basket='rotation_EW4', loggrowth=log_growth(R[ti].mean(axis=1), L), cheat_gate=log_growth(simulate_rot(R[ti], R[ti].argmax(axis=1)), L)))
    return out, pd.DataFrame(bh), cuts


# ---------------- S-map ----------------
def embed(x, E):
    n = len(x); X = np.full((n, E), np.nan)
    for k in range(E): X[k:, k] = x[:n - k]
    return X


def simplex_loo(x, E):
    X = embed(x, E); idx = np.arange(E - 1, len(x) - 1); A = X[idx]; y = x[idx + 1]
    dist = np.sqrt(((A[:, None, :] - A[None, :, :]) ** 2).sum(-1)); np.fill_diagonal(dist, np.inf)
    nn = np.argsort(dist, axis=1)[:, :E + 1]; dn = np.take_along_axis(dist, nn, 1)
    w = np.exp(-dn / np.maximum(dn[:, :1], 1e-12)); pred = (w * y[nn]).sum(1) / w.sum(1)
    return float(np.corrcoef(pred, y)[0, 1])


def smap_forward(x, E, first_pred_t):
    """Predict x[t+1] from embedding at t, library pairs (X_j, x_{j+1}) with j+1 <= t."""
    X = embed(x, E); preds = np.full((len(THETAS), len(x)), np.nan); th = np.asarray(THETAS)[:, None]
    for t in range(first_pred_t, len(x) - 1):
        j = np.arange(E - 1, t); A = X[j]; y = x[j + 1]; q = X[t]
        d = np.sqrt(((A - q) ** 2).sum(1)); dbar = max(d.mean(), 1e-12)
        W = np.exp(-th * d[None, :] / dbar)  # (T, N)
        Z = np.column_stack([np.ones(len(j)), A])
        M = np.einsum('tn,ni,nk->tik', W, Z, Z) + 1e-8 * np.eye(E + 1)[None]
        bvec = np.einsum('tn,ni,n->ti', W, Z, y)
        beta = np.linalg.solve(M, bvec[..., None])[..., 0]
        preds[:, t + 1] = beta @ np.r_[1., q]
    return preds


def aaft(x, rng):
    n = len(x); g = np.sort(rng.standard_normal(n)); y = np.empty(n); y[np.argsort(np.argsort(x))] = g
    Y = np.fft.rfft(y); ph = rng.uniform(0, 2 * np.pi, len(Y)); ph[0] = 0
    if n % 2 == 0: ph[-1] = 0
    yp = np.fft.irfft(np.abs(Y) * np.exp(1j * ph), n)
    out = np.empty(n); out[np.argsort(yp)] = np.sort(x); return out


def smap_series(raw, dates, name, nsur=200):
    train = dates <= TRAIN_END; first_test = int(np.flatnonzero(dates >= TEST_START)[0])
    def run(series, E=None):
        mu, sd = series[train].mean(), series[train].std(ddof=1); x = (series - mu) / sd
        if E is None:
            rhoE = {e: simplex_loo(x[train], e) for e in range(1, 9)}; E = max(rhoE, key=rhoE.get)
        else: rhoE = None
        P = smap_forward(x, E, first_test - 1); obs = x[first_test:]; pr = P[:, first_test:]
        rho = np.array([np.corrcoef(p, obs)[0, 1] for p in pr]); mae = np.abs(pr - obs).mean(1)
        return E, rhoE, rho, mae
    E, rhoE, rho, mae = run(raw)
    gain = float(rho[1:].max() - rho[0])
    null = np.empty(nsur); rng = np.random.default_rng({'size_LS': 11, 'reversal_LS': 12}[name])
    for k in range(nsur):
        _, _, rs, _ = run(aaft(raw, rng), E); null[k] = rs[1:].max() - rs[0]
        if k % 50 == 0: print('smap', name, k, flush=True)
    p = float((1 + (null >= gain).sum()) / (1 + nsur))
    rows = [dict(series=name, E=E, theta=t, rho=r, mae=m) for t, r, m in zip(THETAS, rho, mae)]
    summ = dict(series=name, E=E, simplex_rho_by_E=rhoE, rho_theta0=float(rho[0]), rho_best=float(rho.max()), theta_best=THETAS[int(rho.argmax())], gain=gain, null95=float(np.quantile(null, .95)), null_mean=float(null.mean()), p=p, n_test=int(len(raw) - first_test))
    return pd.DataFrame(rows), summ


def main():
    f = build(); print('built', f.shape, 'peak GiB', round(peak_gib(), 2), flush=True)
    res5, bh5, cuts = timing(f, 5, '5d'); res1, bh1, _ = timing(f, 1, '1d')
    res = pd.concat([res5, res1]); bh = pd.concat([bh5, bh1])
    res.to_csv(DP0 / 'p0_4_timing.csv', index=False); bh.to_csv(DP0 / 'p0_4_buyhold_cheat.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
    print(bh.to_string()); print(res.to_string(), flush=True)
    sm_rows, sm_summ = [], []
    for s in ['size_LS', 'reversal_LS']:
        z = f[s].dropna(); r, sm = smap_series(z.to_numpy(float), z.index, s); sm_rows.append(r); sm_summ.append(sm); print(sm, flush=True)
    pd.concat(sm_rows).to_csv(DP0 / 'p0_4_smap_rho.csv', index=False); pd.DataFrame(sm_summ).to_csv(DP0 / 'p0_4_smap_summary.csv', index=False)
    mi_ok = bool((res5.mi_p_holm > 0.1).all()); maxF = float(res5.realized_fraction.max()); f_ok = maxF < 0.10
    verdict = dict(all_holm_p_gt_0_1=mi_ok, min_holm_p=float(res5.mi_p_holm.min()), min_raw_p=float(res5.mi_p.min()), max_realized_fraction=maxF, argmax=res5.loc[res5.realized_fraction.idxmax(), ['problem', 'state']].to_dict(), downgrade=bool(mi_ok and f_ok), partial=bool(mi_ok != f_ok),
                   smap={s['series']: dict(E=s['E'], gain=s['gain'], p=s['p']) for s in sm_summ}, tercile_cuts={k: v.tolist() for k, v in cuts.items()}, peak_rss_gib=peak_gib())
    (DP0 / 'p0_4_verdict.json').write_text(json.dumps(verdict, indent=2, default=str)); print('VERDICT', verdict)
    log_attempt(dict(status='completed', item='P0-4', job='p0_4_timing_bound_smap', code_sha256=sha256(__file__), prereg_sha256=sha256(P0 / 'PREREG_P0.md'), **{k: v for k, v in verdict.items() if k != 'tercile_cuts'}))


if __name__ == '__main__':
    main()
