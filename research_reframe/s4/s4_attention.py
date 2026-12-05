"""S4 attention package (ATTENTION_PACKAGE.md + Revision 1 + W2-C §1.6 A1-A10). Blind, frozen, run once.

Usage: python s4_attention.py smoke   -> pipeline check on 2021 only, prints only counts (no statistics)
       python s4_attention.py run     -> the single registered run on the test period 2022-01-01..2026-09-30
"""
import sys, os
os.environ.setdefault('MIMALLOC_PURGE_DELAY', '0')  # return freed memory to the OS promptly (keeps RSS < 4GB)
os.environ.setdefault('MIMALLOC_ARENA_EAGER_COMMIT', '0')
sys.path.insert(0, r'D:\quant\research_reframe\p0')
from common import *   # noqa
import gc
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy.optimize import curve_fit
from scipy.stats import norm
from research_reframe.benchmark import hac
from research_reframe.decision import performance

MODE = sys.argv[1] if len(sys.argv) > 1 else 'smoke'
D_ = datetime.date
TRAIN = (D_(2020, 1, 2), D_(2021, 12, 31))
TEST = (D_(2021, 7, 1), D_(2021, 12, 31)) if MODE == 'smoke' else (D_(2022, 1, 1), D_(2026, 9, 30))
OUTD = OUT / 'data/s4' / ('smoke' if MODE == 'smoke' else 'run'); OUTD.mkdir(parents=True, exist_ok=True)
SEED = 20261201
CFG = dict(q_abs=0.95, v_aa_q=0.95, v_abs_q=0.50, decluster=5, cell_min=5, eps_rv=1e-4, n_shift=200, n_perm=200, code_k=5, corr_k=10, corr_win=120, corr_min=100,
           ticket=20000., earnings_months=[4, 8, 10])
RNG = np.random.default_rng(SEED)


def say(*a):
    print(*a, flush=True)


def stage(name):
    import psutil as _ps
    print('STAGE', name, 'rss GiB', round(_ps.Process().memory_info().rss / 2**30, 2), flush=True)


def stats_only(msg, obj):
    """In smoke mode never print statistics."""
    if MODE != 'smoke': say(msg); say(obj if not isinstance(obj, pd.DataFrame) else obj.round(5).to_string())


def log_s4(row):
    row = {'trial_family': 's4_attention', 'scope': 's4_' + MODE, 'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(), **row}
    with ATTEMPTS.open('a', encoding='utf-8') as f: f.write(json.dumps(row, default=str, ensure_ascii=False) + '\n')


def lp(ref, rate, up=True):
    return ((ref * (1 + rate if up else 1 - rate)) * 100 + .500000001).floor() / 100


# ------------------------------------------------------------------ build
def build():
    cols = ['date', 'symbol', 'day_id', 'open', 'high', 'low', 'close', 'prev_close', 'factor', 'amount', 'bars', 'suspect_action', 'ret1', 'rv', 'range', 'vol20', 'ret20', 'ret5', 'size_proxy', 'market_ret', 'market_amount', 'market_vol']
    med = scan_panel().group_by('date').agg(pl.col('ret1').median().alias('ret1_med')).collect()
    syms = scan_panel().select('symbol').unique().collect()['symbol'].sort().to_list()
    parts = []
    for i in range(0, len(syms), 700):
        q = scan_panel().filter(pl.col('symbol').is_in(syms[i:i + 700])).select(cols).collect().sort(['symbol', 'date']).join(med, on='date', how='left')
        parts.append(_features(q)); del q; gc.collect()
    p = pl.concat(parts); del parts; gc.collect()
    p = p.hstack(p.select(pl.col('symbol').rank('dense').cast(pl.Int32).alias('sid'),
                       pl.when(pl.col('symbol').str.ends_with('XSHG')).then(0).when(pl.col('symbol').str.ends_with('XSHE')).then(1).otherwise(2).cast(pl.Int8).alias('exch'),
                       pl.col('symbol').str.slice(0, 6).cast(pl.Int32, strict=False).alias('num')))
    say('built', p.shape, 'peak GiB', round(peak_gib(), 2))
    return p


def _features(p):
    code = pl.col('symbol').str.slice(0, 3)
    bse = pl.col('symbol').str.contains('XBSE'); star = code.is_in(['688', '689']); cn = code.is_in(['300', '301']) & pl.col('symbol').str.ends_with('XSHE')
    p = p.with_columns(
        pl.when(bse).then(pl.lit('BSE')).when(star | cn).then(pl.lit('CNSTAR')).otherwise(pl.lit('MAIN')).alias('bg'),
        pl.when(bse).then(.30).when(star | (cn & (pl.col('date') >= D_(2020, 8, 24)))).then(.20).otherwise(.10).alias('rate'),
        (pl.col('prev_close').cast(pl.Float64) * pl.col('factor').shift(1).over('symbol').cast(pl.Float64) / pl.col('factor').cast(pl.Float64)).alias('ref'),
        pl.col('date').min().over('symbol').alias('first_date'), pl.col('date').cum_count().over('symbol').alias('age'), pl.int_range(pl.len()).over('symbol').alias('rown'))
    c = pl.col('close').cast(pl.Float64); near = lambda x, y: (x - y).abs() < .0051; one = pl.col('high') == pl.col('low')
    main = pl.col('bg') == 'MAIN'
    ev5 = main & (pl.col('amount') > 0) & one & (near(c, lp(pl.col('ref'), .05)) | near(c, lp(pl.col('ref'), .05, False))) & ~(near(c, lp(pl.col('ref'), .10)) | near(c, lp(pl.col('ref'), .10, False)))
    p = p.with_columns(ev5.fill_null(False).cum_max().over('symbol').alias('susp_st'))
    p = p.with_columns((near(c, lp(pl.col('ref'), pl.col('rate'))) | (pl.col('susp_st') & near(c, lp(pl.col('ref'), .05)))).fill_null(False).alias('seal_up'),
                       (near(c, lp(pl.col('ref'), pl.col('rate'), False)) | (pl.col('susp_st') & near(c, lp(pl.col('ref'), .05, False)))).fill_null(False).alias('seal_dn'),
                       one.fill_null(False).alias('oneprice'))
    la = pl.when(pl.col('amount') > 0).then(pl.col('amount').cast(pl.Float64).log()).otherwise(None)
    lrv = (pl.col('rv').cast(pl.Float64) + CFG['eps_rv']).log()
    p = p.with_columns(la.alias('la'), lrv.alias('lrv'))
    _adv = pl.col('amount').cast(pl.Float64).rolling_mean(20, min_samples=10).shift(1).over('symbol')
    p = p.with_columns(pl.when(_adv > 0).then(_adv.log()).otherwise(None).alias('ladv'),  # bugfix: ADV20 = 0 -> missing (was -inf)
                       (pl.col('rv').cast(pl.Float64).rolling_mean(20, min_samples=10).shift(1).over('symbol') + CFG['eps_rv']).log().alias('lrvb'),
                       pl.col('vol20').shift(1).over('symbol').alias('vol20l'), pl.col('ret20').shift(1).over('symbol').alias('ret20l'),
                       pl.col('vol20').shift(1).over('symbol').alias('sig_l'), pl.col('size_proxy').shift(1).over('symbol').alias('adv_l'))
    p = p.with_columns((pl.col('ret1') - pl.col('ret1_med')).alias('rt'))
    fwd = lambda col, a, b: pl.col(col).rolling_mean(b - a + 1, min_samples=(b - a + 2) // 2).shift(-b).over('symbol')
    p = p.with_columns((pl.col('la') - pl.col('ladv')).alias('AA0'), (pl.col('lrv') - pl.col('lrvb')).alias('AV0'),
                       (pl.col('la').shift(-1).over('symbol') - pl.col('ladv')).alias('AA1'), (pl.col('lrv').shift(-1).over('symbol') - pl.col('lrvb')).alias('AV1'),
                       (fwd('la', 2, 10) - pl.col('ladv')).alias('PAA'), (fwd('lrv', 2, 10) - pl.col('lrvb')).alias('PAV'),
                       (fwd('la', 11, 20) - pl.col('ladv')).alias('PAA_late'), (fwd('la', 4, 20) - pl.col('ladv')).alias('PAA_4_20'),
                       (pl.col('la').rolling_mean(5, min_samples=3).shift(1).over('symbol') - pl.col('ladv')).alias('PRE_AA'))
    adj_o = pl.col('open').cast(pl.Float64) * pl.col('factor').cast(pl.Float64); adj_c = pl.col('close').cast(pl.Float64) * pl.col('factor').cast(pl.Float64)
    p = p.with_columns(adj_o.alias('ao'), adj_c.alias('ac'))
    p = p.with_columns(lp(pl.col('ref'), pl.col('rate')).shift(-1).over('symbol').alias('U_next'), pl.col('open').shift(-1).over('symbol').alias('open_next'))
    p = p.with_columns(((pl.col('open_next').cast(pl.Float64) - pl.col('U_next')).abs() < .0051).fill_null(True).alias('open_lim_next'),
                       (pl.col('ao').shift(-1).over('symbol') / pl.col('ac') - 1).alias('GAP1'),
                       (pl.col('ao').shift(-1).over('symbol')).alias('ao1'), pl.col('open').shift(-1).over('symbol').alias('praw1'))
    for h in [1, 5, 10, 20]:
        p = p.with_columns((pl.col('ao').shift(-(h + 1)).over('symbol') / pl.col('ao1') - 1).alias(f'R{h}'))
    p = p.with_columns(pl.col('open').shift(-6).over('symbol').alias('praw6'), pl.col('vol20').shift(5).over('symbol').alias('sig_x'), pl.col('size_proxy').shift(5).over('symbol').alias('adv_x'),
                       pl.col('date').shift(-6).over('symbol').alias('date6'))
    for h in [1, 2, 3]: p = p.with_columns(pl.col('rt').shift(-h).over('symbol').alias(f'rt_{h}'))
    p = p.with_columns((pl.col('rt_1') + pl.col('rt_2') + pl.col('rt_3')).alias('cum_rt_1_3'))
    elig = ~pl.col('suspect_action') & (pl.col('bars') >= 200) & (pl.col('amount') > 0) & pl.col('ref').is_not_null() & pl.col('ladv').is_not_null() & pl.col('vol20l').is_not_null() & pl.col('ret20l').is_not_null() & ((pl.col('first_date') == D_(2020, 1, 2)) | (pl.col('age') >= 20))
    p = p.with_columns(elig.alias('elig'))
    keep = ['date', 'symbol', 'day_id', 'rown', 'bg', 'rate', 'elig', 'susp_st', 'seal_up', 'seal_dn', 'oneprice', 'rt', 'AA0', 'AV0', 'AA1', 'AV1', 'PAA', 'PAV', 'PAA_late', 'PAA_4_20', 'PRE_AA', 'la', 'lrv', 'ladv', 'lrvb',
            'open_lim_next', 'GAP1', 'R1', 'R5', 'R10', 'R20', 'praw1', 'praw6', 'sig_l', 'adv_l', 'sig_x', 'adv_x', 'date6', 'cum_rt_1_3', 'ret5', 'ret20l', 'vol20l', 'size_proxy', 'close', 'range', 'market_ret', 'market_amount', 'market_vol']
    p = p.select(keep).with_columns(pl.selectors.float().cast(pl.Float32))
    return p


def thresholds(p):
    t = p.lazy().filter(pl.col('elig') & pl.col('date').is_between(*TRAIN) & ~pl.col('oneprice')).select('rt', 'AA0').collect()
    c = float(t['rt'].abs().quantile(CFG['q_abs'])); aa = float(t['AA0'].quantile(CFG['v_aa_q'])); ab = float(t['rt'].abs().quantile(CFG['v_abs_q']))
    return dict(abs_rt_q95=c, AA0_q95=aa, abs_rt_q50=ab)


def classify(p, th):
    ev = pl.col('elig')
    U = ev & (pl.col('rt') >= th['abs_rt_q95']); Dn = ev & (pl.col('rt') <= -th['abs_rt_q95']); V = ev & (pl.col('AA0') >= th['AA0_q95']) & (pl.col('rt').abs() <= th['abs_rt_q50'])
    GE = pl.Enum(['U', 'D', 'V']); SE = pl.Enum(['open', 'sealed', 'oneprice'])
    p = p.hstack(p.select(pl.when(U).then(pl.lit('U', dtype=GE)).when(Dn).then(pl.lit('D', dtype=GE)).when(V).then(pl.lit('V', dtype=GE)).otherwise(None).alias('grp')))
    stage('cls_grp_done')
    p = p.hstack(p.select(pl.when(pl.col('oneprice')).then(pl.lit('oneprice', dtype=SE)).when((pl.col('grp') == 'U') & pl.col('seal_up')).then(pl.lit('sealed', dtype=SE))
                       .when((pl.col('grp') == 'D') & pl.col('seal_dn')).then(pl.lit('sealed', dtype=SE)).otherwise(pl.lit('open', dtype=SE)).alias('stratum')))
    # cells: date x bg x ADV20 quintile x vol20 tercile x ret20 tercile, ranked among eligible rows (numpy lexsort, low memory)
    stage('cls_stratum_done')
    elig = p['elig'].to_numpy(); ei = np.flatnonzero(elig)
    bgc = p.select(pl.when(pl.col('bg') == 'MAIN').then(0).when(pl.col('bg') == 'CNSTAR').then(1).otherwise(2).cast(pl.Int64)).to_series().to_numpy()
    key = p['day_id'].to_numpy()[ei].astype(np.int64) * 3 + bgc[ei]; del bgc
    newcols = []
    for col, n, name in [('ladv', 5, 'qa'), ('vol20l', 3, 'qv'), ('ret20l', 3, 'qr')]:
        v = p[col].to_numpy()[ei]
        order = np.lexsort((np.arange(len(v)), v, key)); ks = key[order]
        _, start, cnt = np.unique(ks, return_index=True, return_counts=True)
        gid = np.repeat(np.arange(len(start)), cnt); rank = np.arange(len(ks)) - start[gid]
        qv = np.floor(rank * n / cnt[gid]).astype(np.int8)
        out = np.full(len(elig), -1, np.int8); out[ei[order]] = qv
        newcols.append(pl.Series(name, out).replace(-1, None)); del v, order, ks, gid, rank, qv, out; gc.collect()
    stage('cls_rank_done_before_hstack')
    p = p.hstack(newcols); del key, ei, elig; gc.collect()
    p = p.hstack(p.select((pl.col('day_id').cast(pl.Int64) * 1000 + pl.when(pl.col('bg') == 'MAIN').then(0).when(pl.col('bg') == 'CNSTAR').then(1).otherwise(2) * 100
                        + pl.col('qa').cast(pl.Int64) * 9 + pl.col('qv').cast(pl.Int64) * 3 + pl.col('qr').cast(pl.Int64)).alias('cell')))
    return p


def decluster(ev):
    ev = ev.with_columns(pl.col('grp').cast(pl.String), pl.col('stratum').cast(pl.String)).sort(['symbol', 'date']).to_pandas()
    keep = np.zeros(len(ev), bool); last_s, last_d = None, -10**9
    for i, (s, d) in enumerate(zip(ev.symbol.to_numpy(), ev.day_id.to_numpy())):
        if s != last_s: last_s, last_d = s, -10**9
        if d - last_d >= CFG['decluster']: keep[i] = True; last_d = d
    return ev[keep].reset_index(drop=True)


def contrasts(p, cols):
    """Cell means over the non-event control pool; adds c_<col> = col - cell mean (NaN if the cell has < cell_min controls). One column at a time (low memory)."""
    ctrl = p.lazy().filter(pl.col('elig') & pl.col('grp').is_null() & ~pl.col('oneprice') & pl.col('cell').is_not_null()).select(['cell'] + cols).collect()
    cm = ctrl.group_by('cell').agg([pl.len().alias('ncell')] + [pl.col(c).mean().cast(pl.Float32).alias('m_' + c) for c in cols]); del ctrl; gc.collect()
    cm = cm.with_columns(pl.col('ncell') >= CFG['cell_min']).rename({'ncell': 'okcell'})
    stage('contr_cm_done')
    for c in cols:
        j = p.select('cell').join(cm.select('cell', 'okcell', 'm_' + c), on='cell', how='left', maintain_order='left')
        assert len(j) == len(p)
        v = (p[c].cast(pl.Float32) - j['m_' + c]).to_numpy().astype(np.float32)
        v[~j['okcell'].fill_null(False).to_numpy()] = np.nan
        del j; p = p.hstack([pl.Series('c_' + c, v)]); del v; gc.collect(); stage('contr_' + c)
    del cm; gc.collect()
    return p


# ------------------------------------------------------------------ inference helpers
def ols_cluster(y, X, groups, w=None, two_way=None):
    good = np.isfinite(y) & np.isfinite(X).all(1)
    y, X, g = y[good], X[good], groups[good]; w = None if w is None else w[good]
    mod = sm.WLS(y, X, weights=w) if w is not None else sm.OLS(y, X)
    if two_way is not None:
        g2 = two_way[good]; f = mod.fit(cov_type='cluster', cov_kwds={'groups': np.column_stack([pd.factorize(g)[0], pd.factorize(g2)[0]])})
    else:
        f = mod.fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g)[0]})
    return f


def holm(p):
    p = np.nan_to_num(np.asarray(p, float), nan=1.0); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0  # bugfix: NaN p -> 1
    for r, j in enumerate(o): run = max(run, (m - r) * p[j]); adj[j] = min(1, run)
    return adj


def d_weights(E):
    """Reweight D to U's |rt| distribution (deciles of |rt| among U ∪ D within the same stratum)."""
    ud = E[E.grp.isin(['U', 'D'])].copy(); ud['a'] = ud.rt.abs()
    ud['bin'] = pd.qcut(ud.a, 10, labels=False, duplicates='drop')
    su = ud[ud.grp == 'U'].bin.value_counts(normalize=True); sd = ud[ud.grp == 'D'].bin.value_counts(normalize=True)
    w = pd.Series(1.0, index=ud.index); m = ud.grp == 'D'; w[m] = (su.reindex(ud.loc[m, 'bin']).to_numpy() / sd.reindex(ud.loc[m, 'bin']).to_numpy())
    W = pd.Series(1.0, index=E.index); W.loc[w.index] = w.fillna(0).to_numpy(); return W


def compare(E, col, a, b, weights=None, two_way=False):
    """Difference mean(c_col | grp a) - mean(c_col | grp b); b may be 'N' (zero, i.e. test a's mean contrast)."""
    if b == 'N':
        z = E[E.grp == a]; X = np.ones((len(z), 1)); f = ols_cluster(z[col].to_numpy(float), X, z.date.to_numpy(), two_way=z.symbol.to_numpy() if two_way else None)
        return float(f.params[0]), float(f.tvalues[0]), float(f.pvalues[0]), int(f.nobs)
    z = E[E.grp.isin([a, b])]; X = np.column_stack([np.ones(len(z)), (z.grp == a).to_numpy(float)])
    w = None if weights is None else weights.loc[z.index].to_numpy(float)
    f = ols_cluster(z[col].to_numpy(float), X, z.date.to_numpy(), w=w, two_way=z.symbol.to_numpy() if two_way else None)
    return float(f.params[1]), float(f.tvalues[1]), float(f.pvalues[1]), int(f.nobs)


def ndates(df): return int(df.date.nunique())


# ------------------------------------------------------------------ main analyses
def main():
    watchdog()
    p = build(); th = thresholds(p); say('thresholds', th)
    p = classify(p, th)
    stage('classify_returned')
    dayf = p.lazy().filter(pl.col('elig')).group_by('date').agg(pl.col('seal_up').sum().alias('N_seal_all'), pl.col('market_ret').first(), pl.col('market_amount').first(), pl.col('market_vol').first()).sort('date').collect()
    p = p.drop(['market_ret', 'market_amount', 'market_vol', 'rate', 'seal_dn'])
    p = contrasts(p, ['PAA', 'PAV', 'PAA_late', 'PAA_4_20', 'PRE_AA', 'AA1', 'AV1', 'R1', 'R5', 'R10', 'R20', 'GAP1'])
    p = p.drop(['PAV', 'PAA_late', 'PRE_AA', 'AA1', 'AV1', 'R1', 'R10', 'R20', 'GAP1'])
    gc.collect(); say('contrasts done, peak GiB', round(peak_gib(), 2))
    dl_base = p.select('sid', 'date', 'elig', 'oneprice', 'rt', 'AA0', 'AV0')
    trU = p.lazy().filter(pl.col('date').is_between(*TRAIN) & (pl.col('grp') == 'U') & (pl.col('stratum') == 'open')).select('cum_rt_1_3').collect()['cum_rt_1_3'].drop_nulls().to_numpy()
    test = pl.col('date').is_between(*TEST)
    events = decluster(p.lazy().filter(test & pl.col('grp').is_not_null()).select('symbol', 'sid', 'date', 'day_id', 'rown', 'grp', 'stratum', 'bg', 'rt', 'AA0', 'size_proxy', 'close', 'range', 'susp_st', 'cum_rt_1_3', 'ret5', 'open_lim_next', 'praw1', 'praw6', 'sig_l', 'adv_l', 'sig_x', 'adv_x', 'date6', 'R5',
                                                                                     *[c for c in p.columns if c.startswith('c_')]).collect())
    events['date'] = pd.to_datetime(events.date)
    say('events', events.groupby(['grp', 'stratum']).size().to_dict())
    keepcols = ['date', 'symbol', 'sid', 'day_id', 'rown', 'bg', 'elig', 'oneprice', 'grp', 'stratum', 'rt', 'la', 'lrv', 'ladv', 'lrvb', 'open_lim_next', 'R5', 'ret5', 'ret20l', 'vol20l', 'size_proxy', 'range', 'exch', 'num', 'cell', 'c_PAA', 'c_PAV']
    p = p.select(keepcols); gc.collect()
    stage('events')
    events.to_parquet(OUTD / 'events.parquet')
    res = {}
    # ---- Family 1 (UDV persistence), unsealed ('open') stratum primary
    E = events[events.stratum == 'open'].copy(); W = d_weights(E)
    fam1 = []
    for col in ['c_PAA', 'c_PAV']:
        for a, b in [('U', 'D'), ('U', 'V'), ('U', 'N'), ('D', 'N'), ('V', 'N')]:
            est, t, pv, n = compare(E, col, a, b, weights=W if (a, b) == ('U', 'D') else None)
            est2, t2, pv2, _ = compare(E, col, a, b, weights=W if (a, b) == ('U', 'D') else None, two_way=True)
            fam1.append(dict(outcome=col, contrast=f'{a}-{b}', est=est, t=t, p=pv, n=n, t_twoway=t2, p_twoway=pv2))
    F1 = pd.DataFrame(fam1); F1['p_holm'] = holm(F1.p.to_numpy()); F1.to_csv(OUTD / 'family1_persistence.csv', index=False); res['family1'] = F1
    stage('family1')
    stats_only('FAMILY1', F1)
    # descriptive tables by group x stratum for many outcomes (incl. pre-trend negative control)
    desc = []
    for (g, s), q in events.groupby(['grp', 'stratum']):
        row = dict(grp=g, stratum=s, n=len(q), dates=ndates(q))
        for col in ['c_PRE_AA', 'c_AA1', 'c_PAA', 'c_PAA_late', 'c_AV1', 'c_PAV', 'c_GAP1', 'c_R1', 'c_R5', 'c_R10', 'c_R20']:
            qq = q[np.isfinite(q[col])]
            if len(qq) > 10:
                f = ols_cluster(qq[col].to_numpy(float), np.ones((len(qq), 1)), qq.date.to_numpy()); row[col] = float(f.params[0]); row[col + '_t'] = float(f.tvalues[0])
        desc.append(row)
    stage('desc_start')
    DESC = pd.DataFrame(desc); DESC.to_csv(OUTD / 'group_stratum_table.csv', index=False); stats_only('DESC', DESC)
    # ---- decay curves k=1..20 (open stratum) and fits
    curves = []
    pool = p.lazy().filter(pl.col('elig') & pl.col('grp').is_null() & ~pl.col('oneprice') & test).select('sid', 'cell', 'rown', 'ladv', 'lrvb').collect()
    for k in range(1, 21):
        sh = p.lazy().filter(pl.col('date') >= TEST[0]).select('sid', pl.col('rown') - k, pl.col('la').alias('la_k'), pl.col('lrv').alias('lrv_k')).collect()
        pk = pool.join(sh, on=['sid', 'rown'], how='left').with_columns((pl.col('la_k') - pl.col('ladv')).alias('aa'), (pl.col('lrv_k') - pl.col('lrvb')).alias('av'))
        cmk = pk.group_by(['cell']).agg(pl.col('aa').mean().alias('m_aa'), pl.col('av').mean().alias('m_av'), pl.len().alias('nc'))
        ek = pl.from_pandas(E[['sid', 'rown', 'grp']]).with_columns(pl.col('rown').cast(p.schema['rown']), pl.col('sid').cast(pl.Int32)).join(p.select('sid', 'rown', 'cell', 'ladv', 'lrvb'), on=['sid', 'rown'], how='left')
        ek = ek.join(sh, on=['sid', 'rown'], how='left').join(cmk, on=['cell'], how='left').filter(pl.col('nc') >= CFG['cell_min'])
        ek = ek.with_columns((pl.col('la_k') - pl.col('ladv') - pl.col('m_aa')).alias('caa'), (pl.col('lrv_k') - pl.col('lrvb') - pl.col('m_av')).alias('cav')).to_pandas()
        for g, q in ek.groupby('grp'):
            curves.append(dict(grp=g, k=k, caa=float(np.nanmean(q.caa)), cav=float(np.nanmean(q.cav)), n=int(np.isfinite(q.caa).sum())))
    stage('curves')
    CV = pd.DataFrame(curves); CV.to_csv(OUTD / 'decay_curves.csv', index=False)
    fits = []
    for g, q in CV.groupby('grp'):
        q = q[q.k >= 2]; k = q.k.to_numpy(float); y = q.caa.to_numpy(float)
        row = dict(grp=g)
        try:
            (A, lam), _ = curve_fit(lambda k, A, lam: A * np.exp(-lam * k), k, y, p0=[max(y[0], 1e-3), .1], maxfev=20000); row.update(exp_A=A, exp_lambda=lam, exp_halflife=np.log(2) / lam if lam > 0 else np.inf)
        except Exception as ex: row['exp_err'] = str(ex)[:60]
        try:
            (A, pw), _ = curve_fit(lambda k, A, pw: A * k ** (-pw), k, y, p0=[max(y[0], 1e-3), .5], maxfev=20000); row.update(pow_A=A, pow_p=pw)
        except Exception as ex: row['pow_err'] = str(ex)[:60]
        fits.append(row)
    FT = pd.DataFrame(fits); FT.to_csv(OUTD / 'decay_fits.csv', index=False); stats_only('DECAY FITS', FT)
    gc.collect()
    # ---- time-shift null (within stock random dates)
    allc = p.lazy().filter(test & pl.col('elig') & ~pl.col('oneprice') & pl.col('c_PAA').is_not_nan() & pl.col('c_PAA').is_not_null()).select('symbol', 'day_id', 'c_PAA', 'c_PAV').collect()
    forbid = pl.from_pandas(events[['symbol', 'day_id']]).with_columns(pl.int_ranges(pl.col('day_id') - 10, pl.col('day_id') + 11).alias('d')).explode('d').select('symbol', pl.col('d').cast(allc.schema['day_id']).alias('day_id')).unique()
    allc = allc.join(forbid, on=['symbol', 'day_id'], how='anti')
    pools = {k[0]: g.select('c_PAA', 'c_PAV').to_numpy() for k, g in allc.group_by(['symbol'])}
    nulls = []
    Eo = E.reset_index(drop=True)
    for drw in range(CFG['n_shift'] if MODE != 'smoke' else 3):
        vals = np.full((len(Eo), 2), np.nan)
        for i, s in enumerate(Eo.symbol.to_numpy()):
            pl_ = pools.get(s)
            if pl_ is not None and len(pl_): vals[i] = pl_[RNG.integers(len(pl_))]
        r = {}
        for gi in ['U', 'D', 'V']:
            m = (Eo.grp == gi).to_numpy(); r[f'{gi}_PAA'] = float(np.nanmean(vals[m, 0])); r[f'{gi}_PAV'] = float(np.nanmean(vals[m, 1]))
        r['UminusD_PAA'] = r['U_PAA'] - r['D_PAA']; r['UminusV_PAA'] = r['U_PAA'] - r['V_PAA']; nulls.append(r)
    NL = pd.DataFrame(nulls); NL.to_csv(OUTD / 'timeshift_null.csv', index=False)
    obs = {f'{g}_PAA': float(np.nanmean(Eo.loc[Eo.grp == g, 'c_PAA'])) for g in ['U', 'D', 'V']}; obs.update({f'{g}_PAV': float(np.nanmean(Eo.loc[Eo.grp == g, 'c_PAV'])) for g in ['U', 'D', 'V']})
    obs['UminusD_PAA'] = obs['U_PAA'] - obs['D_PAA']; obs['UminusV_PAA'] = obs['U_PAA'] - obs['V_PAA']
    TS = pd.DataFrame([dict(stat=k, observed=v, null_mean=NL[k].mean(), null_q025=NL[k].quantile(.025), null_q975=NL[k].quantile(.975), p_two=float((1 + (np.abs(NL[k] - NL[k].mean()) >= abs(v - NL[k].mean())).sum()) / (1 + len(NL)))) for k, v in obs.items()])
    stage('timeshift')
    TS.to_csv(OUTD / 'timeshift_summary.csv', index=False); stats_only('TIMESHIFT', TS)
    del allc, pools; gc.collect()
    # ---- Family 2: attention competition (A4/P1). N_t = sealed-limit-up count among eligible
    day = dayf.to_pandas()
    day['date'] = pd.to_datetime(day.date); day['lN'] = np.log1p(day.N_seal_all)
    day['lma'] = np.log(day.market_amount.astype(float)); day['lma_rel'] = day.lma - day.lma.shift(1).rolling(20, min_periods=10).mean()
    tr = day[(day.date >= pd.Timestamp(TRAIN[0])) & (day.date <= pd.Timestamp(TRAIN[1]))].dropna(subset=['lN', 'market_ret', 'lma_rel', 'market_vol'])
    Xtr = sm.add_constant(tr[['market_ret', 'lma_rel', 'market_vol']].astype(float)); bz = sm.OLS(tr.lN, Xtr).fit().params
    day['z'] = day.lN - (bz['const'] + bz['market_ret'] * day.market_ret + bz['lma_rel'] * day.lma_rel + bz['market_vol'] * day.market_vol)
    day['z_lag5'] = day.z.shift(5)
    Uall = events[(events.grp == 'U') & (events.stratum != 'oneprice')].merge(day[['date', 'z', 'z_lag5', 'N_seal_all']], on='date', how='left')
    Uall['sealed'] = (Uall.stratum == 'sealed').astype(float); Uall['absrt'] = Uall.rt.abs(); Uall['srank'] = Uall.groupby('date').size_proxy.rank(pct=True)
    Uall['cn'] = (Uall.bg == 'CNSTAR').astype(float); Uall['bse'] = (Uall.bg == 'BSE').astype(float)
    def comp_reg(df, zcol, y):
        q = df[np.isfinite(df[y]) & np.isfinite(df[zcol])]
        X = np.column_stack([np.ones(len(q)), q[zcol], q.sealed, q.absrt, q.cn, q.bse])
        f = ols_cluster(q[y].to_numpy(float), X, q.date.to_numpy()); return float(f.params[1]), float(f.tvalues[1]), int(f.nobs)
    fam2 = []
    dirs = {'c_PAA': -1, 'c_PAV': -1, 'c_AA1': -1, 'c_R5': +1}
    for y, sgn in dirs.items():
        b, t, n = comp_reg(Uall, 'z', y); b5, t5, _ = comp_reg(Uall, 'z_lag5', y)
        # random-day placebo: permute z across test dates
        zd = day[(day.date >= pd.Timestamp(TEST[0])) & (day.date <= pd.Timestamp(TEST[1]))][['date', 'z']].dropna().reset_index(drop=True)
        perm = []
        for _ in range(CFG['n_perm'] if MODE != 'smoke' else 2):
            zz = zd.assign(zp=RNG.permutation(zd.z.to_numpy()))
            perm.append(comp_reg(Uall.drop(columns=['z']).merge(zz[['date', 'zp']].rename(columns={'zp': 'z'}), on='date', how='left'), 'z', y)[0])
        perm = np.array(perm); p_perm = float((1 + (sgn * perm >= sgn * b).sum()) / (1 + len(perm)))
        fam2.append(dict(outcome=y, predicted_sign=sgn, beta=b, t=t, p_one=float(1 - norm.cdf(sgn * t)), n=n, beta_lag5_placebo=b5, t_lag5_placebo=t5, perm_p_one=p_perm, perm_beta_mean=float(perm.mean()), perm_beta_q05=float(np.quantile(perm, .05)), perm_beta_q95=float(np.quantile(perm, .95))))
    stage('family2')
    F2 = pd.DataFrame(fam2); F2['p_holm'] = holm(F2.p_one.to_numpy()); F2.to_csv(OUTD / 'family2_competition.csv', index=False); stats_only('FAMILY2', F2)
    # by stratum (descriptive)
    st2 = []
    for s, q in Uall.groupby('stratum'):
        for y in dirs:
            b, t, n = comp_reg(q, 'z', y); st2.append(dict(stratum=s, outcome=y, beta=b, t=t, n=n))
    pd.DataFrame(st2).to_csv(OUTD / 'family2_by_stratum.csv', index=False)
    # ---- A6 2x2 (U open): give-back (R10 contrast<0) x persistence
    a6 = []
    Ug = E[(E.grp == 'U') & np.isfinite(E.c_R10)]
    for gb, q in Ug.groupby(Ug.c_R10 < 0):
        f = ols_cluster(q.c_PAA.to_numpy(float), np.ones((len(q), 1)), q.date.to_numpy()); a6.append(dict(giveback=bool(gb), n=len(q), c_PAA=float(f.params[0]), t=float(f.tvalues[0])))
    pd.DataFrame(a6).to_csv(OUTD / 'a6_giveback_x_persistence.csv', index=False)
    # ---- A7 earnings windows
    Uw = E[E.grp == 'U'].copy(); Uw['win'] = Uw.date.dt.month.isin(CFG['earnings_months']).astype(float)
    a7 = {}
    for y in ['c_PAA', 'c_PAV', 'c_R5']:
        q = Uw[np.isfinite(Uw[y])]; f = ols_cluster(q[y].to_numpy(float), np.column_stack([np.ones(len(q)), q.win]), q.date.to_numpy())
        a7[y] = dict(out_window=float(f.params[0]), in_minus_out=float(f.params[1]), t=float(f.tvalues[1]), p_two=float(f.pvalues[1]))
    (OUTD / 'a7_earnings_window.json').write_text(json.dumps(a7, indent=2)); stats_only('A7', a7)
    # ---- A9 V subtypes by range (training median of range among training V events)
    trV = p.lazy().filter(pl.col('date').is_between(*TRAIN) & (pl.col('grp') == 'V')).select('range').collect()['range'].drop_nulls().to_numpy(); rcut = float(np.median(trV))
    a9 = []
    Vv = E[E.grp == 'V']
    for nm, q in [('V_wide', Vv[Vv.range >= rcut]), ('V_narrow', Vv[Vv.range < rcut])]:
        for y in ['c_AA1', 'c_PAA', 'c_PAV', 'c_R5']:
            qq = q[np.isfinite(q[y])]
            if len(qq) > 10: f = ols_cluster(qq[y].to_numpy(float), np.ones((len(qq), 1)), qq.date.to_numpy()); a9.append(dict(subtype=nm, outcome=y, n=len(qq), est=float(f.params[0]), t=float(f.tvalues[0])))
    pd.DataFrame(a9).to_csv(OUTD / 'a9_v_subtypes.csv', index=False)
    # ---- Family 3: diffusion to code neighbours and correlation neighbours
    stage('before_diffusion')
    F3 = diffusion(p, E, test); F3.to_csv(OUTD / 'family3_diffusion.csv', index=False); stats_only('FAMILY3', F3)
    # ---- Returns: give-back of U (open), tradable (T+1 open buy, exclude open at limit)
    stage('after_diffusion')
    Rr = E[~E.open_lim_next.astype(bool)].copy()
    ret_rows = []
    for g, q in Rr.groupby('grp'):
        for y in ['c_GAP1', 'c_R1', 'c_R5', 'c_R10', 'c_R20']:
            qq = q[np.isfinite(q[y])]
            if len(qq) > 10: f = ols_cluster(qq[y].to_numpy(float), np.ones((len(qq), 1)), qq.date.to_numpy()); ret_rows.append(dict(grp=g, outcome=y, n=len(qq), est=float(f.params[0]), t=float(f.tvalues[0]), p_two=float(f.pvalues[0])))
    RT = pd.DataFrame(ret_rows); RT.to_csv(OUTD / 'returns_by_group.csv', index=False); stats_only('RETURNS', RT)
    het = []
    Uq = Rr[Rr.grp == 'U'].copy(); Uq['size_t'] = Uq.groupby('date').size_proxy.rank(pct=True)
    Uq['size_bucket'] = pd.cut(Uq.size_t, [0, 1 / 3, 2 / 3, 1.01], labels=['small', 'mid', 'large']); Uq['price_bucket'] = pd.cut(Uq.close, [0, 5, 10, 20, 1e9], labels=['<5', '5-10', '10-20', '>=20'], right=False)
    for dim in ['size_bucket', 'price_bucket', 'bg']:
        for v, q in Uq.groupby(dim, observed=True):
            qq = q[np.isfinite(q.c_R5)]
            if len(qq) > 10: f = ols_cluster(qq.c_R5.to_numpy(float), np.ones((len(qq), 1)), qq.date.to_numpy()); het.append(dict(dim=dim, value=str(v), n=len(qq), c_R5=float(f.params[0]), t=float(f.tvalues[0])))
    pd.DataFrame(het).to_csv(OUTD / 'returns_heterogeneity.csv', index=False)
    stage('before_fm')
    fm = fama_macbeth(p, test); stats_only('FM', fm)
    F5 = pd.DataFrame([dict(test='U open: mean c_R5 < 0', est=float(RT[(RT.grp == 'U') & (RT.outcome == 'c_R5')].est.iloc[0]), t=float(RT[(RT.grp == 'U') & (RT.outcome == 'c_R5')].t.iloc[0])),
                       dict(test='FM: U dummy on R5 (controls ret5, ret20, size, vol20 ranks) < 0', est=fm['U']['mean'], t=fm['U']['t'])])
    F5['p_one'] = 1 - norm.cdf(-F5.t); F5['p_holm'] = holm(F5.p_one.to_numpy()); F5.to_csv(OUTD / 'family5_returns.csv', index=False); stats_only('FAMILY5', F5)
    (OUTD / 'fama_macbeth.json').write_text(json.dumps(fm, indent=2))
    # ---- portfolios (return table): 5 sleeves, T+1 open buy, T+6 open sell, tick costs
    cal = pd.DatetimeIndex(sorted(p.lazy().filter(test).select('date').unique().collect()['date'].to_list()))
    stage('before_portfolios')
    PT = portfolios(E, events, cal); PT.to_csv(OUTD / 'portfolios.csv', index=False); stats_only('PORTFOLIOS', PT)
    # ---- CB channel (prediction 5)
    stage('before_cb')
    cbr = cb_channel(p, events, test); cbr.to_csv(OUTD / 'family4_cb.csv', index=False); stats_only('CB', cbr)
    # ---- A8 auxiliary: ChiNext 2020-08-24 DDD on attention persistence (training era, uses P0-3 windows)
    stage('before_a8')
    a8 = a8_ddd(p); (OUTD / 'a8_chinext_ddd.json').write_text(json.dumps(a8, indent=2, default=str)); stats_only('A8', a8)
    del p; gc.collect(); say('freed panel; peak GiB', round(peak_gib(), 2))
    # A5 internal split among U (open): cum rt T+1..T+3 terciles (training cuts among training U events)
    cuts = np.quantile(trU, [1 / 3, 2 / 3])
    Uo = E[E.grp == 'U'].copy(); Uo['terc'] = np.digitize(Uo.cum_rt_1_3.to_numpy(float), cuts)
    Uo = Uo[np.isfinite(Uo.cum_rt_1_3)]
    z = Uo[Uo.terc.isin([1, 2])]; X = np.column_stack([np.ones(len(z)), (z.terc == 2).to_numpy(float)])
    f = ols_cluster(z.c_PAA_4_20.to_numpy(float), X, z.date.to_numpy())
    a5_split = dict(test='U: top vs middle tercile of cum rt(T+1..T+3), outcome c_PAA_4_20', est=float(f.params[1]), t=float(f.tvalues[1]), p_one=float(1 - norm.cdf(f.tvalues[1])), n=int(f.nobs), cuts=cuts.tolist(),
                    mean_top=float(np.nanmean(z[z.terc == 2].c_PAA_4_20)), mean_mid=float(np.nanmean(z[z.terc == 1].c_PAA_4_20)), mean_bottom=float(np.nanmean(Uo[Uo.terc == 0].c_PAA_4_20)))
    a5 = distributed_lag(dl_base, test); stats_only('A5', a5)
    FA5 = pd.DataFrame([dict(test='asymmetry Σβ+ + Σβ- (AA)', est=a5['AA']['asym'], t=a5['AA']['asym_t'], p=a5['AA']['asym_p']),
                        dict(test='asymmetry Σβ+ + Σβ- (AV)', est=a5['AV']['asym'], t=a5['AV']['asym_t'], p=a5['AV']['asym_p']),
                        dict(test=a5_split['test'], est=a5_split['est'], t=a5_split['t'], p=a5_split['p_one'])])
    FA5['p_holm'] = holm(FA5.p.to_numpy()); FA5.to_csv(OUTD / 'familyA5.csv', index=False); stats_only('FAMILY A5', FA5); stats_only('A5 split', a5_split)
    (OUTD / 'a5_detail.json').write_text(json.dumps(dict(dl=a5, split=a5_split), indent=2, default=str))
    summary = dict(mode=MODE, thresholds=th, n_events={f'{a}|{b}': int(n) for (a, b), n in events.groupby(['grp', 'stratum']).size().items()}, peak_rss_gib=peak_gib(), code_sha256=sha256(__file__))
    (OUTD / 'run_summary.json').write_text(json.dumps({str(k): v for k, v in summary.items()}, indent=2, default=str))
    say('DONE', 'peak GiB', round(peak_gib(), 2))
    log_s4(dict(status='completed', job=f's4_{MODE}', code_sha256=sha256(__file__), prereg_sha256=sha256(OUT / 's4/PREREG_S4.md') if (OUT / 's4/PREREG_S4.md').exists() else None, peak_rss_gib=peak_gib(), thresholds=th))


def distributed_lag(p, test):
    q = p.lazy().select('sid', 'date', 'elig', 'oneprice', 'rt', 'AA0', 'AV0').sort(['sid', 'date'])
    exprs = []
    for k in range(1, 11):
        exprs += [pl.col('rt').shift(k).over('sid').clip(lower_bound=0).cast(pl.Float32).alias(f'up{k}'), pl.col('rt').shift(k).over('sid').clip(upper_bound=0).cast(pl.Float32).alias(f'dn{k}')]
    q = q.with_columns(exprs + [pl.col('AA0').shift(1).over('sid').alias('AA0_l1'), pl.col('AV0').shift(1).over('sid').alias('AV0_l1')])
    q = q.filter(test & pl.col('elig') & ~pl.col('oneprice')).drop(['elig', 'oneprice', 'sid']).collect()
    out = {}
    names = [f'up{k}' for k in range(1, 11)] + [f'dn{k}' for k in range(1, 11)]
    for y, ylag in [('AA0', 'AA0_l1'), ('AV0', 'AV0_l1')]:
        cols = names + [ylag]
        z = q.select(['date', y] + cols).drop_nulls()
        z = z.with_columns([(pl.col(c) - pl.col(c).mean().over('date')).cast(pl.Float32).alias(c) for c in [y] + cols]).sort('date')
        dts = z['date'].to_numpy(); _, idx = np.unique(dts, return_inverse=True); n = len(z); K = len(cols)
        XtX = np.zeros((K, K)); Xty = np.zeros(K); CH = 400000
        for a in range(0, n, CH):
            X = z[a:a + CH].select(cols).to_numpy().astype(np.float64); Y = z[a:a + CH][y].to_numpy().astype(np.float64)
            XtX += X.T @ X; Xty += X.T @ Y
        beta = np.linalg.solve(XtX, Xty); S = np.zeros((idx.max() + 1, K))
        for a in range(0, n, CH):
            X = z[a:a + CH].select(cols).to_numpy().astype(np.float64); Y = z[a:a + CH][y].to_numpy().astype(np.float64)
            u = Y - X @ beta; np.add.at(S, idx[a:a + CH], X * u[:, None])
        meat = S.T @ S
        for L in range(1, 7):
            G = S[L:].T @ S[:-L]; meat += (1 - L / 7) * (G + G.T)
        inv = np.linalg.inv(XtX); V = inv @ meat @ inv
        a = np.r_[np.ones(10), np.ones(10), 0.]
        sp = np.r_[np.ones(10), np.zeros(11)]; sn = np.r_[np.zeros(10), np.ones(10), 0.]
        est = float(a @ beta); se = float(np.sqrt(a @ V @ a)); t = est / se
        out[y.replace('0', '')] = dict(sum_up=float(sp @ beta), sum_up_se=float(np.sqrt(sp @ V @ sp)), sum_dn=float(sn @ beta), sum_dn_se=float(np.sqrt(sn @ V @ sn)), asym=est, asym_t=t, asym_p=float(2 * (1 - norm.cdf(abs(t)))),
                                       beta_up=beta[:10].tolist(), beta_dn=beta[10:20].tolist(), gamma=float(beta[20]), n=int(n), dates=int(idx.max() + 1))
        del z; gc.collect()
    del q; gc.collect()
    return out


def diffusion(p, E, test):
    """Neighbour spillover. Code neighbours: k each side by code within exchange on the same day (non-event neighbours only).
    Correlation neighbours: top-k by r~ correlation over the previous corr_win days, recomputed at each month start."""
    base = p.lazy().filter(test & pl.col('elig')).select('sid', 'date', 'exch', 'num', 'grp', 'c_PAA').collect()
    base = base.with_columns(pl.when(pl.col('grp').is_null() & pl.col('c_PAA').is_not_nan()).then(pl.col('c_PAA')).otherwise(None).alias('v')).sort(['date', 'exch', 'num'])
    K = CFG['code_k']; w = 2 * K + 1
    base = base.with_columns(pl.col('v').fill_null(0).rolling_sum(w, center=True, min_samples=1).over(['date', 'exch']).alias('sv'),
                             pl.col('v').is_not_null().cast(pl.Int32).rolling_sum(w, center=True, min_samples=1).over(['date', 'exch']).alias('nv'))
    base = base.with_columns(((pl.col('sv') - pl.col('v').fill_null(0)) / (pl.col('nv') - pl.col('v').is_not_null().cast(pl.Int32))).alias('code_nb'))
    ev = pl.from_pandas(E[['sid', 'date', 'grp', 'rt']]).with_columns(pl.col('sid').cast(pl.Int32), pl.col('date').cast(pl.Date))
    out = ev.join(base.select('sid', 'date', 'code_nb'), on=['sid', 'date'], how='left')
    # correlation neighbours
    win0 = TEST[0] - datetime.timedelta(days=250)
    R = p.lazy().filter(pl.col('elig') & (pl.col('date') >= win0) & (pl.col('date') <= TEST[1])).select('date', 'sid', 'rt').collect()
    dates = R['date'].unique().sort().to_list(); sids = R['sid'].unique().sort().to_numpy()
    di = {d: i for i, d in enumerate(dates)}; si = np.searchsorted(sids, R['sid'].to_numpy())
    M = np.full((len(dates), len(sids)), np.nan, np.float32); M[np.array([di[d] for d in R['date'].to_list()]), si] = R['rt'].to_numpy(); del R
    months = sorted({(d.year, d.month) for d in dates if d >= TEST[0]}); links = []
    for (y, m) in months:
        pos = next(i for i, d in enumerate(dates) if d.year == y and d.month == m)
        Wm = M[max(0, pos - CFG['corr_win']):pos]; ok = np.isfinite(Wm).sum(0) >= CFG['corr_min']
        X = Wm[:, ok]; X = (X - np.nanmean(X, 0)) / np.nanstd(X, 0); X = np.nan_to_num(X).astype(np.float32)
        C = (X.T @ X) / max(len(X) - 1, 1); np.fill_diagonal(C, -np.inf)
        top = np.argpartition(-C, CFG['corr_k'], axis=1)[:, :CFG['corr_k']]; ss = sids[ok]
        links.append(pl.DataFrame({'ym': np.full(len(ss) * CFG['corr_k'], y * 100 + m, np.int32), 'sid': np.repeat(ss, CFG['corr_k']).astype(np.int32), 'nb': ss[top].ravel().astype(np.int32)}))
        del C, X, Wm
    del M; gc.collect()
    L = pl.concat(links)
    ev2 = ev.with_columns((pl.col('date').dt.year() * 100 + pl.col('date').dt.month()).cast(pl.Int32).alias('ym')).join(L, on=['ym', 'sid'], how='inner')
    ev2 = ev2.join(base.select(pl.col('sid').alias('nb'), 'date', 'v'), on=['nb', 'date'], how='left')
    cn = ev2.group_by(['sid', 'date']).agg(pl.col('v').mean().alias('corr_nb'))
    out = out.join(cn, on=['sid', 'date'], how='left')
    Dd = out.to_pandas(); Dd['date'] = pd.to_datetime(Dd.date); Dd.to_parquet(OUTD / 'diffusion_events.parquet')
    del base, ev2, L; gc.collect()
    Dd['grp'] = Dd.grp.astype(str); Dd['symbol'] = Dd.sid.astype(str); W = d_weights(Dd.assign(stratum='open'))
    out = []
    for col in ['code_nb', 'corr_nb']:
        for a, b in [('U', 'D'), ('U', 'V'), ('U', 'N'), ('D', 'N'), ('V', 'N')]:
            est, t, pv, n = compare(Dd, col, a, b, weights=W if (a, b) == ('U', 'D') else None)
            out.append(dict(neighbours=col, contrast=f'{a}-{b}', est=est, t=t, p_two=pv, n=n))
    F3 = pd.DataFrame(out); m = F3.contrast == 'U-D'; F3['p_one_UgtD'] = np.where(m, 1 - norm.cdf(F3.t), np.nan)
    F3['p_holm'] = np.nan; F3.loc[m, 'p_holm'] = holm(F3.loc[m, 'p_one_UgtD'].to_numpy())
    return F3


def fama_macbeth(p, test):
    q = p.lazy().filter(test & pl.col('elig') & ~pl.col('open_lim_next') & pl.col('R5').is_not_null()).select('date', 'grp', 'R5', 'ret5', 'ret20l', 'size_proxy', 'vol20l').collect().drop_nulls(['ret5', 'ret20l', 'size_proxy', 'vol20l'])
    q = q.with_columns([((pl.col(c).rank() / pl.len()).over('date')).alias(c + '_rk') for c in ['ret5', 'ret20l', 'size_proxy', 'vol20l']] + [(pl.col('R5') - pl.col('R5').mean().over('date')).alias('y')] +
                       [(pl.col('grp') == g).fill_null(False).cast(pl.Float64).alias(g) for g in ['U', 'D', 'V']])
    names = ['U', 'D', 'V', 'ret5_rk', 'ret20l_rk', 'size_proxy_rk', 'vol20l_rk']
    co = []
    for (d,), g in q.group_by(['date']):
        X = np.column_stack([np.ones(len(g))] + [g[c].to_numpy() for c in names]); y = g['y'].to_numpy()
        if len(g) < 100: continue
        b = np.linalg.lstsq(X, y, rcond=None)[0]; co.append([d] + b[1:].tolist())
    C = pd.DataFrame(co, columns=['date'] + names).sort_values('date')
    return {c: dict(mean=float(C[c].mean()), t=float(hac(C[c].to_numpy())), days=int(len(C))) for c in names}


def costs_net(gross, p_in, p_out, sig_in, adv_in, sig_out, adv_out, date_out):
    V = CFG['ticket']
    def f(val, P, s, a, sell, d):
        s = np.where(np.isfinite(s), s, .02); a = np.where(np.isfinite(a) & (a > 0), a, 1e7)
        stamp = np.where(pd.to_datetime(d) >= pd.Timestamp('2023-08-28'), .0005, .001) if sell else 0.
        return np.maximum(5., val * .0002) + val * np.maximum(.0005, .005 / P) + val * np.minimum(.1, np.maximum(s, 0) * np.sqrt(val / a)) + val * stamp
    fb = f(V, p_in, sig_in, adv_in, False, None); vs = V * (1 + gross); fs = f(vs, p_out, sig_out, adv_out, True, date_out)
    return (vs - fs) / (V + fb) - 1


def portfolios(E, events, cal):
    rows = []
    def build(df, col):
        df = df[np.isfinite(df[col])]
        coh = df.groupby('date')[col].mean()
        navs = np.ones((5, len(cal)))
        for j in range(5):
            v = 1.0
            for i in range(len(cal)):
                if i >= 5 and (i - 5) % 5 == j:
                    d0 = cal[i - 5]
                    if d0 in coh.index: v *= 1 + coh[d0]
                navs[j, i] = v
        nav = navs.mean(0); r = np.r_[nav[0] - 1, nav[1:] / nav[:-1] - 1]
        return pd.Series(r, index=cal)
    sets = {}
    Uo = E[(E.grp == 'U') & ~E.open_lim_next.astype(bool)].copy(); Do = E[(E.grp == 'D') & ~E.open_lim_next.astype(bool)].copy()
    for nm, df in [('U_open', Uo), ('D_open', Do)]:
        g = df.R5.to_numpy(float)
        df['net5'] = costs_net(g, df.praw1.to_numpy(float), df.praw6.to_numpy(float), df.sig_l.to_numpy(float), df.adv_l.to_numpy(float), df.sig_x.to_numpy(float), df.adv_x.to_numpy(float), df.date6.to_numpy())
        sets[f'{nm}_long_net'] = build(df, 'net5')
    Uo['spread'] = -Uo.c_R5  # idealised: matched cell (long) minus U (short), zero cost, short not feasible for retail
    sets['giveback_spread_cell_minus_U_gross'] = build(Uo, 'spread')
    for nm, s in sets.items():
        for seg, m in [('ALL', np.ones(len(cal), bool)), ('S2', cal < '2024-01-01'), ('S3', cal >= '2024-01-01')]:
            if m.any(): rows.append(dict(set=nm, segment=seg, **performance(s[m].to_numpy())))
    return pd.DataFrame(rows)


def cb_channel(p, events, test):
    f = OUT / 'data/s1/bond_stock_days.parquet'
    if not f.exists(): return pd.DataFrame([dict(note='bond_stock_days missing')])
    b = pl.read_parquet(f, columns=['symbol', 'date', 'stock', 'notional', 'adv', 'high', 'low', 'close']).sort(['symbol', 'date'])
    b = b.with_columns(pl.col('notional').log().alias('ln'), ((pl.col('high') / pl.col('low')) - 1).alias('rg'))
    b = b.with_columns((pl.col('ln').rolling_mean(9, min_samples=5).shift(-10).over('symbol') - pl.col('adv').log()).alias('cbPAA'),
                       (pl.col('ln').shift(-1).over('symbol') - pl.col('adv').log()).alias('cbAA1'),
                       (pl.col('rg').rolling_mean(9, min_samples=5).shift(-10).over('symbol') / pl.col('rg').rolling_mean(20, min_samples=10).shift(1).over('symbol')).log().alias('cbPRG'))
    b = b.filter(test)
    ev = pl.from_pandas(events[['symbol', 'date', 'grp', 'stratum']]).with_columns(pl.col('date').cast(pl.Date)).rename({'symbol': 'stock'})
    allev = p.lazy().filter(test & pl.col('grp').is_not_null()).select(pl.col('symbol').alias('stock'), 'date').collect().with_columns(pl.lit(True).alias('any_ev'))
    b = b.join(allev, on=['stock', 'date'], how='left').join(ev, on=['stock', 'date'], how='left')
    for c in ['cbPAA', 'cbAA1', 'cbPRG']:
        b = b.with_columns((pl.col(c) - pl.col(c).filter(pl.col('any_ev').is_null()).mean().over('date')).alias('c_' + c))
    z = b.filter(pl.col('grp').is_not_null() & (pl.col('stratum') == 'open')).to_pandas(); z['date'] = pd.to_datetime(z.date)
    out = []
    for col in ['c_cbAA1', 'c_cbPAA', 'c_cbPRG']:
        for a, bb in [('U', 'N'), ('D', 'N'), ('V', 'N'), ('U', 'D'), ('U', 'V')]:
            q = z[np.isfinite(z[col])]
            if (q.grp == a).sum() < 10 or (bb != 'N' and (q.grp == bb).sum() < 10): continue
            est, t, pv, n = compare(q, col, a, bb)
            out.append(dict(outcome=col, contrast=f'{a}-{bb}', est=est, t=t, p_two=pv, n=n))
    F4 = pd.DataFrame(out)
    m = (F4.outcome == 'c_cbPAA') & F4.contrast.isin(['U-D', 'U-V']); F4['p_holm'] = np.nan
    if m.any(): F4.loc[m, 'p_holm'] = holm(F4.loc[m, 'p_two'].to_numpy())
    return F4


def a8_ddd(p):
    q = p.lazy().filter(pl.col('elig') & ~pl.col('oneprice') & pl.col('symbol').str.ends_with('XSHE') & (pl.col('date') <= D_(2021, 6, 30))).select('symbol', 'date', 'day_id', 'rt', 'c_PAA', 'grp', 'bg').collect().to_pandas()
    q['ret'] = q.rt  # residual return proxy for bins
    code = q.symbol.str[:3]; q['T'] = code.isin(['300', '301']).astype(float); q = q[code.isin(['300', '301', '000', '001', '002', '003'])]
    pan = scan_panel().filter((pl.col('date') <= D_(2021, 6, 30)) & pl.col('symbol').str.ends_with('XSHE')).select('symbol', 'date', 'ret1').collect().to_pandas()
    q['date'] = pd.to_datetime(q.date); pan['date'] = pd.to_datetime(pan.date); q = q.merge(pan, on=['symbol', 'date'], how='left')
    q['bin'] = np.where(q.ret1.between(.095, .105), 'H', np.where(q.ret1.between(.07, .09), 'M', None)); q = q[q.bin.notna()]
    q['date'] = pd.to_datetime(q.date)
    pre = (q.date >= '2020-01-02') & (q.date <= '2020-08-21'); post = (q.date >= '2020-08-31') & (q.date <= '2021-06-30'); q = q[pre | post].copy(); q['P'] = (q.date >= '2020-08-31').astype(float); q['H'] = (q.bin == 'H').astype(float)
    q = q[np.isfinite(q.c_PAA)]
    X = np.column_stack([np.ones(len(q)), q['T'], q.P, q.H, q['T'] * q.P, q['T'] * q.H, q.P * q.H, q['T'] * q.P * q.H])
    f = ols_cluster(q.c_PAA.to_numpy(float), X, q.date.to_numpy())
    return dict(ddd_PAA=float(f.params[7]), t=float(f.tvalues[7]), n=int(f.nobs), note='auxiliary; training-era natural experiment; prediction under salience-of-limit attention: ddd < 0')


if __name__ == '__main__':
    main()
