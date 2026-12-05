"""P0-3: ChiNext 2020-08-24 +/-20% natural experiment, triple difference with placebos."""
from common import *
import numpy as np, pandas as pd
import statsmodels.api as sm
from research_reframe.decision_v2 import at_limit

watchdog()
D = datetime.date
REFORM = D(2020, 8, 24)
OUTCOMES = ['Y5', 'Y1', 'L_union', 'L_board', 'G', 'C5']


def load():
    cols = ['date', 'symbol', 'day_id', 'open', 'high', 'low', 'close', 'prev_close', 'factor', 'ret1', 'overnight', 'suspect_action', 'bars', 'amount', 'hold_resid1', 'hold_resid5', 'close_resid5']
    d = scan_panel().filter(pl.col('date') <= D(2022, 7, 31)).filter(pl.col('symbol').str.ends_with('XSHE') | pl.col('symbol').str.ends_with('XSHG')).select(cols).collect().sort(['symbol', 'date'])
    code = pl.col('symbol').str.slice(0, 3)
    d = d.with_columns(
        pl.when(pl.col('symbol').str.ends_with('XSHE') & code.is_in(['300', '301'])).then(pl.lit('CN'))
          .when(pl.col('symbol').str.ends_with('XSHE') & code.is_in(['000', '001', '002', '003'])).then(pl.lit('SZM'))
          .when(pl.col('symbol').str.ends_with('XSHG') & code.is_in(['600', '601', '603', '605'])).then(pl.lit('SHM')).otherwise(None).alias('board'),
        pl.col('date').min().over('symbol').alias('first_date'),
        pl.col('date').cum_count().over('symbol').alias('age'),
        (pl.col('prev_close').cast(pl.Float64) * pl.col('factor').shift(1).over('symbol').cast(pl.Float64) / pl.col('factor').cast(pl.Float64)).alias('ref'))
    nxt = lambda c: pl.col(c).shift(-1).over('symbol')
    d = d.with_columns(nxt('open').alias('open_n'), nxt('ref').alias('ref_n'), nxt('overnight').alias('G_raw'), nxt('date').alias('date_n'), (nxt('day_id') - pl.col('day_id') == 1).alias('contig'))
    return d.filter(pl.col('board').is_not_null())


def facts(d):
    out = {}
    cn = d.filter((pl.col('board') == 'CN') & (pl.col('date') < REFORM) & (pl.col('amount') > 0))
    p5u = ((cn['ref'] * 1.05 * 100 + .500000001).floor() / 100).to_numpy(); p5d = ((cn['ref'] * .95 * 100 + .500000001).floor() / 100).to_numpy()
    c = cn['close'].to_numpy().astype(float); one = (cn['high'] == cn['low']).to_numpy()
    out['chinext_pre_oneprice_at_5pct'] = int((one & ((np.abs(c - p5u) < .0051) | (np.abs(c - p5d) < .0051))).sum())
    out['chinext_pre_rows'] = len(cn)
    out['chinext_pre_max_abs_ret1'] = float(cn.filter(pl.col('first_date') == pl.col('first_date').min())['ret1'].abs().max())
    f5 = d.filter((pl.col('board') == 'CN') & (pl.col('date') >= REFORM) & (pl.col('date') <= D(2020, 8, 28)) & (pl.col('first_date') < REFORM))
    out['chinext_first5_existing_rows'] = len(f5)
    out['chinext_first5_existing_n_abs_ret_gt_10.5pct'] = int((f5['ret1'].abs() > .105).sum())
    out['chinext_first5_existing_max_ret1'] = float(f5['ret1'].max())
    post = d.filter((pl.col('board') == 'CN') & (pl.col('date') >= D(2020, 8, 31)) & (pl.col('date') <= D(2021, 6, 30)) & (pl.col('first_date') < REFORM))
    out['chinext_post_existing_max_ret1'] = float(post['ret1'].max())
    return out


def prepare_events(d):
    e = d.filter(~pl.col('suspect_action') & (pl.col('bars') >= 200) & (pl.col('amount') > 0) & pl.col('ret1').is_not_null())
    e = e.filter((pl.col('first_date') < REFORM) & ((pl.col('first_date') == D(2020, 1, 2)) | (pl.col('age') >= 5)))
    e = e.with_columns(pl.when(pl.col('ret1').is_between(.095, .105)).then(pl.lit('H')).when(pl.col('ret1').is_between(.07, .09)).then(pl.lit('M'))
                       .when((pl.col('ret1') > .105) & (pl.col('ret1') < .195)).then(pl.lit('X')).otherwise(None).alias('bin'))
    e = e.filter(pl.col('bin').is_not_null()).to_pandas()
    sym = e.symbol.to_numpy(); dt = e.date_n.to_numpy()
    lu, lb, at10 = [], [], []
    for r in e.itertuples(index=False):
        ok = bool(r.contig) and np.isfinite(r.open_n) and np.isfinite(r.ref_n)
        lu.append(float(at_limit(r.symbol, r.date_n, float(r.open_n), float(r.ref_n), True)) if ok else np.nan)
        rate = .20 if (r.board == 'CN' and pd.Timestamp(r.date_n) >= pd.Timestamp(REFORM)) else .10
        lb.append(float(abs(float(r.open_n) - np.floor(r.ref_n * (1 + rate) * 100 + .500000001) / 100) < .0051) if ok else np.nan)
        at10.append(float(abs(float(r.close) - np.floor(r.ref * 1.10 * 100 + .500000001) / 100) < .0051))
    e['L_union'] = lu; e['L_board'] = lb; e['at10_close'] = at10
    e['G'] = np.where(e.contig, e.G_raw, np.nan)
    e = e.rename(columns={'hold_resid5': 'Y5', 'hold_resid1': 'Y1', 'close_resid5': 'C5'})
    e['date'] = pd.to_datetime(e.date)
    return e


def decluster(e):
    keep = np.zeros(len(e), bool); e = e.sort_values(['symbol', 'date']).reset_index(drop=True)
    last_sym, last_day = None, -10**9
    for k, (s, day) in enumerate(zip(e.symbol.to_numpy(), e.day_id.to_numpy())):
        if s != last_sym: last_sym, last_day = s, -10**9
        if day - last_day >= 5: keep[k] = True; last_day = day
    return e[keep].reset_index(drop=True)


def design_sample(e, treat, control, pre, post):
    z = e[e.board.isin([treat, control]) & e.bin.isin(['H', 'M'])]
    z = z[((z.date >= pd.Timestamp(pre[0])) & (z.date <= pd.Timestamp(pre[1]))) | ((z.date >= pd.Timestamp(post[0])) & (z.date <= pd.Timestamp(post[1])))].copy()
    z = decluster(z)
    z['T'] = (z.board == treat).astype(float); z['P'] = (z.date >= pd.Timestamp(post[0])).astype(float); z['Hb'] = (z.bin == 'H').astype(float)
    return z


def ddd(z, y):
    q = z[np.isfinite(z[y])]
    X = pd.DataFrame({'const': 1., 'T': q['T'], 'P': q.P, 'H': q.Hb, 'TP': q['T'] * q.P, 'TH': q['T'] * q.Hb, 'PH': q.P * q.Hb, 'TPH': q['T'] * q.P * q.Hb})
    fit = sm.OLS(q[y].to_numpy(float), X).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(q.date)[0]})
    return dict(outcome=y, n=len(q), dates=q.date.nunique(), ddd=fit.params['TPH'], ddd_t=fit.tvalues['TPH'], pre_treat_HminusM=fit.params['H'] + fit.params['TH'], pre_treat_HminusM_se=np.sqrt(fit.cov_params().loc[['H', 'TH'], ['H', 'TH']].to_numpy().sum()))


def cell_diff(q, y):
    q = q[np.isfinite(q[y])]
    if q.Hb.nunique() < 2: return np.nan, np.nan
    X = sm.add_constant(q[['Hb']]); fit = sm.OLS(q[y].to_numpy(float), X).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(q.date)[0]})
    return fit.params['Hb'], fit.tvalues['Hb']


def mean_t(x, dates):
    good = np.isfinite(x); x = x[good]; g = pd.factorize(dates[good])[0]
    if len(x) < 5: return np.nan, np.nan
    fit = sm.OLS(x, np.ones((len(x), 1))).fit(cov_type='cluster', cov_kwds={'groups': g}); return fit.params[0], fit.tvalues[0]


def main():
    d = load(); print('loaded', d.shape, 'peak GiB', round(peak_gib(), 2), flush=True)
    fx = facts(d); print('FACTS', fx, flush=True)
    e = prepare_events(d); del d
    e.to_parquet(DP0 / 'p0_3_events_raw.parquet', index=False)
    designs = {
        'real': ('CN', 'SZM', (D(2020, 1, 2), D(2020, 8, 21)), (D(2020, 8, 31), D(2021, 6, 30))),
        'real_long': ('CN', 'SZM', (D(2020, 1, 2), D(2020, 8, 21)), (D(2020, 8, 31), D(2021, 12, 31))),
        'real_incl_first5': ('CN', 'SZM', (D(2020, 1, 2), D(2020, 8, 21)), (D(2020, 8, 24), D(2021, 6, 30))),
        'placebo_P1_2021': ('CN', 'SZM', (D(2021, 1, 4), D(2021, 8, 23)), (D(2021, 8, 31), D(2022, 6, 30))),
        'placebo_P2_SZM_vs_SHM': ('SZM', 'SHM', (D(2020, 1, 2), D(2020, 8, 21)), (D(2020, 8, 31), D(2021, 6, 30))),
    }
    reg, cells = [], []
    for name, (tr, ct, pre, post) in designs.items():
        z = design_sample(e, tr, ct, pre, post)
        for y in OUTCOMES:
            reg.append(dict(design=name, sample='all', **ddd(z, y)))
        reg.append(dict(design=name, sample='buyable_L_board0', **ddd(z[z.L_board == 0], 'Y5')))
        for (b, p), q in z.groupby(['board', 'P']):
            row = dict(design=name, board=b, period='post' if p else 'pre')
            for bn in ['H', 'M']:
                qq = q[q.bin == bn]; row[f'n_{bn}'] = len(qq)
                for y in OUTCOMES + ['at10_close']: row[f'{y}_{bn}'] = float(np.nanmean(qq[y])) if len(qq) else np.nan
            for y in ['Y5', 'Y1', 'C5', 'G']:
                row[f'{y}_HminusM'], row[f'{y}_HminusM_t'] = cell_diff(q, y)
            qb = q[q.L_board == 0]; row['Y5_HminusM_buyable'], row['Y5_HminusM_buyable_t'] = cell_diff(qb, 'Y5')
            cells.append(row)
    reg = pd.DataFrame(reg); cells = pd.DataFrame(cells)
    reg.to_csv(DP0 / 'p0_3_ddd.csv', index=False); cells.to_csv(DP0 / 'p0_3_cells.csv', index=False)
    # +10%..+20% band, post-reform ChiNext existing stocks
    x = decluster(e[(e.board == 'CN') & (e.date >= pd.Timestamp(D(2020, 8, 31))) & (e.date <= pd.Timestamp(D(2021, 6, 30)))])
    band = []
    for bn in ['M', 'H', 'X']:
        q = x[x.bin == bn]; row = dict(bin=bn, n=len(q))
        for y in ['Y5', 'Y1', 'C5', 'G', 'L_board']: row[y], row[y + '_t'] = mean_t(q[y].to_numpy(float), q.date.to_numpy())
        band.append(row)
    band = pd.DataFrame(band); band.to_csv(DP0 / 'p0_3_band_10_20.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 60)
    print(reg.to_string()); print(cells.to_string()); print(band.to_string())
    r = reg[(reg.design == 'real') & (reg['sample'] == 'all')].set_index('outcome')
    c = cells[(cells.design == 'real') & (cells.board == 'CN') & (cells.period == 'post')].iloc[0]
    pl_t = reg[reg.design.str.startswith('placebo') & (reg['sample'] == 'all') & (reg.outcome == 'Y5')].ddd_t
    mech = bool(r.loc['Y5', 'ddd'] < 0 and r.loc['Y5', 'ddd_t'] <= -1.96)
    info = bool(c.Y5_HminusM > 0 and c.Y5_HminusM_t >= 1.96 and c.L_board_H < 0.20)
    verdict = dict(facts=fx, ddd_Y5=r.loc['Y5', 'ddd'], ddd_Y5_t=r.loc['Y5', 'ddd_t'], pre_CN_HminusM_Y5=r.loc['Y5', 'pre_treat_HminusM'], mechanical_share=float(-r.loc['Y5', 'ddd'] / r.loc['Y5', 'pre_treat_HminusM']) if r.loc['Y5', 'pre_treat_HminusM'] != 0 else np.nan,
                   post_CN_HminusM_Y5=c.Y5_HminusM, post_CN_HminusM_Y5_t=c.Y5_HminusM_t, post_CN_L_H=c.L_board_H, post_CN_C5_HminusM=c.C5_HminusM, post_CN_C5_HminusM_t=c.C5_HminusM_t,
                   mechanical=mech, information_buyable=info, placebo_max_abs_t=float(pl_t.abs().max()), placebo_flag=bool((pl_t.abs() >= 1.96).any()), peak_rss_gib=peak_gib())
    (DP0 / 'p0_3_verdict.json').write_text(json.dumps(verdict, indent=2, default=str)); print('VERDICT', verdict)
    log_attempt(dict(status='completed', item='P0-3', job='p0_3_chinext_ddd', code_sha256=sha256(__file__), prereg_sha256=sha256(P0 / 'PREREG_P0.md'), **{k: v for k, v in verdict.items() if k != 'facts'}))


if __name__ == '__main__':
    main()
