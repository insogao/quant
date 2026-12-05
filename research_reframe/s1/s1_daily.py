"""S1 daily: bond panel, mapping check, H1 (stock sealed limit-up -> CB at T close), H3 daily (stock sealed limit-down)."""
from s1_common import *
import duckdb

watchdog()
SEED = 20261201


def bond_panel():
    con = duckdb.connect(config={'memory_limit': '3.5GB', 'threads': 4})
    q = f"""select symbol, trading_date as date, open, high, low, close, volume, source
            from read_parquet('{(CB / 'parquet/bond_daily').as_posix()}/**/*.parquet', hive_partitioning=1, union_by_name=1)
            where trading_date >= date '2019-09-01' and trading_date < date '2026-10-01'"""
    b = con.sql(q).pl().with_columns(pl.col('date').cast(pl.Date))
    assert b['date'].max() < CUTOFF
    assert b.select(pl.struct('symbol', 'date').is_duplicated().sum()).item() == 0
    m = con.sql(f"select symbol, underlying_code, listing_date from read_parquet('{(CB / 'parquet/instrument_master/source=eastmoney').as_posix()}/**/*.parquet')").pl()
    ex = con.sql(f"select bond_code from read_parquet('{(CB / 'exit_sources/p0_01_exit_candidates.parquet').as_posix()}')").pl()['bond_code'].to_list()
    m = m.with_columns(pl.when(pl.col('underlying_code').str.starts_with('6')).then(pl.col('underlying_code') + '.XSHG')
                       .when(pl.col('underlying_code').str.slice(0, 1).is_in(['0', '3'])).then(pl.col('underlying_code') + '.XSHE').otherwise(None).alias('stock'))
    b = b.join(m.select('symbol', 'stock'), on='symbol', how='left').sort(['symbol', 'date'])
    b = b.with_columns(pl.col('symbol').str.slice(2).alias('code'))
    b = b.with_columns(pl.int_range(pl.len()).over('symbol').alias('k'), pl.len().over('symbol').alias('n'), pl.col('date').max().over('symbol').alias('last_date'),
                       (pl.col('volume') * 10 * pl.col('close')).alias('notional'), (pl.col('close') / pl.col('close').shift(1).over('symbol') - 1).alias('r'))
    b = b.with_columns(pl.col('r').rolling_std(20, min_samples=10).shift(1).over('symbol').alias('sig'), pl.col('notional').rolling_mean(20, min_samples=10).shift(1).over('symbol').alias('adv'),
                       pl.col('close').shift(1).over('symbol').alias('prev_close'))
    nx = lambda c, k=1: pl.col(c).shift(-k).over('symbol')
    b = b.with_columns(nx('open').alias('open1'), nx('close').alias('close1'), nx('close', 2).alias('close2'), nx('date').alias('date1'), nx('date', 2).alias('date2'),
                       nx('sig').alias('sig1'), nx('adv').alias('adv1'), nx('sig', 2).alias('sig2'), nx('adv', 2).alias('adv2'))
    exited = pl.col('code').is_in(ex) | (pl.col('last_date') < D(2026, 9, 1))
    # the first 5 rows are counted from the bond's first observed row in the full history
    first_all = con.sql(f"select symbol, min(trading_date) f from read_parquet('{(CB / 'parquet/bond_daily').as_posix()}/**/*.parquet', hive_partitioning=1, union_by_name=1) where trading_date < date '2026-10-01' group by 1").pl().with_columns(pl.col('f').cast(pl.Date))
    b = b.join(first_all, on='symbol', how='left')
    b = b.with_columns(pl.col('date').cum_count().over('symbol').alias('kk'))
    b = b.with_columns((((pl.col('f') < D(2019, 9, 1)) | (pl.col('kk') >= 5)) & ~(exited & (pl.col('k') >= pl.col('n') - 30)) & (pl.col('volume') > 0) & (pl.col('close') > 0) & pl.col('stock').is_not_null()).alias('bond_ok'))
    val = con.sql(f"select bond_code as code, trading_date as date, conversion_value, premium_pct from read_parquet('{(CB / 'valuation_audit.parquet').as_posix()}') where trading_date < date '2026-10-01'").pl().with_columns(pl.col('date').cast(pl.Date))
    b = b.join(val, on=['code', 'date'], how='left')
    return b.filter(pl.col('date') >= D(2020, 1, 2)), int(len(m)), len(ex)


def stock_days(symbols):
    cols = ['date', 'symbol', 'day_id', 'open', 'high', 'low', 'close', 'prev_close', 'factor', 'amount', 'bars', 'suspect_action']
    p = scan_panel().filter(pl.col('symbol').is_in(symbols)).select(cols).collect().sort(['symbol', 'date'])
    code = pl.col('symbol').str.slice(0, 3)
    p = p.with_columns(pl.when(code.is_in(['688', '689'])).then(pl.lit('STAR')).when(code.is_in(['300', '301'])).then(pl.lit('CN')).otherwise(pl.lit('MAIN')).alias('board'),
                       (pl.col('prev_close').cast(pl.Float64) * pl.col('factor').shift(1).over('symbol').cast(pl.Float64) / pl.col('factor').cast(pl.Float64)).alias('ref'),
                       pl.col('date').min().over('symbol').alias('first_date'), pl.col('date').cum_count().over('symbol').alias('age'))
    p = p.with_columns(pl.when(pl.col('board') == 'STAR').then(.20).when((pl.col('board') == 'CN') & (pl.col('date') >= D(2020, 8, 24))).then(.20).otherwise(.10).alias('rate'))
    p = p.with_columns(limit_price(pl.col('ref'), pl.col('rate')).alias('U'), limit_price(pl.col('ref'), pl.col('rate'), False).alias('Dn'), limit_price(pl.col('ref'), .05).alias('U5'))
    c = pl.col('close').cast(pl.Float64); near = lambda x, y: (x - y).abs() < .0051; one = pl.col('high') == pl.col('low')
    ev5 = (pl.col('board') == 'MAIN') & (pl.col('amount') > 0) & one & (near(c, pl.col('U5')) | near(c, limit_price(pl.col('ref'), .05, False))) & ~(near(c, limit_price(pl.col('ref'), .10)) | near(c, limit_price(pl.col('ref'), .10, False)))
    p = p.with_columns(ev5.fill_null(False).cum_max().over('symbol').alias('susp_st'))
    elig = (~pl.col('suspect_action') & (pl.col('bars') >= 200) & (pl.col('amount') > 0) & pl.col('ref').is_not_null() & ((pl.col('first_date') == D(2020, 1, 2)) | (pl.col('age') >= 5)))
    p = p.with_columns(elig.alias('s_elig'), (c / pl.col('ref') - 1).alias('sret'), near(c, pl.col('U')).alias('sealed_up'), near(c, pl.col('Dn')).alias('sealed_dn'), near(c, pl.col('U5')).alias('sealed_up5'))
    return p.select('symbol', 'date', 'board', 'rate', 'ref', 'U', 'Dn', 'close', 'sret', 'sealed_up', 'sealed_dn', 'sealed_up5', 'susp_st', 's_elig').rename({'symbol': 'stock', 'close': 'stock_close'})


def mapping_check(b, s):
    z = b.filter(pl.col('conversion_value').is_not_null() & (pl.col('conversion_value') > 0)).select('symbol', 'date', 'stock', 'conversion_value').join(s.select('stock', 'date', 'stock_close'), on=['stock', 'date'], how='inner').sort(['symbol', 'date'])
    z = z.with_columns((pl.col('conversion_value').log().diff().over('symbol') - pl.col('stock_close').cast(pl.Float64).log().diff().over('symbol')).abs().alias('dd'))
    g = z.filter(pl.col('dd').is_not_null()).group_by('symbol').agg((pl.col('dd') < .005).mean().alias('consistent'), pl.len().alias('n'))
    return g


def trades(z, entry='close'):
    """z: pandas rows (bond-day joined with stock-day). Returns per-trade frame for exits."""
    out = pd.DataFrame({'date': pd.to_datetime(z.date.to_numpy()), 'symbol': z.symbol.to_numpy(), 'stock': z.stock.to_numpy(), 'board': z.board.to_numpy(), 'premium': z.premium_pct.to_numpy()})
    post = (out.date >= REFORM).to_numpy()
    if entry == 'close':
        pin = z.close.to_numpy(float); lim = np.round(z.prev_close.to_numpy(float) * 1.2, 3)
        ok = ~(post & (pin >= lim - .0005)); sin, ain = z.sig.to_numpy(float), z.adv.to_numpy(float)
        exits = [('T+1open', z.open1, z.sig1, z.adv1), ('T+1close', z.close1, z.sig1, z.adv1), ('T+2close', z.close2, z.sig2, z.adv2)]
    else:
        pin = z.open1.to_numpy(float); lim = np.round(z.close.to_numpy(float) * 1.2, 3)
        ok = ~(pd.to_datetime(z.date1.to_numpy()) >= REFORM) | (pin < lim - .0005); sin, ain = z.sig1.to_numpy(float), z.adv1.to_numpy(float)
        exits = [('T+1close', z.close1, z.sig1, z.adv1), ('T+2close', z.close2, z.sig2, z.adv2)]
    out['p_in'] = pin; out['blocked_cb_limit'] = ~ok
    for name, px, sg, ad in exits:
        g, n = net_return(pin, px.to_numpy(float), sin, ain, sg.to_numpy(float), ad.to_numpy(float))
        _, n_st = net_return(pin, px.to_numpy(float), sin, ain, sg.to_numpy(float), ad.to_numpy(float), stamp=.0005)
        _, n_x2 = net_return(pin, px.to_numpy(float), sin, ain, sg.to_numpy(float), ad.to_numpy(float), mult=2.)
        out[f'gross_{name}'] = g; out[f'net_{name}'] = n; out[f'netstamp_{name}'] = n_st; out[f'netx2_{name}'] = n_x2
    out['regime'] = np.where(post, 'post', 'pre')
    out['pbucket'] = pd.cut(out.p_in, [0, 110, 130, 1e9], labels=['<110', '110-130', '>130'], right=False)
    return out[ok].reset_index(drop=True), int((~ok).sum())


def main():
    b, n_master, n_exit = bond_panel(); print('bond rows', len(b), 'peak', round(peak_gib(), 2), flush=True)
    s = stock_days(b['stock'].drop_nulls().unique().to_list()); print('stock rows', len(s), flush=True)
    mc = mapping_check(b, s); mc.write_csv(DS1 / 'mapping_check.csv')
    bad = mc.filter(pl.col('consistent') < .9)['symbol'].to_list()
    print('mapping: bonds checked', len(mc), 'inconsistent(<90%)', len(bad), 'median consistency', mc['consistent'].median(), flush=True)
    x = b.join(s, on=['stock', 'date'], how='inner').filter(pl.col('bond_ok') & pl.col('s_elig') & ~pl.col('symbol').is_in(bad))
    x.write_parquet(DS1 / 'bond_stock_days.parquet')
    xp = x.to_pandas()
    print('analysis bond-days', len(xp), 'bonds', xp.symbol.nunique(), flush=True)
    ev = xp[xp.sealed_up]; ctrl = xp[(xp.sret >= .7 * xp.rate - 1e-9) & (xp.sret < .9 * xp.rate - 1e-9) & ~xp.sealed_up]
    # same day & same board control restriction
    keys = set(zip(ev.date, ev.board)); ctrl = ctrl[[k in keys for k in zip(ctrl.date, ctrl.board)]]
    E, nb_e = trades(ev); C, nb_c = trades(ctrl); E1, nb_e1 = trades(ev, 'open1')
    E.to_parquet(DS1 / 'h1_event_trades.parquet'); C.to_parquet(DS1 / 'h1_control_trades.parquet'); E1.to_parquet(DS1 / 'h1_event_trades_open1.parquet')
    rows = []
    for nm, T in [('event', E), ('control', C), ('event_entryT+1open', E1)]:
        for reg in ['pre', 'post', 'ALL']:
            q = T if reg == 'ALL' else T[T.regime == reg]
            for ex in ['T+1open', 'T+1close', 'T+2close']:
                if f'net_{ex}' not in q: continue
                for var in ['net', 'netstamp', 'netx2', 'gross']:
                    rows.append(dict(set=nm, regime=reg, exit=ex, cost=var, **tstats(q, f'{var}_{ex}')))
    R = pd.DataFrame(rows)
    fam = (R.set == 'event') & (R.regime != 'ALL') & (R.cost == 'net')
    R['p_holm'] = np.nan; R.loc[fam, 'p_holm'] = holm(R.loc[fam, 'p_one'].fillna(1).to_numpy())
    # paired event - control by day
    for reg in ['pre', 'post', 'ALL']:
        for ex in ['T+1open', 'T+1close', 'T+2close']:
            e = (E if reg == 'ALL' else E[E.regime == reg]).groupby('date')[f'net_{ex}'].mean(); c = (C if reg == 'ALL' else C[C.regime == reg]).groupby('date')[f'net_{ex}'].mean()
            d = (e - c).dropna(); ht = hac(d.to_numpy()) if len(d) > 3 else np.nan
            rows.append(dict(set='event_minus_control', regime=reg, exit=ex, cost='net', days=len(d), daily_mean=float(d.mean()) if len(d) else np.nan, hac_t=ht))
    R = pd.concat([R, pd.DataFrame(rows[len(R):])], ignore_index=True)
    R.to_csv(DS1 / 'h1_tests.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    print(R[R.cost.isin(['net'])].round(5).to_string(), flush=True)
    # strata
    st = []
    for (reg, pb), q in E.groupby(['regime', 'pbucket'], observed=True): st.append(dict(dim='regime x price', regime=reg, value=str(pb), **tstats(q, 'net_T+1close')))
    Eq = E[np.isfinite(E.premium)].copy()
    if len(Eq) > 30:
        Eq['prem_tercile'] = pd.qcut(Eq.premium, 3, labels=['low', 'mid', 'high'])
        for t, q in Eq.groupby('prem_tercile', observed=True): st.append(dict(dim='premium tercile', regime='ALL', value=f'{t} ({q.premium.min():.1f}..{q.premium.max():.1f}%)', **tstats(q, 'net_T+1close')))
    for bd, q in E.groupby('board'): st.append(dict(dim='board', regime='ALL', value=bd, **tstats(q, 'net_T+1close')))
    for y, q in E.groupby(E.date.dt.year): st.append(dict(dim='year', regime='ALL', value=str(y), **tstats(q, 'net_T+1close')))
    Ens = trades(ev[~ev.susp_st])[0]; st.append(dict(dim='ST sensitivity', regime='ALL', value='exclude suspected ST', **tstats(Ens, 'net_T+1close')))
    ev5 = xp[xp.susp_st & (xp.board == 'MAIN') & xp.sealed_up5]
    if len(ev5): E5 = trades(ev5)[0]; st.append(dict(dim='ST sensitivity', regime='ALL', value='suspected ST at 5% limit', **tstats(E5, 'net_T+1close')))
    ST = pd.DataFrame(st); ST.to_csv(DS1 / 'h1_strata.csv', index=False); print(ST.round(5).to_string(), flush=True)
    # placebo
    rng = np.random.default_rng(SEED); xs = xp.sort_values(['symbol', 'date']).reset_index(drop=True)
    xs['pos'] = xs.groupby('symbol').cumcount()
    evpos = xs[xs.sealed_up][['symbol', 'pos']]
    forbid = {}
    for sym, g in evpos.groupby('symbol'): forbid[sym] = set(np.concatenate([np.arange(p - 5, p + 6) for p in g.pos]))
    pool = {sym: g.index[~g.pos.isin(forbid.get(sym, set()))].to_numpy() for sym, g in xs.groupby('symbol')}
    ev_syms = xs.loc[xs.sealed_up, 'symbol'].to_numpy(); pl_rows = []
    for d in range(20):
        idx = [rng.choice(pool[sym]) for sym in ev_syms if len(pool[sym])]
        P, _ = trades(xs.loc[idx]); r = tstats(P, 'net_T+1close'); pl_rows.append(dict(draw=d, **r))
    PL = pd.DataFrame(pl_rows); PL.to_csv(DS1 / 'h1_placebo.csv', index=False); print(PL[['mean', 'daily_mean', 'hac_t']].describe().round(5).to_string(), flush=True)
    # H3 daily
    dn = xp[xp.sealed_dn]; H, _ = trades(dn); allb, _ = trades(xp.sample(min(len(xp), 200000), random_state=SEED))
    h3 = []
    for nm, T in [('stock_sealed_limit_down', H), ('all_bond_days_sample', allb)]:
        for reg in ['pre', 'post', 'ALL']:
            q = T if reg == 'ALL' else T[T.regime == reg]
            for ex in ['T+1open', 'T+1close']:
                g = q[f'gross_{ex}'].dropna()
                h3.append(dict(set=nm, regime=reg, exit=ex, n=len(g), mean=g.mean(), median=g.median(), q05=g.quantile(.05), q25=g.quantile(.25), q75=g.quantile(.75), q95=g.quantile(.95), neg_share=(g < 0).mean()))
    H3 = pd.DataFrame(h3); H3.to_csv(DS1 / 'h3_daily.csv', index=False); print(H3.round(4).to_string(), flush=True)
    # return table
    cal = pd.DatetimeIndex(sorted(xp.date.unique()))
    port = [dict(set=nm, **r) for nm, T in [('event_Tclose_T+1close', E), ('control_Tclose_T+1close', C)] for r in portfolio(T, 'net_T+1close', cal)]
    PT = pd.DataFrame(port); PT.to_csv(DS1 / 'h1_portfolios.csv', index=False); print(PT.round(4).to_string(), flush=True)
    fam = (R.set == 'event') & (R.regime != 'ALL') & (R.cost == 'net')
    m = R[fam & (R.exit == 'T+1close')].set_index('regime')
    h1 = bool(((m.p_holm < .05) & (m['mean'] > 0)).any() and (m['mean'] > 0).all())
    verdict = dict(n_master=n_master, n_exit_list=n_exit, mapping_checked=len(mc), mapping_bad=len(bad), events=len(E), controls=len(C), blocked_cb_limit_events=nb_e,
                   main=m[['trades', 'days', 'mean', 'daily_mean', 'hac_t', 'p_holm']].to_dict('index'), H1_holds=h1, placebo_mean_of_means=float(PL['mean'].mean()), peak_rss_gib=peak_gib())
    (DS1 / 'h1_verdict.json').write_text(json.dumps(verdict, indent=2, default=str)); print('VERDICT', verdict)
    log_s1(dict(status='completed', item='S1-H1H3daily', job='s1_daily', code_sha256=sha256(__file__), prereg_sha256=sha256(S1 / 'PREREG_S1.md'), **verdict))


if __name__ == '__main__':
    main()
