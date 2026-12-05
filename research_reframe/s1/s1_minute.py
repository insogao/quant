"""S1 minute (2024-11-14..2026-09-30, surviving bonds only): sync check, H2 (CB at first stock limit-up touch), H3 minute (exit at first limit-down touch)."""
from s1_common import *
import duckdb

watchdog()
ROOTQ = Path(r'D:\quant')
START = D(2024, 11, 14)
TMP = DS1 / 'duckdb_tmp'; TMP.mkdir(exist_ok=True)


def con_():
    return duckdb.connect(config={'memory_limit': '3.5GB', 'threads': 4, 'temp_directory': str(TMP), 'preserve_insertion_order': False})


def bond_bars(con, period):
    files = (CB / f'supplement/{period}').as_posix() + '/*.parquet'
    q = f"""select symbol, make_date(year::bigint, month::bigint, day::bigint) as date, (hour*60+minute)::integer as e, open, high, low, close, vol, amount
            from read_parquet('{files}', union_by_name=1) where make_date(year::bigint, month::bigint, day::bigint) < date '2026-10-01'"""
    b = con.sql(q).pl()
    assert b['date'].max() < CUTOFF
    return b.unique(['symbol', 'date', 'e'], keep='first')


def stock_minutes(con, cand):
    out = []
    months = sorted({(d.year, d.month) for d in cand['date'].to_list()})
    for y, m in months:
        path = ROOTQ / (f'{y}.parquet' if y < 2026 else f'{y}-{m:02d}.parquet')
        a = np.datetime64(f'{y}-{m:02d}-01T00:00') - np.timedelta64(8, 'h'); ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
        b = np.datetime64(f'{ny}-{nm:02d}-01T00:00') - np.timedelta64(8, 'h')
        lo, hi = int(a.astype('datetime64[ms]').astype('int64')), int(b.astype('datetime64[ms]').astype('int64'))
        cm = cand.filter((pl.col('date').dt.year() == y) & (pl.col('date').dt.month() == m)).select('stock', 'date')
        con.register('cm', cm.to_arrow())
        q = f"""with x as (select symbol, cast(epoch_ms(ts + 28800000) as date) as d, cast(((ts // 60000) + 480) % 1440 as integer) as mi, high, low, close, volume
                         from read_parquet('{path.as_posix()}') where ts >= {lo} and ts < {hi})
                select x.symbol as stock, x.d as date, mi, high, low, close, volume from x join cm on x.symbol = cm.stock and x.d = cm.date"""
        out.append(con.sql(q).pl()); con.unregister('cm')
        print('stock minutes', y, m, len(out[-1]), 'peak', round(peak_gib(), 2), flush=True)
    return pl.concat(out)


def sync_check(b1, b5, sm, bmap):
    # (a) 1m -> 5m aggregation vs 5m file (close of last 1m bar in (e-5, e])
    a = b1.with_columns(((pl.col('e') + 4) // 5 * 5).alias('e5')).sort(['symbol', 'date', 'e']).group_by(['symbol', 'date', 'e5']).agg(pl.col('close').last().alias('c1'))
    j = a.join(b5.select('symbol', 'date', 'e', 'close'), left_on=['symbol', 'date', 'e5'], right_on=['symbol', 'date', 'e'], how='inner')
    share_a = float(((j['c1'] - j['close']).abs() <= .0011).mean())
    # (b) lead-lag correlation, bond 5m vs stock 5m log returns
    s5 = sm.filter(pl.col('mi') >= 571).with_columns(((pl.col('mi') + 4) // 5 * 5).alias('e')).sort(['stock', 'date', 'mi']).group_by(['stock', 'date', 'e']).agg(pl.col('close').last().alias('sc'))
    s5 = s5.sort(['stock', 'date', 'e']).with_columns((pl.col('sc').log() - pl.col('sc').log().shift(1).over(['stock', 'date'])).alias('sr'))
    bb = b5.join(bmap, on='symbol', how='inner').sort(['symbol', 'date', 'e']).with_columns((pl.col('close').log() - pl.col('close').log().shift(1).over(['symbol', 'date'])).alias('br'))
    res = {}
    for lag in [-2, -1, 0, 1, 2]:
        t = s5.with_columns((pl.col('e') - 5 * lag).alias('e'))  # stock return of bar e+5*lag aligned to bond bar e
        jj = bb.join(t.select('stock', 'date', 'e', 'sr'), on=['stock', 'date', 'e'], how='inner').drop_nulls(['br', 'sr'])
        jj = jj.filter(pl.col('e') != 785)  # cross-lunch
        res[lag] = float(np.corrcoef(jj['br'].to_numpy(), jj['sr'].to_numpy())[0, 1])
    return share_a, len(j), res


def first_bar_after(bars_e, bars_vol, tau):
    for e, v in zip(bars_e, bars_vol):
        if e - 5 >= tau and v > 0: return e
    return None


def main():
    con = con_()
    b5 = bond_bars(con, '5m'); b1 = bond_bars(con, '1m'); print('bond bars 5m', len(b5), '1m', len(b1), flush=True)
    bd = pl.read_parquet(DS1 / 'bond_stock_days.parquet').filter(pl.col('date') >= START)
    bmap = bd.select('symbol', 'stock').unique()
    sup_syms = set(b5['symbol'].unique().to_list()); bd = bd.filter(pl.col('symbol').is_in(list(sup_syms)))
    print('bond-days with 5m in analysis sample', len(bd), 'bonds', bd['symbol'].n_unique(), flush=True)
    # candidate stock-days from daily panel high/low
    pan = scan_panel().filter((pl.col('date') >= START) & pl.col('symbol').is_in(bd['stock'].unique().to_list())).select('symbol', 'date', 'high', 'low').collect().rename({'symbol': 'stock'})
    sd = bd.select('stock', 'date', 'ref', 'rate', 'U', 'Dn', 'sealed_up', 'sealed_dn').unique(['stock', 'date']).join(pan, on=['stock', 'date'], how='inner')
    cand = sd.filter((pl.col('high').cast(pl.Float64) >= pl.col('ref') * (1 + .8 * pl.col('rate')) - .005) | (pl.col('low').cast(pl.Float64) <= pl.col('Dn') + .005))
    print('candidate stock-days', len(cand), flush=True)
    sm = stock_minutes(con, cand); sm.write_parquet(DS1 / 'stock_minutes_candidates.parquet')
    share_a, n_a, lagcorr = sync_check(b1, b5, sm, bmap)
    sync_ok = share_a >= .95 and max(lagcorr, key=lagcorr.get) == 0
    print('SYNC', share_a, n_a, lagcorr, sync_ok, flush=True)
    sync = dict(share_1m_to_5m_close_match=share_a, n_bars=n_a, lag_corr=lagcorr, passed=sync_ok)
    (DS1 / 'h2_sync_check.json').write_text(json.dumps(sync, indent=2))
    if not sync_ok:
        log_s1(dict(status='stopped', item='S1-H2', job='s1_minute', reason='sync check failed', **sync)); return
    # per stock-day path features
    smp = sm.sort(['stock', 'date', 'mi']).to_pandas()
    sdp = cand.to_pandas().set_index(['stock', 'date'])
    paths = {k: g for k, g in smp.groupby(['stock', 'date'])}
    b5p = b5.sort(['symbol', 'date', 'e']).to_pandas(); bars = {k: g for k, g in b5p.groupby(['symbol', 'date'])}
    bdp = bd.to_pandas(); bdp['date'] = pd.to_datetime(bdp.date)
    events, controls, h3 = [], [], []
    by_day = {d: g for d, g in bdp.groupby('date')}
    for d, day in by_day.items():
        info = {}
        for r in day.itertuples(index=False):
            key = (r.stock, d)
            if key not in paths: continue
            g = paths[key]; mi = g.mi.to_numpy(); hi = g.high.to_numpy(float); lo = g.low.to_numpy(float); cl = g.close.to_numpy(float); vo = g.volume.to_numpy(float)
            touch = np.flatnonzero((vo > 0) & (hi >= r.U - .005))
            dtouch = np.flatnonzero((vo > 0) & (lo <= r.Dn + .005))
            info[r.symbol] = (r, mi, hi, cl, touch, dtouch)
        for sym, (r, mi, hi, cl, touch, dtouch) in info.items():
            bk = (sym, d)
            if bk not in bars: continue
            bg = bars[bk]; be, bv = bg.e.to_numpy(), bg.vol.to_numpy()
            if len(touch):
                tau = int(mi[touch[0]])
                if tau == 570: events.append(dict(kind='open_at_limit', symbol=sym, date=d, tau=tau, sealed=bool(r.sealed_up)))
                elif 571 <= tau <= 895:
                    e = first_bar_after(be, bv, tau)
                    if e is not None:
                        row = bg[bg.e == e].iloc[0]
                        events.append(dict(kind='touch', symbol=sym, stock=r.stock, date=d, tau=tau, e=e, p_open=row.open, p_vwap=row.amount / (row.vol * 10), sealed=bool(r.sealed_up)))
                        # controls at this tau
                        for s2, (r2, mi2, hi2, cl2, t2, _) in info.items():
                            if s2 == sym: continue
                            k = np.searchsorted(mi2, tau, side='right') - 1
                            if k < 0: continue
                            ret = cl2[k] / r2.ref - 1
                            if (.8 * r2.rate - 1e-9 <= ret < .9 * r2.rate - 1e-9) and hi2[:k + 1].max() < r2.U - .005 and (s2, d) in bars:
                                g2 = bars[(s2, d)]; e2 = first_bar_after(g2.e.to_numpy(), g2.vol.to_numpy(), tau)
                                if e2 is not None:
                                    rw = g2[g2.e == e2].iloc[0]; controls.append(dict(symbol=s2, date=d, tau=tau, e=e2, p_open=rw.open, p_vwap=rw.amount / (rw.vol * 10)))
            if len(dtouch):
                taud = int(mi[dtouch[0]])
                if 571 <= taud <= 895:
                    e = first_bar_after(be, bv, taud)
                    if e is not None:
                        rw = bg[bg.e == e].iloc[0]; h3.append(dict(symbol=sym, date=d, tau=taud, e=e, p_sell=rw.open, sealed_dn=bool(r.sealed_dn)))
    EV = pd.DataFrame(events); CT = pd.DataFrame(controls).drop_duplicates(['symbol', 'date'], keep='first') if controls else pd.DataFrame(); H3 = pd.DataFrame(h3)
    look = bdp.set_index(['symbol', 'date'])[['close', 'close1', 'prev_close', 'sig', 'adv', 'sig1', 'adv1']]

    def outcome(T, pcol):
        T = T.join(look, on=['symbol', 'date'])
        lim = np.round(T.prev_close.to_numpy(float) * 1.2, 3); ok = T[pcol].to_numpy(float) < lim - .0005
        T = T[ok].copy()
        for ex, px, sg, ad in [('Tclose', 'close', 'sig', 'adv'), ('T+1close', 'close1', 'sig1', 'adv1')]:
            g, n = net_return(T[pcol].to_numpy(float), T[px].to_numpy(float), T.sig.to_numpy(float), T.adv.to_numpy(float), T[sg].to_numpy(float), T[ad].to_numpy(float))
            T[f'gross_{ex}'] = g; T[f'net_{ex}'] = n
        return T, int((~ok).sum())
    touch = EV[EV.kind == 'touch'].copy() if len(EV) else EV
    rows = []
    res = {}
    for pcol in ['p_open', 'p_vwap']:
        Tt, nb = outcome(touch, pcol); Cc, _ = outcome(CT, pcol) if len(CT) else (pd.DataFrame(), 0)
        res[pcol] = (Tt, Cc)
        for nm, T in [('all_touch', Tt), ('sealed (ex post)', Tt[Tt.sealed]), ('failed (ex post)', Tt[~Tt.sealed]), ('control_80_90', Cc)]:
            for ex in ['Tclose', 'T+1close']:
                if len(T): rows.append(dict(entry=pcol, set=nm, exit=ex, blocked_cb_limit=nb if nm == 'all_touch' else np.nan, **tstats(T, f'net_{ex}'), gross_mean=float(T[f'gross_{ex}'].mean())))
    R = pd.DataFrame(rows)
    fam = (R.entry == 'p_open') & (R.set == 'all_touch'); R['p_holm'] = np.nan; R.loc[fam, 'p_holm'] = holm(R.loc[fam, 'p_one'].fillna(1).to_numpy())
    Tt, Cc = res['p_open']
    for ex in ['Tclose', 'T+1close']:
        e = Tt.groupby('date')[f'net_{ex}'].mean(); c = Cc.groupby('date')[f'net_{ex}'].mean(); dd = (e - c).dropna()
        R = pd.concat([R, pd.DataFrame([dict(entry='p_open', set='touch_minus_control', exit=ex, days=len(dd), daily_mean=float(dd.mean()) if len(dd) else np.nan, hac_t=hac(dd.to_numpy()) if len(dd) > 3 else np.nan)])], ignore_index=True)
    R.to_csv(DS1 / 'h2_tests.csv', index=False); Tt.to_parquet(DS1 / 'h2_touch_trades.parquet'); Cc.to_parquet(DS1 / 'h2_control_trades.parquet')
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30); print(R.round(5).to_string(), flush=True)
    oal = EV[EV.kind == 'open_at_limit'] if len(EV) else EV
    print('open_at_limit events', len(oal), 'sealed share among touches', float(Tt.sealed.mean()) if len(Tt) else np.nan, flush=True)
    # H3 minute
    H = H3.join(look, on=['symbol', 'date'])
    H['hold_Tclose_vs_sell'] = H.close / H.p_sell - 1; H['hold_T1close_vs_sell'] = H.close1 / H.p_sell - 1
    h3r = []
    for nm, q in [('all_first_touch_down', H), ('stock sealed limit-down at close', H[H.sealed_dn]), ('stock rebounded (not sealed)', H[~H.sealed_dn])]:
        for col in ['hold_Tclose_vs_sell', 'hold_T1close_vs_sell']:
            g = q[col].dropna()
            if len(g): h3r.append(dict(set=nm, measure=col, n=len(g), mean=g.mean(), median=g.median(), q05=g.quantile(.05), q25=g.quantile(.25), q75=g.quantile(.75), q95=g.quantile(.95), neg_share=(g < 0).mean()))
    H3R = pd.DataFrame(h3r); H3R.to_csv(DS1 / 'h3_minute.csv', index=False); print(H3R.round(4).to_string(), flush=True)
    # portfolio (H2 main: p_open entry, T close exit -> intraday, non-overlapping)
    cal = pd.DatetimeIndex(sorted(bdp.date.unique()))
    PT = pd.DataFrame([dict(set=nm, **r) for nm, T in [('H2_touch_open_Tclose', Tt), ('H2_control_open_Tclose', Cc)] for r in portfolio(T, 'net_Tclose', cal)])
    PT.to_csv(DS1 / 'h2_portfolios.csv', index=False); print(PT.round(4).to_string(), flush=True)
    fam = (R.entry == 'p_open') & (R.set == 'all_touch')
    m = R[fam].set_index('exit')
    verdict = dict(sync=sync, touches=len(Tt), controls=len(Cc), open_at_limit=len(oal), sealed_share=float(Tt.sealed.mean()) if len(Tt) else np.nan,
                   main=m[['trades', 'days', 'mean', 'daily_mean', 'hac_t', 'p_holm']].to_dict('index'), h3_events=len(H), peak_rss_gib=peak_gib())
    (DS1 / 'h2_verdict.json').write_text(json.dumps(verdict, indent=2, default=str)); print('VERDICT', verdict)
    log_s1(dict(status='completed', item='S1-H2H3minute', job='s1_minute', code_sha256=sha256(__file__), prereg_sha256=sha256(S1 / 'PREREG_S1.md'), **verdict))


if __name__ == '__main__':
    main()
