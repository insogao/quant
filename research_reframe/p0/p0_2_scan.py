"""P0-2 stage 1: candidate stock-days from the panel + per-stock-day minute aggregates via DuckDB (monthly, streaming)."""
from common import *
import gc
import numpy as np
import duckdb

watchdog()
D = datetime.date
ROOTQ = Path(r'D:\quant')
AGG = DP0 / 'p0_2_minute_agg'; AGG.mkdir(exist_ok=True)
TMP = DP0 / 'duckdb_tmp'; TMP.mkdir(exist_ok=True)
T_POINTS = {'1330': (810, 811), '1400': (840, 841), '1430': (870, 871), '1450': (890, 891), '1457': (897, 900)}
SEED = 20261201


def limit_price(ref, rate, up=True):
    return ((ref * (1 + rate if up else 1 - rate)) * 100 + .500000001).floor() / 100


def stockdays():
    cols = ['date', 'symbol', 'day_id', 'open', 'high', 'low', 'close', 'prev_close', 'factor', 'amount', 'bars', 'suspect_action', 'vol20', 'size_proxy']
    p = read_panel(cols).sort(['symbol', 'date'])
    code = pl.col('symbol').str.slice(0, 3)
    is_bse = pl.col('symbol').str.contains('XBSE'); is_star = code.is_in(['688', '689']); is_cn = code.is_in(['300', '301']) & pl.col('symbol').str.ends_with('XSHE')
    p = p.with_columns(
        pl.when(is_bse).then(pl.lit('BSE')).when(is_star).then(pl.lit('STAR')).when(is_cn).then(pl.lit('CN')).otherwise(pl.lit('MAIN')).alias('board'),
        (pl.col('prev_close').cast(pl.Float64) * pl.col('factor').shift(1).over('symbol').cast(pl.Float64) / pl.col('factor').cast(pl.Float64)).alias('ref'),
        pl.col('date').min().over('symbol').alias('first_date'), pl.col('date').cum_count().over('symbol').alias('age'),
        pl.int_range(pl.len()).alias('row'))
    p = p.with_columns(pl.when(pl.col('board') == 'BSE').then(.30).when(pl.col('board') == 'STAR').then(.20)
                       .when((pl.col('board') == 'CN') & (pl.col('date') >= D(2020, 8, 24))).then(.20).otherwise(.10).alias('rate'))
    p = p.with_columns(limit_price(pl.col('ref'), pl.col('rate')).alias('U'), limit_price(pl.col('ref'), .05).alias('U5'))
    close = pl.col('close').cast(pl.Float64); op = pl.col('open').cast(pl.Float64)
    near = lambda x, y: (x - y).abs() < .0051
    one = pl.col('high') == pl.col('low')
    # PIT suspected ST (addendum rule): main-board one-price close at +/-5% price and not at +/-10%
    ev5 = (pl.col('board') == 'MAIN') & (pl.col('amount') > 0) & one & (near(close, pl.col('U5')) | near(close, limit_price(pl.col('ref'), .05, False))) & ~(near(close, limit_price(pl.col('ref'), .10)) | near(close, limit_price(pl.col('ref'), .10, False)))
    p = p.with_columns(ev5.fill_null(False).cum_max().over('symbol').alias('susp_st'))
    # sellability (V2: block one-price lower limit, union 5%/10% on main; suspect_action; no trade)
    dn = pl.when(pl.col('board') == 'MAIN').then(near(op, limit_price(pl.col('ref'), .05, False)) | near(op, limit_price(pl.col('ref'), .10, False))).otherwise(near(op, limit_price(pl.col('ref'), pl.col('rate'), False)))
    sellable = pl.col('open').is_finite() & (pl.col('amount') > 0) & ~pl.col('suspect_action') & ~(one & dn.fill_null(False))
    p = p.with_columns(pl.when(sellable).then(pl.col('row')).otherwise(None).alias('sell_row'))
    p = p.with_columns(pl.col('sell_row').backward_fill().over('symbol').alias('next_sell'))
    nx = lambda c, k: pl.col(c).shift(-k).over('symbol')
    p = p.with_columns(nx('next_sell', 1).alias('exit1_row'), nx('next_sell', 2).alias('exit2_row'), pl.col('row').last().over('symbol').alias('last_row'),
                       pl.col('vol20').shift(1).over('symbol').alias('sigma_buy'), pl.col('size_proxy').shift(1).over('symbol').alias('adv_buy'),
                       (nx('day_id', 1) - pl.col('day_id') == 1).alias('contig1'), nx('open', 1).alias('open_n'), nx('U', 1).alias('U_n'))
    p = p.with_columns((pl.col('contig1') & near(pl.col('open_n').cast(pl.Float64), pl.col('U_n'))).fill_null(False).alias('A_event'))
    elig = (~pl.col('suspect_action') & (pl.col('bars') >= 200) & (pl.col('amount') > 0) & pl.col('ref').is_not_null() & ((pl.col('first_date') == D(2020, 1, 2)) | (pl.col('age') >= 5)))
    p = p.with_columns(elig.alias('elig'))
    p = p.with_columns(pl.when(pl.col('elig')).then(pl.struct('symbol', 'date').hash(seed=SEED)).otherwise(None).alias('h'))
    p = p.with_columns((pl.col('h').rank('ordinal').over('date') <= 20).fill_null(False).alias('random_pick'))
    hi_ret = pl.col('high').cast(pl.Float64) / pl.col('ref') - 1
    cand = pl.col('elig') & ((hi_ret >= .5 * pl.col('rate') - 1e-9) | pl.col('A_event') | pl.col('random_pick') | (pl.col('susp_st') & (hi_ret >= .025 - 1e-9)))
    # exit/market lookups kept as a compact array table
    mkt = p.select('row', 'date', 'open', 'close', 'factor', 'vol20', 'size_proxy')
    c = p.filter(cand).select('symbol', 'date', 'day_id', 'row', 'board', 'rate', 'ref', 'U', 'U5', 'susp_st', 'A_event', 'random_pick', 'close', 'factor', 'high', 'sigma_buy', 'adv_buy', 'exit1_row', 'exit2_row', 'last_row')
    n_elig = int(p['elig'].sum()); del p; gc.collect()
    return c, mkt, n_elig


def scan_month(con, path, lo, hi, cand_month, out):
    con.register('cand', cand_month.to_arrow())
    aggs = ["max(mi) filter (where volume>0 and low < U-0.005) as last_below",
            "arg_max(close, mi) filter (where volume>0 and low < U-0.005) as close_last_below",
            "min(mi) filter (where volume>0 and high >= U-0.005) as first_touch",
            "max(close) filter (where mi=900) as close_1500", "count(*) as nbars"]
    for k, (t, n) in T_POINTS.items():
        aggs += [f"max(close) filter (where mi={t}) as close_{k}", f"max(high) filter (where mi<={t} and volume>0) as hh_{k}",
                 f"min(low) filter (where mi={n} and volume>0) as lown_{k}", f"sum(volume) filter (where mi={n}) as voln_{k}", f"sum(amount) filter (where mi={n}) as amtn_{k}"]
    q = f"""
    with m as (select symbol, cast(epoch_ms(ts + 28800000) as date) as d, cast(((ts // 60000) + 480) % 1440 as integer) as mi, high, low, close, volume, amount
               from read_parquet('{path.as_posix()}') where ts >= {lo} and ts < {hi})
    select c.symbol, c.date, c.variant, {', '.join(aggs)}
    from m join cand c on m.symbol = c.symbol and m.d = c.date
    group by c.symbol, c.date, c.variant"""
    con.execute(f"copy ({q}) to '{out.as_posix()}' (format parquet, compression zstd)")
    con.unregister('cand')


def month_bounds(y, mth):
    a = np.datetime64(f'{y}-{mth:02d}-01T00:00') - np.timedelta64(8, 'h'); ny, nm = (y + 1, 1) if mth == 12 else (y, mth + 1)
    b = np.datetime64(f'{ny}-{nm:02d}-01T00:00') - np.timedelta64(8, 'h')
    return int(a.astype('datetime64[ms]').astype('int64')), int(b.astype('datetime64[ms]').astype('int64'))


def main(stage):
    if stage == 'prep':
        c, mkt, n_elig = stockdays()
        c.write_parquet(DP0 / 'p0_2_stockdays.parquet'); mkt.write_parquet(DP0 / 'p0_2_market_rows.parquet')
        print('candidates', len(c), 'of eligible', n_elig, 'A events', int(c['A_event'].sum()), 'peak GiB', round(peak_gib(), 2), flush=True)
        log_attempt(dict(status='completed', item='P0-2', job='p0_2_prep_stockdays', code_sha256=sha256(__file__), candidates=len(c), eligible=n_elig, peak_rss_gib=peak_gib()))
        return
    c = pl.read_parquet(DP0 / 'p0_2_stockdays.parquet', columns=['symbol', 'date', 'U', 'U5', 'susp_st', 'board'])
    v = pl.concat([c.select('symbol', 'date', pl.lit('board').alias('variant'), 'U'),
                   c.filter(pl.col('susp_st') & (pl.col('board') == 'MAIN')).select('symbol', 'date', pl.lit('st5').alias('variant'), pl.col('U5').alias('U'))])
    con = duckdb.connect(config={'memory_limit': '3.5GB', 'threads': 4, 'temp_directory': str(TMP), 'preserve_insertion_order': False})
    log = []
    for y in range(2020, 2027):
        for mth in range(1, 13):
            if y == 2026 and mth > 9: break
            out = AGG / f'{y}-{mth:02d}.parquet'
            if out.exists(): continue
            path = ROOTQ / (f'{y}.parquet' if y < 2026 else f'{y}-{mth:02d}.parquet')
            lo, hi = month_bounds(y, mth); assert hi <= month_bounds(2026, 10)[0]
            cm = v.filter((pl.col('date').dt.year() == y) & (pl.col('date').dt.month() == mth))
            t0 = time.time(); scan_month(con, path, lo, hi, cm, out)
            n = pl.scan_parquet(out).select(pl.len()).collect().item()
            log.append(dict(month=f'{y}-{mth:02d}', cand=len(cm), agg_rows=n, sec=round(time.time() - t0, 1)))
            print(log[-1], 'peak GiB', round(peak_gib(), 2), flush=True)
    log_attempt(dict(status='completed', item='P0-2', job='p0_2_minute_scan', code_sha256=sha256(__file__), months=len(log), peak_rss_gib=peak_gib()))


if __name__ == '__main__':
    main(sys.argv[1])
