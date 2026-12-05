"""S1 POST-HOC (not pre-registered): H1 mechanism - how much of the stock's limit move the CB already priced on T, and next-day gaps."""
from s1_common import *
watchdog()
x = pl.read_parquet(DS1 / 'bond_stock_days.parquet')
pan = scan_panel().filter(pl.col('symbol').is_in(x['stock'].unique().to_list())).select('symbol', 'date', 'overnight', 'open', 'close', 'factor').collect().sort(['symbol', 'date'])
pan = pan.with_columns(pl.col('overnight').shift(-1).over('symbol').alias('stock_gap1'), (pl.col('close').shift(-1).over('symbol') * pl.col('factor').shift(-1).over('symbol') / (pl.col('close') * pl.col('factor')) - 1).alias('stock_ret1')).rename({'symbol': 'stock'}).select('stock', 'date', 'stock_gap1', 'stock_ret1')
x = x.join(pan, on=['stock', 'date'], how='left').with_columns((pl.col('close') / pl.col('prev_close') - 1).alias('cb_ret_T'), (pl.col('open1') / pl.col('close') - 1).alias('cb_gap1'), (pl.col('close1') / pl.col('close') - 1).alias('cb_ret1'))
x = x.with_columns(pl.when(pl.col('sealed_up')).then(pl.lit('event: stock sealed up')).when((pl.col('sret') >= .7 * pl.col('rate')) & (pl.col('sret') < .9 * pl.col('rate'))).then(pl.lit('control: stock +70-90% band')).otherwise(pl.lit('other')).alias('grp'),
                   pl.when(pl.col('date') < D(2022, 8, 1)).then(pl.lit('pre')).otherwise(pl.lit('post')).alias('regime'))
g = x.filter(pl.col('grp') != 'other').group_by(['grp', 'regime']).agg(pl.len().alias('n'), pl.col('sret').mean().alias('stock_ret_T'), pl.col('cb_ret_T').mean(), pl.col('cb_ret_T').median().alias('cb_ret_T_med'),
    pl.col('premium_pct').median().alias('premium_med'), pl.col('stock_gap1').mean(), pl.col('cb_gap1').mean(), pl.col('stock_ret1').mean(), pl.col('cb_ret1').mean()).sort(['grp', 'regime'])
pd.set_option('display.width', 250); print(g.to_pandas().round(4).to_string())
g.write_csv(DS1 / 'h1_posthoc_mechanism.csv')
log_s1(dict(status='completed', item='S1-H1', job='s1_posthoc_h1_mechanism', post_hoc=True, code_sha256=sha256(__file__)))
