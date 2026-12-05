"""S6 diagnostic overlay (PREREG_S6 section 4): block L3Rank buy candidates whose RLOCAL (main) is in the bottom quintile that day. No tuning."""
import sys, os
os.environ.setdefault('MIMALLOC_PURGE_DELAY', '0')
sys.path.insert(0, r'D:\quant\research_reframe\s4'); sys.path.insert(0, r'D:\quant\research_reframe\p0')
from common import *  # noqa
import numpy as np, pandas as pd
from scipy.stats import norm
import s4o_overlay as S4O
from research_reframe.decision_v2 import Policy, prepare_market, segment_summary
from research_reframe.benchmark import hac

DS6 = OUT / 'data/s6'


def main():
    RL = np.load(DS6 / 'rlocal_main.npy'); syms = pd.read_csv(DS6 / 'symbols.csv').iloc[:, 0].tolist(); dates = pd.to_datetime(pd.read_csv(DS6 / 'dates.csv').iloc[:, 0])
    cols = ['date', 'symbol', 'day_id', 'open', 'high', 'low', 'close', 'factor', 'vol20', 'size_proxy', 'amount', 'prev_close', 'suspect_action']
    mkt = read_panel(cols, start=datetime.date(2021, 11, 1))
    pred = pl.concat([pl.read_parquet(f) for f in sorted((DP0 / 'l3_predictions').glob('*_L3Rank_hold_resid5.parquet'))])
    prepared = prepare_market(mkt); _, sid, _ = prepared
    B = {}
    for d in range(len(dates)):
        r = RL[d]; ok = np.flatnonzero(np.isfinite(r))
        if len(ok) < 100: continue
        cut = np.quantile(r[ok], .2); low = ok[r[ok] <= cut]
        B[pd.Timestamp(dates[d])] = {sid[syms[j]] for j in low if syms[j] in sid}
    mod = S4O.engine(); res, daily = [], {}
    for val, stale in [('carry', None), ('stale20', 20)]:
        for nm, blk in [('control', {}), ('rlocal_q1_block', B)]:
            mod.BLOCK = blk
            pol = Policy(n=50, h=5, structure='single', buffer=True, costfree=False, stale_days=stale, lots=True, block_opening_limit=True)
            d, t, st = mod.run_ledger(mkt, pred, pol, prepared, record=False)
            key = f'{nm}_{val}'; daily[key] = d.set_index('date').return_
            res += [dict(**r, terminal_nav=st['terminal_nav']) for r in segment_summary(d, key)]
            print(key, round(st['terminal_nav'], 2), flush=True)
    R = pd.DataFrame(res); R = R[R.segment != 'S1']; R.to_csv(DS6 / 'overlay_returns.csv', index=False)
    tests = []
    for val in ['carry', 'stale20']:
        ex = (daily[f'rlocal_q1_block_{val}'] - daily[f'control_{val}']).dropna(); t_ = hac(ex.to_numpy())
        tests.append(dict(valuation=val, days=len(ex), annualised_excess=float(ex.mean() * 252), hac_t=t_, p_one=float(1 - norm.cdf(t_))))
    T = pd.DataFrame(tests); T.to_csv(DS6 / 'overlay_tests.csv', index=False)
    print(R.round(4).to_string()); print(T.round(5).to_string())
    row = {'trial_family': 's6_neighbors', 'scope': 's6', 'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'status': 'completed', 'item': 'S6', 'job': 's6_overlay_diagnostic',
           'note': 'run under lenient reading of prereg section 2 (criteria 1-2 passed, distant placebo significant)', 'code_sha256': sha256(__file__), 'tests': T.round(6).to_dict('records')}
    with ATTEMPTS.open('a', encoding='utf-8') as f: f.write(json.dumps(row, default=str, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
