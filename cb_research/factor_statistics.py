"""Stage 3 diagnostic statistics, explicitly separate from investable returns."""
import itertools
import numpy as np
import pandas as pd
from scipy import stats
from cb_research.config import SEGMENTS, START, END

PERIODS = {'ALL': (START, END), **SEGMENTS}


def forward_returns(p, dates, horizon):
    """T+1 observed open -> T+h close/last mark. Unexecuted buys remain cash.

    Keep delisted/missing-tail bonds at last observable mark, just like the
    engine. This is a conditional price diagnostic, not a verified recovery.
    Never drop a selected bond because its future close is missing.
    """
    codes = sorted(p.bond_code.unique())
    op = p.pivot(index='trading_date', columns='bond_code', values='open').reindex(index=dates, columns=codes).shift(-1)
    close = p.pivot(index='trading_date', columns='bond_code', values='close').reindex(index=dates, columns=codes)
    terminal = close.ffill().shift(-horizon)
    r = (terminal/op-1).where(op.gt(0), 0.)
    r.iloc[-horizon:] = np.nan
    z = r.rename_axis(index='trading_date', columns='bond_code').stack().rename('forward_return').reset_index()
    z['next_open_available'] = op.rename_axis(index='trading_date', columns='bond_code').stack().reindex(
        pd.MultiIndex.from_frame(z[['trading_date', 'bond_code']])).gt(0).to_numpy()
    return z


def factor_diagnostics(p, dates, column, horizon):
    a = p.loc[p[column].notna() & p.eligible_clean_bound, ['bond_code', 'trading_date', column]].merge(
        forward_returns(p, dates, horizon), on=['bond_code', 'trading_date'], how='left')
    daily = []; groups = []
    for date, g in a.groupby('trading_date', sort=True):
        avalid = g[g.forward_return.notna()].sort_values([column, 'bond_code'])
        if len(avalid) < 25: continue
        r = stats.spearmanr(-avalid[column], avalid.forward_return).statistic
        daily.append(dict(date=date, rank_ic=r, n=len(avalid), no_next_open=1-avalid.next_open_available.mean()))
        # Q1 is lowest residual, therefore the expected strongest long group.
        q = np.minimum(np.arange(len(avalid))*5//len(avalid)+1, 5)
        for group in range(1, 6):
            zz = avalid.loc[q == group]
            groups.append(dict(date=date, group=group, forward_return=zz.forward_return.mean(), n=len(zz)))
    d = pd.DataFrame(daily);g = pd.DataFrame(groups);rows = [];qrows = []
    for seg, (start, end) in PERIODS.items():
        z = d[d.date.between(start, end)];ic = z.rank_ic.dropna();sd = ic.std(ddof=1)
        # Overlapping horizons: HAC for the mean, ICIR left unannualized.
        xx = ic.to_numpy()-ic.mean();n = len(ic)
        variance = xx@xx/n if n else np.nan
        for lag in range(1, min(horizon, n)):
            variance += 2*(1-lag/horizon)*(xx[lag:]@xx[:-lag])/n
        se = np.sqrt(max(variance, 0)/n) if n else np.nan
        rows.append(dict(signal=column, horizon=horizon, segment=seg, rank_ic_mean=ic.mean(), icir=ic.mean()/sd if sd > 0 else np.nan,
                         hac_t=ic.mean()/se if se > 0 else np.nan, positive_fraction=ic.gt(0).mean(), days=n,
                         mean_cross_section=z.n.mean(), no_next_open=z.no_next_open.mean()))
        for group, zz in g[g.date.between(start, end)].groupby('group'):
            qrows.append(dict(signal=column, horizon=horizon, segment=seg, group=group,
                              mean_forward_return=zz.forward_return.mean(), dates=len(zz)))
    return pd.DataFrame(rows), pd.DataFrame(qrows), d, g


def deflated_sharpe_upper_bound(results, log_rows):
    """Historical flawed recipe, retained solely as a labelled comparison."""
    trials = max(2, sum(r.get('status') == 'started' for r in log_rows))
    sharpes = [r['metrics']['sharpe']/np.sqrt(252) for r in log_rows
               if r.get('status') == 'completed' and r.get('role') not in ['noninvestable_timing_test', 'noninvestable_snapshot_rating'] and 'sharpe' in r.get('metrics', {})]
    sigma = np.std(sharpes, ddof=1) if len(sharpes) > 1 else 0
    expected_max = sigma*((1-np.euler_gamma)*stats.norm.ppf(1-1/trials)+np.euler_gamma*stats.norm.ppf(1-1/(trials*np.e)))
    rows = []
    for name, d in results.items():
        r = d.ret.to_numpy();sd = r.std(ddof=1);sr = r.mean()/sd if sd > 0 else 0
        sk = stats.skew(r, bias=False);ku = stats.kurtosis(r, fisher=False, bias=False)
        denom = np.sqrt(max(1-sk*sr+(ku-1)*sr**2/4, 1e-12))
        prob = stats.norm.cdf((sr-expected_max)*np.sqrt(len(r)-1)/denom)
        rows.append(dict(strategy=name, DSR_iid_approx=prob, trial_count_upper_bound=trials,
                         benchmark_daily_sharpe=expected_max, skewness=sk, kurtosis=ku))
    return pd.DataFrame(rows)


def deflated_sharpe(results, log_rows):
    """Selection-only clustered DSR, with old upper-bound fields for audit.

    In-memory callers without archived strategy artifacts can only reproduce
    the legacy diagnostic; production Registry batches always have artifacts.
    """
    from cb_research.methods_revision import trial_census, revised_dsr
    from cb_research.config import ROOT
    _, selected = trial_census(log_rows)
    if not selected:
        return deflated_sharpe_upper_bound(results, log_rows)
    matrix = pd.DataFrame({key: pd.read_parquet(ROOT/row['artifact']).set_index('date').ret for key, row in selected.items()})
    corrected, _, _, _ = revised_dsr(results, matrix, log_rows)
    corrected['DSR_iid_approx'] = corrected.DSR_effective_iid
    corrected['trial_count_upper_bound'] = corrected.legacy_started_upper
    return corrected


def cscv_pbo(returns, blocks=8, embargo=5):
    """Exploratory CSCV of a specified family; daily net returns, contiguous blocks.

    Discard embargo sessions at both ends of each block. No claim of true
    independent trials or nested walk-forward validation.
    """
    if returns.shape[1] < 2 or len(returns) < blocks*(2*embargo+10): return pd.DataFrame()
    chunks = [c[embargo:len(c)-embargo] if embargo else c for c in np.array_split(np.arange(len(returns)), blocks)]
    a = returns.to_numpy();rows = []
    def sharpe(ix):
        z = a[ix];sd = z.std(axis=0, ddof=1)
        return np.divide(z.mean(axis=0), sd, out=np.zeros(len(sd)), where=sd > 0)
    for selected in itertools.combinations(range(blocks), blocks//2):
        ins = np.concatenate([chunks[i] for i in selected]);outs = np.concatenate([chunks[i] for i in range(blocks) if i not in selected])
        si = sharpe(ins);so = sharpe(outs);winner = int(np.argmax(si))
        percentile = stats.rankdata(so, method='average')[winner]/(len(so)+1)
        rows.append(dict(in_blocks=','.join(map(str, selected)), winner=returns.columns[winner],
                         in_sharpe=si[winner]*np.sqrt(252), out_sharpe=so[winner]*np.sqrt(252),
                         oos_percentile=percentile, logit=np.log(percentile/(1-percentile)), overfit=percentile <= .5))
    return pd.DataFrame(rows)
