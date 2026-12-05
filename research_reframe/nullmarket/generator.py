"""Bounded symmetric tick martingales with factor dependence and causal features."""
from dataclasses import dataclass
import argparse
from pathlib import Path
import numpy as np
import polars as pl
from research_reframe.dataset import add_features, add_labels


@dataclass(frozen=True)
class MarketConfig:
    days: int = 252
    stocks: int = 96
    seed: int = 20261201
    start: str = '2023-01-02'
    suspension_rate: float = .015
    limit_event_rate: float = .04
    signal_strength: float = 0.0  # expected next-session intraday return per +/-1 min_skew
    style_premium: float = 0.0   # expected next-session return per static size exposure


def can_sell(buy_session, sell_session):
    """A-share inventory acquired today becomes available next market session."""
    if sell_session < buy_session:
        raise ValueError('Sell precedes buy')
    return sell_session >= buy_session + 1


def generate(config=MarketConfig()):
    """Return (panel, audit). Panel has the existing 56-column schema.

    audit is a separate test oracle: NEVER merge it into a model feature matrix.
    Null prices are martingales in integer ticks, without asymmetric clipping.
    """
    c = config
    if not 12 <= c.days <= 2000 or not 8 <= c.stocks <= 512 or c.days*c.stocks > 400_000:
        raise ValueError('Synthetic fixture budget: <=400k rows, <=2000 days, <=512 stocks')
    if not 0 <= c.suspension_rate < .3 or not 0 <= c.limit_event_rate < .3:
        raise ValueError('Invalid event probabilities')
    if abs(c.signal_strength)+abs(c.style_premium) > .002:
        raise ValueError('Injection/premium total must be <=20bp per session')
    rng = np.random.default_rng(c.seed)
    dates = np.busday_offset(np.datetime64(c.start), np.arange(c.days), roll='forward')
    n = c.stocks
    symbols = [f'{[600000,300000,688000,830000][i%4]+i//4:06d}.'+
               ['XSHG','XSHE','XSHG','XBSE'][i%4] for i in range(n)]
    exposure = np.linspace(-1, 1, n)
    liquidity = np.exp(17 + 1.1*exposure + rng.normal(0, .3, n))
    previous = rng.integers(1500, 6000, n)
    sigma = np.full(n, .018)
    lag_signal = rng.choice([-1., 1.], n)
    data, audit = [], []
    for t, day in enumerate(dates):
        # Board schedules include ChiNext's 2020-08-24 reform; no IPO/ST simulation.
        rates = np.array([.3 if 'XBSE' in s else .2 if s.startswith('688') or
                         (s.startswith('300') and day >= np.datetime64('2020-08-24')) else .1 for s in symbols])
        band = np.floor(previous*rates + .5).astype(int)
        lower, upper = previous-band, previous+band
        active = rng.random(n) >= c.suspension_rate
        event = rng.random(n) < c.limit_event_rate
        kind = rng.integers(0, 3, n)  # sealed, opened, one-price
        common, common2 = rng.choice([-1., 1.], 2)
        # Predictable magnitudes + fresh symmetric signs give conditional zero mean.
        overnight_k = np.maximum(1, np.minimum((previous*sigma*.25).astype(int), band//4))
        overnight_sign = np.where(rng.random(n) < .35, common, rng.choice([-1., 1.], n))
        op = previous + overnight_k*overnight_sign.astype(int)
        k = np.maximum(1, np.minimum((previous*sigma*.8).astype(int), np.minimum(upper-op, op-lower)))
        drift = c.signal_strength*lag_signal + c.style_premium*exposure
        # E[(close-open)/open | past] = drift exactly, before float32 conversion.
        # Use open denominator so hold-return signal has an interpretable coefficient.
        probability = .5 + drift*op/(2*k)
        if ((probability < 0) | (probability > 1)).any():
            raise ValueError('Drift exceeds attainable conditional move')
        sign = np.where(rng.random(n) < .35, common2, rng.choice([-1., 1.], n))
        if c.signal_strength or c.style_premium:
            sign = np.where(rng.random(n) < probability, 1, -1)
        close = op + k*sign.astype(int)
        direction = rng.choice([-1, 1], n)
        # Limit events are fresh symmetric shocks, independent of observable history.
        # Injection skips these events, so its population strength is scaled by (1-event_rate).
        for i in np.flatnonzero(event):
            bound = previous[i]+direction[i]*band[i]
            if kind[i] == 2:
                op[i] = close[i] = bound
            elif kind[i] == 0:
                op[i] = previous[i]
                close[i] = bound
            else:
                op[i] = previous[i]
                close[i] = previous[i]
        high = np.minimum(upper, np.maximum(op, close)+np.maximum(1, k//2))
        low = np.maximum(lower, np.minimum(op, close)-np.maximum(1, k//2))
        high[event & (kind == 1) & (direction > 0)] = upper[event & (kind == 1) & (direction > 0)]
        low[event & (kind == 1) & (direction < 0)] = lower[event & (kind == 1) & (direction < 0)]
        high[event & (kind == 2)] = close[event & (kind == 2)]
        low[event & (kind == 2)] = close[event & (kind == 2)]
        signal = rng.choice([-1., 1.], n)
        returns = close/previous-1
        amount = liquidity*(.5 + np.abs(returns)/.02)*np.exp(rng.normal(0, .25, n))
        for i in range(n):
            audit.append(dict(date=str(day), symbol=symbols[i], suspended=not bool(active[i]),
                limit_rate=float(rates[i]), lower=lower[i]/100, upper=upper[i]/100,
                limit_event=bool(event[i]), event_kind=int(kind[i]),
                signal_lag=float(lag_signal[i]), size_exposure=float(exposure[i]),
                conditional_intra_mean=float((1-c.limit_event_rate)*drift[i]),
                intraday_return=float(close[i]/op[i]-1)))
            if not active[i]:
                continue
            data.append(dict(symbol=symbols[i], date=day.astype(object),
                open=op[i]/100, high=high[i]/100, low=low[i]/100, close=close[i]/100,
                volume=amount[i]/(close[i]/100), amount=amount[i], bars=240,
                open30=(close[i]/op[i]-1)/4, close30=(close[i]/op[i]-1)/4,
                morning=(close[i]/op[i]-1)/2, afternoon=(close[i]/op[i]-1)/2,
                min_skew=float(signal[i]), rv=float(sigma[i]), down_share=float(close[i]<op[i]),
                pv_corr=float(rng.uniform(-1, 1)), open_volume_share=.15, close_volume_share=.15,
                mdd=low[i]/op[i]-1, mup=high[i]/op[i]-1))
        # Volatility clustering from prior squared shocks; no predictable signed residual mean.
        sigma = np.clip(np.sqrt(.000012+.88*sigma**2+.08*returns**2), .008, .07)
        previous = np.where(active, close, previous)
        lag_signal = signal
    daily = pl.DataFrame(data).with_columns(pl.col('bars').cast(pl.UInt32), pl.col('date').cast(pl.Date))
    panel = add_labels(add_features(daily, include_filters=False))
    redundant = ['hfq_factor','factor_ratio','raw_gap','market_gap','volume20','size_rank',
                 'adj_open','adj_close','feature_end','exec1','exec5','close_exec1','close_exec5','hold_exec1','hold_exec5']
    panel = panel.drop(redundant).sort(['symbol','date'])
    return panel, pl.DataFrame(audit)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('destination')
    parser.add_argument('--days', type=int, default=252)
    parser.add_argument('--stocks', type=int, default=96)
    parser.add_argument('--seed', type=int, default=20261201)
    parser.add_argument('--signal-strength', type=float, default=0.)
    args = parser.parse_args()
    dest = Path(args.destination)
    if dest.exists():
        parser.error('Destination already exists')
    panel, _ = generate(MarketConfig(days=args.days, stocks=args.stocks, seed=args.seed,
                                    signal_strength=args.signal_strength))
    dest.parent.mkdir(parents=True, exist_ok=True)
    panel.write_parquet(dest)
