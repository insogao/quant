"""E073 signal families (spec v0.2 §3). Every signal is confirmed at the CLOSE of a minute bar m (0..239) using data up to
and including bar m, plus day <= t-1 history (scales / medians); entry happens later in the execution engine.

Output per signal id: (pos, neg, sig1) where pos/neg are (G, 240) bool masks of "expect up" / "expect down" events and
sig1 is the (G, 240) per-minute volatility unit used to size stop/take levels (sigma_h = sig1 * sqrt(h)).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtr

from research_reframe.l7.pulse.daydata import N_BLK, N_MIN, Day, History, kret_block, kret_minute, window_sum

TICK = 0.01
M_1430 = 209  # minute index of the 14:30 bar (m=120 is 13:01)
M_1456 = 235  # last continuous minute before the closing call auction


def _block_to_minute(x: np.ndarray, fill=False) -> np.ndarray:
    """(G, 48) block values -> (G, 240), placed at each block's last minute (5b+4)."""
    out = np.full((x.shape[0], N_MIN), fill, dtype=x.dtype)
    out[:, 4::5] = x
    return out


def _trade_ok(tr: np.ndarray, k: int) -> np.ndarray:
    """Window m-k+1..m: >= ceil(0.6k) traded bars and both end bars traded (DeepSeek M8)."""
    n_tr = window_sum(tr.astype(np.int32), k)
    first = np.zeros_like(tr)
    first[:, k - 1:] = tr[:, : N_MIN - k + 1]
    return (n_tr >= math.ceil(0.6 * k)) & tr & first


def _tick_ok(cff: np.ndarray, p0: np.ndarray, k: int, ticks: int = 3) -> np.ndarray:
    ext = np.concatenate([p0[:, None], cff], axis=1)
    end = np.arange(1, N_MIN + 1)
    start = np.maximum(end - k, 0)
    return np.abs(ext[:, end] - ext[:, start]) >= ticks * TICK - 1e-9


def pulse(d: Day, hist: History, k: int, theta: float, vmult: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Up/down pulses: |r_k| >= theta * std20(same slot), vol_k >= vmult * median20(same slot), >= 3 ticks, traded window.
    Returns (up, down, sig1)."""
    if k in (5, 15, 30):
        r = kret_block(d.R, k)
        vol = window_sum(d.v, k)[:, 4::5]
        sd = hist.stat(f"r{k}", d.sid, "std")
        vmed = hist.stat(f"v{k}", d.sid, "median")
        with np.errstate(invalid="ignore"):
            hit = (np.abs(r) >= theta * sd) & (vol >= vmult * vmed) & (sd > 0)
        up, dn = _block_to_minute(hit & (r > 0)), _block_to_minute(hit & (r < 0))
        sig1 = _block_to_minute((sd / math.sqrt(k)).astype(np.float64), fill=np.nan)
    else:
        r = kret_minute(d.cff, d.p0, k)
        vol = window_sum(d.v, k)
        sd = hist.stat(f"r{k}m", d.sid, "std")
        vmed = hist.stat(f"v{k}m", d.sid, "median")
        with np.errstate(invalid="ignore"):
            hit = (np.abs(r) >= theta * sd) & (vol >= vmult * vmed) & (sd > 0)
        up, dn = hit & (r > 0), hit & (r < 0)
        sig1 = (sd / math.sqrt(k)).astype(np.float64)
    ok = _trade_ok(d.tr, k) & _tick_ok(d.cff, d.p0, k) & d.universe[:, None]
    return up & ok, dn & ok, sig1


def lee_mykland(d: Day, window: int = 30, min_obs: int = 20, alpha: float = 0.01) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lee & Mykland (2008) jump test on 1-minute returns; local vol = bipower variation over the previous `window`
    minutes of the same day (>= min_obs). Critical value from the Gumbel limit with n = 240."""
    lc = np.log(np.concatenate([d.p0[:, None], d.cff], axis=1))
    rm = np.diff(lc, axis=1)  # (G, 240)
    ab = np.abs(rm)
    prod = np.zeros_like(rm)
    prod[:, 1:] = ab[:, 1:] * ab[:, :-1]
    s = window_sum(prod, window)
    bv_prev = np.full_like(rm, np.nan)
    bv_prev[:, 1:] = s[:, :-1] / np.maximum(np.minimum(np.arange(1, N_MIN), window - 1), 1)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        sig = np.sqrt(bv_prev * math.pi / 2.0)
        L = rm / sig
    n_obs = np.minimum(np.arange(N_MIN), window - 1)
    n = 240.0
    c = math.sqrt(2 * math.log(n)) / 0.6 - (math.log(math.pi) + math.log(math.log(n))) / (2 * 0.6 * math.sqrt(2 * math.log(n)))
    sn = 1.0 / (0.6 * math.sqrt(2 * math.log(n)))
    beta = -math.log(-math.log(1 - alpha))
    with np.errstate(invalid="ignore"):
        jump = ((np.abs(L) - c) / sn > beta) & (n_obs[None, :] >= min_obs) & (sig > 0)
    ok = _trade_ok(d.tr, 1) & _tick_ok(d.cff, d.p0, 1) & d.universe[:, None]
    return jump & (rm > 0) & ok, jump & (rm < 0) & ok, sig


def market_momentum(d: Day, use: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gao, Han, Li & Zhou (2018): first-30-min return predicts the last 30 minutes. Signal at the 14:30 bar close.
    use='mkt': equal-weight first-30-min return of the universe; use='own': the stock's own first-30-min return."""
    r30 = d.R[:, 5]
    if use == "mkt":
        m = np.nanmean(r30[d.universe]) if d.universe.any() else np.nan
        sgn = np.full(len(r30), np.sign(m))
    else:
        sgn = np.sign(r30)
    up = np.zeros((len(r30), N_MIN), dtype=bool)
    dn = np.zeros_like(up)
    ok = d.universe & d.tr[:, M_1430]
    up[:, M_1430] = ok & (sgn > 0)
    dn[:, M_1430] = ok & (sgn < 0)
    return up, dn, np.full(up.shape, np.nan)


def periodicity(d: Day, hist: History, n_days: int, gran: int, q: float = 0.1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Heston, Korajczyk & Sadka (2010): same-slot returns over the past `n_days` predict today's same slot.
    gran=5: 5-minute block slots; gran=30: 30-minute slots (6 blocks). Signal at the close of the bar BEFORE the slot
    (slot 0 is skipped: no prior bar); top / bottom cross-sectional `q` of the universe -> up / down."""
    m = hist.recent_mean("r5", d.sid, n_days, min_n=max(3, int(0.6 * n_days)))  # (G, 48) per 5-min block
    if gran == 30:
        m = m.reshape(len(m), 8, 6).sum(axis=2)
        starts = np.arange(8) * 30
    else:
        starts = np.arange(48) * 5
    up = np.zeros((len(m), N_MIN), dtype=bool)
    dn = np.zeros_like(up)
    u = d.universe
    for j in range(1, m.shape[1]):
        x = np.where(u, m[:, j], np.nan)
        if np.isfinite(x).sum() < 50:
            continue
        hi, lo = np.nanquantile(x, 1 - q), np.nanquantile(x, q)
        col = starts[j] - 1
        up[:, col] = np.nan_to_num(x >= hi, nan=False) & d.tr[:, col]
        dn[:, col] = np.nan_to_num(x <= lo, nan=False) & d.tr[:, col]
    return up, dn, np.full(up.shape, np.nan)


def vwap_deviation(d: Day, hist: History, theta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean reversion to the day's cumulative VWAP: z = log(price / cumVWAP) / std20(same block slot of that deviation).
    Fade: z >= theta -> expect down; z <= -theta -> expect up. Evaluated at block ends."""
    with np.errstate(divide="ignore", invalid="ignore"):
        dev = np.log(d.cff[:, 4::5] / d.cum_vwap[:, 4::5])
    sd = hist.stat("dev", d.sid, "std")
    with np.errstate(invalid="ignore", divide="ignore"):
        z = dev / sd
    ok = d.universe[:, None] & d.tr[:, 4::5]
    up = _block_to_minute(np.nan_to_num(z <= -theta, nan=False) & ok)
    dn = _block_to_minute(np.nan_to_num(z >= theta, nan=False) & ok)
    sd5 = hist.stat("r5", d.sid, "std")
    return up, dn, _block_to_minute((sd5 / math.sqrt(5)).astype(np.float64), fill=np.nan)


def bvc(d: Day, hist: History, w: int, theta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bulk volume classification (Easley, Lopez de Prado & O'Hara 2012) per 5-min block: buy fraction = Phi(rb / std20),
    order imbalance over the last `w` blocks OI = sum(V_b (2 Phi - 1)) / sum(V_b). |OI| >= theta -> event (sign of OI)."""
    rb = kret_block(d.R, 5)
    sd = hist.stat("r5", d.sid, "std")
    with np.errstate(invalid="ignore", divide="ignore"):
        phi = ndtr(rb / sd)
    vb = d.v.reshape(len(rb), N_BLK, 5).sum(axis=2)
    num = window_sum(np.nan_to_num(vb * (2 * phi - 1)), w)
    den = window_sum(vb, w)
    nvalid = window_sum(np.isfinite(phi).astype(np.int32), w)
    with np.errstate(invalid="ignore", divide="ignore"):
        oi = np.where((den > 0) & (nvalid == np.minimum(np.arange(1, N_BLK + 1), w)), num / den, np.nan)
    ok = d.universe[:, None] & d.tr[:, 4::5]
    up = _block_to_minute(np.nan_to_num(oi >= theta, nan=False) & ok)
    dn = _block_to_minute(np.nan_to_num(oi <= -theta, nan=False) & ok)
    return up, dn, _block_to_minute((sd / math.sqrt(5)).astype(np.float64), fill=np.nan)


def compute_signals(d: Day, hist: History, signal_specs: list[dict]) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Evaluate every distinct signal spec once. Returns {signal_id: (up, down, sig1)} BEFORE the follow/fade mapping."""
    out = {}
    for sp in signal_specs:
        f = sp["family"]
        if f == "pulse":
            out[sp["sid"]] = pulse(d, hist, sp["k"], sp["theta"], sp["v"])
        elif f == "lm":
            out[sp["sid"]] = lee_mykland(d)
        elif f == "mom":
            out[sp["sid"]] = market_momentum(d, sp["use"])
        elif f == "period":
            out[sp["sid"]] = periodicity(d, hist, sp["n"], sp["gran"])
        elif f == "vwapdev":
            out[sp["sid"]] = vwap_deviation(d, hist, sp["theta"])
        elif f == "bvc":
            out[sp["sid"]] = bvc(d, hist, sp["w"], sp["theta"])
        else:
            raise ValueError(f)
    return out
