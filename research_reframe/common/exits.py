"""Exit-aware trade labels for L7 EXITLABEL (I056, batch `nnopt_exitlabel_k2`).

Frozen spec: `l7_design/L7_EXITLABEL_SYNTHESIS_v0.2.md` §2. One simulated 10k-RMB trade per
(symbol, signal day t), vectorised over ALL (t, s) at once on dense (T, S) arrays:

Entry  : buy at open(t+1). Skipped (label 0 for every target) when t+1 is untradable/suspended,
         `suspect_action`, or open(t+1) >= limit_up(t+1) - 1 tick (EXEC_v2 board/ST/IPO limits).
Stop   : SL = entry * (1 - sl_mult * ATR20%_t) (adjusted prices, fixed at entry), checked from t+2.
         Gap-through fills at min(SL, open); stop slippage = 1 extra tick below the fill
         (never below the day's low); decision_v3 fees (incl. impact) apply to every sell.
Time   : exit at open(t+time_j) (default t+6, aligned with `hold_resid5`).
Blocks : EXEC_v2 — every open at the limit-down price is unsellable; untradable/suspect days
         are unsellable; a blocked exit carries to the next fill-able open.
Cap    : carry capped at t+H_CAP (16): still-unsold positions (and delisted names) are marked at
         the last close with a -50% haircut (`exec_v2.compute_stale_exit_cashflow`), no sell fee.
Purge  : `label_end_hcap` = calendar[idx(t) + H_CAP], fixed per row (never the realised exit).

Price limits come from `exec_v2.statutory_limit_rate` (evaluated once per unique
(board, date, ST, IPO-age<5, pre-2020) key, then broadcast); the 0.01-RMB rounding mirrors
`exec_v2.statutory_limit_price` and is asserted bit-equal in tests. Fees are the closed form of
`decision_v3.compute_fees(spread_mode="tick")` / `compute_buy_value`, also asserted equal.

Lenses (descriptive, §5 I061): `stop_mode` in {"atr", "none", "breakeven", "structural"},
`norise_j` (exit at open(t+norise_j+1) if close(t+norise_j) <= entry).
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from research_reframe.common.exec_v2 import (
    DEFAULT_STALE_HAIRCUT,
    classify_board_sym,
    compute_stale_exit_cashflow,
    statutory_limit_rate,
)

TICK: float = 0.01
H_CAP: int = 16
TICKET: float = 10_000.0
STAMP_CUT_DATE = np.datetime64("2023-08-28", "D")

REASON = {"skip": 0, "stop_intraday": 1, "stop_gap": 2, "time": 3, "carry": 4, "cap_haircut": 5,
          "delist_haircut": 6, "norise": 7, "incomplete": -1}

_BOARD_REP = {"main": "600000.XSHG", "chinext": "300001.XSHE", "star": "688001.XSHG", "bse": "430001.XBSE"}
_BOARD_CODE = {"main": 0, "chinext": 1, "star": 2, "bse": 3}


@dataclass(frozen=True)
class ExitSpec:
    stop_mode: str = "atr"        # "atr" | "none" | "breakeven" | "structural"
    sl_mult: float = 2.0
    time_j: int = 6               # exit at open(t + time_j)
    norise_j: int | None = None   # lens (a): 3 -> exit at open(t+4) if close(t+3) <= entry
    h_cap: int = H_CAP
    stop_slip_ticks: int = 1


E_STAR = ExitSpec()
NO_STOP = ExitSpec(stop_mode="none")


# ---------------------------------------------------------------------------
# Dense arrays
# ---------------------------------------------------------------------------
def build_dense(panel: pl.DataFrame) -> dict[str, Any]:
    """Pivot a truncated panel into aligned (T, S) arrays on the global trading calendar."""
    need = ["symbol", "date", "open", "high", "low", "close", "amount", "factor", "suspect_action",
            "reference_close", "vol20", "size_proxy", "st_proxy", "ipo_age_days", "ipo_pre_2020"]
    p = panel.select(need).sort(["symbol", "date"])
    dates = np.array(sorted(p["date"].unique().to_list()), dtype="datetime64[D]")
    syms = sorted(p["symbol"].unique().to_list())
    T, S = len(dates), len(syms)
    di = np.searchsorted(dates, p["date"].to_numpy().astype("datetime64[D]"))
    sidx = {s: i for i, s in enumerate(syms)}
    si = np.array([sidx[s] for s in p["symbol"].to_list()], dtype=np.int64)

    def dense(col: str, fill: float = np.nan, dtype: Any = np.float64) -> np.ndarray:
        a = np.full((T, S), fill, dtype=dtype)
        a[di, si] = p[col].fill_null(fill).to_numpy().astype(dtype)
        return a

    d: dict[str, Any] = {"dates": dates, "symbols": syms, "T": T, "S": S}
    for c in ["open", "high", "low", "close", "amount", "factor", "reference_close", "vol20", "size_proxy"]:
        d[c] = dense(c)
    d["suspect"] = dense("suspect_action", 0, np.uint8).astype(bool)
    d["st"] = dense("st_proxy", 0, np.uint8).astype(bool)
    d["ipo_age"] = dense("ipo_age_days", 999.0)
    d["present"] = np.zeros((T, S), dtype=bool)
    d["present"][di, si] = True
    pre = p.group_by("symbol").agg(pl.col("ipo_pre_2020").first())
    ipo_pre = np.ones(S, dtype=bool)
    for s, v in zip(pre["symbol"].to_list(), pre["ipo_pre_2020"].to_list()):
        ipo_pre[sidx[s]] = bool(v) if v is not None else True
    d["ipo_pre"] = ipo_pre
    d["board"] = np.array([_BOARD_CODE[classify_board_sym(s)] for s in syms], dtype=np.int8)
    d["last_idx"] = np.where(d["present"].any(0), T - 1 - np.argmax(d["present"][::-1], axis=0), -1)
    d["lim_up"], d["lim_dn"] = limit_prices(d)
    return d


def limit_rates(d: dict[str, Any]) -> np.ndarray:
    """(T, S) statutory limit rate (NaN = uncapped) via `exec_v2.statutory_limit_rate` per unique key."""
    T, S = d["T"], d["S"]
    age = np.where(np.isfinite(d["ipo_age"]), np.minimum(d["ipo_age"], 5.0), np.nan)
    board = np.broadcast_to(d["board"][None, :], (T, S))
    pre = np.broadcast_to(d["ipo_pre"][None, :], (T, S))
    tix = np.broadcast_to(np.arange(T)[:, None], (T, S))
    # NaN -> -2, any negative age -> -1 (statutory_limit_rate treats all ages < 0 alike), else trunc(min(age, 5))
    age_code = np.where(np.isfinite(age), np.where(age < 0, -1.0, np.trunc(age)), -2.0).astype(np.int16)
    key = (((tix.astype(np.int64) * 4 + board) * 2 + d["st"]) * 2 + pre) * 16 + (age_code + 2)
    uk, inv = np.unique(key.ravel(), return_inverse=True)
    rates = np.empty(len(uk), dtype=np.float64)
    codes = {v: k for k, v in _BOARD_CODE.items()}
    for j, k in enumerate(uk):
        a_c = int(k % 16) - 2; k //= 16
        pr = bool(k % 2); k //= 2
        st = bool(k % 2); k //= 2
        b = int(k % 4); t = int(k // 4)
        r = statutory_limit_rate(_BOARD_REP[codes[b]], d["dates"][t].astype(dt.date), is_st=st,
                                 ipo_age_days=float("nan") if a_c == -2 else float(a_c), ipo_pre_2020=pr)
        rates[j] = np.nan if r is None else r
    return rates[inv].reshape(T, S)


def round_limit(reference: np.ndarray, rate: np.ndarray, up: bool) -> np.ndarray:
    """Vector form of `exec_v2.statutory_limit_price` rounding (floor(x*100 + 0.500000001)/100)."""
    sign = 1.0 if up else -1.0
    with np.errstate(invalid="ignore"):
        px = np.floor(reference * (1.0 + sign * rate) * 100.0 + 0.500000001) / 100.0
    ok = np.isfinite(reference) & (reference > 0) & np.isfinite(rate)
    return np.where(ok, px, np.nan)


def limit_prices(d: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    r = limit_rates(d)
    return round_limit(d["reference_close"], r, True), round_limit(d["reference_close"], r, False)


def atr_pct(d: dict[str, Any], n: int = 20) -> np.ndarray:
    """ATR20% at t on adjusted prices: mean true range over t-n+1..t divided by close_t."""
    h, l, c = d["high"] * d["factor"], d["low"] * d["factor"], d["close"] * d["factor"]
    pc = np.vstack([np.full((1, d["S"]), np.nan), c[:-1]])
    tr = np.fmax(h, pc) - np.fmin(l, pc)
    tr = np.where(np.isfinite(h) & np.isfinite(l), tr, np.nan)
    cs = np.nancumsum(np.nan_to_num(tr), axis=0)
    cnt = np.cumsum(np.isfinite(tr), axis=0)
    s = cs - np.vstack([np.zeros((n, d["S"])), cs[:-n]])
    k = cnt - np.vstack([np.zeros((n, d["S"]), dtype=cnt.dtype), cnt[:-n]])
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(k >= int(0.75 * n), s / np.maximum(k, 1), np.nan) / c
    return out


# ---------------------------------------------------------------------------
# Fees (closed form of decision_v3 tick engine; equality asserted in tests)
# ---------------------------------------------------------------------------
def _spread_rate(price: np.ndarray) -> np.ndarray:
    return np.maximum(0.0005, 0.5 * TICK / price)


def fees_vec(value: np.ndarray, sigma: np.ndarray, amount: np.ndarray, sell: bool,
             date: np.ndarray, price: np.ndarray) -> np.ndarray:
    value = np.abs(value)
    comm = value * 0.0002
    minp = np.maximum(0.0, 5.0 - comm)
    stamp = value * np.where(date >= STAMP_CUT_DATE, 0.0005, 0.001) if sell else 0.0
    spread = value * _spread_rate(price)
    impact = value * np.minimum(0.1, np.maximum(0.0, sigma) * np.sqrt(value / np.maximum(amount, 1.0)))
    tot = comm + minp + stamp + spread + impact
    return np.where(value > 0, tot, 0.0)


def buy_value_vec(budget: float, sigma: np.ndarray, amount: np.ndarray, price: np.ndarray) -> np.ndarray:
    s = _spread_rate(price)
    x = np.full(np.shape(sigma), budget - 5.0)
    sig = np.maximum(0.0, sigma)
    am = np.maximum(amount, 1.0)
    for _ in range(10):
        imp = np.minimum(0.1, sig * np.sqrt(np.maximum(x, 0.0) / am))
        c = np.where(x * 0.0002 >= 5, 0.0002, 0.0)
        fixed = np.where(c > 0, 0.0, 5.0)
        deriv = 1 + c + s + imp * np.where(imp < 0.1, 1.5, 1.0)
        resid = x * (1 + c + s + imp) + fixed - budget
        x = np.maximum(0.0, x - resid / deriv)
    return np.maximum(0.0, np.minimum(x, budget))


def _cost_inputs(d: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Ledger convention: sigma = vol20[i-1], amount = size_proxy[i-1], forward-filled last-known."""
    def ffill(a: np.ndarray, default: float) -> np.ndarray:
        out = a.copy()
        idx = np.where(np.isfinite(out), np.arange(len(out))[:, None], 0)
        np.maximum.accumulate(idx, axis=0, out=idx)
        out = np.take_along_axis(out, idx, axis=0)
        return np.where(np.isfinite(out), out, default)
    sig = ffill(d["vol20"], 0.02)
    am = ffill(d["size_proxy"], 1e7)
    sig = np.vstack([np.full((1, d["S"]), 0.02), sig[:-1]])
    am = np.vstack([np.full((1, d["S"]), 1e7), am[:-1]])
    return sig, am


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
def _shift(a: np.ndarray, j: int, fill: Any) -> np.ndarray:
    """out[t] = a[t + j] (fill beyond the end)."""
    out = np.full_like(a, fill)
    if j < len(a):
        out[: len(a) - j] = a[j:]
    return out


def simulate_exits(d: dict[str, Any], spec: ExitSpec = E_STAR, *, struct_stop: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Simulate one trade per (t, s) with signal at close t. Returns (T, S) arrays."""
    T, S = d["T"], d["S"]
    fac = d["factor"]
    o_adj, h_adj, l_adj, c_adj = d["open"] * fac, d["high"] * fac, d["low"] * fac, d["close"] * fac
    tradable = np.isfinite(d["open"]) & (np.nan_to_num(d["amount"]) > 0) & ~d["suspect"] & d["present"]
    open_at_dn = np.abs(d["open"] - d["lim_dn"]) < 0.0051
    sell_ok = tradable & ~open_at_dn
    buy_ok = tradable & ~(np.isfinite(d["lim_up"]) & (d["open"] >= d["lim_up"] - TICK - 1e-9))
    atr = atr_pct(d)
    sig_c, am_c = _cost_inputs(d)

    # entry at t+1
    E_buy_ok = _shift(buy_ok, 1, False)
    entry_adj = _shift(o_adj, 1, np.nan)
    entry_raw = _shift(d["open"], 1, np.nan)
    row = d["present"]
    entered = row & E_buy_ok & np.isfinite(entry_adj) & np.isfinite(atr)
    # skipped = a real trade attempt blocked at t+1 (label 0); missing ATR warm-up -> no label (NaN)
    skipped = row & ~(E_buy_ok & np.isfinite(entry_adj)) & (np.arange(T)[:, None] + 1 < T)
    R_adj = spec.sl_mult * atr * entry_adj  # 1R in adjusted price units
    if spec.stop_mode in ("atr", "breakeven"):
        sl_adj = entry_adj - R_adj
    elif spec.stop_mode == "structural":
        assert struct_stop is not None
        sl_adj = np.minimum(struct_stop, entry_adj)  # adjusted price level fixed at t
    else:
        sl_adj = np.full((T, S), -np.inf)

    is_open = entered.copy()
    pending = np.zeros((T, S), dtype=bool)
    exit_adj = np.full((T, S), np.nan)
    exit_raw = np.full((T, S), np.nan)
    exit_j = np.full((T, S), -1, dtype=np.int16)
    reason = np.where(skipped, REASON["skip"], REASON["incomplete"]).astype(np.int8)
    haircut = np.zeros((T, S), dtype=bool)
    mfe_hi = np.where(entered, np.fmax(entry_adj, _shift(h_adj, 1, np.nan)), np.nan)
    mae_lo = np.where(entered, np.fmin(entry_adj, _shift(l_adj, 1, np.nan)), np.nan)
    last_close = np.where(entered, _shift(c_adj, 1, np.nan), np.nan)
    last_idx = d["last_idx"][None, :]
    tix = np.arange(T)[:, None]

    def close_out(mask: np.ndarray, px_adj: np.ndarray, px_raw: np.ndarray, j: int, why: str) -> None:
        nonlocal is_open, pending
        exit_adj[mask] = px_adj[mask]
        exit_raw[mask] = px_raw[mask]
        exit_j[mask] = j
        reason[mask] = REASON[why]
        is_open = is_open & ~mask
        pending = pending & ~mask

    for j in range(2, spec.h_cap + 1):
        D_ok = (tix + j) < T
        so = _shift(sell_ok, j, False)
        tr = _shift(tradable, j, False)
        oA, hA, lA, cA = (_shift(x, j, np.nan) for x in (o_adj, h_adj, l_adj, c_adj))
        oR, lR = _shift(d["open"], j, np.nan), _shift(d["low"], j, np.nan)
        fj = _shift(fac, j, np.nan)

        # delisted before day t+j -> haircut at last close
        gone = is_open & D_ok & ((tix + j) > last_idx)
        if gone.any():
            haircut[gone] = True
            close_out(gone, last_close * (1.0 - DEFAULT_STALE_HAIRCUT), last_close, j, "delist_haircut")

        # pending exits (stop triggered earlier / time reached) sell at the first fill-able open
        m = is_open & pending & D_ok & so
        close_out(m, oA, oR, j, "carry")

        # lens (a): no-rise exit at open(t+norise_j+1)
        if spec.norise_j is not None and j == spec.norise_j + 1:
            c_prev = _shift(c_adj, j - 1, np.nan)
            nr = is_open & ~pending & D_ok & np.isfinite(c_prev) & (c_prev <= entry_adj)
            m = nr & so
            close_out(m, oA, oR, j, "norise")
            pending = pending | (nr & ~so & is_open)

        # stops: t+2 .. t+time_j-1 (intraday), gap at open
        if spec.stop_mode != "none" and j < spec.time_j:
            active = is_open & ~pending & D_ok & tr
            sl_raw = sl_adj / fj
            gap = active & (oR <= sl_raw)
            g_fill_raw = np.fmax(oR - spec.stop_slip_ticks * TICK, np.fmin(oR, lR))
            m = gap & so
            close_out(m, g_fill_raw * fj, g_fill_raw, j, "stop_gap")
            pending = pending | (gap & ~so & is_open)
            intr = active & ~gap & (lR <= sl_raw) & is_open
            i_fill_raw = np.fmax(sl_raw - spec.stop_slip_ticks * TICK, lR)
            close_out(intr, i_fill_raw * fj, i_fill_raw, j, "stop_intraday")
            mae_lo = np.where(intr | m, np.fmin(mae_lo, np.where(intr, i_fill_raw * fj, g_fill_raw * fj)), mae_lo)

        # time exit at open(t+time_j)
        if j == spec.time_j:
            tm = is_open & ~pending & D_ok
            m = tm & so
            close_out(m, oA, oR, j, "time")
            pending = pending | (tm & ~so & is_open)
        if j > spec.time_j:
            pending = pending | (is_open & D_ok)

        # path extremes / last close for positions still open after today's open
        still = is_open & D_ok
        upd = still & np.isfinite(hA)
        mfe_hi = np.where(upd, np.fmax(mfe_hi, hA), mfe_hi)
        mae_lo = np.where(upd, np.fmin(mae_lo, lA), mae_lo)
        last_close = np.where(still & np.isfinite(cA), cA, last_close)
        if spec.stop_mode == "breakeven":  # lens (b): arm break-even once MFE >= 1R
            armed = still & (mfe_hi - entry_adj >= R_adj)
            sl_adj = np.where(armed, np.fmax(sl_adj, entry_adj), sl_adj)

        # carry cap reached at t+h_cap
        if j == spec.h_cap:
            cap = is_open & D_ok
            haircut[cap] = True
            close_out(cap, last_close * (1.0 - DEFAULT_STALE_HAIRCUT), last_close, j, "cap_haircut")

    # exit-day open counts toward MFE/MAE for open fills
    ofill = (reason == REASON["time"]) | (reason == REASON["carry"]) | (reason == REASON["norise"])
    mfe_hi = np.where(ofill, np.fmax(mfe_hi, exit_adj), mfe_hi)
    mae_lo = np.where(ofill, np.fmin(mae_lo, exit_adj), mae_lo)

    # costs: 10k ticket; sigma/amount from day-before-trade (ledger convention)
    e_sig, e_am = _shift(sig_c, 1, np.nan), _shift(am_c, 1, np.nan)
    v_buy = buy_value_vec(TICKET, e_sig, e_am, entry_raw)
    f_buy = fees_vec(v_buy, e_sig, e_am, False, np.zeros(1, "datetime64[D]"), entry_raw)
    v_sell = v_buy * exit_adj / entry_adj
    xi = np.clip(tix + np.maximum(exit_j, 0), 0, T - 1)
    sidx = np.broadcast_to(np.arange(S)[None, :], (T, S))
    x_sig, x_am = sig_c[xi, sidx], am_c[xi, sidx]
    x_date = d["dates"][xi]
    f_sell = np.where(haircut, 0.0, fees_vec(v_sell, x_sig, x_am, True, x_date, exit_raw))
    with np.errstate(invalid="ignore", divide="ignore"):
        net = (v_sell - f_sell) / (v_buy + f_buy)
        y_real = np.where(skipped, 0.0, np.log(net))
        y_mfe_R = np.where(skipped, 0.0, (mfe_hi / entry_adj - 1.0) / (spec.sl_mult * atr))
        y_mae_R = np.where(skipped, 0.0, (mae_lo / entry_adj - 1.0) / (spec.sl_mult * atr))
    done = reason != REASON["incomplete"]
    y_real = np.where(done, y_real, np.nan)
    y_mfe_R = np.where(done, y_mfe_R, np.nan)
    y_mae_R = np.where(done, y_mae_R, np.nan)
    hcap_idx = tix + spec.h_cap
    led = np.where(hcap_idx < T, d["dates"][np.minimum(hcap_idx, T - 1)], np.datetime64("2099-12-31", "D"))
    return {"y_real": y_real, "y_mfe_R": y_mfe_R, "y_mae_R": y_mae_R, "reason": reason, "exit_j": exit_j,
            "skipped": skipped, "entered": entered, "atr_pct": atr, "label_end_hcap": np.broadcast_to(led, (T, S)),
            "gross_ret": exit_adj / entry_adj - 1.0, "haircut": haircut}


def to_frame(d: dict[str, Any], res: dict[str, np.ndarray], prefix: str = "") -> pl.DataFrame:
    """Long frame of the present (t, s) rows."""
    ti, si = np.nonzero(d["present"])
    cols = {"symbol": np.array(d["symbols"])[si], "date": d["dates"][ti]}
    for k in ("y_real", "y_mfe_R", "y_mae_R", "reason", "exit_j", "skipped", "atr_pct", "label_end_hcap", "gross_ret"):
        cols[prefix + k] = res[k][ti, si]
    return pl.DataFrame(cols).with_columns(pl.col("date").cast(pl.Date), pl.col(prefix + "label_end_hcap").cast(pl.Date))


def structural_stop_level(d: dict[str, Any]) -> np.ndarray:
    """Lens (c): min(low over t-4..t, EMA(EMA(close,10),10) at t), adjusted prices."""
    c = d["close"] * d["factor"]
    l = d["low"] * d["factor"]
    a = 2.0 / 11.0

    def ema(x: np.ndarray) -> np.ndarray:
        out = np.full_like(x, np.nan)
        prev = np.full(x.shape[1], np.nan)
        for t in range(len(x)):
            v = x[t]
            prev = np.where(np.isfinite(v), np.where(np.isfinite(prev), a * v + (1 - a) * prev, v), prev)
            out[t] = prev
        return out
    white = ema(ema(c))
    lo5 = np.full_like(l, np.nan)
    for t in range(len(l)):
        lo5[t] = np.nanmin(l[max(0, t - 4): t + 1], axis=0) if t >= 0 else np.nan
    return np.fmin(lo5, white)


__all__ = ["ExitSpec", "E_STAR", "NO_STOP", "H_CAP", "REASON", "build_dense", "limit_rates", "round_limit",
           "limit_prices", "atr_pct", "fees_vec", "buy_value_vec", "simulate_exits", "to_frame",
           "structural_stop_level", "compute_stale_exit_cashflow"]
