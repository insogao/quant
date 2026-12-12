"""E073 execution engine on 1-minute bars (spec v0.2 §2).

- A signal confirmed at the close of bar m is acted on at bar e = m + latency (latency 1 = the next bar; lenses 3 / 5).
- Fill price lenses: 'next_vwap' (bar amount / volume, main), 'next_open' (bar open), 'worst' (buy at bar high, sell at low).
- A fill needs: the bar traded, bar amount >= 10 x ticket AND ticket <= 20% of bar amount (participation cap), and the
  price not at the statutory limit against us (buy blocked at >= limit_up - 0.005, sell blocked at <= limit_down + 0.005).
- Exits: hold h minutes (exit order at bar e + h), optional stop / take at +-m * sigma_h (sigma_h = sig1 * sqrt(h)) monitored
  on bar high / low from e + 1; a trigger at bar t exits at bar t + 1; if stop and take trigger in the same bar -> stop.
  'close' exits at the official close. A blocked / thin exit bar rolls to the next fillable bar; nothing fillable before
  the close -> official close (U) or the caller's failure rule (T).
"""
from __future__ import annotations

import numpy as np

from research_reframe.l7.pulse.daydata import N_MIN, Day

TOL = 0.005
BUCKETS = ((0, 29), (30, 209), (210, 239))  # open 30 min / midday / last 30 min (minute index ranges)


def bucket_of(m: np.ndarray) -> np.ndarray:
    return np.where(m <= 29, 0, np.where(m <= 209, 1, 2))


def bar_price(d: Day, g: np.ndarray, e: np.ndarray, side_buy: np.ndarray, lens: str) -> np.ndarray:
    e_c = np.clip(e, 0, N_MIN - 1)
    if lens == "next_vwap":
        p = d.vwap_bar[g, e_c]
    elif lens == "next_open":
        p = d.o[g, e_c]
    elif lens == "worst":
        p = np.where(side_buy, d.h[g, e_c], d.lo[g, e_c])
    else:
        raise ValueError(lens)
    return np.where((e >= 0) & (e < N_MIN), p, np.nan)


def fillable(d: Day, g: np.ndarray, e: np.ndarray, side_buy: np.ndarray, price: np.ndarray, ticket: float | np.ndarray,
             *, part_max: float = 0.20, amt_mult: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    """(ok, reason): reason 0 ok, 1 no_trade / out of session, 2 too_thin, 3 limit_blocked."""
    e_c = np.clip(e, 0, N_MIN - 1)
    inside = (e >= 0) & (e < N_MIN)
    traded = inside & d.tr[g, e_c] & np.isfinite(price)
    amt = d.a[g, e_c]
    t = np.broadcast_to(np.asarray(ticket, dtype=np.float64), g.shape)
    thick = (amt >= amt_mult * t) & (t <= part_max * amt)
    lu, ld = d.lu[g], d.ld[g]
    blocked = np.where(side_buy, np.isfinite(lu) & (price >= lu - TOL), np.isfinite(ld) & (price <= ld + TOL))
    reason = np.where(~traded, 1, np.where(~thick, 2, np.where(blocked, 3, 0)))
    return reason == 0, reason


def price_matrix(d: Day, g: np.ndarray, side_buy: np.ndarray, lens: str) -> np.ndarray:
    if lens == "next_vwap":
        return d.vwap_bar[g]
    if lens == "next_open":
        return d.o[g]
    if lens == "worst":
        return np.where(side_buy[:, None], d.h[g], d.lo[g])
    raise ValueError(lens)


def ok_matrix(d: Day, g: np.ndarray, side_buy: np.ndarray, P: np.ndarray, ticket, *, part_max: float = 0.20, amt_mult: float = 10.0) -> np.ndarray:
    amt = d.a[g]
    t = np.asarray(ticket, dtype=np.float64)
    t = t[:, None] if t.ndim == 1 else t
    with np.errstate(invalid="ignore"):
        thick = (amt >= amt_mult * t) & (t <= part_max * amt)
        lu, ld = d.lu[g][:, None], d.ld[g][:, None]
        blocked = np.where(side_buy[:, None], np.isfinite(lu) & (P >= lu - TOL), np.isfinite(ld) & (P <= ld + TOL))
    return d.tr[g] & np.isfinite(P) & thick & ~blocked


def first_fill_from(d: Day, g: np.ndarray, e0: np.ndarray, side_buy: np.ndarray, ticket, lens: str, last: int = N_MIN - 1,
                    max_scan: int = N_MIN) -> tuple[np.ndarray, np.ndarray]:
    """First fillable bar e in [e0, last]; returns (bar, price) with bar = -1 / price NaN if none. Vectorised over bars."""
    if len(g) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0)
    P = price_matrix(d, g, side_buy, lens)
    ok = ok_matrix(d, g, side_buy, P, ticket)
    cols = np.arange(N_MIN)[None, :]
    ok &= (cols >= e0[:, None]) & (cols <= last)
    has = ok.any(axis=1)
    bar = np.where(has, ok.argmax(axis=1), -1)
    px = np.where(has, P[np.arange(len(g)), np.clip(bar, 0, N_MIN - 1)], np.nan)
    return bar.astype(np.int64), px


def simulate_trades(d: Day, g: np.ndarray, m_sig: np.ndarray, side: np.ndarray, sig1: np.ndarray, exit_spec: dict, *, ticket,
                    lens: str = "next_vwap", latency: int = 1) -> dict[str, np.ndarray]:
    """Round trips for events (row g, signal bar m_sig, side +1 long / -1 short). Entry must fill exactly at m_sig + latency
    (no chasing); exit per `exit_spec`. Returns per-event arrays (entry/exit bars and prices, filled flag, reasons, gross)."""
    n = len(g)
    e = m_sig + latency
    buy_in = side > 0
    p_in = bar_price(d, g, e, buy_in, lens)
    ok_in, why_in = fillable(d, g, e, buy_in, p_in, ticket)
    kind = exit_spec["kind"]
    stop_hit = np.zeros(n, dtype=bool)
    take_hit = np.zeros(n, dtype=bool)
    buy_out = ~buy_in
    if kind == "close":
        x_bar = np.full(n, -1, dtype=np.int64)
        p_out = np.full(n, np.nan)
        exit_close = np.ones(n, dtype=bool)
    else:
        if kind == "hold":
            h = np.broadcast_to(np.asarray(exit_spec["h"], dtype=np.int64), (n,))  # scalar, or one holding period per trade
            target = e + h
            trig = np.full(n, -1, dtype=np.int64)
            mstop = float(exit_spec.get("m", 0))
            if mstop > 0 and n:
                lvl = mstop * sig1 * np.sqrt(h)
                up_px = (p_in * np.exp(lvl))[:, None]
                dn_px = (p_in * np.exp(-lvl))[:, None]
                cols = np.arange(N_MIN)[None, :]
                win = (cols > e[:, None]) & (cols < target[:, None]) & ok_in[:, None]
                hi, lo = d.h[g], d.lo[g]
                with np.errstate(invalid="ignore"):
                    s_m = np.where(buy_in[:, None], lo <= dn_px, hi >= up_px) & win
                    t_m = np.where(buy_in[:, None], hi >= up_px, lo <= dn_px) & win
                any_m = s_m | t_m
                has = any_m.any(axis=1)
                tb = np.where(has, any_m.argmax(axis=1), -1)
                rr = np.arange(n)
                s_first = has & s_m[rr, np.clip(tb, 0, N_MIN - 1)]
                stop_hit = s_first  # stop wins if both trigger in the same bar
                take_hit = has & ~s_first
                trig = tb
            start = np.where(trig >= 0, trig + 1, target)
        else:  # fixed bar exit ("at"); never before the bar after entry
            start = np.maximum(np.full(n, int(exit_spec["m_exit"])), e + 1)
        bar, px = first_fill_from(d, g, np.minimum(start, N_MIN), buy_out, ticket, lens)
        x_bar, p_out = bar, px
        exit_close = bar < 0
    p_close = d.close_off[g]
    p_out = np.where(exit_close, p_close, p_out)
    x_bar = np.where(exit_close, N_MIN, x_bar)
    with np.errstate(invalid="ignore", divide="ignore"):
        gross_ret = np.where(ok_in, side * (p_out / p_in - 1.0), np.nan)
    return {"g": g, "m_sig": m_sig, "side": side, "entry_bar": np.where(ok_in, e, -1), "p_in": p_in, "filled": ok_in,
            "why_in": why_in, "exit_bar": np.where(ok_in, x_bar, -1), "p_out": p_out, "exit_close": exit_close & ok_in,
            "stop": stop_hit & ok_in, "take": take_hit & ok_in, "gross_ret": gross_ret}


def random_control_entries(d: Day, g: np.ndarray, m_sig: np.ndarray, block_lo: np.ndarray, block_hi: np.ndarray, rng: np.random.Generator,
                           n_try: int = 16) -> np.ndarray:
    """Matched random signal bar: same stock-day, same session bucket as m_sig, bar traded, and the control's [m', m'+1]
    entry outside the event's own window [block_lo, block_hi]. Returns m' (-1 if none found)."""
    b = bucket_of(m_sig)
    lo = np.array([BUCKETS[k][0] for k in b])
    hi = np.array([BUCKETS[k][1] for k in b])
    out = np.full(len(g), -1, dtype=np.int64)
    for _ in range(n_try):
        cand = rng.integers(lo, hi + 1)
        e = cand + 1
        ok = (out < 0) & ((cand < block_lo) | (cand > block_hi)) & (e < N_MIN)
        ok &= d.tr[g, np.clip(e, 0, N_MIN - 1)]
        out = np.where(ok, cand, out)
    return out


def portfolio_select(day_codes: np.ndarray, entry_bar: np.ndarray, exit_bar: np.ndarray, order_key: np.ndarray, *, slots: int,
                     max_per_minute: int = 2) -> np.ndarray:
    """Account-level FCFS selection: per day, process filled trades by entry time (ties by `order_key`), accept while
    concurrent open trades < slots and <= max_per_minute entries in the same minute. Returns an accept mask."""
    acc = np.zeros(len(entry_bar), dtype=bool)
    order = np.lexsort((order_key, entry_bar, day_codes))
    cur_day, open_exits, per_min = None, [], {}
    for i in order:
        if entry_bar[i] < 0:
            continue
        if day_codes[i] != cur_day:
            cur_day, open_exits, per_min = day_codes[i], [], {}
        t = entry_bar[i]
        open_exits = [x for x in open_exits if x > t]
        if len(open_exits) >= slots or per_min.get(t, 0) >= max_per_minute:
            continue
        acc[i] = True
        open_exits.append(exit_bar[i])
        per_min[t] = per_min.get(t, 0) + 1
    return acc
