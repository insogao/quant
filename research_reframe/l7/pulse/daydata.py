"""E073 data layer: per-day minute arrays (930 dropped) + cross-month 20-day same-slot history (t-1 and earlier only).

Minute axis: m = 0..239  <->  hhmm 931..1130, 1301..1500 (column m+1 of the (G, 241) cache-API arrays).
Block axis:  b = 0..47   <->  minutes 5b..5b+4; a block-level signal is confirmed at the close of minute 5b+4.

Look-ahead rules (spec §2, Opus M6): no same-day full-day quantity is used for filtering or scaling. The universe filter
uses only pre-open information (PIT ST, pre-BSE, V1 meta eligibility, previous close, 20-day amount up to t-1);
`anomaly_any` is NEVER used on day t. History rings are updated only AFTER day t is processed, so day t's scales use
days <= t-1 (the ring may store day t-1 values that were themselves flagged anomalous; those are skipped then, which
uses information that was public by the close of t-1).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

N_MIN, N_BLK = 240, 48
HIST_DAYS = 20
MIN_HIST = 15
K_BLOCK = (5, 15, 30)  # minutes; computed from the block cache
K_MINUTE = (3,)  # computed from minute bars


@dataclass
class Day:
    """All arrays have G rows (stock-days of one trading day)."""
    date: object
    symbols: list[str]
    idx: pl.DataFrame  # cache index rows for the day
    p0: np.ndarray  # official open
    o: np.ndarray  # (G, 240) raw minute open (NaN if no trade)
    h: np.ndarray
    lo: np.ndarray
    c: np.ndarray  # raw minute close (NaN if no trade)
    v: np.ndarray  # (G, 240) volume (0 if no trade)
    a: np.ndarray  # amount
    tr: np.ndarray  # traded mask
    cff: np.ndarray  # forward-filled close seeded with P0
    vwap_bar: np.ndarray  # amount / volume (NaN if no trade)
    cum_vwap: np.ndarray  # cumulative VWAP from 931 (NaN before the first trade)
    R: np.ndarray  # (G, 48) block r_open (log close/P0)
    resid: np.ndarray  # (G, 48) resid channel
    lu: np.ndarray
    ld: np.ndarray
    close_off: np.ndarray  # official close (SH pre-2018-08-20 = last-minute VWAP)
    post_auction: np.ndarray
    universe: np.ndarray  # pre-open eligibility (bool)
    sigma_d: np.ndarray  # daily return std (20d, t-1) for the impact model
    amt20: np.ndarray  # mean daily amount (20d, t-1)
    sid: np.ndarray  # global symbol ids (history ring rows)


def ffill_close(c: np.ndarray, tr: np.ndarray, p0: np.ndarray) -> np.ndarray:
    x = np.where(tr & np.isfinite(c) & (c > 0), c, np.nan).astype(np.float64)
    x = np.concatenate([p0[:, None].astype(np.float64), x], axis=1)
    i = np.where(np.isfinite(x), np.arange(x.shape[1])[None, :], 0)
    np.maximum.accumulate(i, axis=1, out=i)
    return np.take_along_axis(x, i, axis=1)[:, 1:]


def kret_minute(cff: np.ndarray, p0: np.ndarray, k: int) -> np.ndarray:
    """k-minute log return ending at minute m (window m-k+1..m), anchored on P0 before 931 (clipped). (G, 240)"""
    lc = np.log(np.concatenate([p0[:, None], cff], axis=1))  # (G, 241): col 0 = P0, col m+1 = minute m
    end = np.arange(1, cff.shape[1] + 1)
    start = np.maximum(end - k, 0)
    return lc[:, end] - lc[:, start]


def kret_block(R: np.ndarray, k: int) -> np.ndarray:
    """k-minute (k multiple of 5) log return ending at block b, from block r_open. (G, 48)"""
    nb = k // 5
    Rp = np.concatenate([np.zeros((len(R), nb)), R], axis=1)
    return Rp[:, nb:] - Rp[:, :-nb]


def window_sum(x: np.ndarray, k: int) -> np.ndarray:
    """Trailing k-sum along the last axis (partial windows at the start)."""
    cs = np.cumsum(x, axis=-1)
    out = cs.copy()
    out[..., k:] = cs[..., k:] - cs[..., :-k]
    return out


class History:
    """Per-symbol ring buffers of the last HIST_DAYS days (values pushed after each day)."""

    def __init__(self, n_slots: dict[str, int], cap: int = 8000) -> None:
        self.sym2id: dict[str, int] = {}
        self.cap = cap
        self.rings = {name: np.full((cap, HIST_DAYS, n), np.nan, dtype=np.float32) for name, n in n_slots.items()}
        self.daily = {name: np.full((cap, HIST_DAYS), np.nan, dtype=np.float64) for name in ("ret", "amount")}
        self.ptr = np.zeros(cap, dtype=np.int64)

    def ids(self, symbols: list[str]) -> np.ndarray:
        out = np.empty(len(symbols), dtype=np.int64)
        for j, s in enumerate(symbols):
            k = self.sym2id.get(s)
            if k is None:
                k = len(self.sym2id)
                assert k < self.cap, "History capacity exceeded"
                self.sym2id[s] = k
            out[j] = k
        return out

    def stat(self, name: str, sid: np.ndarray, how: str) -> np.ndarray:
        """(G, slots) std / median / mean over the ring (>= MIN_HIST valid days), using only past pushes."""
        x = self.rings[name][sid].astype(np.float64)  # (G, 20, slots)
        n = np.isfinite(x).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            if how == "std":
                r = np.nanstd(x, axis=1, ddof=1)
            elif how == "median":
                r = np.nanmedian(x, axis=1)
            elif how == "mean":
                r = np.nanmean(x, axis=1)
            else:
                raise ValueError(how)
        return np.where(n >= MIN_HIST, r, np.nan)

    def recent_mean(self, name: str, sid: np.ndarray, n_days: int, min_n: int) -> np.ndarray:
        """Mean over the most recent `n_days` pushes (periodicity family)."""
        x = self.rings[name][sid].astype(np.float64)
        order = (self.ptr[sid][:, None] - 1 - np.arange(n_days)[None, :]) % HIST_DAYS  # most recent first
        sel = np.take_along_axis(x, order[:, :, None], axis=1)
        cnt = np.isfinite(sel).sum(axis=1)
        with np.errstate(invalid="ignore"):
            m = np.nanmean(sel, axis=1)
        return np.where(cnt >= min_n, m, np.nan)

    def daily_stat(self, name: str, sid: np.ndarray, how: str, min_n: int = 10) -> np.ndarray:
        x = self.daily[name][sid]
        n = np.isfinite(x).sum(axis=1)
        with np.errstate(invalid="ignore"):
            r = np.nanstd(x, axis=1, ddof=1) if how == "std" else np.nanmean(x, axis=1)
        return np.where(n >= min_n, r, np.nan)

    def push(self, sid: np.ndarray, values: dict[str, np.ndarray], daily: dict[str, np.ndarray], keep: np.ndarray) -> None:
        """Push day t's values for rows `keep` (rows not kept get NaN so the ring still advances one day)."""
        p = self.ptr[sid] % HIST_DAYS
        for name, v in values.items():
            self.rings[name][sid, p] = np.where(keep[:, None], v, np.nan).astype(np.float32)
        for name, v in daily.items():
            self.daily[name][sid, p] = np.where(keep, v, np.nan)
        self.ptr[sid] += 1


def build_day(idx: pl.DataFrame, blocks: np.ndarray, mins: dict[str, np.ndarray], hist: History) -> Day:
    g = lambda k: idx[k].to_numpy()  # noqa: E731
    p0 = g("official_open").astype(np.float64)
    v = mins["volume"][:, 1:].astype(np.float64)
    a = mins["amount"][:, 1:].astype(np.float64)
    tr = v > 0
    nanw = lambda x: np.where(tr, x[:, 1:].astype(np.float64), np.nan)  # noqa: E731
    o, h, lo, c = nanw(mins["open"]), nanw(mins["high"]), nanw(mins["low"]), nanw(mins["close"])
    cff = ffill_close(c, tr, p0)
    with np.errstate(divide="ignore", invalid="ignore"):
        vwap_bar = np.where(tr, a / v, np.nan)
        cum_vwap = np.cumsum(a, axis=1) / np.cumsum(v, axis=1)
    cum_vwap = np.where(np.cumsum(v, axis=1) > 0, cum_vwap, np.nan)
    b = np.asarray(blocks, dtype=np.float32).astype(np.float64)
    syms = idx["symbol"].to_list()
    sid = hist.ids(syms)
    ref = g("ref_prev_close").astype(np.float64)
    amt20 = hist.daily_stat("amount", sid, "mean")
    sigma_d = hist.daily_stat("ret", sid, "std")
    universe = (g("meta_eligible").astype(bool) & ~g("is_st").astype(bool) & ~g("pre_bse").astype(bool)
                & (ref >= 2.0) & (np.nan_to_num(amt20) >= 3e7))
    return Day(date=idx["date"][0], symbols=syms, idx=idx, p0=p0, o=o, h=h, lo=lo, c=c, v=v, a=a, tr=tr, cff=cff,
               vwap_bar=vwap_bar, cum_vwap=cum_vwap, R=b[:, :, 0], resid=b[:, :, 4],
               lu=g("limit_up_px").astype(np.float64), ld=g("limit_down_px").astype(np.float64),
               close_off=g("official_close").astype(np.float64), post_auction=g("post_close_auction").astype(bool),
               universe=universe, sigma_d=np.nan_to_num(sigma_d, nan=0.02), amt20=np.nan_to_num(amt20, nan=1e7), sid=sid)


def history_values(d: Day) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Day-t values to push into the rings after the day is processed."""
    vals = {}
    for k in K_BLOCK:
        vals[f"r{k}"] = kret_block(d.R, k)
        vals[f"v{k}"] = window_sum(d.v, k)[:, 4::5]
    for k in K_MINUTE:
        vals[f"r{k}m"] = kret_minute(d.cff, d.p0, k)
        vals[f"v{k}m"] = window_sum(d.v, k)
    with np.errstate(divide="ignore", invalid="ignore"):
        vals["dev"] = np.log(d.cff[:, 4::5] / d.cum_vwap[:, 4::5])
    with np.errstate(divide="ignore", invalid="ignore"):
        daily = {"ret": np.log(d.close_off / np.where(d.idx["ref_prev_close"].to_numpy() > 0, d.idx["ref_prev_close"].to_numpy(), np.nan)),
                 "amount": d.idx["amount"].to_numpy().astype(np.float64)}
    return vals, daily


HIST_SLOTS = {**{f"r{k}": N_BLK for k in K_BLOCK}, **{f"v{k}": N_BLK for k in K_BLOCK}, **{f"r{k}m": N_MIN for k in K_MINUTE},
              **{f"v{k}m": N_MIN for k in K_MINUTE}, "dev": N_BLK}
