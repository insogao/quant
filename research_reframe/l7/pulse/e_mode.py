"""E073 mode E (main line): re-time the trades the base book makes anyway, using intraday signals (spec v0.2 §1, §4).

For each base ledger (S0b path: COMBO pack + `run_exec_v2_ledger`, CFG_LOT_USER) and span:
 1. Baseline run at the t+1 open (= the current rule) -> baseline holdings.
 2. One streaming pass over the 1-minute data (warm-up included, history for the signals): for every day, the candidate
    buys (top 3M of the prior-day ranking) and candidate sells (names held at the previous close in the baseline) get an
    execution price per policy x latency (next-bar VWAP lens, participation and limit checks at the execution bar):
      controls: dayvwap (931..1456 amount / volume), twap (mean bar VWAP 931..1456)
      signal policies: first event in the favourable direction (sell: "expect down"; buy: "expect up") at or before the
      deadline -> order at bar m + latency, else at the deadline bar; first fillable bar from there; none -> NaN (blocked).
 3. Ledger reruns with `exec_price_fn` (prices for candidates; anything not priced -> None = open, counted as coverage)
    for scopes {sell-only (main; E071: keep the auction limit-up buy), both sides}.
Main metric: LogG difference vs the open-execution book (disc ALL / S1-S3, repl ALL / years / ex-2024-09..11).
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "4")

import argparse
import datetime as dt
import gc
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from research_reframe.common.config import MAX_ALLOWED_DATE
from research_reframe.common.resources import tree_rss_gib
from research_reframe.l7.combo import runner as R
from research_reframe.l7.daytoken.cache_api import MonthSlice, iter_months, load_minute_dense
from research_reframe.l7.pulse.daydata import HIST_SLOTS, History, build_day, history_values
from research_reframe.l7.pulse.execution import first_fill_from
from research_reframe.l7.pulse.grid import GRID_PATH, grid_sha256, load_grid
from research_reframe.l7.pulse.signals import compute_signals

HERE = Path(__file__).resolve().parent
LATENCIES = (1, 3)
SPAN_DATES = {"discovery": (dt.date(2013, 1, 4), dt.date(2021, 12, 31)), "replication": (dt.date(2021, 11, 1), dt.date(2024, 12, 31))}


class PriceStore:
    """Compact store: (date, symbol, side) -> one float32 row; columns = (policy, latency) keys (+ ("open", 0)).
    ~300 columns x ~280k orders ~ 0.3 GB instead of ~8 GB of Python dicts."""

    def __init__(self) -> None:
        self.cols: dict = {}
        self.index: dict = {}
        self.rows: list[np.ndarray] = []

    def add(self, key, rec: dict) -> None:
        if not self.cols:
            self.cols = {k: j for j, k in enumerate(rec)}
        row = np.full(len(self.cols), np.nan, dtype=np.float32)
        for k, v in rec.items():
            row[self.cols[k]] = v
        self.index[key] = len(self.rows)
        self.rows.append(row)

    def __len__(self) -> int:
        return len(self.rows)

    def value(self, key, col):
        r = self.index.get(key)
        if r is None or col not in self.cols:
            return None
        return float(self.rows[r][self.cols[col]])

    def items(self):
        inv = list(self.cols)
        for key, r in self.index.items():
            yield key, {inv[j]: float(v) for j, v in enumerate(self.rows[r])}


def run_ledger(span: str, source: str, M: int, H: int, q: float, *, exec_fn=None, record_hold: bool = False):
    from research_reframe.common.exec_v2 import run_exec_v2_ledger
    from research_reframe.common.ledger import LoserExitPolicy
    from research_reframe.l7.concn.study_concn import CAPITAL_CNY, CFG_LOT_USER

    S = R._span(span)
    sig = R._signals(span, source, False)
    pol = LoserExitPolicy(m=M, h=H, exit_mode="percentile", exit_q=q, capital=CAPITAL_CNY, lots=True)
    held: dict = {}

    def rec(ti, pos, _a, _aux):
        held[S["dates"][ti].date()] = {int(s): float(p["qty"]) for s, p in pos.items()}
        return []

    df, st = run_exec_v2_ledger((S["dates"], S["sid"], S["a"]), sig, S["sg_map"], pol, cfg=CFG_LOT_USER, aux=S["aux"],
                                max_allowed_date=R.MAX_DATE[span], exec_price_fn=exec_fn, overlay_day_end_fn=rec if record_hold else None)
    return df, st, held


def candidates(span: str, source: str, M: int, held: dict) -> dict:
    """{date: (buy candidate symbols, sell candidate symbols)} for execution day t (signals of t-1, holdings at close t-1)."""
    S = R._span(span)
    sig = R._signals(span, source, False)
    syms = list(S["sid"])
    dates = S["dates"]
    out = {}
    for i in range(1, len(dates)):
        prev = dates[i - 1]
        rk = sig.get(prev) or []
        buy = [syms[s] for s in rk[: 3 * M]]
        sell = [syms[s] for s in held.get(prev.date(), {})]
        out[dates[i].date()] = (buy, sell)
    return out


def worked_fill(d, rows: np.ndarray, start: np.ndarray, side_buy: np.ndarray, ticket: float, amt_mult: float = 10.0) -> np.ndarray:
    """'Worked order' lens (ledger orders can be split): from `start`, accumulate amount over traded, non-limit-locked bars
    until it reaches amt_mult x ticket (participation <= 1/amt_mult); fill = VWAP of those bars; NaN if not reached by 15:00."""
    n = len(rows)
    if n == 0:
        return np.zeros(0)
    P = d.vwap_bar[rows]
    lu, ld = d.lu[rows][:, None], d.ld[rows][:, None]
    with np.errstate(invalid="ignore"):
        blocked = np.where(side_buy[:, None], np.isfinite(lu) & (P >= lu - 0.005), np.isfinite(ld) & (P <= ld + 0.005))
    cols = np.arange(240)[None, :]
    use = d.tr[rows] & np.isfinite(P) & ~blocked & (cols >= start[:, None])
    a = np.where(use, d.a[rows], 0.0)
    v = np.where(use, d.v[rows], 0.0)
    ca, cv = np.cumsum(a, axis=1), np.cumsum(v, axis=1)
    reach = ca >= amt_mult * ticket
    has = reach.any(axis=1)
    k = np.where(has, reach.argmax(axis=1), 0)
    rr = np.arange(n)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(has, ca[rr, k] / cv[rr, k], np.nan)


def price_policies(d, sigs: dict, pol: list[dict], rows: np.ndarray, side_buy: bool, ticket: float) -> dict[tuple[str, int], np.ndarray]:
    """Execution prices for the given rows under every policy x latency (NaN = could not fill)."""
    out = {}
    n = len(rows)
    if n == 0:
        return out
    sb = np.full(n, side_buy)
    with np.errstate(invalid="ignore", divide="ignore"):
        vw = d.a[rows, :236].sum(axis=1) / d.v[rows, :236].sum(axis=1)
        tw = np.nanmean(d.vwap_bar[rows, :236], axis=1)
    locked = ~np.isfinite(first_fill_from(d, rows, np.zeros(n, dtype=np.int64), sb, ticket, "next_vwap", last=235)[1])
    for lat in LATENCIES + ("w1",):
        out[("dayvwap", lat)] = np.where(locked, np.nan, vw)
        out[("twap", lat)] = np.where(locked, np.nan, tw)
    for p in pol:
        if p["kind"] != "signal":
            continue
        up, dn, _ = sigs[p["sid"]]
        # favourable event for this order side: a buy waits for "expect up", a sell for "expect down"
        # (follow: up mask = expect up; fade: down mask = expect up). Events of the other sign are ignored.
        want = 1 if side_buy else -1
        upm, dnm = up[rows], dn[rows]
        fav = (upm if (want == 1) == (p["action"] == "follow") else dnm) & (np.arange(240) <= p["deadline"])
        has = fav.any(axis=1)
        m_f = np.where(has, fav.argmax(axis=1), -1)
        for lat in LATENCIES:
            start = np.where(has, m_f + lat, p["deadline"])
            _, px = first_fill_from(d, rows, start.astype(np.int64), sb, ticket, "next_vwap", last=239)
            out[(p["policy"], lat)] = px
        out[(p["policy"], "w1")] = worked_fill(d, rows, np.where(has, m_f + 1, p["deadline"]).astype(np.int64), sb, ticket)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--span", choices=("discovery", "replication"), required=True)
    ap.add_argument("--ledgers", default="L1_orig:30:5:0.3,L_V1:30:5:0.3", help="source:M:H:q,...")
    ap.add_argument("--pack-dir", type=Path, default=R.CACHE)
    ap.add_argument("--out-dir", type=Path, default=HERE / "out_E")
    ap.add_argument("--grid-sha", default=None)
    ap.add_argument("--smoke-month", default=None, help="YYYY-MM: price one month only (no ledger reruns)")
    ap.add_argument("--days-per-chunk", type=int, default=5)
    a = ap.parse_args(argv)
    if a.smoke_month is None and a.grid_sha is None:
        raise SystemExit("--grid-sha is required")
    grid = load_grid(GRID_PATH, expect_sha=a.grid_sha)
    pol = grid["e_policies"]
    specs = [s for s in grid["signals"] if s["sid"] in {p.get("sid") for p in pol}]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    R._init(str(a.pack_dir))
    ledgers = [(x.split(":")[0], int(x.split(":")[1]), int(x.split(":")[2]), float(x.split(":")[3])) for x in a.ledgers.split(",")]
    t0 = time.time()
    # 1. baselines and candidates
    base, cands = {}, {}
    for (src, M, H, q) in ledgers:
        df, st, held = run_ledger(a.span, src, M, H, q, record_hold=True)
        base[(src, M, H, q)] = (df, st)
        for dte, (b, s) in candidates(a.span, src, M, held).items():
            cb, cs = cands.setdefault(dte, (set(), set()))
            cb.update(b)
            cs.update(s)
    ticket = 300_000.0 / min(L[1] for L in ledgers)
    # 2. one streaming pass: prices for candidates
    d0, d1 = SPAN_DATES[a.span]
    if a.smoke_month:
        y, m = (int(x) for x in a.smoke_month.split("-"))
        d0, d1 = dt.date(y, m, 1), (dt.date(y + 1, 1, 1) if m == 12 else dt.date(y, m + 1, 1)) - dt.timedelta(days=1)
        warm = d0
    else:
        warm = dt.date(d0.year, d0.month, 1) - dt.timedelta(days=62)
    price = PriceStore()  # (date, symbol, side) -> {(policy, lat): price}
    hist = History(HIST_SLOTS)
    for ms in iter_months(warm, min(d1, MAX_ALLOWED_DATE)):
        idx_m = ms.index
        dates_m = idx_m["date"].to_numpy()
        udays = np.unique(dates_m)
        for c0 in range(0, len(udays), a.days_per_chunk):
            chunk = udays[c0 : c0 + a.days_per_chunk]
            rows_c = np.flatnonzero(np.isin(dates_m, chunk))
            sub = MonthSlice(ms.year, ms.month, idx_m[rows_c[0] : rows_c[-1] + 1].with_columns(pl.Series("row", np.arange(len(rows_c), dtype=np.uint32))),
                             np.asarray(ms.blocks[rows_c[0] : rows_c[-1] + 1]))
            mins = load_minute_dense(sub, fields=("open", "high", "low", "close", "volume", "amount"))
            idx = sub.index
            dates = idx["date"].to_numpy()
            for day in chunk:
                rows = np.flatnonzero(dates == day)
                sl = slice(rows[0], rows[-1] + 1)
                d = build_day(idx[sl], sub.blocks[sl], {k: v[sl] for k, v in mins.items()}, hist)
                if d0 <= d.date <= d1 and d.date in cands:
                    sigs = compute_signals(d, hist, specs)
                    pos = {s: j for j, s in enumerate(d.symbols)}
                    for side_buy, names in ((True, cands[d.date][0]), (False, cands[d.date][1])):
                        r_ = np.array([pos[s] for s in names if s in pos], dtype=np.int64)
                        pr = price_policies(d, sigs, pol, r_, side_buy, ticket)
                        sname = "buy" if side_buy else "sell"
                        for j, rr in enumerate(r_):
                            rec = {k: float(v[j]) for k, v in pr.items()}
                            rec[("open", 0)] = float(d.p0[rr])
                            price.add((d.date, d.symbols[rr], sname), rec)
                    del sigs
                vals, daily = history_values(d)
                keep = d.idx["in_meta"].to_numpy() & ~d.idx["anomaly_any"].to_numpy() & (d.idx["n_vpos"].to_numpy() > 0)
                hist.push(d.sid, vals, daily, keep)
                del d
            del mins
            gc.collect()
        print(f"[E] priced {ms.year}-{ms.month:02d} keys={len(price):,} rss={tree_rss_gib():.2f} {time.time() - t0:.0f}s", flush=True)
    imp = price_improvement(price)
    imp.to_parquet(a.out_dir / f"E_price_improvement_{a.span}{'_' + a.smoke_month if a.smoke_month else ''}.parquet")
    if a.smoke_month:
        print(f"[E] smoke done: {len(price):,} priced orders", flush=True)
        print(imp.sort_values(["side", "mean_bp"], ascending=[True, False]).groupby("side").head(6).to_string(index=False), flush=True)
        return
    # 3. ledger reruns
    S = R._span(a.span)
    syms = list(S["sid"])
    dts = [x.date() for x in S["dates"]]
    rows_out = []
    for (src, M, H, q), (df0, st0) in base.items():
        for p in pol:
            for lat in LATENCIES + ("w1",):
                for scope in ("sell", "both"):
                    if p["kind"] == "control" and p["policy"] == "open":
                        continue
                    stat = {"hit": 0, "miss": 0}
                    key = (p["policy"], lat)

                    def fn(i, s, side, _key=key, _scope=scope, _stat=stat):
                        if _scope == "sell" and side == "buy":
                            return None
                        v = price.value((dts[i], syms[s], side), _key)
                        if v is None:
                            _stat["miss"] += 1
                            return None
                        _stat["hit"] += 1
                        return v

                    df, st, _ = run_ledger(a.span, src, M, H, q, exec_fn=fn)
                    rows_out.append(summarise(a.span, src, M, H, q, p["policy"], lat, scope, df, df0, stat, st))
        print(f"[E] ledger {src} M{M} H{H} done {time.time() - t0:.0f}s", flush=True)
    out = pd.DataFrame(rows_out)
    out.to_parquet(a.out_dir / f"E_{a.span}.parquet")
    (a.out_dir / f"E_{a.span}_meta.json").write_text(json.dumps({"grid_sha256": grid_sha256(GRID_PATH), "ledgers": a.ledgers, "n_priced": len(price),
                                                                  "elapsed_s": round(time.time() - t0, 1), "rss_gib": round(tree_rss_gib(), 2)}, indent=1), encoding="utf-8")


def price_improvement(price: dict) -> pd.DataFrame:
    """Per policy x latency x side: execution price vs the official open in bp (sell: +ve = better; buy: sign flipped so
    +ve = better), blocked (NaN) rate, n. Descriptive (order-level, no portfolio effects)."""
    acc: dict = {}
    for (dte, sym, side), rec in price.items():
        op = rec.get(("open", 0))
        if not op or not np.isfinite(op):
            continue
        sgn = 1.0 if side == "sell" else -1.0
        for k, v in rec.items():
            if k == ("open", 0):
                continue
            a = acc.setdefault((k[0], k[1], side), [0, 0, 0.0, 0.0])
            a[0] += 1
            if np.isfinite(v):
                bp = sgn * (v / op - 1.0) * 1e4
                a[1] += 1
                a[2] += bp
                a[3] += bp * bp
    rows = []
    for (pol, lat, side), (n, nf, s1, s2) in acc.items():
        m = s1 / nf if nf else np.nan
        sd = np.sqrt(max(s2 / nf - m * m, 0.0)) if nf else np.nan
        rows.append({"policy": pol, "latency": str(lat), "side": side, "n": n, "blocked_rate": 1 - nf / n if n else np.nan, "mean_bp": m, "sd_bp": sd})
    return pd.DataFrame(rows)


def summarise(span, src, M, H, q, policy, lat, scope, df, df0, stat, st) -> dict:
    from research_reframe.l7.v1_converge.study_s0b import summarize_returns

    def prep(x):
        x = x.copy()
        x["d"] = pd.to_datetime(x["date"]).dt.date
        return x[x["d"] >= R.SCORE_START[span]]

    a, b = prep(df), prep(df0)
    out = {"span": span, "source": src, "M": M, "H": H, "q": q, "policy": policy, "latency": str(lat), "scope": scope,
           "coverage": stat["hit"] / max(stat["hit"] + stat["miss"], 1), "n_fn_calls": stat["hit"] + stat["miss"],
           "exec_fn_blocked_sells": st.get("exec_fn_blocked_sells", 0), "exec_fn_blocked_buys": st.get("exec_fn_blocked_buys", 0)}
    segs = R.SEGMENTS[span] + ([("exEP", dt.date(2022, 1, 4), dt.date(2024, 12, 31))] if span == "replication" else [])
    for name, s0, s1 in segs:
        ma = (a["d"] >= s0) & (a["d"] <= s1)
        mb = (b["d"] >= s0) & (b["d"] <= s1)
        if name == "exEP":
            ma &= ~((a["d"] >= R.EX_EP[0]) & (a["d"] <= R.EX_EP[1]))
            mb &= ~((b["d"] >= R.EX_EP[0]) & (b["d"] <= R.EX_EP[1]))
        sa, sb = summarize_returns(a.loc[ma, "return_"].to_numpy()), summarize_returns(b.loc[mb, "return_"].to_numpy())
        out[f"{name}_logg"] = sa.get("log_growth_pct")
        out[f"{name}_mdd"] = sa.get("mdd_pct")
        out[f"{name}_dlogg_vs_open"] = (sa.get("log_growth_pct") or np.nan) - (sb.get("log_growth_pct") or np.nan)
    ra = a.set_index("d")["return_"]
    rb = b.set_index("d")["return_"]
    diff = (np.log1p(ra) - np.log1p(rb)).dropna()
    out["daily_dlog_mean_bp"] = float(diff.mean() * 1e4)
    out["daily_dlog_t"] = float(diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))) if len(diff) > 2 else np.nan
    return out


if __name__ == "__main__":
    from tools.ops.heavy_lock import heavy_job

    with heavy_job("E073_pulse_E", session=os.environ.get("QUANT_SESSION"), job=os.environ.get("QUANT_JOB")):
        main()
