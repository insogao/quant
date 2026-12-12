"""E073 driver for modes U and T: month-streaming over the DAYTOKEN cache + 1-minute bars (`cache_api`).

    python -m research_reframe.l7.pulse.run --start 2013-04-01 --end 2021-12-31 --out-dir <dir> [--holdings <parquet>]
           [--grid-sha <sha256>] [--threads 4]

- Two warm-up months before --start fill the 20-day same-slot history (no outputs for warm-up days).
- grid.json must match --grid-sha (frozen; the sha256 is logged to the attempts ledger before the run).
- Outputs per month: `agg_U_{YYYY-MM}.parquet` (cell x variant x day: counts, gross / cost CNY per cost lens, matched control),
  `trades_U_{YYYY-MM}.parquet` (main variant, filled events), `agg_T_{YYYY-MM}.parquet` (if --holdings).
- Idempotent per month (skips months whose outputs exist unless --force). <= 2024-12-31 only.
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
import polars as pl

from research_reframe.common.config import MAX_ALLOWED_DATE
from research_reframe.common.resources import tree_rss_gib
from research_reframe.l7.daytoken.cache_api import MonthSlice, iter_months, load_daily, load_minute_dense
from research_reframe.l7.pulse.daydata import HIST_SLOTS, History, build_day, history_values
from research_reframe.l7.pulse.grid import GRID_PATH, grid_sha256, load_grid
from research_reframe.l7.pulse.signals import compute_signals
from research_reframe.l7.pulse.ut import TRADE_COLS, t_day, u_day

HERE = Path(__file__).resolve().parent
CAPITAL = 300_000.0


def _shift_months(d: dt.date, n: int) -> dt.date:
    y, m = d.year, d.month - n
    while m <= 0:
        y, m = y - 1, m + 12
    return dt.date(y, m, 1)


def load_holdings(path: Path | None) -> dict:
    """holdings parquet (date, symbol, qty, price) = T-able positions per day -> {date: {symbol: (qty, price)}}."""
    if path is None:
        return {}
    h = pl.read_parquet(path)
    out: dict = {}
    for dte, sym, q, p in h.select(["date", "symbol", "qty", "price"]).iter_rows():
        out.setdefault(dte, {})[sym] = (float(q), float(p))
    return out


def next_open_map(holdings: dict, start: dt.date, end: dt.date) -> dict:
    """{date: {symbol: next trading day's official open}} for held symbols only (T recovery-failure rule)."""
    if not holdings:
        return {}
    syms = sorted({s for v in holdings.values() for s in v})
    dd = load_daily(start, min(MAX_ALLOWED_DATE, end + dt.timedelta(days=20)), columns=["official_open"]).filter(pl.col("symbol").is_in(syms))
    dd = dd.sort(["symbol", "date"]).with_columns(pl.col("official_open").shift(-1).over("symbol").alias("nxt"))
    out: dict = {}
    for s, dte, nx in dd.select(["symbol", "date", "nxt"]).iter_rows():
        if nx is not None and dte in holdings and s in holdings[dte]:
            out.setdefault(dte, {})[s] = float(nx)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2013-04-01")
    ap.add_argument("--end", default="2021-12-31")
    ap.add_argument("--out-dir", type=Path, default=HERE / "out")
    ap.add_argument("--holdings", nargs="*", default=[], help="label=path pairs of T-able holdings (one agg_T_<label> per book)")
    ap.add_argument("--grid-sha", default=None, help="frozen grid.json sha256 (required unless --smoke)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cells", default=None, help="comma-separated cell-id prefixes (smoke only)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--days-per-chunk", type=int, default=5, help="trading days of 1-minute data loaded at once (memory)")
    ap.add_argument("--warm-months", type=int, default=2, help="history warm-up months before --start (smoke: 0 = warm up inside the month)")
    a = ap.parse_args(argv)
    start, end = dt.date.fromisoformat(a.start), min(dt.date.fromisoformat(a.end), MAX_ALLOWED_DATE)
    if not a.smoke and a.grid_sha is None:
        raise SystemExit("--grid-sha is required (grid.json must be frozen and logged before the run)")
    grid = load_grid(GRID_PATH, expect_sha=a.grid_sha)
    cells = grid["ut_cells"]
    if a.cells:
        pref = tuple(a.cells.split(","))
        cells = [c for c in cells if c["cell"].startswith(pref)]
    for c in cells:
        if c["family"] == "pulse":
            c["k"] = int(c["sid"].split("_k")[1].split("_")[0])
        elif c["family"] == "lm":
            c["k"] = 1
    used = {c["sid"] for c in cells}
    specs = [s for s in grid["signals"] if s["sid"] in used]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    books = {}
    for item in a.holdings:
        lab, pth = item.split("=", 1) if "=" in item else ("book", item)
        hb = load_holdings(Path(pth))
        books[lab] = (hb, next_open_map(hb, start, end))
    reserves = {"c10": 0.10 * CAPITAL, "c20": 0.20 * CAPITAL}
    hist = History(HIST_SLOTS)
    rng = np.random.default_rng(a.seed)
    t0, peak = time.time(), 0.0
    warm = _shift_months(start, a.warm_months) if a.warm_months > 0 else dt.date(start.year, start.month, 1)
    for ms in iter_months(warm, end):
        key = f"{ms.year}-{ms.month:02d}"
        in_scope = dt.date(ms.year, ms.month, 1) >= dt.date(start.year, start.month, 1) or a.warm_months == 0
        out_u = a.out_dir / f"agg_U_{key}.parquet"
        t1 = time.time()
        idx_m = ms.index
        dates_m = idx_m["date"].to_numpy()
        udays = np.unique(dates_m)
        agg_u, trades = [], []
        agg_t = {lab: [] for lab in books}
        for c0 in range(0, len(udays), a.days_per_chunk):
            chunk = udays[c0 : c0 + a.days_per_chunk]
            rows_c = np.flatnonzero(np.isin(dates_m, chunk))
            sub = MonthSlice(ms.year, ms.month, idx_m[rows_c[0] : rows_c[-1] + 1].with_columns(pl.Series("row", np.arange(len(rows_c), dtype=np.uint32))),
                             np.asarray(ms.blocks[rows_c[0] : rows_c[-1] + 1]))
            mins = load_minute_dense(sub, fields=("open", "high", "low", "close", "volume", "amount"))
            idx = sub.index
            dates = idx["date"].to_numpy()
            for day in chunk:
                di = int(np.flatnonzero(udays == day)[0])
                rows = np.flatnonzero(dates == day)
                sl = slice(rows[0], rows[-1] + 1)
                d = build_day(idx[sl], sub.blocks[sl], {k: v[sl] for k, v in mins.items()}, hist)
                dday = d.date
                if in_scope and start <= dday <= end:
                    sigs = compute_signals(d, hist, specs)
                    if a.force or not out_u.exists():
                        au, tu = u_day(d, sigs, cells, rng, di)
                        agg_u += au
                        trades += tu
                    for lab, (holdings, nxt) in books.items():
                        if not holdings.get(dday):
                            continue
                        # T: the base book's T-able names join the signal universe (liquidity is enforced by the
                        # participation rule; the U-universe amount filter would drop most small-cap holdings)
                        hmask = np.isin(np.array(d.symbols), list(holdings[dday]))
                        if (hmask & ~d.universe).any():
                            d_t = replace(d, universe=d.universe | hmask)
                            sigs_t = compute_signals(d_t, hist, specs)
                        else:
                            d_t, sigs_t = d, sigs
                        agg_t[lab] += t_day(d_t, sigs_t, cells, holdings[dday], nxt.get(dday, {}), reserves)
                        del sigs_t
                    del sigs
                vals, daily = history_values(d)
                keep = d.idx["in_meta"].to_numpy() & ~d.idx["anomaly_any"].to_numpy() & (d.idx["n_vpos"].to_numpy() > 0)  # pushed AFTER day t
                hist.push(d.sid, vals, daily, keep)
                del d
            del mins
            gc.collect()
        if agg_u:
            pl.DataFrame(agg_u).write_parquet(out_u)
        if trades:
            pl.DataFrame(trades, schema=TRADE_COLS, orient="row").write_parquet(a.out_dir / f"trades_U_{key}.parquet")
        for lab, rows_t in agg_t.items():
            if rows_t:
                pl.DataFrame(rows_t).write_parquet(a.out_dir / f"agg_T_{lab}_{key}.parquet")
        peak = max(peak, tree_rss_gib())
        print(f"[pulse] {key} {'scope' if in_scope else 'warmup'} {time.time() - t1:.1f}s rows_u={len(agg_u)} trades={len(trades)} rss={tree_rss_gib():.2f}", flush=True)
    (a.out_dir / "run_meta.json").write_text(json.dumps({
        "start": str(start), "end": str(end), "grid_sha256": grid_sha256(GRID_PATH), "n_cells": len(cells), "elapsed_s": round(time.time() - t0, 1),
        "peak_rss_gib": round(peak, 2), "holdings": list(a.holdings), "seed": a.seed,
        "max_date": str(MAX_ALLOWED_DATE)}, indent=1), encoding="utf-8")
    print(f"[pulse] done {time.time() - t0:.0f}s peak={peak:.2f}", flush=True)


if __name__ == "__main__":
    from tools.ops.heavy_lock import heavy_job

    with heavy_job("E073_pulse_UT", session=os.environ.get("QUANT_SESSION"), job=os.environ.get("QUANT_JOB")):
        main()
