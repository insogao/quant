"""E073: T-able share statistics per ledger (spec §1 "另外报告") + daily T-able holdings for mode T.

T-able on day t = shares held at the close of t-1 AND still held by the base book at the close of t (the book's t+1-open
rebalance has happened), raw price <= 100 CNY, >= 1 lot (100 shares). Raw shares = ledger qty (adjusted units) x hfq factor.
Also reports the fraction of t-1 positions that the book sells on day t (upper bound for mode E sells).
Holdings are written at the 300k-CNY ACCOUNT scale (spec §4): raw shares x 300k / ledger NAV(t-1), floored to 100 shares,
so T trade sizes match the account (the ledger itself compounds from 300k and would otherwise give 100k+ tickets).

    python -m research_reframe.l7.pulse.holdings --out-dir <dir>      (light: ledger runs on the COMBO packs)
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "4")

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from research_reframe.l7.combo import runner as R
from research_reframe.l7.pulse.e_mode import run_ledger

HERE = Path(__file__).resolve().parent
ACCOUNT = 300_000.0


def table_stats(span: str, source: str, M: int, H: int, q: float, *, want_rows: bool = False):
    S = R._span(span)
    df_l, _, held = run_ledger(span, source, M, H, q, record_hold=True)
    nav = {pd.Timestamp(x).date(): float(v) for x, v in zip(df_l["date"], df_l["nav"])}
    syms = list(S["sid"])
    d2i = {d.date(): i for i, d in enumerate(S["dates"])}
    close, fac = S["a"]["close"], S["a"]["factor"]
    days = sorted(held)
    tot_v = tab_v = 0.0
    n_pos = n_tab = n_sold = n_prev = 0
    rows = []
    by_year: dict = {}
    for k in range(1, len(days)):
        d0, d1 = days[k - 1], days[k]
        if d1 < R.SCORE_START[span]:
            continue
        i = d2i[d1]
        prev, cur = held[d0], held[d1]
        n_prev += len(prev)
        n_sold += sum(1 for s in prev if s not in cur)
        y = by_year.setdefault(d1.year, [0.0, 0.0])
        for s, qty in cur.items():
            px = float(close[i, s])
            f = float(fac[i, s])
            if not (np.isfinite(px) and np.isfinite(f)):
                continue
            raw = qty * f
            v = raw * px
            tot_v += v
            n_pos += 1
            y[0] += v
            if s in prev and px <= 100.0 and raw >= 100:
                tab_v += v
                n_tab += 1
                y[1] += v
                if want_rows:
                    scale = ACCOUNT / nav[d0] if nav.get(d0) else np.nan
                    q_acct = float(np.floor(raw * scale / 100.0) * 100.0) if np.isfinite(scale) else 0.0
                    if q_acct >= 100:
                        rows.append((d1, syms[s], q_acct, px, raw))
    st = {"span": span, "source": source, "M": M, "H": H, "q": q, "table_value_share": tab_v / tot_v if tot_v else np.nan,
          "table_count_share": n_tab / n_pos if n_pos else np.nan, "sold_at_open_share": n_sold / n_prev if n_prev else np.nan,
          "by_year_value_share": {str(k): (v[1] / v[0] if v[0] else None) for k, v in sorted(by_year.items())}}
    return st, rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE / "out_holdings")
    ap.add_argument("--pack-dir", type=Path, default=R.CACHE)
    ap.add_argument("--holdings-ledgers", default="L1_orig:30:5:0.3", help="ledgers whose daily T-able holdings are written")
    a = ap.parse_args(argv)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    R._init(str(a.pack_dir))
    want = {tuple(x.split(":")) for x in a.holdings_ledgers.split(",")}
    t0 = time.time()
    stats = []
    for span, src, M, H in itertools.product(("discovery", "replication"), ("L1_orig", "L_V1"), (10, 20, 30, 50), (1, 3, 5, 10)):
        key = (src, str(M), str(H), "0.3")
        st, rows = table_stats(span, src, M, H, 0.3, want_rows=key in want)
        stats.append(st)
        if rows:
            pl.DataFrame(rows, schema=["date", "symbol", "qty", "price", "qty_ledger_raw"], orient="row").write_parquet(
                a.out_dir / f"holdings_{src}_M{M}_H{H}_q0.3_{span}.parquet")
    pl.DataFrame([{k: v for k, v in s.items() if k != "by_year_value_share"} for s in stats]).write_parquet(a.out_dir / "table_share.parquet")
    (a.out_dir / "table_share.json").write_text(json.dumps(stats, indent=1, default=str), encoding="utf-8")
    print(f"[holdings] {len(stats)} ledgers in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
