"""E072 Block G runner (L8 / Opus). Pass 1 per cache month -> pass 2 over the panel -> yearly parquet outputs.

Usage: python -m research_reframe.l7.daytoken.blockg_opus.run [--start 2011-01 --end 2024-12 --out-dir ...]
Single process (polars <= 12 threads), <= 12 GB, <= 2024-12-31, refuses the trading-day 15:00-16:30 window.
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "12")
os.environ.setdefault("OMP_NUM_THREADS", "12")

import argparse
import datetime as dt
import gc
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from research_reframe.common.config import MAX_ALLOWED_DATE, assert_max_date_le_2024
from research_reframe.common.resources import check_memory_headroom, tree_rss_gib
from research_reframe.l7.daytoken.blockg_opus.features import (
    ANOMALY_EXEMPT,
    DAILY_IDS,
    M20_IDS,
    col,
    month_frame,
)
from research_reframe.l7.daytoken.cache_api import iter_months

HERE = Path(__file__).resolve().parent
WIN, MINP = 20, 10
BETA_COLS = ["b_n", "b_sx", "b_sy", "b_sxx", "b_sxy"]


def _nan_to_null(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    return df.with_columns([pl.col(c).fill_nan(None) for c in cols])


def panel_pass2(p: pl.DataFrame) -> pl.DataFrame:
    """Pass 2 on a (symbol, date)-sorted pass-1 panel. Every rolling window is per symbol over its own cache rows
    (trading days present in the cache), trailing and including t; nothing after t is read (append-invariant)."""
    p = p.sort(["symbol", "date"])
    daily = [col(g) for g in DAILY_IDS if col(g) in p.columns]  # G30 is created below (pass 2)
    p = _nan_to_null(p, daily + ["v930", "R47", "vr_daily"])
    an = pl.col("anomaly_any")
    # anomaly masking of daily values (exempt: G25, G29, G43, G44) and of the 20-day-stat inputs
    p = p.with_columns(
        [pl.when(an).then(None).otherwise(pl.col(col(g))).alias(col(g)) for g in DAILY_IDS if g not in ANOMALY_EXEMPT and col(g) in p.columns]
        + [pl.when(an).then(None).otherwise(pl.col(c)).alias(c) for c in ("R47", "vr_daily")]
        + [pl.when(an).then(0.0).otherwise(pl.col(c)).alias(c) for c in BETA_COLS]
    )
    s = "symbol"
    # G30: auction volume vs median of the previous 5 trading days (t excluded), >= 3 samples.
    # Zero auction volume IS a sample (architect 2026-12-11, spec-literal); log undefined -> NaN when v930_t <= 0 or median <= 0.
    p = p.with_columns(pl.col("v930").shift(1).rolling_median(window_size=5, min_samples=3).over(s).alias("_v930_med5"))
    ok30 = (pl.col("v930") > 0) & (pl.col("_v930_med5") > 0) & ~an
    p = p.with_columns(pl.when(ok30).then((pl.col("v930") / pl.col("_v930_med5")).log()).otherwise(None).alias(col("G30")))
    # 20-day means of daily values (>= 10 valid)
    p = p.with_columns([pl.col(col(g)).rolling_mean(window_size=WIN, min_samples=MINP).over(s).alias(f"{col(g)}_m20") for g in M20_IDS])
    # G38: 20d Pearson corr of overnight gap (G05) and intraday R47, pairwise-complete, >= 10 pairs
    x, y = pl.col(col("G05")), pl.col("R47")
    ok = x.is_not_null() & y.is_not_null()
    xs, ys = pl.when(ok).then(x).otherwise(0.0), pl.when(ok).then(y).otherwise(0.0)
    rs = lambda e: e.rolling_sum(window_size=WIN, min_samples=1).over(s)  # noqa: E731
    p = p.with_columns(rs(ok.cast(pl.Float64)).alias("_cn"), rs(xs).alias("_cx"), rs(ys).alias("_cy"), rs(xs * ys).alias("_cxy"),
                       rs(xs * xs).alias("_cxx"), rs(ys * ys).alias("_cyy"))
    num = pl.col("_cn") * pl.col("_cxy") - pl.col("_cx") * pl.col("_cy")
    dx = pl.col("_cn") * pl.col("_cxx") - pl.col("_cx") ** 2
    dy = pl.col("_cn") * pl.col("_cyy") - pl.col("_cy") ** 2
    p = p.with_columns(pl.when((pl.col("_cn") >= MINP) & (dx > 0) & (dy > 0)).then(num / (dx * dy).sqrt()).otherwise(None).alias(col("G38")))
    # G39: 20-day x 48-block OLS slope (with intercept) of stock rb on market block rb; >= 10 valid days
    p = p.with_columns([rs(pl.col(c)).alias(f"_r{c}") for c in BETA_COLS] + [rs((pl.col("b_n") > 0).cast(pl.Float64)).alias("_bdays")])
    bn, bx, by, bxx, bxy = (pl.col(f"_r{c}") for c in BETA_COLS)
    bden = bn * bxx - bx**2
    p = p.with_columns(pl.when((pl.col("_bdays") >= MINP) & (bden > 0)).then((bn * bxy - bx * by) / bden).otherwise(None).alias(col("G39")))
    # G40-G42
    p = p.with_columns(
        pl.col("vr_daily").rolling_mean(window_size=WIN, min_samples=MINP).over(s).alias(col("G40")),
        pl.col(col("G10")).rolling_std(window_size=WIN, min_samples=MINP).over(s).alias(col("G41")),
        pl.col(col("G04")).rolling_std(window_size=WIN, min_samples=MINP).over(s).alias(col("G42")),
    )
    return p.drop([c for c in p.columns if c.startswith("_")])


def feature_columns(p: pl.DataFrame) -> list[str]:
    return [c for c in p.columns if c.startswith("G")]


def cross_sectional_rank(p: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    """Per date within meta_eligible rows: average rank -> (r - 1) / (n - 1) - 0.5 in [-0.5, 0.5] (n = non-null
    count; n == 1 -> 0). G31 / G32 (and their _m20) are ranked within (date, post_close_auction) groups."""
    elig = pl.col("meta_eligible")
    exprs = []
    for c in cols:
        grp = ["date", "post_close_auction"] if c.startswith(("G31_", "G32_")) else ["date"]
        v = pl.when(elig).then(pl.col(c)).otherwise(None)
        r = v.rank("average").over(grp)
        n = v.count().over(grp)
        exprs.append(pl.when(n > 1).then((r - 1.0) / (n - 1.0) - 0.5).when(n == 1).then(0.0).otherwise(None).alias(c))
    return p.with_columns(exprs)


LOOKBACK_ROWS = 25  # >= every window used in pass 2 (20-row rolls; G30 = shift 1 + 5)


def pass2_streaming(year_frames):
    """Yield (year, pass-2 frame restricted to that year) from an iterable of (year, pass-1 frame), carrying each
    symbol's last LOOKBACK_ROWS pass-1 rows across years. Identical to running `panel_pass2` on the whole panel
    (unit-tested), but memory scales with one year instead of the full history."""
    carry = None
    for y, fy in year_frames:
        p_in = fy if carry is None else pl.concat([carry, fy], how="vertical_relaxed")
        out = panel_pass2(p_in).filter(pl.col("date").dt.year() == y)
        carry = p_in.sort(["symbol", "date"]).group_by("symbol", maintain_order=True).tail(LOOKBACK_ROWS)
        yield y, out


def _year_frames(start: str, end: str, stats: dict):
    cur_y, frames = None, []
    for ms in iter_months(start, end):
        if cur_y is not None and ms.year != cur_y:
            yield cur_y, pl.concat(frames, how="vertical")
            frames = []
        cur_y = ms.year
        t1 = time.time()
        fr = month_frame(ms)
        num = [c for c, dtp in fr.schema.items() if dtp == pl.Float64 and c not in ("b_sx", "b_sy", "b_sxx", "b_sxy")]
        frames.append(fr.with_columns([pl.col(c).cast(pl.Float32) for c in num]))
        stats["peak"] = max(stats["peak"], tree_rss_gib())
        print(f"[blockg] {ms.year}-{ms.month:02d} rows={fr.height:,} {time.time() - t1:.1f}s rss={tree_rss_gib():.2f}", flush=True)
        del fr, ms
        gc.collect()
        check_memory_headroom("blockg_pass1", max_tree_rss_gib=stats["max_rss"], min_free_ram_gib=3.0)
    if frames:
        yield cur_y, pl.concat(frames, how="vertical")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2011-01-01")
    ap.add_argument("--end", default="2024-12-31")
    ap.add_argument("--out-dir", type=Path, default=HERE / "out")
    ap.add_argument("--max-rss-gib", type=float, default=12.0, help="abort if process RSS exceeds this (local smoke: 4)")
    a = ap.parse_args(argv)
    now = dt.datetime.now()
    if now.weekday() < 5 and dt.time(15, 0) <= now.time() <= dt.time(16, 30):
        raise SystemExit("trading-day 15:00-16:30 window: not starting")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    stats = {"peak": 0.0, "max_rss": a.max_rss_gib}
    summary: dict = {"years": {}}
    keep = ["symbol", "date"]
    feats: list[str] = []
    n_rows = 0
    for y, p in pass2_streaming(_year_frames(a.start, a.end, stats)):
        assert_max_date_le_2024(p, f"blockg_{y}")
        feats = feature_columns(p)
        p = p.filter(pl.col("in_meta"))
        ranked = cross_sectional_rank(p, feats)
        stats["peak"] = max(stats["peak"], tree_rss_gib())
        raw_y = p.select(keep + ["meta_eligible", "anomaly_any", "post_close_auction"] + feats)
        raw_y.write_parquet(a.out_dir / f"blockg_raw_{y}.parquet")
        ranked.select(keep + feats).write_parquet(a.out_dir / f"blockg_{y}.parquet")
        e = raw_y.filter(pl.col("meta_eligible"))
        summary["years"][str(y)] = {
            "rows": raw_y.height, "eligible_rows": e.height,
            "nan_rate": {c: round(float(e[c].fill_nan(None).null_count() / max(e.height, 1)), 4) for c in feats},
            "mean": {c: (None if e[c].fill_nan(None).drop_nulls().len() == 0 else round(float(e[c].fill_nan(None).mean()), 6)) for c in feats},
            "std": {c: (None if e[c].fill_nan(None).drop_nulls().len() < 2 else round(float(e[c].fill_nan(None).std()), 6)) for c in feats},
        }
        n_rows += raw_y.height
        print(f"[blockg] year {y} written rows={raw_y.height:,} rss={tree_rss_gib():.2f}", flush=True)
        del p, ranked, raw_y, e
        gc.collect()
    summary.update({"elapsed_s": round(time.time() - t0, 1), "peak_rss_gib": round(stats["peak"], 2), "n_features": len(feats),
                    "features": feats, "rows_in_meta": n_rows, "max_date": str(MAX_ALLOWED_DATE),
                    "range": [a.start, a.end]})
    (a.out_dir / "blockg_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"[blockg] done {summary['elapsed_s']}s peak={summary['peak_rss_gib']} GiB", flush=True)


if __name__ == "__main__":
    # machine-wide heavy-job lock + commit gate (tools/ops/heavy_lock.py, rule 2026-12-11)
    from tools.ops.heavy_lock import heavy_job

    with heavy_job("E072_blockg_opus", session=os.environ.get("QUANT_SESSION"), job=os.environ.get("QUANT_JOB")):
        main()
