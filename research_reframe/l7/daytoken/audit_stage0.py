"""E072 DAYTOKEN stage 0, pass 1: per-(symbol, date) 1m bar-semantics digest, 2011-01..2024-12.

Spec: `l7_design/L7_DAYTOKEN_SYNTHESIS_v0.2.md` §2 stage 0. Data-description only: no labels, no returns
of any horizon are computed. Reads 1m only through `common.load_1m` (RESEARCH_POLICY, month by month).

Output: `<out-dir>/sd_<YYYY>.parquet` (one row per symbol-day present in 1m) + `hhmm_<YYYY>.parquet`
(bar-count per hhmm per exchange per day), idempotent per year (skip if exists unless --force).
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

import polars as pl

from research_reframe.common.config import MAX_ALLOWED_DATE, RESEARCH_POLICY
from research_reframe.common.load_1m import iter_1m_months, load_1m
from research_reframe.common.resources import check_memory_headroom, tree_rss_gib

STUDY_DIR = Path(__file__).resolve().parent
AUCTION_CLOSE_HHMM = (1457, 1458, 1459)


def month_digest(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Aggregate one month of 1m bars (with `date`, `hhmm_bj`) into per-symbol-day bar-semantics columns."""
    h = pl.col("hhmm_bj")
    v = pl.col("volume")
    cont = (h != 930) & (h != 1500) & ~h.is_in(AUCTION_CLOSE_HHMM)  # 931..1456 continuous minutes

    def at(hh: int, col: str, alias: str) -> pl.Expr:
        return pl.col(col).filter(h == hh).first().alias(alias)

    sd = (
        df.group_by(["symbol", "date"])
        .agg(
            pl.len().cast(pl.Int16).alias("n_bars"),
            h.n_unique().cast(pl.Int16).alias("n_hhmm"),
            (v > 0).sum().cast(pl.Int16).alias("n_vpos"),
            ((v > 0) & cont).sum().cast(pl.Int16).alias("n_vpos_cont"),
            at(930, "open", "o930"), at(930, "high", "h930"), at(930, "low", "l930"), at(930, "close", "c930"),
            at(930, "volume", "v930"),
            at(931, "open", "o931"),
            at(1456, "close", "c1456"),
            at(1457, "volume", "v1457"), at(1458, "volume", "v1458"), at(1459, "volume", "v1459"),
            at(1500, "open", "o1500"), at(1500, "high", "h1500"), at(1500, "low", "l1500"), at(1500, "close", "c1500"),
            at(1500, "volume", "v1500"),
            pl.col("high").filter((h != 930) & (v > 0)).max().alias("hi_ex930"),
            pl.col("low").filter((h != 930) & (v > 0)).min().alias("lo_ex930"),
            v.sum().alias("vol_1m"),
            pl.col("amount").sum().alias("amt_1m"),
            h.filter((v > 0) & (h != 930)).min().alias("first_trade_hhmm"),
            h.filter((v > 0) & cont).max().alias("last_cont_trade_hhmm"),
        )
        .with_columns(pl.col(pl.Float64).exclude("vol_1m", "amt_1m").cast(pl.Float32))
    )
    exch = pl.when(pl.col("symbol").str.ends_with(".XSHG")).then(pl.lit("SH")).when(pl.col("symbol").str.ends_with(".XSHE")).then(pl.lit("SZ")).otherwise(pl.lit("OTHER"))
    hist = df.group_by([exch.alias("exch"), "date", "hhmm_bj"]).agg(pl.len().alias("n"), (v > 0).sum().alias("n_vpos"))
    return sd, hist


def run_year(year: int, out_dir: Path) -> dict:
    t0 = time.time()
    sds, hists = [], []
    peak = 0.0
    end = min(dt.date(year, 12, 31), MAX_ALLOWED_DATE)
    for y, m, _files in iter_1m_months(dt.date(year, 1, 1), end, window_policy=RESEARCH_POLICY):
        m_end = (dt.date(y + 1, 1, 1) if m == 12 else dt.date(y, m + 1, 1)) - dt.timedelta(days=1)
        df = load_1m(dt.date(y, m, 1), min(m_end, end), window_policy=RESEARCH_POLICY, add_beijing_cols=True)
        assert df["date"].max() <= MAX_ALLOWED_DATE
        sd, hist = month_digest(df)
        peak = max(peak, tree_rss_gib())
        del df
        gc.collect()
        sds.append(sd)
        hists.append(hist)
        check_memory_headroom(f"audit_{y}-{m:02d}")
    sd_y = pl.concat(sds).sort(["symbol", "date"])
    hist_y = pl.concat(hists).sort(["exch", "date", "hhmm_bj"])
    sd_y.write_parquet(out_dir / f"sd_{year}.parquet")
    hist_y.write_parquet(out_dir / f"hhmm_{year}.parquet")
    return {"year": year, "rows": sd_y.height, "elapsed_s": round(time.time() - t0, 1), "peak_rss_gib": round(peak, 2)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=STUDY_DIR / "cache" / "audit")
    ap.add_argument("--years", type=str, default="2011-2024")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    y0, y1 = (int(x) for x in a.years.split("-")) if "-" in a.years else (int(a.years), int(a.years))
    assert y1 <= MAX_ALLOWED_DATE.year
    log = []
    for y in range(y0, y1 + 1):
        if (a.out_dir / f"sd_{y}.parquet").exists() and not a.force:
            print(f"[audit] {y} exists, skip", flush=True)
            continue
        info = run_year(y, a.out_dir)
        print(f"[audit] {info}", flush=True)
        log.append(info)
    (a.out_dir / f"pass1_log_{dt.datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps(log, indent=1), encoding="utf-8")


if __name__ == "__main__":
    # machine-wide heavy-job lock + commit gate (tools/ops/heavy_lock.py, rule 2026-12-11)
    from tools.ops.heavy_lock import heavy_job

    with heavy_job("E072_audit_pass1", session=os.environ.get("QUANT_SESSION"), job=os.environ.get("QUANT_JOB")):
        main()
