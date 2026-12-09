"""Build compact local minute cache for L7 INTRAT (I069 / E058) from explicit 2011–2024 1-min files.

STRICT GUARANTEES:
- NEVER globs minute directories: uses an explicit allow-list for years 2011..2024 only
  (`data_quark/minute/{2011..2020}.parquet` + root `{2021..2024}.parquet`).
- Hard date cap `<= 2024-12-31` asserted on every year and final output; Discovery cache
  `intrat_2011_2021.parquet` separately asserts `<= 2021-12-31`.
- Drops the `09:30` opening-auction bar (`mod == 570`) uniformly in every year from all features,
  VWAPs, and intraday path statistics; uses official panel `open` for gap and 30-min anchor.
- Computes zero IC, PnL, or performance numbers anywhere in this script.
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "8")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import datetime as dt
import gc
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from research_reframe.common.data import is_b_share_expr, is_bse_expr
from research_reframe.common.exec_v2 import (
    BSE_LAUNCH_DATE,
    CHINEXT_20PCT_DATE,
    MAIN_REG_IPO_DATE,
)
from research_reframe.common.paths import quant_root
from research_reframe.l7.histx.data_histx import _add_causal_st_and_ipo
from research_reframe.l7.intrat.rules import (
    ALLOWED_MINUTE_YEARS,
    DISCOVERY_MAX_DATE,
    LIMIT_EPS,
    MAX_INTRAT_DATE,
    assert_date_le,
)

RV_SCALES: tuple[int, ...] = (2, 4, 8, 16, 32, 64)
RV_FILTER_COLS: tuple[str, ...] = tuple(
    f"rv_{kind}{k}_prev" for k in RV_SCALES for kind in ("ema", "diff", "z")
)


def explicit_minute_file_map(root: Path) -> dict[int, Path]:
    """Return the explicit allow-list of 2011..2024 1-minute parquet files. NEVER globs."""
    out: dict[int, Path] = {}
    for yr in ALLOWED_MINUTE_YEARS:
        if yr <= 2020:
            p = root / "data_quark" / "minute" / f"{yr}.parquet"
        else:
            p = root / f"{yr}.parquet"
        if not p.exists():
            raise FileNotFoundError(f"Missing explicit minute file for {yr}: {p}")
        out[yr] = p
    return out


def _resolve_panel_20_24(root: Path) -> Path:
    cache_dir = root / "research_reframe" / "data" / "cache"
    cands: list[tuple[float, Path]] = []
    if cache_dir.exists():
        for meta_p in sorted(cache_dir.glob("panel_trunc_2024-12-31_*.meta.json")):
            try:
                m = json.loads(meta_p.read_text(encoding="utf-8"))
                if m.get("schema_version") == "common_trunc_panel_v2_no_prebse":
                    pq = meta_p.with_name(meta_p.name.replace(".meta.json", ".parquet"))
                    if pq.exists():
                        cands.append((pq.stat().st_mtime, pq))
            except Exception:
                continue
    if cands:
        cands.sort(key=lambda x: -x[0])
        return cands[0][1]
    p = cache_dir / "panel_trunc_2024-12-31_2f47f427f8ef.parquet"
    if not p.exists():
        raise FileNotFoundError(f"Missing panel_trunc_2024-12-31 parquet in {cache_dir}")
    return p


def _add_vectorized_statutory_limits(df: pl.DataFrame) -> pl.DataFrame:
    """Vectorized exact mirror of `common.exec_v2.statutory_limit_price` (verified in unit tests)."""
    board_expr = (
        pl.when(is_bse_expr("symbol"))
        .then(pl.lit(3, dtype=pl.Int8))
        .when(pl.col("symbol").str.starts_with("688") | pl.col("symbol").str.starts_with("689"))
        .then(pl.lit(2, dtype=pl.Int8))
        .when(
            pl.col("symbol").str.starts_with("300")
            | pl.col("symbol").str.starts_with("301")
            | pl.col("symbol").str.starts_with("302")
        )
        .then(pl.lit(1, dtype=pl.Int8))
        .otherwise(pl.lit(0, dtype=pl.Int8))
    )
    df = df.with_columns(board_expr.alias("board_id"))

    age = pl.col("ipo_age_days").cast(pl.Int32)
    pre20 = pl.col("ipo_pre_2020").fill_null(True)
    d = pl.col("date")
    b = pl.col("board_id")

    uncapped = (
        (~pre20)
        & pl.col("ipo_age_days").is_finite()
        & (age >= 0)
        & (
            ((b == 3) & (age == 0))
            | ((b == 2) & (age < 5))
            | ((b == 1) & pl.when(d >= pl.lit(CHINEXT_20PCT_DATE)).then(age < 5).otherwise(age == 0))
            | ((b == 0) & pl.when(d >= pl.lit(MAIN_REG_IPO_DATE)).then(age < 5).otherwise(age == 0))
        )
    )
    rate = (
        pl.when(uncapped)
        .then(None)
        .when(b == 3)
        .then(pl.when(d < pl.lit(BSE_LAUNCH_DATE)).then(None).otherwise(pl.lit(0.30)))
        .when(b == 2)
        .then(pl.lit(0.20))
        .when(b == 1)
        .then(pl.when(d >= pl.lit(CHINEXT_20PCT_DATE)).then(pl.lit(0.20)).otherwise(pl.lit(0.10)))
        .otherwise(pl.when(pl.col("st_proxy_prev").fill_null(False)).then(pl.lit(0.05)).otherwise(pl.lit(0.10)))
    )

    ref = pl.col("reference_close").cast(pl.Float64)
    ok_ref = ref.is_finite() & (ref > 0.0) & rate.is_not_null()
    lim_up = (
        pl.when(ok_ref)
        .then(((ref * (1.0 + rate) * 100.0 + 0.500000001).floor()) / 100.0)
        .otherwise(None)
        .cast(pl.Float32)
    )
    lim_dn = (
        pl.when(ok_ref)
        .then(((ref * (1.0 - rate) * 100.0 + 0.500000001).floor()) / 100.0)
        .otherwise(None)
        .cast(pl.Float32)
    )
    return df.with_columns(lim_up.alias("limit_up_px"), lim_dn.alias("limit_down_px"))


def build_daily_reference(root: Path) -> pl.DataFrame:
    """Build stitched 2011-01..2024-12 official daily reference with causal covariates & statutory limits."""
    t0 = time.perf_counter()
    p11_21 = root / "research_reframe" / "data" / "hist_oos" / "panel_2011_2021.parquet"
    p20_24 = _resolve_panel_20_24(root)
    pred_13_21 = root / "research_reframe" / "data" / "hist_oos" / "preds" / "L1_expanding_M_hist.parquet"
    pred_22_24 = root / "research_reframe" / "l7" / "nnopt" / "results" / "preds" / "L1_expanding_M.parquet"

    cols_common = [
        "symbol", "date", "open", "close", "amount", "bars",
        "prev_close", "factor", "vol20", "size_proxy", "suspect_action",
    ]
    d1 = (
        pl.scan_parquet(p11_21)
        .select(cols_common + ["ret1"])
        .with_columns(pl.col("date").cast(pl.Date))
        .filter(
            (pl.col("date") <= pl.lit(DISCOVERY_MAX_DATE))
            & (~is_b_share_expr("symbol"))
            & (~(is_bse_expr("symbol") & (pl.col("date") < pl.lit(BSE_LAUNCH_DATE))))
        )
        .collect(engine="streaming")
    )
    assert_date_le(d1["date"], "panel_2011_2021", cap=DISCOVERY_MAX_DATE)

    d2 = (
        pl.scan_parquet(p20_24)
        .select(cols_common + ["ret1"])
        .with_columns(pl.col("date").cast(pl.Date))
        .filter(
            (pl.col("date") > pl.lit(DISCOVERY_MAX_DATE))
            & (pl.col("date") <= pl.lit(MAX_INTRAT_DATE))
            & (~is_b_share_expr("symbol"))
            & (~(is_bse_expr("symbol") & (pl.col("date") < pl.lit(BSE_LAUNCH_DATE))))
        )
        .collect(engine="streaming")
    )
    assert_date_le(d2["date"], "panel_2022_2024", cap=MAX_INTRAT_DATE)

    # Harmonize dtypes before vertical concat
    def _cast_daily(df: pl.DataFrame) -> pl.DataFrame:
        return df.select(
            pl.col("symbol").cast(pl.Utf8),
            pl.col("date").cast(pl.Date),
            pl.col("open").cast(pl.Float32),
            pl.col("close").cast(pl.Float32),
            pl.col("amount").cast(pl.Float32),
            pl.col("bars").cast(pl.Int32),
            pl.col("prev_close").cast(pl.Float32),
            pl.col("factor").cast(pl.Float32),
            pl.col("vol20").cast(pl.Float32),
            pl.col("size_proxy").cast(pl.Float32),
            pl.col("suspect_action").fill_null(False).cast(pl.Boolean),
            pl.col("ret1").cast(pl.Float32),
        )

    daily = pl.concat([_cast_daily(d1), _cast_daily(d2)], how="vertical").sort(["symbol", "date"])
    del d1, d2
    gc.collect()
    assert_date_le(daily["date"], "stitched_daily_2011_2024", cap=MAX_INTRAT_DATE)

    # Add causal ST proxy & IPO age over full 2011..2024 history
    daily = _add_causal_st_and_ipo(daily)
    daily = daily.sort(["symbol", "date"]).with_columns(
        ((pl.col("bars") >= 200) & (pl.col("amount") > 0.0)).fill_null(False).alias("eligible_day"),
        ((pl.col("amount") > 0.0) & (~pl.col("suspect_action"))).fill_null(False).alias("is_tradable"),
        (
            pl.col("prev_close").cast(pl.Float64)
            * pl.col("factor").shift(1).over("symbol").cast(pl.Float64)
            / pl.col("factor").cast(pl.Float64)
        )
        .cast(pl.Float32)
        .alias("reference_close"),
        pl.col("vol20").shift(1).over("symbol").cast(pl.Float32).alias("vol20_prev"),
        pl.col("size_proxy").shift(1).over("symbol").cast(pl.Float32).alias("size_proxy_prev"),
        pl.col("close").shift(1).over("symbol").cast(pl.Float32).alias("close_prev"),
        pl.col("st_proxy").shift(1).over("symbol").fill_null(False).cast(pl.Boolean).alias("st_proxy_prev"),
    ).with_columns(
        pl.col("eligible_day").shift(1).over("symbol").fill_null(False).cast(pl.Boolean).alias("eligible_prev"),
    )

    # Attach strictly lagged d-1 L1 cross-sectional percentile rank (zero labels touched!)
    p_frames: list[pl.DataFrame] = []
    if pred_13_21.exists():
        p1 = (
            pl.scan_parquet(pred_13_21)
            .select(pl.col("symbol").cast(pl.Utf8), pl.col("date").cast(pl.Date), pl.col("prediction").cast(pl.Float64))
            .filter((pl.col("date") <= pl.lit(DISCOVERY_MAX_DATE)) & pl.col("prediction").is_finite())
            .collect(engine="streaming")
        )
        assert_date_le(p1["date"], "L1_preds_13_21", cap=DISCOVERY_MAX_DATE)
        p_frames.append(p1)
    if pred_22_24.exists():
        p2 = (
            pl.scan_parquet(pred_22_24)
            .select(pl.col("symbol").cast(pl.Utf8), pl.col("date").cast(pl.Date), pl.col("prediction").cast(pl.Float64))
            .filter(
                (pl.col("date") > pl.lit(DISCOVERY_MAX_DATE))
                & (pl.col("date") <= pl.lit(MAX_INTRAT_DATE))
                & pl.col("prediction").is_finite()
            )
            .collect(engine="streaming")
        )
        assert_date_le(p2["date"], "L1_preds_22_24", cap=MAX_INTRAT_DATE)
        p_frames.append(p2)

    if p_frames:
        preds = pl.concat(p_frames, how="vertical").unique(subset=["symbol", "date"], keep="last")
        preds = preds.with_columns(
            ((pl.col("prediction").rank(method="average").over("date") - 0.5) / pl.len().over("date"))
            .cast(pl.Float32)
            .alias("_l1_rank_same_day")
        ).select("symbol", "date", "_l1_rank_same_day")
        daily = (
            daily.join(preds, on=["symbol", "date"], how="left")
            .sort(["symbol", "date"])
            .with_columns(pl.col("_l1_rank_same_day").shift(1).over("symbol").alias("l1_rank_prev"))
            .drop("_l1_rank_same_day")
        )
    else:
        daily = daily.with_columns(pl.lit(None, dtype=pl.Float32).alias("l1_rank_prev"))

    daily = _add_vectorized_statutory_limits(daily)
    daily = daily.rename({"open": "official_open", "close": "close_daily", "amount": "amount_daily"}).select(
        "date",
        "symbol",
        "official_open",
        "prev_close",
        "reference_close",
        "factor",
        "close_daily",
        "amount_daily",
        "is_tradable",
        "eligible_day",
        "eligible_prev",
        "vol20_prev",
        "size_proxy_prev",
        "close_prev",
        "st_proxy_prev",
        "ipo_age_days",
        "ipo_pre_2020",
        "board_id",
        "limit_up_px",
        "limit_down_px",
        "l1_rank_prev",
    )
    print(
        f"[daily_ref] Built {len(daily):,} rows ({daily['date'].min()}..{daily['date'].max()}) "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return daily


def _vwap_expr(amt_expr: pl.Expr, vol_expr: pl.Expr, alias: str) -> pl.Expr:
    return (
        pl.when(vol_expr > 0.0)
        .then(amt_expr / vol_expr)
        .otherwise(None)
        .cast(pl.Float32)
        .alias(alias)
    )


def _extract_month_chunk(
    minute_path: Path,
    year: int,
    month: int,
    daily_month: pl.DataFrame,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Stream one calendar month of 1-minute bars via `ts` predicate pushdown (< 1 GB peak RAM)."""
    yr_end = min(dt.date(year, 12, 31), MAX_INTRAT_DATE)
    ny, nm = (year + 1, 1) if month == 12 else (year, month + 1)
    lo_dt = dt.datetime(year, month, 1, tzinfo=dt.timezone.utc) - dt.timedelta(hours=8)
    hi_dt = dt.datetime(ny, nm, 1, tzinfo=dt.timezone.utc) - dt.timedelta(hours=8)
    lo_ms = int(lo_dt.timestamp() * 1000)
    hi_ms = int(hi_dt.timestamp() * 1000)

    raw = (
        pl.scan_parquet(minute_path)
        .select("ts", "symbol", "open", "high", "low", "close", "volume", "amount")
        .filter((pl.col("ts") >= lo_ms) & (pl.col("ts") < hi_ms))
        .filter((pl.col("open") > 0.0) & (pl.col("low") > 0.0) & (pl.col("volume") >= 0.0))
        .with_columns(pl.from_epoch(pl.col("ts"), time_unit="ms").dt.offset_by("8h").alias("_dt_cn"))
        .with_columns(
            pl.col("_dt_cn").dt.date().alias("date"),
            (
                pl.col("_dt_cn").dt.hour().cast(pl.Int32) * 60
                + pl.col("_dt_cn").dt.minute().cast(pl.Int32)
            ).alias("mod"),
        )
        .filter(
            (pl.col("date") >= pl.lit(dt.date(year, month, 1)))
            & (pl.col("date") <= pl.lit(yr_end))
            & (pl.col("mod") >= 570)
            & (pl.col("mod") <= 900)
        )
        .select(
            "date",
            "symbol",
            pl.col("mod").cast(pl.Int16),
            pl.col("open").cast(pl.Float32),
            pl.col("high").cast(pl.Float32),
            pl.col("low").cast(pl.Float32),
            pl.col("close").cast(pl.Float32),
            pl.col("volume").cast(pl.Float32),
            pl.col("amount").cast(pl.Float32),
        )
        .collect(engine="streaming")
    )
    if len(raw) == 0:
        return daily_month, {"min_mod": 999, "max_mod": 0, "n_lunch": 0, "n930_eq": 0, "n930_tot": 0}
    assert_date_le(raw["date"], f"minute_{year}_{month:02d}", cap=yr_end)

    raw = raw.unique(subset=["date", "symbol", "mod"], keep="last").sort(["date", "symbol", "mod"])
    n_lunch = int(raw.filter((pl.col("mod") > 690) & (pl.col("mod") <= 780)).height)
    assert n_lunch == 0, f"[{year}-{month:02d}] Found {n_lunch} illegal bars in 11:31..13:00!"
    min_mod = int(raw["mod"].min())
    max_mod = int(raw["mod"].max())
    assert min_mod >= 570 and max_mod <= 900

    b930 = (
        raw.filter(pl.col("mod") == 570)
        .select("date", "symbol", pl.col("open").alias("_o930"))
        .join(daily_month.select("date", "symbol", "official_open", "is_tradable"), on=["date", "symbol"], how="inner")
        .filter(pl.col("is_tradable") & pl.col("official_open").is_finite())
    )
    n930_tot = int(len(b930))
    n930_eq = int(b930.select(((pl.col("_o930") - pl.col("official_open")).abs() < 0.0051).sum()).item()) if n930_tot > 0 else 0
    del b930

    # DROP 09:30 auction bar uniformly in EVERY month/year (L7_INTRAT_SYNTHESIS_v0.2 §0)
    ref_join = daily_month.select("date", "symbol", "official_open", "limit_up_px", "limit_down_px")
    bars = raw.filter(pl.col("mod") >= 571).join(ref_join, on=["date", "symbol"], how="inner")
    del raw
    gc.collect()

    bars = bars.with_columns(
        (pl.col("volume") > 0.0).alias("_pos"),
        (
            pl.when(pl.col("limit_up_px").is_finite())
            .then(pl.col("close") >= (pl.col("limit_up_px") - LIMIT_EPS))
            .otherwise(False)
        ).alias("_at_lu"),
        (
            pl.when(pl.col("limit_down_px").is_finite())
            .then(pl.col("close") <= (pl.col("limit_down_px") + LIMIT_EPS))
            .otherwise(False)
        ).alias("_at_ld"),
        (
            (pl.col("close") / pl.col("close").shift(1).over(["date", "symbol"]) - 1.0)
            .fill_null(pl.col("close") / pl.col("official_open") - 1.0)
        )
        .cast(pl.Float32)
        .alias("_mr"),
    )

    pos = pl.col("_pos")
    m = pl.col("mod")
    w_0945 = m.is_between(571, 585)
    w_0947 = m.is_between(587, 591)
    w_1000 = m.is_between(571, 600)
    w_1002 = m.is_between(602, 606)
    w_1030 = m.is_between(571, 630)
    w_1032 = m.is_between(632, 636)
    w_1451 = m.is_between(891, 895)
    w_1456 = m.is_between(896, 900)
    w_p1007 = m.is_between(607, 890)
    w_p0952 = m.is_between(592, 890)
    w_p1037 = m.is_between(637, 890)
    w_aft10 = m.is_between(601, 900)

    agg = (
        bars.group_by(["date", "symbol"], maintain_order=True)
        .agg(
            pl.col("_mr").pow(2).sum().sqrt().cast(pl.Float32).alias("rv_day"),
            pos.sum().cast(pl.Int16).alias("n_vol_bars_day"),
            pl.col("close").filter(w_1000 & pos).last().cast(pl.Float32).alias("close_1000"),
            pl.col("high").filter(w_1000 & pos).max().cast(pl.Float32).alias("high_0931_1000"),
            pl.col("low").filter(w_1000 & pos).min().cast(pl.Float32).alias("low_0931_1000"),
            pl.col("amount").filter(w_1000 & pos).sum().cast(pl.Float64).alias("_amt_1000"),
            pl.col("volume").filter(w_1000 & pos).sum().cast(pl.Float64).alias("_vol_1000"),
            (w_1000 & pos).sum().cast(pl.Int16).alias("n_bars_0931_1000"),
            pl.col("_at_lu").filter(w_1000 & pos).any().fill_null(False).alias("touched_lu_by_1000"),
            pl.col("amount").filter(w_1002 & pos).sum().cast(pl.Float64).alias("_amt_1002"),
            pl.col("volume").filter(w_1002 & pos).sum().cast(pl.Float64).alias("_vol_1002"),
            pl.col("open").filter(w_1002 & pos).first().cast(pl.Float32).alias("open_1002"),
            pl.col("close").filter(w_1002 & pos).min().cast(pl.Float32).alias("min_close_1002_1006"),
            pl.col("close").filter(w_1002 & pos).max().cast(pl.Float32).alias("max_close_1002_1006"),
            pl.col("low").filter(w_1002 & pos).min().cast(pl.Float32).alias("min_low_1002_1006"),
            pl.col("high").filter(w_1002 & pos).max().cast(pl.Float32).alias("max_high_1002_1006"),
            (w_1002 & pos).sum().cast(pl.Int16).alias("n_bars_1002_1006"),
            pl.col("amount").filter(w_1451 & pos).sum().cast(pl.Float64).alias("_amt_1451"),
            pl.col("volume").filter(w_1451 & pos).sum().cast(pl.Float64).alias("_vol_1451"),
            pl.col("open").filter(w_1451 & pos).first().cast(pl.Float32).alias("open_1451"),
            pl.col("close").filter(w_1451 & pos).min().cast(pl.Float32).alias("min_close_1451_1455"),
            pl.col("close").filter(w_1451 & pos).max().cast(pl.Float32).alias("max_close_1451_1455"),
            pl.col("low").filter(w_1451 & pos).min().cast(pl.Float32).alias("min_low_1451_1455"),
            pl.col("high").filter(w_1451 & pos).max().cast(pl.Float32).alias("max_high_1451_1455"),
            (w_1451 & pos).sum().cast(pl.Int16).alias("n_bars_1451_1455"),
            pl.col("amount").filter(w_1456 & pos).sum().cast(pl.Float64).alias("_amt_1456"),
            pl.col("volume").filter(w_1456 & pos).sum().cast(pl.Float64).alias("_vol_1456"),
            pl.col("close").filter(w_1456 & pos).last().cast(pl.Float32).alias("close_1500"),
            pl.col("close").filter(w_0945 & pos).last().cast(pl.Float32).alias("close_0945"),
            pl.col("high").filter(w_0945 & pos).max().cast(pl.Float32).alias("high_0931_0945"),
            pl.col("low").filter(w_0945 & pos).min().cast(pl.Float32).alias("low_0931_0945"),
            pl.col("amount").filter(w_0945 & pos).sum().cast(pl.Float64).alias("_amt_0945"),
            pl.col("volume").filter(w_0945 & pos).sum().cast(pl.Float64).alias("_vol_0945"),
            pl.col("amount").filter(w_0947 & pos).sum().cast(pl.Float64).alias("_amt_0947"),
            pl.col("volume").filter(w_0947 & pos).sum().cast(pl.Float64).alias("_vol_0947"),
            pl.col("close").filter(w_0947 & pos).min().cast(pl.Float32).alias("min_close_0947_0951"),
            pl.col("close").filter(w_0947 & pos).max().cast(pl.Float32).alias("max_close_0947_0951"),
            pl.col("close").filter(w_1030 & pos).last().cast(pl.Float32).alias("close_1030"),
            pl.col("high").filter(w_1030 & pos).max().cast(pl.Float32).alias("high_0931_1030"),
            pl.col("low").filter(w_1030 & pos).min().cast(pl.Float32).alias("low_0931_1030"),
            pl.col("amount").filter(w_1030 & pos).sum().cast(pl.Float64).alias("_amt_1030"),
            pl.col("volume").filter(w_1030 & pos).sum().cast(pl.Float64).alias("_vol_1030"),
            pl.col("amount").filter(w_1032 & pos).sum().cast(pl.Float64).alias("_amt_1032"),
            pl.col("volume").filter(w_1032 & pos).sum().cast(pl.Float64).alias("_vol_1032"),
            pl.col("close").filter(w_1032 & pos).min().cast(pl.Float32).alias("min_close_1032_1036"),
            pl.col("close").filter(w_1032 & pos).max().cast(pl.Float32).alias("max_close_1032_1036"),
            pl.col("low").filter(w_p1007 & pos & (~pl.col("_at_lu"))).min().cast(pl.Float32).alias("min_low_ex_lu_1007_1450"),
            pl.col("high").filter(w_p1007 & pos & (~pl.col("_at_ld"))).max().cast(pl.Float32).alias("max_high_ex_ld_1007_1450"),
            pl.col("low").filter(w_p0952 & pos & (~pl.col("_at_lu"))).min().cast(pl.Float32).alias("min_low_ex_lu_0952_1450"),
            pl.col("low").filter(w_p1037 & pos & (~pl.col("_at_lu"))).min().cast(pl.Float32).alias("min_low_ex_lu_1037_1450"),
            pl.col("high").filter(w_aft10 & pos).max().cast(pl.Float32).alias("high_after_1000"),
            pl.col("low").filter(w_aft10 & pos).min().cast(pl.Float32).alias("low_after_1000"),
            pl.col("mod").filter(w_aft10 & pos).get(pl.col("high").filter(w_aft10 & pos).arg_max()).cast(pl.Int16).alias("t_high_after_1000"),
            pl.col("mod").filter(w_aft10 & pos).get(pl.col("low").filter(w_aft10 & pos).arg_min()).cast(pl.Int16).alias("t_low_after_1000"),
        )
        .with_columns(
            _vwap_expr(pl.col("_amt_1000"), pl.col("_vol_1000"), "vwap_0931_1000"),
            _vwap_expr(pl.col("_amt_1002"), pl.col("_vol_1002"), "vwap_1002_1006"),
            _vwap_expr(pl.col("_amt_1451"), pl.col("_vol_1451"), "vwap_1451_1455"),
            _vwap_expr(pl.col("_amt_1456"), pl.col("_vol_1456"), "vwap_1456_1500"),
            _vwap_expr(pl.col("_amt_0945"), pl.col("_vol_0945"), "vwap_0931_0945"),
            _vwap_expr(pl.col("_amt_0947"), pl.col("_vol_0947"), "vwap_0947_0951"),
            _vwap_expr(pl.col("_amt_1030"), pl.col("_vol_1030"), "vwap_0931_1030"),
            _vwap_expr(pl.col("_amt_1032"), pl.col("_vol_1032"), "vwap_1032_1036"),
            pl.col("_amt_1000").cast(pl.Float32).alias("amt_0931_1000"),
            pl.col("_vol_1000").cast(pl.Float32).alias("vol_0931_1000"),
            pl.col("_amt_1002").cast(pl.Float32).alias("amt_1002_1006"),
            pl.col("_vol_1002").cast(pl.Float32).alias("vol_1002_1006"),
            pl.col("_amt_1451").cast(pl.Float32).alias("amt_1451_1455"),
            pl.col("_vol_1451").cast(pl.Float32).alias("vol_1451_1455"),
            pl.col("_amt_0945").cast(pl.Float32).alias("amt_0931_0945"),
            pl.col("_amt_0947").cast(pl.Float32).alias("amt_0947_0951"),
            pl.col("_vol_0947").cast(pl.Float32).alias("vol_0947_0951"),
            pl.col("_amt_1030").cast(pl.Float32).alias("amt_0931_1030"),
            pl.col("_amt_1032").cast(pl.Float32).alias("amt_1032_1036"),
            pl.col("_vol_1032").cast(pl.Float32).alias("vol_1032_1036"),
            pl.when(
                pl.col("t_high_after_1000").is_not_null()
                & pl.col("t_low_after_1000").is_not_null()
                & (pl.col("t_high_after_1000") != pl.col("t_low_after_1000"))
            )
            .then(pl.col("t_high_after_1000") < pl.col("t_low_after_1000"))
            .otherwise(None)
            .alias("high_before_low_after_1000"),
        )
        .drop(
            [
                "_amt_1000", "_vol_1000", "_amt_1002", "_vol_1002",
                "_amt_1451", "_vol_1451", "_amt_1456", "_vol_1456",
                "_amt_0945", "_vol_0945", "_amt_0947", "_vol_0947",
                "_amt_1030", "_vol_1030", "_amt_1032", "_vol_1032",
            ]
        )
    )

    key_df = agg.select("date", "symbol").with_row_index("_sd_id")
    n_sd = len(key_df)
    agg_open = (
        key_df.join(daily_month.select("date", "symbol", "official_open"), on=["date", "symbol"], how="left")
        .sort("_sd_id")["official_open"]
        .to_numpy()
        .astype(np.float64)
    )

    m_0931_1030 = (
        bars.filter(pl.col("mod").is_between(571, 630))
        .select("date", "symbol", "mod", "close", "volume")
        .join(key_df, on=["date", "symbol"], how="inner")
    )
    del bars
    gc.collect()

    sd_ids = m_0931_1030["_sd_id"].to_numpy()
    mods = m_0931_1030["mod"].to_numpy()
    cls_v = m_0931_1030["close"].to_numpy()
    vol_v = m_0931_1030["volume"].to_numpy()
    del m_0931_1030
    gc.collect()

    mask30 = mods <= 600
    c30 = np.full((n_sd, 30), np.nan, dtype=np.float32)
    v30 = np.zeros((n_sd, 30), dtype=np.float32)
    s30 = sd_ids[mask30]
    sl30 = mods[mask30] - 571
    c30[s30, sl30] = np.where(vol_v[mask30] > 0.0, cls_v[mask30], np.nan)
    v30[s30, sl30] = vol_v[mask30]

    c30_ff = np.empty((n_sd, 30), dtype=np.float64)
    prev_c = agg_open.copy()
    for j in range(30):
        cur = c30[:, j].astype(np.float64)
        ok = np.isfinite(cur) & (cur > 0.0)
        prev_c = np.where(ok, cur, prev_c)
        c30_ff[:, j] = prev_c

    mr30 = np.full((n_sd, 30), np.nan, dtype=np.float32)
    ok0 = np.isfinite(agg_open) & (agg_open > 0.0) & np.isfinite(c30_ff[:, 0])
    mr30[ok0, 0] = (c30_ff[ok0, 0] / agg_open[ok0] - 1.0).astype(np.float32)
    for j in range(1, 30):
        okj = np.isfinite(c30_ff[:, j - 1]) & (c30_ff[:, j - 1] > 0.0) & np.isfinite(c30_ff[:, j])
        mr30[okj, j] = (c30_ff[okj, j] / c30_ff[okj, j - 1] - 1.0).astype(np.float32)

    v30_sum = v30.sum(axis=1, keepdims=True)
    vs30 = np.where(v30_sum > 0.0, v30 / np.maximum(v30_sum, 1e-12), np.nan).astype(np.float32)

    mask_aft = mods > 600
    c5m = np.full((n_sd, 6), np.nan, dtype=np.float32)
    v5m = np.zeros((n_sd, 6), dtype=np.float32)
    if np.any(mask_aft):
        sa = sd_ids[mask_aft]
        ba = (mods[mask_aft] - 601) // 5
        pos_a = vol_v[mask_aft] > 0.0
        c5m[sa[pos_a], ba[pos_a]] = cls_v[mask_aft][pos_a]
        np.add.at(v5m, (sa, ba), vol_v[mask_aft])

    mr5m = np.full((n_sd, 6), np.nan, dtype=np.float32)
    prev_5 = c30_ff[:, 29].copy()
    for j in range(6):
        cur = c5m[:, j].astype(np.float64)
        ok = np.isfinite(cur) & (cur > 0.0)
        new_p = np.where(ok, cur, prev_5)
        ok_r = np.isfinite(prev_5) & (prev_5 > 0.0) & np.isfinite(new_p)
        mr5m[ok_r, j] = (new_p[ok_r] / prev_5[ok_r] - 1.0).astype(np.float32)
        prev_5 = new_p

    v60_sum = v30_sum[:, 0] + v5m.sum(axis=1)
    vs5m = np.where(v60_sum[:, None] > 0.0, v5m / np.maximum(v60_sum[:, None], 1e-12), np.nan).astype(np.float32)

    del c30, v30, c30_ff, c5m, v5m, sd_ids, mods, cls_v, vol_v
    gc.collect()

    feat_cols: list[pl.Series] = []
    for j in range(30):
        feat_cols.append(pl.Series(f"mr_{j + 1:02d}", mr30[:, j], dtype=pl.Float32))
    for j in range(30):
        feat_cols.append(pl.Series(f"vs_{j + 1:02d}", vs30[:, j], dtype=pl.Float32))
    for j in range(6):
        feat_cols.append(pl.Series(f"mr_5m_{j + 1}", mr5m[:, j], dtype=pl.Float32))
    for j in range(6):
        feat_cols.append(pl.Series(f"vs_5m_{j + 1}", vs5m[:, j], dtype=pl.Float32))

    out_m = daily_month.join(agg.with_columns(feat_cols), on=["date", "symbol"], how="left")
    del agg, key_df, mr30, vs30, mr5m, vs5m, feat_cols
    gc.collect()
    return out_m, {"min_mod": min_mod, "max_mod": max_mod, "n_lunch": n_lunch, "n930_eq": n930_eq, "n930_tot": n930_tot}


def extract_year_cache(
    year: int,
    minute_path: Path,
    daily_year: pl.DataFrame,
    out_path: Path,
) -> dict[str, Any]:
    """Stream one year's 1-minute parquet month-by-month into a compact `(date, symbol)` table."""
    assert 2011 <= year <= 2024, f"Forbidden year outside 2011..2024: {year}"
    t0 = time.perf_counter()
    yr_end = min(dt.date(year, 12, 31), MAX_INTRAT_DATE)

    month_frames: list[pl.DataFrame] = []
    min_mod_yr = 999
    max_mod_yr = 0
    n_lunch_yr = 0
    n930_eq_yr = 0
    n930_tot_yr = 0

    for mo in range(1, 13):
        dm = daily_year.filter(pl.col("date").dt.month() == mo)
        if len(dm) == 0:
            continue
        mf, info = _extract_month_chunk(minute_path, year, mo, dm)
        month_frames.append(mf)
        min_mod_yr = min(min_mod_yr, info["min_mod"])
        max_mod_yr = max(max_mod_yr, info["max_mod"])
        n_lunch_yr += info["n_lunch"]
        n930_eq_yr += info["n930_eq"]
        n930_tot_yr += info["n930_tot"]
        gc.collect()

    out_df = pl.concat(month_frames, how="vertical").sort(["date", "symbol"])
    del month_frames
    assert_date_le(out_df["date"], f"intrat_year_{year}", cap=yr_end)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_path.with_suffix(".tmp.parquet")
    out_df.write_parquet(tmp_p, compression="zstd")
    os.replace(tmp_p, out_path)

    mb = out_path.stat().st_size / (1024 * 1024)
    sec = time.perf_counter() - t0
    pct_930_eq = (n930_eq_yr / float(n930_tot_yr)) if n930_tot_yr > 0 else float("nan")
    audit = {
        "year": year,
        "source_file": str(minute_path.name),
        "rows": int(len(out_df)),
        "min_mod": min_mod_yr,
        "max_mod": max_mod_yr,
        "bars_in_1131_1300": n_lunch_yr,
        "pct_0930_eq_official_open": round(pct_930_eq, 5) if np.isfinite(pct_930_eq) else None,
        "pct_has_vwap_1002_1006": round(float(out_df["vwap_1002_1006"].is_finite().mean()), 5),
        "pct_has_vwap_1451_1455": round(float(out_df["vwap_1451_1455"].is_finite().mean()), 5),
        "size_mb": round(mb, 2),
        "sec": round(sec, 1),
    }
    print(
        f"  [{year}] rows={audit['rows']:,} | mod={min_mod_yr}..{max_mod_yr} (lunch=0) | "
        f"0930==open {audit['pct_0930_eq_official_open']:.1%} | "
        f"vwap1002 {audit['pct_has_vwap_1002_1006']:.1%} | {mb:.1f} MB | {sec:.1f}s",
        flush=True,
    )
    del out_df
    gc.collect()
    return audit


def stitch_rv_filters_and_split(
    years_dir: Path,
    out_dir: Path,
    years: list[int],
) -> dict[str, Any]:
    """Compute strictly causal 18 prior-day `rv_*` filters across 2011..2024 and write span caches."""
    t0 = time.perf_counter()
    # Read only (date, symbol, rv_day) across all years to compute the 18 multi-scale rv filters in < 150 MB RAM
    rv_parts = [
        pl.read_parquet(years_dir / f"y{yr}.parquet", columns=["date", "symbol", "rv_day"])
        for yr in years
    ]
    rv_df = pl.concat(rv_parts, how="vertical").sort(["symbol", "date"])
    del rv_parts
    assert_date_le(rv_df["date"], "rv_stitch", cap=MAX_INTRAT_DATE)

    for k in RV_SCALES:
        mean_k = pl.col("rv_day").rolling_mean(k, min_samples=k).over("symbol")
        std_k = pl.col("rv_day").rolling_std(k, min_samples=k).over("symbol")
        ema_k = pl.col("rv_day").ewm_mean(span=k, adjust=False, min_samples=k, ignore_nulls=False).over("symbol")
        fast_k = pl.col("rv_day").ewm_mean(span=max(1, k // 2), adjust=False, min_samples=k, ignore_nulls=False).over("symbol")
        rv_df = rv_df.with_columns(
            ema_k.shift(1).over("symbol").cast(pl.Float32).alias(f"rv_ema{k}_prev"),
            (fast_k - ema_k).shift(1).over("symbol").cast(pl.Float32).alias(f"rv_diff{k}_prev"),
            ((pl.col("rv_day") - mean_k) / (std_k + 1e-8)).shift(1).over("symbol").cast(pl.Float32).alias(f"rv_z{k}_prev"),
        )
    rv_df = rv_df.drop("rv_day")

    # Join the 18 causal rv_* filters back into per-year files & write two clean span parquets
    # (Also keep per-year parquets OR compact two-file layout: two span parquets are super clean!)
    span_info: dict[str, Any] = {}
    spans = [
        ("discovery_2011_2021", [y for y in years if y <= 2021], DISCOVERY_MAX_DATE, out_dir / "intrat_2011_2021.parquet"),
        ("replication_2022_2024", [y for y in years if y >= 2022], MAX_INTRAT_DATE, out_dir / "intrat_2022_2024.parquet"),
    ]
    for sp_name, sp_years, sp_cap, sp_path in spans:
        if not sp_years:
            continue
        # Join per-year to keep peak RAM low, then stream-concat via sink_parquet / concat
        tmp_enriched: list[Path] = []
        for yr in sp_years:
            yp = years_dir / f"y{yr}.parquet"
            yr_df = pl.read_parquet(yp).join(
                rv_df.filter(pl.col("date").dt.year() == yr), on=["date", "symbol"], how="left"
            ).sort(["date", "symbol"])
            assert_date_le(yr_df["date"], f"{sp_name}_{yr}", cap=sp_cap)
            ep = years_dir / f"y{yr}_enr.parquet"
            yr_df.write_parquet(ep, compression="zstd")
            tmp_enriched.append(ep)
            del yr_df
            gc.collect()

        # Stream-concat all years of this span into final parquet with zero full-span RAM spike
        tmp_out = sp_path.with_suffix(".tmp.parquet")
        pl.scan_parquet(tmp_enriched).sink_parquet(tmp_out, compression="zstd")
        os.replace(tmp_out, sp_path)

        # Verify date cap & schema on written file
        chk = pl.scan_parquet(sp_path).select(
            pl.len().alias("n"),
            pl.col("date").min().alias("dmin"),
            pl.col("date").max().alias("dmax"),
        ).collect()
        d_max = chk["dmax"][0]
        assert_date_le(d_max, sp_name, cap=sp_cap)
        mb = sp_path.stat().st_size / (1024 * 1024)
        span_info[sp_name] = {
            "path": str(sp_path.name),
            "rows": int(chk["n"][0]),
            "date_min": chk["dmin"][0].isoformat(),
            "date_max": d_max.isoformat(),
            "size_mb": round(mb, 2),
        }
        print(
            f"[stitch] {sp_name}: {span_info[sp_name]['rows']:,} rows "
            f"({span_info[sp_name]['date_min']}..{span_info[sp_name]['date_max']}), {mb:.1f} MB",
            flush=True,
        )
        for ep in tmp_enriched:
            ep.unlink(missing_ok=True)

    del rv_df
    gc.collect()
    span_info["stitch_sec"] = round(time.perf_counter() - t0, 1)
    return span_info


def main() -> None:
    ap = argparse.ArgumentParser(description="Build local 2011-2024 INTRAT minute cache (explicit list, <=2024-12-31).")
    ap.add_argument("--data-root", type=Path, default=None, help="Override QUANT_DATA_ROOT")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output cache dir (default <root>/research_reframe/l7/intrat/cache)",
    )
    ap.add_argument("--years", type=str, default=None, help="Optional subset of years e.g. '2011-2024'")
    ap.add_argument("--keep-years", action="store_true", help="Keep intermediate per-year parquets")
    args = ap.parse_args()

    t0 = time.perf_counter()
    root = Path(args.data_root) if args.data_root is not None else quant_root()
    out_dir = Path(args.out_dir) if args.out_dir is not None else (root / "research_reframe" / "l7" / "intrat" / "cache")
    years_dir = out_dir / "_years"
    out_dir.mkdir(parents=True, exist_ok=True)
    years_dir.mkdir(parents=True, exist_ok=True)

    file_map = explicit_minute_file_map(root)
    if args.years:
        if "-" in args.years:
            lo, hi = args.years.split("-", 1)
            years = list(range(int(lo), int(hi) + 1))
        else:
            years = [int(x.strip()) for x in args.years.split(",") if x.strip()]
        for y in years:
            assert y in file_map, f"Year {y} outside allowed 2011..2024"
    else:
        years = list(ALLOWED_MINUTE_YEARS)

    daily_ref = build_daily_reference(root)
    audits: list[dict[str, Any]] = []
    for yr in years:
        yp = years_dir / f"y{yr}.parquet"
        ap_meta = years_dir / f"y{yr}.audit.json"
        if yp.exists() and ap_meta.exists():
            aud = json.loads(ap_meta.read_text(encoding="utf-8"))
            print(f"  [{yr}] reusing cached year parquet ({aud['rows']:,} rows, {aud['size_mb']:.1f} MB)", flush=True)
            audits.append(aud)
            continue
        dy = daily_ref.filter(pl.col("date").dt.year() == yr)
        aud = extract_year_cache(yr, file_map[yr], dy, yp)
        ap_meta.write_text(json.dumps(aud, indent=1), encoding="utf-8")
        audits.append(aud)

    del daily_ref
    gc.collect()

    span_info = stitch_rv_filters_and_split(years_dir, out_dir, years)
    audit_payload = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "max_allowed_date": MAX_INTRAT_DATE.isoformat(),
        "years": years,
        "per_year_audit": audits,
        "spans": span_info,
        "total_elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "cache_audit.json").write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")

    if not args.keep_years and years == list(ALLOWED_MINUTE_YEARS):
        shutil.rmtree(years_dir, ignore_errors=True)

    print(
        f"[INTRAT cache] DONE in {audit_payload['total_elapsed_sec']:.1f}s -> {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
