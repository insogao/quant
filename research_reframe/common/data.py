"""Sealed-date-guarded data loaders with content-hashed truncated-panel caching.

Extracts and wraps the verified loaders from `l7/diag/data_loader.py` and
`data/ext_build/cleaning.py`. Every loader enforces predicate pushdown `date <= 2024-12-31`
and `assert_max_date_le_2024` BEFORE computing any forward return or summary statistic.

Cached truncated panel + recomputed labels parquet lives under:
    `D:\\quant\\research_reframe\\data\\cache\\panel_trunc_<max_date>_<hash12>.parquet`
so subsequent loads take ~0.2s instead of recomputing rolling ST proxies and labels.
"""
from __future__ import annotations

import datetime as dt
import gc
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from ..data.ext_build.cleaning import (
    HARD_CUTOFF_DATE,
    attach_sw_pit_unified,
    classify_board_expr,
    clean_raw_daily_frame,
    is_b_share_expr,
    is_bse_expr,
)
from ..l7.diag.data_loader import (
    DiagMarketData,
    build_diag_market_data,
    load_csi1000_index,
    load_daily_ew_sg0,
    load_explicit_predictions as _raw_load_explicit_predictions,
    load_minute_vwap_for_keys,
    load_truncated_panel as _compute_truncated_panel,
    trim_panel_to_work_window,
)
from .config import (
    CACHE_DIR,
    DATA_DIR,
    INDEX_DAILY_DIR,
    MAX_ALLOWED_DATE,
    PANEL_PATH,
    PANEL_START_DATE,
    SW_PIT_PATH,
    assert_max_date_le_2024,
    forbid_shadow_path,
)


def load_explicit_predictions(
    max_date: dt.date = MAX_ALLOWED_DATE,
    *,
    path: Path | str | None = None,
) -> pl.DataFrame:
    """Research prediction loader with shadow-store refusal guard (V1-CONVERGE §6)."""
    if path is not None:
        forbid_shadow_path(path)
        raise ValueError(
            "load_explicit_predictions() loads only frozen EXPLICIT_PRED_FILES; "
            f"custom path={path!r} is not supported."
        )
    if isinstance(max_date, (str, Path)):
        forbid_shadow_path(max_date)
        raise TypeError(f"max_date must be datetime.date, got {type(max_date).__name__}: {max_date!r}")
    return _raw_load_explicit_predictions(max_date=max_date)

DAILY_EXT_PATH: Path = DATA_DIR / "daily_ext_2011_2019.parquet"
MARKET_DAILY_PATH: Path = DATA_DIR / "market_daily_2011_2024.parquet"

__all__ = [
    "DAILY_EXT_PATH",
    "MARKET_DAILY_PATH",
    "is_bse_expr",
    "classify_board_expr",
    "is_b_share_expr",
    "attach_sw_pit_unified",
    "DiagMarketData",
    "panel_cache_key",
    "load_truncated_panel",
    "trim_panel_to_work_window",
    "load_explicit_predictions",
    "load_index_daily",
    "load_csi1000_index",
    "load_daily_ew_sg0",
    "compute_open_based_sg0_from_frame",
    "load_open_based_sg0_and_ew",
    "build_diag_market_data",
    "load_minute_vwap_for_keys",
]

CACHE_SCHEMA_VERSION = "common_trunc_panel_v3_n005_master_cutoff"  # v3: per-symbol pre-BSE cutoff (N005)
OPEN_SG0_SCHEMA_VERSION = "common_open_sg0_ew_v1"


def _file_fingerprint(path: Path) -> dict[str, Any]:
    """Fast content fingerprint (size + mtime_ns + first 64 KiB + last 64 KiB Parquet footer)."""
    if not path.exists():
        return {"exists": False}
    st = path.stat()
    size = st.st_size
    h = hashlib.sha256()
    with path.open("rb") as f:
        h.update(f.read(min(size, 65536)))
        if size > 65536:
            f.seek(max(0, size - 65536))
            h.update(f.read(65536))
    return {
        "exists": True,
        "size": int(size),
        "mtime_ns": int(st.st_mtime_ns),
        "edge_sha256": h.hexdigest(),
    }


def panel_cache_key(
    start_date: dt.date = PANEL_START_DATE,
    max_date: dt.date = MAX_ALLOWED_DATE,
) -> tuple[str, dict[str, Any]]:
    """Deterministic content hash for the truncated panel + recomputed labels cache."""
    assert max_date <= MAX_ALLOWED_DATE, f"Forbidden max_date > {MAX_ALLOWED_DATE}: {max_date}"
    meta = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "start_date": start_date.isoformat(),
        "max_date": max_date.isoformat(),
        "panel": _file_fingerprint(PANEL_PATH),
        "sw_pit": _file_fingerprint(SW_PIT_PATH),
    }
    digest = hashlib.sha256(json.dumps(meta, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    return digest, meta


def load_truncated_panel(
    start_date: dt.date = PANEL_START_DATE,
    max_date: dt.date = MAX_ALLOWED_DATE,
    *,
    use_cache: bool = True,
    force_rebuild: bool = False,
    include_precomputed_label_for_test: bool = False,
    columns: list[str] | None = None,
) -> pl.DataFrame:
    """Load strictly `<= max_date` panel with recomputed labels, causal ST proxy, board/BSE,
    IPO age, liquidity terciles (`size_group`), and PIT SW-L1.

    When `use_cache=True` (default) and `include_precomputed_label_for_test=False`, reads from
    (or builds atomically into) `D:\\quant\\research_reframe\\data\\cache\\panel_trunc_<max>_<hash>.parquet`
    and asserts `max(date) <= max_date` on every load.
    """
    assert max_date <= MAX_ALLOWED_DATE, f"Requested max_date {max_date} > {MAX_ALLOWED_DATE}"
    if include_precomputed_label_for_test or not use_cache:
        df = _compute_truncated_panel(
            start_date=start_date,
            max_date=max_date,
            include_precomputed_label_for_test=include_precomputed_label_for_test,
        )
        assert_max_date_le_2024(df, "truncated_panel_uncached", "date", max_date=max_date)
        return df.select(columns) if columns is not None else df

    digest, meta = panel_cache_key(start_date=start_date, max_date=max_date)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"panel_trunc_{max_date.isoformat()}_{digest}"
    cache_pq = CACHE_DIR / f"{stem}.parquet"
    cache_meta = CACHE_DIR / f"{stem}.meta.json"

    if cache_pq.exists() and cache_meta.exists() and not force_rebuild:
        stored_meta = json.loads(cache_meta.read_text(encoding="utf-8"))
        if stored_meta == meta:
            q = pl.scan_parquet(cache_pq).filter(pl.col("date") <= pl.lit(max_date))
            if columns is not None:
                need = list(dict.fromkeys(["date"] + list(columns)))
                q = q.select(need)
            df = q.collect(engine="streaming")
            assert_max_date_le_2024(df, f"cached_{stem}", "date", max_date=max_date)
            return df.select(columns) if columns is not None else df

    # Build fresh strictly from truncated source panel, verify, and persist atomically
    df = _compute_truncated_panel(
        start_date=start_date,
        max_date=max_date,
        include_precomputed_label_for_test=False,
    )
    assert_max_date_le_2024(df, f"build_{stem}", "date", max_date=max_date)

    tmp_pq = cache_pq.with_suffix(".parquet.tmp")
    df.write_parquet(tmp_pq, compression="zstd", compression_level=3)
    tmp_pq.replace(cache_pq)
    cache_meta.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")

    return df.select(columns) if columns is not None else df


def load_index_daily(
    symbol: str = "sh000852",
    max_date: dt.date = MAX_ALLOWED_DATE,
) -> pd.DataFrame:
    """Load any local index from `index_daily/source=pytdxdata` strictly `<= 2024-12-31`,
    deduped by `(symbol, date)`, with `ret_c2c` and `ret_o2o`.

    Common symbols: `sh000852` (CSI 1000), `sh000905` (CSI 500), `sh000300` (CSI 300),
    `sh000001` (SSE Composite), `sz399006` (ChiNext).
    """
    assert max_date <= MAX_ALLOWED_DATE, f"Forbidden max_date > {MAX_ALLOWED_DATE}: {max_date}"
    files: list[Path] = []
    for yd in sorted(INDEX_DAILY_DIR.glob("year=*")):
        y = int(yd.name.split("=")[1])
        if y <= max_date.year:
            files.extend(sorted(yd.rglob("*.parquet")))
    assert files, f"No index parquet files found under {INDEX_DAILY_DIR}"

    df = (
        pl.scan_parquet(files)
        .filter((pl.col("symbol") == symbol) & (pl.col("trading_date") <= pl.lit(max_date)))
        .select("symbol", pl.col("trading_date").alias("date"), "open", "high", "low", "close", "volume", "amount")
        .collect()
    )
    assert_max_date_le_2024(df, f"index_{symbol}", "date", max_date=max_date)
    df = df.sort(["symbol", "date"]).unique(subset=["symbol", "date"], keep="last").sort("date")
    pdf = df.to_pandas()
    pdf["date"] = pd.to_datetime(pdf["date"])
    pdf["ret_c2c"] = pdf["close"].pct_change()
    pdf["ret_o2o"] = pdf["open"].shift(-1) / pdf["open"] - 1.0
    return pdf


# ---------------------------------------------------------------------------
# Open-based causal sg0 & EW all-market index builder (2011-2024, strictly <= 2024-12-31)
# ---------------------------------------------------------------------------

_OPEN_CARRY_OBS: int = 25


def _load_clean_tradable_year_with_open(year: int, cal_map: pl.DataFrame) -> pl.DataFrame:
    """Load one calendar year of cleaned tradable A-share rows with BOTH `adj_open` and `adj_close`.

    Strictly `< 2025-01-01`. Suspensions / zero-amount / non-positive-open rows are excluded
    (never forward-filled or treated as zero return).
    """
    assert 2011 <= year <= 2024, f"Refusing out-of-range year {year}"
    lo = dt.date(year, 1, 1)
    hi = dt.date(year + 1, 1, 1)

    if year <= 2019:
        raw = (
            pl.scan_parquet(DAILY_EXT_PATH)
            .filter((pl.col("date") >= pl.lit(lo)) & (pl.col("date") < pl.lit(hi)))
            .select(
                "symbol",
                "date",
                "is_tradable",
                "open",
                "close",
                "adj_factor",
                "adj_close",
                "amount",
                "volume",
                "suspect_action_v2",
            )
            .collect(engine="streaming")
        )
        assert_max_date_le_2024(raw, f"daily_ext_open_{year}")
        valid = (
            pl.col("is_tradable").fill_null(False)
            & pl.col("open").is_finite()
            & (pl.col("open") > 0.0)
            & pl.col("adj_factor").is_finite()
            & (pl.col("adj_factor") > 0.0)
            & pl.col("adj_close").is_finite()
            & (pl.col("adj_close") > 0.0)
            & pl.col("amount").is_finite()
            & (pl.col("amount") > 0.0)
            & pl.col("volume").is_finite()
            & (pl.col("volume") > 0.0)
        )
        df = raw.filter(valid).select(
            pl.col("symbol").cast(pl.Utf8),
            pl.col("date").cast(pl.Date),
            (pl.col("open").cast(pl.Float64) * pl.col("adj_factor").cast(pl.Float64)).alias("adj_open"),
            pl.col("adj_close").cast(pl.Float64),
            pl.col("amount").cast(pl.Float64),
            pl.col("suspect_action_v2").fill_null(False).cast(pl.Boolean).alias("suspect"),
        )
    else:
        raw = (
            pl.scan_parquet(PANEL_PATH)
            .filter((pl.col("date") >= pl.lit(lo)) & (pl.col("date") < pl.lit(hi)))
            .select("symbol", "date", "open", "high", "low", "close", "volume", "amount", "factor", "suspect_action")
            .collect(engine="streaming")
        )
        assert_max_date_le_2024(raw, f"panel_open_{year}")
        cleaned, _ = clean_raw_daily_frame(raw, cutoff=HARD_CUTOFF_DATE)
        valid = (
            pl.col("open").is_finite()
            & (pl.col("open") > 0.0)
            & pl.col("close").is_finite()
            & (pl.col("close") > 0.0)
            & pl.col("factor").is_finite()
            & (pl.col("factor") > 0.0)
            & pl.col("amount").is_finite()
            & (pl.col("amount") > 0.0)
            & pl.col("volume").is_finite()
            & (pl.col("volume") > 0.0)
        )
        df = cleaned.filter(valid).select(
            pl.col("symbol").cast(pl.Utf8),
            pl.col("date").cast(pl.Date),
            (pl.col("open").cast(pl.Float64) * pl.col("factor").cast(pl.Float64)).alias("adj_open"),
            (pl.col("close").cast(pl.Float64) * pl.col("factor").cast(pl.Float64)).alias("adj_close"),
            pl.col("amount").cast(pl.Float64),
            pl.col("suspect_action").fill_null(False).cast(pl.Boolean).alias("suspect"),
        )

    out = df.join(cal_map, on="date", how="inner").select(
        "symbol", "date", "day_id", "adj_open", "adj_close", "amount", "suspect"
    )
    return out.sort(["symbol", "date"])


def compute_open_based_sg0_from_frame(
    tradable_df: pl.DataFrame,
    calendar_df: pl.DataFrame,
    *,
    amt_window: int = 20,
    amt_min_samples: int = 10,
    tercile_cutoff: float = 1.0 / 3.0,
) -> pl.DataFrame:
    """Pure, self-contained open-based causal sg0 & EW index builder (used in unit tests & verification).

    For every contiguous tradable stock-day `d-1 -> d` (with finite positive `adj_open[d]` and
    `adj_close[d-1], adj_close[d]`, neither day `suspect`), computes:
    - `ret_c2c = adj_close[d] / adj_close[d-1] - 1`
    - `ret_on  = adj_open[d]  / adj_close[d-1] - 1` (close[d-1] -> open[d])
    - `ret_id  = adj_close[d] / adj_open[d]    - 1` (open[d] -> close[d])

    Aggregates equal-weight daily returns across the EXACT same valid members for:
    - `sg0`: causal weekly-frozen bottom tercile by trailing 20d mean `amount` (`amt20`)
    - `ew`: all eligible tradable stocks on day `d`.
    """
    assert_max_date_le_2024(tradable_df, "open_sg0_input_tradable")
    assert_max_date_le_2024(calendar_df, "open_sg0_input_calendar")

    cal = (
        calendar_df.select(pl.col("date").cast(pl.Date), pl.col("day_id").cast(pl.Int32))
        .sort("date")
        .with_columns(
            pl.col("date").dt.iso_year().alias("iso_year"),
            pl.col("date").dt.week().alias("iso_week"),
        )
    )
    week_last = (
        cal.group_by(["iso_year", "iso_week"])
        .agg(pl.col("day_id").max().alias("reb_day_id"))
        .sort("reb_day_id")
    )
    reb_day_set = set(week_last["reb_day_id"].to_list())

    cal_days = cal["day_id"].to_list()
    cal_dates = cal["date"].to_list()
    active_reb_day: list[int | None] = []
    last_reb: int | None = None
    for d_id in cal_days:
        active_reb_day.append(last_reb)
        if d_id in reb_day_set:
            last_reb = int(d_id)

    work = tradable_df.sort(["symbol", "day_id"]).with_columns(
        pl.col("day_id").shift(1).over("symbol").alias("_prev_day_id"),
        pl.col("adj_close").shift(1).over("symbol").alias("_prev_adj_close"),
        pl.col("suspect").shift(1).over("symbol").fill_null(False).alias("_prev_suspect"),
        pl.col("amount")
        .rolling_mean(window_size=amt_window, min_samples=amt_min_samples)
        .over("symbol")
        .alias("amt20"),
    )
    is_contig = (
        pl.col("_prev_day_id").is_not_null()
        & ((pl.col("day_id") - pl.col("_prev_day_id")) == 1)
        & (~pl.col("suspect"))
        & (~pl.col("_prev_suspect"))
        & pl.col("_prev_adj_close").is_finite()
        & (pl.col("_prev_adj_close") > 0.0)
        & pl.col("adj_open").is_finite()
        & (pl.col("adj_open") > 0.0)
        & pl.col("adj_close").is_finite()
        & (pl.col("adj_close") > 0.0)
    )
    work = work.with_columns(
        pl.when(is_contig).then(pl.col("adj_close") / pl.col("_prev_adj_close") - 1.0).otherwise(None).alias("ret_c2c"),
        pl.when(is_contig).then(pl.col("adj_open") / pl.col("_prev_adj_close") - 1.0).otherwise(None).alias("ret_on"),
        pl.when(is_contig).then(pl.col("adj_close") / pl.col("adj_open") - 1.0).otherwise(None).alias("ret_id"),
    )

    reb_rows = work.filter(
        pl.col("day_id").is_in(list(reb_day_set))
        & (~pl.col("suspect"))
        & pl.col("amt20").is_not_null()
        & pl.col("amt20").is_finite()
        & (pl.col("amt20") > 0.0)
    )
    reb_baskets: dict[int, set[str]] = {}
    if len(reb_rows) > 0:
        ranked = reb_rows.with_columns(
            (pl.col("amt20").rank(method="average").over("day_id") / pl.len().over("day_id")).alias("_pct_rank")
        ).filter(pl.col("_pct_rank") <= tercile_cutoff)
        for grp in ranked.partition_by("day_id", as_dict=False):
            d_key = int(grp["day_id"][0])
            reb_baskets[d_key] = set(grp["symbol"].to_list())

    valid_ret_df = work.filter(
        pl.col("ret_c2c").is_not_null()
        & pl.col("ret_c2c").is_finite()
        & pl.col("ret_on").is_finite()
        & pl.col("ret_id").is_finite()
    ).select("day_id", "symbol", "ret_c2c", "ret_on", "ret_id")

    ret_by_day: dict[int, tuple[list[str], np.ndarray, np.ndarray, np.ndarray]] = {}
    if len(valid_ret_df) > 0:
        for grp in valid_ret_df.partition_by("day_id", as_dict=False):
            d_key = int(grp["day_id"][0])
            ret_by_day[d_key] = (
                grp["symbol"].to_list(),
                grp["ret_c2c"].to_numpy(),
                grp["ret_on"].to_numpy(),
                grp["ret_id"].to_numpy(),
            )

    out_rows: list[dict[str, Any]] = []
    sg0_nav = 1.0
    ew_nav = 1.0
    for d_date, d_id, reb_id in zip(cal_dates, cal_days, active_reb_day):
        basket = reb_baskets.get(reb_id) if reb_id is not None else None
        n_members = len(basket) if basket is not None else 0
        sg0_c2c = sg0_on = sg0_id = sg0_id_port = None
        ew_c2c = ew_on = ew_id = ew_id_port = None
        n_sg0_valid = 0
        n_ew_valid = 0

        if int(d_id) in ret_by_day:
            syms, rc, ro, ri = ret_by_day[int(d_id)]
            n_ew_valid = len(rc)
            if n_ew_valid > 0:
                ew_c2c = float(np.mean(rc))
                ew_on = float(np.mean(ro))
                ew_id = float(np.mean(ri))
                ew_id_port = float((1.0 + ew_c2c) / (1.0 + ew_on) - 1.0)
                ew_nav *= 1.0 + ew_c2c
            if basket:
                mask = np.fromiter((s in basket for s in syms), dtype=bool, count=len(syms))
                n_sg0_valid = int(mask.sum())
                if n_sg0_valid > 0:
                    sg0_c2c = float(np.mean(rc[mask]))
                    sg0_on = float(np.mean(ro[mask]))
                    sg0_id = float(np.mean(ri[mask]))
                    sg0_id_port = float((1.0 + sg0_c2c) / (1.0 + sg0_on) - 1.0)
                    sg0_nav *= 1.0 + sg0_c2c

        out_rows.append(
            {
                "date": d_date,
                "day_id": int(d_id),
                "active_reb_day_id": int(reb_id) if reb_id is not None else None,
                "is_rebalance_day": bool(int(d_id) in reb_day_set),
                "n_sg0_members": int(n_members),
                "n_sg0_valid_ret": int(n_sg0_valid),
                "sg0_ret": sg0_c2c,
                "sg0_ret_on": sg0_on,
                "sg0_ret_id": sg0_id,
                "sg0_ret_id_port": sg0_id_port,
                "sg0_nav": float(sg0_nav) if sg0_c2c is not None else None,
                "n_ew_valid_ret": int(n_ew_valid),
                "ew_ret": ew_c2c,
                "ew_ret_on": ew_on,
                "ew_ret_id": ew_id,
                "ew_ret_id_port": ew_id_port,
                "ew_nav": float(ew_nav) if ew_c2c is not None else None,
            }
        )

    schema = {
        "date": pl.Date,
        "day_id": pl.Int32,
        "active_reb_day_id": pl.Int32,
        "is_rebalance_day": pl.Boolean,
        "n_sg0_members": pl.Int32,
        "n_sg0_valid_ret": pl.Int32,
        "sg0_ret": pl.Float64,
        "sg0_ret_on": pl.Float64,
        "sg0_ret_id": pl.Float64,
        "sg0_ret_id_port": pl.Float64,
        "sg0_nav": pl.Float64,
        "n_ew_valid_ret": pl.Int32,
        "ew_ret": pl.Float64,
        "ew_ret_on": pl.Float64,
        "ew_ret_id": pl.Float64,
        "ew_ret_id_port": pl.Float64,
        "ew_nav": pl.Float64,
    }
    out_df = pl.DataFrame(out_rows, schema=schema)
    assert_max_date_le_2024(out_df, "open_sg0_output")
    return out_df


def _open_sg0_cache_key(max_date: dt.date = MAX_ALLOWED_DATE) -> tuple[str, dict[str, Any]]:
    assert max_date <= MAX_ALLOWED_DATE
    meta = {
        "schema_version": OPEN_SG0_SCHEMA_VERSION,
        "max_date": max_date.isoformat(),
        "daily_ext": _file_fingerprint(DAILY_EXT_PATH),
        "panel": _file_fingerprint(PANEL_PATH),
        "market_daily": _file_fingerprint(MARKET_DAILY_PATH),
    }
    digest = hashlib.sha256(json.dumps(meta, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    return digest, meta


def load_open_based_sg0_and_ew(
    max_date: dt.date = MAX_ALLOWED_DATE,
    *,
    use_cache: bool = True,
    force_rebuild: bool = False,
    amt_window: int = 20,
    amt_min_samples: int = 10,
    tercile_cutoff: float = 1.0 / 3.0,
) -> pl.DataFrame:
    """Build or load cached open-based causal `sg0` & `EW` daily returns (2011–2024, strictly `<= 2024-12-31`).

    Streams one calendar year at a time from `daily_ext_2011_2019.parquet` and `panel.parquet`
    so peak RSS stays <= 2 GiB. Produces equal-weight close-to-close, overnight (`close[t-1]->open[t]`),
    and intraday (`open[t]->close[t]`) returns from the exact same valid members.
    """
    assert max_date <= MAX_ALLOWED_DATE, f"Forbidden max_date > {MAX_ALLOWED_DATE}: {max_date}"
    digest, meta = _open_sg0_cache_key(max_date=max_date)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"sg0_ew_open_{max_date.isoformat()}_{digest}"
    cache_pq = CACHE_DIR / f"{stem}.parquet"
    cache_meta = CACHE_DIR / f"{stem}.meta.json"

    if use_cache and not force_rebuild and cache_pq.exists() and cache_meta.exists():
        stored_meta = json.loads(cache_meta.read_text(encoding="utf-8"))
        if stored_meta == meta:
            df = pl.scan_parquet(cache_pq).filter(pl.col("date") <= pl.lit(max_date)).collect()
            assert_max_date_le_2024(df, f"cached_{stem}", "date", max_date=max_date)
            return df

    mkt = (
        pl.scan_parquet(MARKET_DAILY_PATH)
        .filter((pl.col("scope") == "market") & (pl.col("date") <= pl.lit(max_date)))
        .select("date", "day_id")
        .sort("date")
        .collect()
    )
    assert_max_date_le_2024(mkt, "market_daily_open_cal", max_date=max_date)

    cal = mkt.with_columns(
        pl.col("date").dt.iso_year().alias("iso_year"),
        pl.col("date").dt.week().alias("iso_week"),
    )
    cal_map = cal.select("date", "day_id")
    week_last = (
        cal.group_by(["iso_year", "iso_week"])
        .agg(pl.col("day_id").max().alias("reb_day_id"))
        .sort("reb_day_id")
    )
    reb_day_set = set(week_last["reb_day_id"].to_list())

    day_to_active_reb: dict[int, int | None] = {}
    last_reb: int | None = None
    for d_id in cal["day_id"].to_list():
        day_to_active_reb[int(d_id)] = last_reb
        if d_id in reb_day_set:
            last_reb = int(d_id)

    carry = pl.DataFrame(
        schema={
            "symbol": pl.Utf8,
            "date": pl.Date,
            "day_id": pl.Int32,
            "adj_open": pl.Float64,
            "adj_close": pl.Float64,
            "amount": pl.Float64,
            "suspect": pl.Boolean,
        }
    )

    reb_baskets: dict[int, set[str]] = {}
    out_rows: list[dict[str, Any]] = []
    sg0_nav = 1.0
    ew_nav = 1.0

    max_year = min(2024, max_date.year)
    for year in range(2011, max_year + 1):
        yr_df = _load_clean_tradable_year_with_open(year, cal_map)
        yr_cal = cal.filter(pl.col("date").dt.year() == year).sort("day_id")
        if len(yr_cal) == 0:
            continue
        yr_min_day = int(yr_cal["day_id"].min())
        yr_max_day = int(yr_cal["day_id"].max())

        comb = pl.concat([carry, yr_df], how="vertical").sort(["symbol", "day_id"]).with_columns(
            pl.col("day_id").shift(1).over("symbol").alias("_prev_day_id"),
            pl.col("adj_close").shift(1).over("symbol").alias("_prev_adj_close"),
            pl.col("suspect").shift(1).over("symbol").fill_null(False).alias("_prev_suspect"),
            pl.col("amount")
            .rolling_mean(window_size=amt_window, min_samples=amt_min_samples)
            .over("symbol")
            .alias("amt20"),
        )
        is_contig = (
            pl.col("_prev_day_id").is_not_null()
            & ((pl.col("day_id") - pl.col("_prev_day_id")) == 1)
            & (~pl.col("suspect"))
            & (~pl.col("_prev_suspect"))
            & pl.col("_prev_adj_close").is_finite()
            & (pl.col("_prev_adj_close") > 0.0)
            & pl.col("adj_open").is_finite()
            & (pl.col("adj_open") > 0.0)
            & pl.col("adj_close").is_finite()
            & (pl.col("adj_close") > 0.0)
        )
        comb = comb.with_columns(
            pl.when(is_contig).then(pl.col("adj_close") / pl.col("_prev_adj_close") - 1.0).otherwise(None).alias("ret_c2c"),
            pl.when(is_contig).then(pl.col("adj_open") / pl.col("_prev_adj_close") - 1.0).otherwise(None).alias("ret_on"),
            pl.when(is_contig).then(pl.col("adj_close") / pl.col("adj_open") - 1.0).otherwise(None).alias("ret_id"),
        )

        yr_enriched = comb.filter((pl.col("day_id") >= yr_min_day) & (pl.col("day_id") <= yr_max_day))

        yr_reb_days = [d for d in range(yr_min_day, yr_max_day + 1) if d in reb_day_set]
        reb_rows = yr_enriched.filter(
            pl.col("day_id").is_in(yr_reb_days)
            & (~pl.col("suspect"))
            & pl.col("amt20").is_not_null()
            & pl.col("amt20").is_finite()
            & (pl.col("amt20") > 0.0)
        )
        if len(reb_rows) > 0:
            ranked = reb_rows.with_columns(
                (pl.col("amt20").rank(method="average").over("day_id") / pl.len().over("day_id")).alias("_pct_rank")
            ).filter(pl.col("_pct_rank") <= tercile_cutoff)
            for grp in ranked.partition_by("day_id", as_dict=False):
                d_key = int(grp["day_id"][0])
                reb_baskets[d_key] = set(grp["symbol"].to_list())

        valid_ret = yr_enriched.filter(
            pl.col("ret_c2c").is_not_null()
            & pl.col("ret_c2c").is_finite()
            & pl.col("ret_on").is_finite()
            & pl.col("ret_id").is_finite()
        ).select("day_id", "symbol", "ret_c2c", "ret_on", "ret_id")

        ret_by_day: dict[int, tuple[list[str], np.ndarray, np.ndarray, np.ndarray]] = {}
        if len(valid_ret) > 0:
            for grp in valid_ret.partition_by("day_id", as_dict=False):
                d_key = int(grp["day_id"][0])
                ret_by_day[d_key] = (
                    grp["symbol"].to_list(),
                    grp["ret_c2c"].to_numpy(),
                    grp["ret_on"].to_numpy(),
                    grp["ret_id"].to_numpy(),
                )

        for d_date, d_id in zip(yr_cal["date"].to_list(), yr_cal["day_id"].to_list()):
            reb_id = day_to_active_reb[int(d_id)]
            basket = reb_baskets.get(reb_id) if reb_id is not None else None
            n_members = len(basket) if basket is not None else 0
            sg0_c2c = sg0_on = sg0_id = sg0_id_port = None
            ew_c2c = ew_on = ew_id = ew_id_port = None
            n_sg0_valid = 0
            n_ew_valid = 0

            if int(d_id) in ret_by_day:
                syms, rc, ro, ri = ret_by_day[int(d_id)]
                n_ew_valid = len(rc)
                if n_ew_valid > 0:
                    ew_c2c = float(np.mean(rc))
                    ew_on = float(np.mean(ro))
                    ew_id = float(np.mean(ri))
                    ew_id_port = float((1.0 + ew_c2c) / (1.0 + ew_on) - 1.0)
                    ew_nav *= 1.0 + ew_c2c
                if basket:
                    mask = np.fromiter((s in basket for s in syms), dtype=bool, count=len(syms))
                    n_sg0_valid = int(mask.sum())
                    if n_sg0_valid > 0:
                        sg0_c2c = float(np.mean(rc[mask]))
                        sg0_on = float(np.mean(ro[mask]))
                        sg0_id = float(np.mean(ri[mask]))
                        sg0_id_port = float((1.0 + sg0_c2c) / (1.0 + sg0_on) - 1.0)
                        sg0_nav *= 1.0 + sg0_c2c

            out_rows.append(
                {
                    "date": d_date,
                    "day_id": int(d_id),
                    "active_reb_day_id": int(reb_id) if reb_id is not None else None,
                    "is_rebalance_day": bool(int(d_id) in reb_day_set),
                    "n_sg0_members": int(n_members),
                    "n_sg0_valid_ret": int(n_sg0_valid),
                    "sg0_ret": sg0_c2c,
                    "sg0_ret_on": sg0_on,
                    "sg0_ret_id": sg0_id,
                    "sg0_ret_id_port": sg0_id_port,
                    "sg0_nav": float(sg0_nav) if sg0_c2c is not None else None,
                    "n_ew_valid_ret": int(n_ew_valid),
                    "ew_ret": ew_c2c,
                    "ew_ret_on": ew_on,
                    "ew_ret_id": ew_id,
                    "ew_ret_id_port": ew_id_port,
                    "ew_nav": float(ew_nav) if ew_c2c is not None else None,
                }
            )

        carry = (
            comb.select("symbol", "date", "day_id", "adj_open", "adj_close", "amount", "suspect")
            .group_by("symbol", maintain_order=False)
            .tail(_OPEN_CARRY_OBS)
            .sort(["symbol", "day_id"])
        )
        if yr_reb_days:
            last_yr_reb = max(yr_reb_days)
            reb_baskets = {k: v for k, v in reb_baskets.items() if k == last_yr_reb}

        del yr_df, comb, yr_enriched, reb_rows, valid_ret, ret_by_day
        gc.collect()

    schema = {
        "date": pl.Date,
        "day_id": pl.Int32,
        "active_reb_day_id": pl.Int32,
        "is_rebalance_day": pl.Boolean,
        "n_sg0_members": pl.Int32,
        "n_sg0_valid_ret": pl.Int32,
        "sg0_ret": pl.Float64,
        "sg0_ret_on": pl.Float64,
        "sg0_ret_id": pl.Float64,
        "sg0_ret_id_port": pl.Float64,
        "sg0_nav": pl.Float64,
        "n_ew_valid_ret": pl.Int32,
        "ew_ret": pl.Float64,
        "ew_ret_on": pl.Float64,
        "ew_ret_id": pl.Float64,
        "ew_ret_id_port": pl.Float64,
        "ew_nav": pl.Float64,
    }
    out_df = pl.DataFrame(out_rows, schema=schema).sort("date")
    assert_max_date_le_2024(out_df, f"build_{stem}", "date", max_date=max_date)

    if use_cache:
        tmp_pq = cache_pq.with_suffix(".parquet.tmp")
        out_df.write_parquet(tmp_pq, compression="zstd", compression_level=3)
        tmp_pq.replace(cache_pq)
        cache_meta.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")

    return out_df
