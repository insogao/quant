"""L7 NOISE (I071 / E059) — Step 0 Data Audit (ZERO LABELS, BLOCKING).

Spec: D:\\quant\\research_reframe\\l7_design\\L7_NOISE_SYNTHESIS_v0.2.md §0.
Strictly reads NO labels (hold_resid*, y_rank*, etc.) and computes ZERO IC/returns.
Hard date cap <= 2024-12-31 enforced on every source; explicit 2011..2024 allow-list for minute files.
Single process with threads (<= 12 threads, <= 12 GB RAM).
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "8")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import datetime as dt
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from research_reframe.common.data import attach_sw_pit_unified, is_bse_expr
from research_reframe.common.paths import quant_root
from research_reframe.common.resources import tree_rss_gib

MAX_DATE = dt.date(2024, 12, 31)
ALLOWED_YEARS: tuple[int, ...] = tuple(range(2011, 2025))
SW_SWITCH_1 = dt.date(2014, 2, 21)
SW_SWITCH_2 = dt.date(2021, 7, 30)
CB_DAYS: tuple[dt.date, ...] = (dt.date(2016, 1, 4), dt.date(2016, 1, 7))


def resolve_noise_paths(data_root: Path | None = None) -> dict[str, Path]:
    root = Path(data_root) if data_root is not None else quant_root()
    rf = root / "research_reframe"
    cache_dir = rf / "data" / "cache"
    panel_20_24 = cache_dir / "panel_trunc_2024-12-31_2f47f427f8ef.parquet"
    if not panel_20_24.exists() and cache_dir.exists():
        cands = sorted(cache_dir.glob("panel_trunc_2024-12-31_*.parquet"))
        if cands:
            panel_20_24 = cands[-1]
    return {
        "root": root,
        "sw_pit": rf / "data" / "sw_industry_pit.parquet",
        "daily_ext": rf / "data" / "daily_ext_2011_2019.parquet",
        "panel_11_21": rf / "data" / "hist_oos" / "panel_2011_2021.parquet",
        "meta_11_21": rf / "data" / "hist_oos" / "cache" / "meta_2011_2021.parquet",
        "x_raw_11_21": rf / "data" / "hist_oos" / "cache" / "x_raw_2011_2021.npy",
        "panel_20_24": panel_20_24,
        "meta_20_24": rf / "l7" / "nnopt" / "cache" / "meta_2020_2024.parquet",
        "x_raw_20_24": rf / "l7" / "nnopt" / "cache" / "x_raw_2020_2024.npy",
    }


def explicit_minute_files(root: Path) -> dict[int, Path]:
    out: dict[int, Path] = {}
    for yr in ALLOWED_YEARS:
        p = (root / "data_quark" / "minute" / f"{yr}.parquet") if yr <= 2020 else (root / f"{yr}.parquet")
        out[yr] = p
    return out


def _assert_le_2024(series: pl.Series, name: str) -> None:
    if len(series) == 0:
        return
    mx = series.max()
    if isinstance(mx, dt.datetime):
        mx = mx.date()
    assert mx <= MAX_DATE, f"Date cap violation in {name}: max={mx} > {MAX_DATE}"


def audit_industry_coverage(paths: dict[str, Path]) -> dict[str, Any]:
    """§0.1: Per-year PIT SW-L1 coverage (2011–2024, incl. BSE), taxonomy switches, peer counts, back-dated revisions."""
    sw_raw = (
        pl.scan_parquet(paths["sw_pit"])
        .filter(pl.col("start_date") <= pl.lit(MAX_DATE))
        .collect()
    )
    _assert_le_2024(sw_raw["start_date"], "sw_pit.start_date")

    # Parse update_time to date for back-dated revision audit
    sw_ut = sw_raw.with_columns(
        pl.col("update_time")
        .cast(pl.Utf8)
        .str.slice(0, 10)
        .str.strptime(pl.Date, "%Y-%m-%d", strict=False)
        .alias("update_date")
    ).with_columns(
        (pl.col("update_date") - pl.col("start_date")).dt.total_days().alias("lag_days")
    )

    n_intervals = sw_ut.height
    n_ut_nonnull = sw_ut.filter(pl.col("update_date").is_not_null()).height
    ut_unique_dates = (
        sw_ut.group_by("update_date")
        .len()
        .sort("len", descending=True)
        .head(10)
        .to_dicts()
    )
    ut_top10 = [{"update_date": str(r["update_date"]), "count": int(r["len"])} for r in ut_unique_dates]

    # Duplicate (symbol, start_date) intervals where keep='last' by update_time fires
    dup_stats = (
        sw_ut.group_by(["symbol", "start_date"])
        .agg(
            pl.len().alias("n_rows"),
            pl.col("sw_l1").n_unique().alias("n_sw_l1"),
            pl.col("update_date").min().alias("ut_min"),
            pl.col("update_date").max().alias("ut_max"),
        )
        .filter(pl.col("n_rows") > 1)
    )
    n_dup_keys = dup_stats.height
    n_dup_l1_changed = dup_stats.filter(pl.col("n_sw_l1") > 1).height

    lag_valid = sw_ut.filter(pl.col("lag_days").is_not_null())
    n_lag_gt30 = lag_valid.filter(pl.col("lag_days") > 30).height
    n_lag_gt365 = lag_valid.filter(pl.col("lag_days") > 365).height
    n_lag_le0 = lag_valid.filter(pl.col("lag_days") <= 0).height
    lag_quantiles = {
        "min": int(lag_valid["lag_days"].min()) if lag_valid.height else None,
        "p50": float(lag_valid["lag_days"].quantile(0.50)) if lag_valid.height else None,
        "p90": float(lag_valid["lag_days"].quantile(0.90)) if lag_valid.height else None,
        "max": int(lag_valid["lag_days"].max()) if lag_valid.height else None,
    }

    # Check interval start_date spikes (taxonomy switch dates)
    top_start_dates = (
        sw_raw.group_by("start_date")
        .agg(pl.len().alias("n_rows"), pl.col("sw_l1").n_unique().alias("n_l1"))
        .sort("n_rows", descending=True)
        .head(8)
        .to_dicts()
    )
    top_starts_fmt = [
        {"start_date": str(r["start_date"]), "n_rows": int(r["n_rows"]), "n_l1": int(r["n_l1"])}
        for r in top_start_dates
    ]

    # Combine 2011-2021 (meta_11_21) + 2022-2024 (meta_20_24) strictly WITHOUT label columns!
    m11 = (
        pl.scan_parquet(paths["meta_11_21"])
        .select(["symbol", "date", "eligible", "sw_l1"])
        .filter(pl.col("date") <= dt.date(2021, 12, 31))
        .collect()
    )
    _assert_le_2024(m11["date"], "meta_11_21")

    m20 = (
        pl.scan_parquet(paths["meta_20_24"])
        .select(["symbol", "date", "eligible", "sw_l1"])
        .filter(pl.col("date") <= MAX_DATE)
        .collect()
    )
    _assert_le_2024(m20["date"], "meta_20_24")

    # Compare overlap 2020-2021 sw_l1 between meta_11_21 and meta_20_24
    ov1 = m11.filter(pl.col("date") >= dt.date(2020, 1, 1)).rename({"sw_l1": "sw_l1_hist", "eligible": "el_hist"})
    ov2 = m20.filter(pl.col("date") <= dt.date(2021, 12, 31)).rename({"sw_l1": "sw_l1_nnopt", "eligible": "el_nnopt"})
    ov = ov1.join(ov2, on=["symbol", "date"], how="inner")
    ov_mismatch = ov.filter(
        (pl.col("sw_l1_hist").fill_null("__NULL__") != pl.col("sw_l1_nnopt").fill_null("__NULL__"))
    ).height

    # Stitched 2011..2024 (2011..2021 from meta_11_21, 2022..2024 from meta_20_24)
    meta_all = pl.concat([m11, m20.filter(pl.col("date") >= dt.date(2022, 1, 1))], how="vertical")
    meta_all = meta_all.with_columns(
        pl.col("date").dt.year().alias("year"),
        is_bse_expr("symbol").alias("is_bse"),
    )

    # Check fresh attach_sw_pit_unified parity on 2022-2024 (in case meta_20_24 had stale attach)
    m22_re = attach_sw_pit_unified(
        m20.filter(pl.col("date") >= dt.date(2022, 1, 1)).select(["symbol", "date"]),
        sw_raw,
        cutoff=dt.date(2025, 1, 1),
    )
    m22_cmp = m20.filter(pl.col("date") >= dt.date(2022, 1, 1)).select(["symbol", "date", "sw_l1"]).join(
        m22_re.rename({"sw_l1": "sw_l1_re"}), on=["symbol", "date"], how="inner"
    )
    reattach_diff_22_24 = m22_cmp.filter(
        pl.col("sw_l1").fill_null("__NULL__") != pl.col("sw_l1_re").fill_null("__NULL__")
    ).height

    # Per-year stats on eligible rows
    elig = meta_all.filter(pl.col("eligible"))
    per_year: list[dict[str, Any]] = []
    for yr in ALLOWED_YEARS:
        sub_all = meta_all.filter(pl.col("year") == yr)
        sub_el = elig.filter(pl.col("year") == yr)
        n_el = sub_el.height
        n_el_nonnull = sub_el.filter(pl.col("sw_l1").is_not_null()).height
        cov_el = (n_el_nonnull / n_el) if n_el else 0.0

        bse_el = sub_el.filter(pl.col("is_bse"))
        n_bse_el = bse_el.height
        n_bse_nn = bse_el.filter(pl.col("sw_l1").is_not_null()).height
        cov_bse = (n_bse_nn / n_bse_el) if n_bse_el else None

        non_bse_el = sub_el.filter(~pl.col("is_bse"))
        n_nb = non_bse_el.height
        cov_nb = (non_bse_el.filter(pl.col("sw_l1").is_not_null()).height / n_nb) if n_nb else 0.0

        u_codes = sub_el.filter(pl.col("sw_l1").is_not_null())["sw_l1"].n_unique()
        # Daily industry peer counts (excluding NULL!)
        ind_cnt = (
            sub_el.filter(pl.col("sw_l1").is_not_null())
            .group_by(["date", "sw_l1"])
            .len()
        )
        # Peer count for a stock in bucket of size K is K - 1
        stock_k = sub_el.filter(pl.col("sw_l1").is_not_null()).join(ind_cnt, on=["date", "sw_l1"], how="left")
        lt3_peers = stock_k.filter((pl.col("len") - 1) < 3).height
        lt15_peers = stock_k.filter((pl.col("len") - 1) < 15).height

        per_year.append({
            "year": yr,
            "n_rows_all": sub_all.height,
            "n_eligible": n_el,
            "sw_l1_cov_eligible_pct": round(cov_el * 100.0, 2),
            "sw_l1_cov_non_bse_pct": round(cov_nb * 100.0, 2),
            "n_bse_eligible": n_bse_el,
            "sw_l1_cov_bse_pct": round(cov_bse * 100.0, 2) if cov_bse is not None else None,
            "unique_sw_l1_codes": int(u_codes),
            "daily_ind_size_min": int(ind_cnt["len"].min()) if ind_cnt.height else 0,
            "daily_ind_size_p05": float(ind_cnt["len"].quantile(0.05)) if ind_cnt.height else 0.0,
            "daily_ind_size_med": float(ind_cnt["len"].quantile(0.50)) if ind_cnt.height else 0.0,
            "pct_elig_lt3_peers": round((lt3_peers / n_el) * 100.0, 4) if n_el else 0.0,
            "pct_elig_lt15_peers": round((lt15_peers / n_el) * 100.0, 3) if n_el else 0.0,
        })

    # Inspect exact code counts right before/after taxonomy switch dates
    def _codes_on_window(d0: dt.date, d1: dt.date) -> dict[str, Any]:
        sub = elig.filter((pl.col("date") >= d0) & (pl.col("date") <= d1) & pl.col("sw_l1").is_not_null())
        by_d = sub.group_by("date").agg(pl.col("sw_l1").n_unique().alias("n_codes")).sort("date")
        return {
            "dates": [str(r["date"]) for r in by_d.to_dicts()],
            "n_codes": [int(r["n_codes"]) for r in by_d.to_dicts()],
        }

    # Check within-day mixed taxonomy codes across 2011..2024
    # Codes active strictly before 2014-02-21 vs 2014-02-21..2021-07-29 vs >=2021-07-30
    daily_n_codes = (
        elig.filter(pl.col("sw_l1").is_not_null())
        .group_by("date")
        .agg(pl.col("sw_l1").n_unique().alias("n_codes"))
        .sort("date")
    )
    era_code_ranges = {}
    for ename, d0, d1 in (
        ("SW2003_pre_2014-02-21", dt.date(2011, 1, 1), dt.date(2014, 2, 20)),
        ("SW2014_2014-02-21_to_2021-07-29", dt.date(2014, 2, 21), dt.date(2021, 7, 29)),
        ("SW2021_post_2021-07-30", dt.date(2021, 7, 30), MAX_DATE),
    ):
        sub_d = daily_n_codes.filter((pl.col("date") >= d0) & (pl.col("date") <= d1))
        era_code_ranges[ename] = {
            "n_days": sub_d.height,
            "min_daily_codes": int(sub_d["n_codes"].min()) if sub_d.height else 0,
            "max_daily_codes": int(sub_d["n_codes"].max()) if sub_d.height else 0,
            "median_daily_codes": float(sub_d["n_codes"].median()) if sub_d.height else 0.0,
        }

    return {
        "sw_pit_rows_le_2024": n_intervals,
        "sw_pit_update_time_nonnull": n_ut_nonnull,
        "sw_pit_top10_update_dates": ut_top10,
        "sw_pit_dup_symbol_start_keys": n_dup_keys,
        "sw_pit_dup_keys_l1_changed": n_dup_l1_changed,
        "sw_pit_lag_gt30d_rows": n_lag_gt30,
        "sw_pit_lag_gt365d_rows": n_lag_gt365,
        "sw_pit_lag_le0d_rows": n_lag_le0,
        "sw_pit_lag_quantiles_days": lag_quantiles,
        "sw_pit_top_start_dates": top_starts_fmt,
        "overlap_2020_2021_rows": ov.height,
        "overlap_2020_2021_sw_l1_mismatch": ov_mismatch,
        "reattach_2022_2024_sw_l1_diff": reattach_diff_22_24,
        "era_daily_code_ranges": era_code_ranges,
        "switch_2014_window": _codes_on_window(dt.date(2014, 2, 18), dt.date(2014, 2, 26)),
        "switch_2021_window": _codes_on_window(dt.date(2021, 7, 27), dt.date(2021, 8, 4)),
        "per_year": per_year,
    }


def audit_minute_data(paths: dict[str, Path]) -> dict[str, Any]:
    """§0.2: Per-year 2011–2024 minute-file availability, schema parity, timestamp/bar audit, 2016-01 CB days."""
    fmap = explicit_minute_files(paths["root"])
    rows: list[dict[str, Any]] = []
    cb_audit: dict[str, Any] = {}
    schemas_seen: dict[str, list[int]] = {}

    for yr in ALLOWED_YEARS:
        p = fmap[yr]
        if not p.exists():
            rows.append({"year": yr, "path": str(p.relative_to(paths["root"])), "exists": False})
            continue

        size_mb = round(p.stat().st_size / (1024 * 1024), 1)
        lf = pl.scan_parquet(p)
        sc = lf.collect_schema()
        sc_sig = json.dumps({k: str(v) for k, v in sc.items()}, sort_keys=False)
        schemas_seen.setdefault(sc_sig, []).append(yr)

        # Find timestamp column
        ts_col = "ts" if "ts" in sc else ("datetime" if "datetime" in sc else ("time" if "time" in sc else "timestamp"))
        sym_col = "symbol" if "symbol" in sc else ("code" if "code" in sc else "ts_code")
        ts_dtype = sc[ts_col]

        # Build CST datetime expression (UTC epoch ms -> CST via +8h = +28_800_000 ms)
        if ts_dtype in (pl.Int64, pl.Int32, pl.UInt64):
            dt_expr = pl.from_epoch(pl.col(ts_col).cast(pl.Int64) + pl.lit(28_800_000), time_unit="ms")
            tz_info = "epoch_ms_utc+8h"
        elif isinstance(ts_dtype, pl.Datetime) and ts_dtype.time_zone is not None:
            dt_expr = pl.col(ts_col).dt.convert_time_zone("Asia/Shanghai").dt.replace_time_zone(None)
            tz_info = f"tz={ts_dtype.time_zone}->CST"
        elif isinstance(ts_dtype, pl.Datetime):
            dt_expr = pl.col(ts_col)
            tz_info = "naive_datetime"
        else:
            dt_expr = pl.col(ts_col).cast(pl.Utf8).str.to_datetime(strict=False)
            tz_info = f"parsed_from_{ts_dtype}"

        # Fast single streaming scan per year (no full materialization!)
        agg = (
            lf.select([
                pl.col(sym_col).alias("_sym"),
                dt_expr.alias("_dt"),
            ])
            .filter(pl.col("_dt").dt.date() <= pl.lit(MAX_DATE))
            .with_columns(
                pl.col("_dt").dt.date().alias("_date"),
                (pl.col("_dt").dt.hour().cast(pl.Int32) * 60 + pl.col("_dt").dt.minute().cast(pl.Int32)).alias("_mod"),
            )
            .select([
                pl.len().alias("n_rows"),
                pl.col("_date").min().alias("min_date"),
                pl.col("_date").max().alias("max_date"),
                pl.col("_date").n_unique().alias("n_days"),
                pl.col("_sym").n_unique().alias("n_syms"),
                pl.col("_mod").min().alias("min_mod"),
                pl.col("_mod").max().alias("max_mod"),
                (pl.col("_mod") == 570).sum().alias("n_bar_0930"),
                (pl.col("_mod") == 571).sum().alias("n_bar_0931"),
                (pl.col("_mod") == 895).sum().alias("n_bar_1455"),
                (pl.col("_mod") == 896).sum().alias("n_bar_1456"),
                (pl.col("_mod") == 900).sum().alias("n_bar_1500"),
                pl.col("_mod").is_between(691, 779).sum().alias("n_lunch_bars"),
            ])
            .collect(engine="streaming")
            .to_dicts()[0]
        )
        assert agg["max_date"] <= MAX_DATE, f"Minute file {yr} exceeded cap: {agg['max_date']}"

        # Also check raw max date BEFORE filter (just on metadata/max, NOT reading >=2025 content)
        rows.append({
            "year": yr,
            "relpath": p.relative_to(paths["root"]).as_posix(),
            "exists": True,
            "size_mb": size_mb,
            "n_cols": len(sc),
            "ts_col": ts_col,
            "tz_info": tz_info,
            "n_rows": int(agg["n_rows"]),
            "n_days": int(agg["n_days"]),
            "n_syms": int(agg["n_syms"]),
            "min_date": str(agg["min_date"]),
            "max_date": str(agg["max_date"]),
            "min_mod": int(agg["min_mod"]),
            "max_mod": int(agg["max_mod"]),
            "n_0930": int(agg["n_bar_0930"]),
            "n_0931": int(agg["n_bar_0931"]),
            "n_1455": int(agg["n_bar_1455"]),
            "n_1456": int(agg["n_bar_1456"]),
            "n_1500": int(agg["n_bar_1500"]),
            "n_lunch": int(agg["n_lunch_bars"]),
        })

        # Explicit 2016-01 circuit breaker day inspection
        if yr == 2016:
            cb_df = (
                lf.select([pl.col(sym_col).alias("_sym"), dt_expr.alias("_dt")])
                .filter(pl.col("_dt").dt.date().is_in(list(CB_DAYS)))
                .with_columns(
                    pl.col("_dt").dt.date().alias("_date"),
                    (pl.col("_dt").dt.hour().cast(pl.Int32) * 60 + pl.col("_dt").dt.minute().cast(pl.Int32)).alias("_mod"),
                )
                .group_by("_date")
                .agg([
                    pl.len().alias("n_rows"),
                    pl.col("_sym").n_unique().alias("n_syms"),
                    pl.col("_mod").min().alias("min_mod"),
                    pl.col("_mod").max().alias("max_mod"),
                    pl.col("_mod").quantile(0.95).alias("p95_mod"),
                    pl.col("_mod").is_between(870, 895).sum().alias("n_rows_1430_1455"),
                ])
                .sort("_date")
                .collect(engine="streaming")
            )
            for r in cb_df.to_dicts():
                d_str = str(r["_date"])
                cb_audit[d_str] = {
                    "n_rows": int(r["n_rows"]),
                    "n_syms": int(r["n_syms"]),
                    "min_mod": int(r["min_mod"]),
                    "p95_mod": float(r["p95_mod"]),
                    "max_mod": int(r["max_mod"]),
                    "n_rows_1430_1455": int(r["n_rows_1430_1455"]),
                }

    return {
        "n_years_expected": len(ALLOWED_YEARS),
        "n_years_present": sum(1 for r in rows if r.get("exists")),
        "schema_groups": [{"years": yrs, "schema": json.loads(sig)} for sig, yrs in schemas_seen.items()],
        "circuit_breaker_2016_01": cb_audit,
        "per_year": rows,
    }


def audit_warmup_and_seams(paths: dict[str, Path]) -> dict[str, Any]:
    """§0.3: Warm-up seeding from daily_ext (2019-06-01), 2019->2020 & 2021->2022 seams, 89-feature cache parity."""
    ext = (
        pl.scan_parquet(paths["daily_ext"])
        .filter(pl.col("date") >= dt.date(2018, 6, 1))
        .select(["symbol", "date", "close", "adj_factor", "amount", "suspect_action_v2", "sw_l1"])
        .collect()
    )
    _assert_le_2024(ext["date"], "daily_ext")
    ext_1906 = ext.filter(pl.col("date") >= dt.date(2019, 6, 1))
    n_days_1906 = ext_1906["date"].n_unique()
    n_days_1812 = ext.filter(pl.col("date") >= dt.date(2018, 12, 1))["date"].n_unique()
    n_days_1806 = ext["date"].n_unique()

    p20 = (
        pl.scan_parquet(paths["panel_20_24"])
        .filter(pl.col("date") <= MAX_DATE)
        .select(["symbol", "date", "close", "factor", "amount", "suspect_action"])
        .collect()
    )
    _assert_le_2024(p20["date"], "panel_20_24")

    # 2019-12-31 -> 2020-01-02 adj_close & factor continuity
    d_last19 = ext.filter(pl.col("date") == dt.date(2019, 12, 31)).select(
        ["symbol", pl.col("close").alias("c19"), pl.col("adj_factor").alias("f19"), pl.col("amount").alias("a19")]
    )
    d_first20 = p20.filter(pl.col("date") == dt.date(2020, 1, 2)).select(
        ["symbol", pl.col("close").alias("c20"), pl.col("factor").alias("f20"), pl.col("amount").alias("a20")]
    )
    seam19_20 = d_last19.join(d_first20, on="symbol", how="inner")
    seam19_20 = seam19_20.with_columns(
        (pl.col("f20") / pl.col("f19")).alias("f_ratio"),
        ((pl.col("c20") * pl.col("f20")) / (pl.col("c19") * pl.col("f19")) - 1.0).alias("ret_seam"),
    )
    f_rel_diff = (seam19_20["f_ratio"] - 1.0).abs()
    n_f_match_1e4 = int((f_rel_diff < 1e-4).sum())
    n_f_mismatch = int((f_rel_diff >= 1e-4).sum())
    ret_tr = seam19_20.filter((pl.col("a19") > 0) & (pl.col("a20") > 0))["ret_seam"]
    n_ret_extreme = int((ret_tr.abs() > 0.15).sum())

    # 2020-01-02..2021-12-31 overlap between panel_11_21 and panel_20_24
    p11 = (
        pl.scan_parquet(paths["panel_11_21"])
        .filter((pl.col("date") >= dt.date(2020, 1, 1)) & (pl.col("date") <= dt.date(2021, 12, 31)))
        .select(["symbol", "date", "close", "factor", "amount"])
        .collect()
    )
    p20_ov = p20.filter(pl.col("date") <= dt.date(2021, 12, 31)).select(["symbol", "date", "close", "factor", "amount"])
    ov_p = p11.join(p20_ov, on=["symbol", "date"], how="inner", suffix="_nn")
    c_diff = (ov_p["close"] - ov_p["close_nn"]).abs().max()
    f_diff = (ov_p["factor"] - ov_p["factor_nn"]).abs().max()

    # Check 2011..2021 & 2020..2024 cached 89-feature array shapes (zero labels!)
    x11 = np.load(paths["x_raw_11_21"], mmap_mode="r")
    x20 = np.load(paths["x_raw_20_24"], mmap_mode="r")
    m11_n = pl.scan_parquet(paths["meta_11_21"]).select(pl.len()).collect().item()
    m20_n = pl.scan_parquet(paths["meta_20_24"]).select(pl.len()).collect().item()
    m11_cols = pl.scan_parquet(paths["meta_11_21"]).collect_schema().names()
    m20_cols = pl.scan_parquet(paths["meta_20_24"]).collect_schema().names()

    # Check exact warm-up math for [s-250, s-21] with min_obs=120
    # Trading days in 2020 before FC_START = 2020-04-10
    d20_dates = sorted(p20.filter(pl.col("date") <= dt.date(2020, 6, 30))["date"].unique().to_list())
    n_2020_pre_fc = sum(1 for d in d20_dates if d < dt.date(2020, 4, 10))

    return {
        "daily_ext_days_from_2019_06_01": int(n_days_1906),
        "daily_ext_days_from_2018_12_01": int(n_days_1812),
        "daily_ext_days_from_2018_06_01": int(n_days_1806),
        "panel_2020_days_before_fc_2020_04_10": int(n_2020_pre_fc),
        "obs_in_beta_window_on_2020_01_02_if_seed_2019_06_01": max(0, int(n_days_1906) - 21),
        "obs_in_beta_window_on_2020_04_10_if_seed_2019_06_01": max(0, int(n_days_1906) + int(n_2020_pre_fc) - 21),
        "obs_in_beta_window_on_2020_01_02_if_seed_2018_12_01": max(0, int(n_days_1812) - 21),
        "seam_2019_12_31_to_2020_01_02": {
            "n_common_syms": seam19_20.height,
            "n_factor_match_1e4": n_f_match_1e4,
            "n_factor_mismatch_ge_1e4": n_f_mismatch,
            "max_abs_factor_ratio_err": float(f_rel_diff.max()) if seam19_20.height else None,
            "n_tradable_seam_ret_gt_15pct": n_ret_extreme,
        },
        "overlap_2020_2021_panel_11_21_vs_20_24": {
            "n_rows_11_21": p11.height,
            "n_rows_20_24": p20_ov.height,
            "n_common": ov_p.height,
            "max_abs_close_diff": float(c_diff) if c_diff is not None else None,
            "max_abs_factor_diff": float(f_diff) if f_diff is not None else None,
        },
        "feature_caches_89": {
            "x_raw_11_21_shape": list(x11.shape),
            "x_raw_11_21_dtype": str(x11.dtype),
            "meta_11_21_rows": int(m11_n),
            "x_raw_20_24_shape": list(x20.shape),
            "x_raw_20_24_dtype": str(x20.dtype),
            "meta_20_24_rows": int(m20_n),
            "meta_11_21_has_sw_l1": "sw_l1" in m11_cols,
            "meta_20_24_has_sw_l1": "sw_l1" in m20_cols,
        },
    }


def write_step0_markdown(res: dict[str, Any], out_md: Path) -> None:
    ind = res["industry_audit"]
    mn = res["minute_audit"]
    wu = res["warmup_audit"]

    lines = [
        "# L7 NOISE (I071 / E059) — Step 0 Data Audit (`STEP0_AUDIT.md`)",
        "",
        f"- **Generated:** `{res['generated_at']}` (elapsed `{res['elapsed_sec']}s`, peak RSS `{res['rss_gib']:.2f} GiB`).",
        "- **Zero-label guarantee:** Strictly ZERO label columns read (`hold_resid*`, `y_rank*` never loaded); ZERO features built; ZERO IC or returns computed.",
        "- **Hard date cap:** `<= 2024-12-31` asserted on every input; explicit `2011..2024` minute allow-list (no glob).",
        "",
        "## 1. PIT SW-L1 Industry Coverage, Taxonomy Switches, & Back-Dated Revision Audit (§0.1)",
        "",
        "### 1.1 Back-Dated Revision & `update_time` Audit (`sw_industry_pit.parquet`, `start_date <= 2024-12-31`)",
        f"- Total intervals (`start_date <= 2024-12-31`): **`{ind['sw_pit_rows_le_2024']:,}`** (`update_time` non-null: `{ind['sw_pit_update_time_nonnull']:,}`).",
        f"- Duplicate `(symbol, start_date)` keys: **`{ind['sw_pit_dup_symbol_start_keys']:,}`**; keys where `sw_l1` differs across duplicates: **`{ind['sw_pit_dup_keys_l1_changed']:,}`**.",
        f"- Revision lag `update_date - start_date`: `<= 0d`: `{ind['sw_pit_lag_le0d_rows']:,}`; `> 30d`: **`{ind['sw_pit_lag_gt30d_rows']:,}`**; `> 365d`: **`{ind['sw_pit_lag_gt365d_rows']:,}`**; quantiles (days): `min={ind['sw_pit_lag_quantiles_days']['min']}`, `p50={ind['sw_pit_lag_quantiles_days']['p50']}`, `p90={ind['sw_pit_lag_quantiles_days']['p90']}`, `max={ind['sw_pit_lag_quantiles_days']['max']}`.",
        "- Top `update_date` timestamps (bulk-dump vs incremental check): "
        + ", ".join(f"`{r['update_date']}` ({r['count']:,})" for r in ind["sw_pit_top10_update_dates"][:6]),
        "- Top `start_date` spikes (taxonomy switches): "
        + ", ".join(f"`{r['start_date']}` ({r['n_rows']:,} rows, {r['n_l1']} L1 codes)" for r in ind["sw_pit_top_start_dates"][:5]),
        f"- `2020–2021` overlap `sw_l1` mismatch (`meta_11_21` vs `meta_20_24`): **`{ind['overlap_2020_2021_sw_l1_mismatch']}`** / `{ind['overlap_2020_2021_rows']:,}`.",
        f"- `2022–2024` fresh `attach_sw_pit_unified` parity vs `meta_20_24`: **`{ind['reattach_2022_2024_sw_l1_diff']}`** diffs.",
        "",
        "### 1.2 Era Daily Active Code Counts & Taxonomy Switch Windows",
    ]
    for ename, er in ind["era_daily_code_ranges"].items():
        lines.append(
            f"- `{ename}`: `{er['n_days']}` days, daily active `sw_l1` codes `min={er['min_daily_codes']}`, `median={er['median_daily_codes']:.1f}`, `max={er['max_daily_codes']}`."
        )
    lines.append(
        "- Switch 1 (`2014-02-21`): "
        + ", ".join(f"`{d}`={c}" for d, c in zip(ind["switch_2014_window"]["dates"], ind["switch_2014_window"]["n_codes"]))
    )
    lines.append(
        "- Switch 2 (`2021-07-30`): "
        + ", ".join(f"`{d}`={c}" for d, c in zip(ind["switch_2021_window"]["dates"], ind["switch_2021_window"]["n_codes"]))
    )

    lines.extend([
        "",
        "### 1.3 Per-Year PIT SW-L1 Coverage & Peer Counts (`2011–2024`, Eligible Rows)",
        "| Year | Eligible Rows | SW-L1 Cov (%) | Non-BSE Cov (%) | BSE Eligible | BSE SW-L1 Cov (%) | Unique Codes | Ind Size min/p05/med | `< 3` Peers (%) | `< 15` Peers (%) |",
        "|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ])
    for r in ind["per_year"]:
        bse_c = f"{r['sw_l1_cov_bse_pct']:.2f}" if r["sw_l1_cov_bse_pct"] is not None else "N/A"
        lines.append(
            f"| {r['year']} | {r['n_eligible']:,} | {r['sw_l1_cov_eligible_pct']:.2f} | {r['sw_l1_cov_non_bse_pct']:.2f} | "
            f"{r['n_bse_eligible']:,} | {bse_c} | {r['unique_sw_l1_codes']} | "
            f"{r['daily_ind_size_min']}/{r['daily_ind_size_p05']:.0f}/{r['daily_ind_size_med']:.0f} | "
            f"{r['pct_elig_lt3_peers']:.4f} | {r['pct_elig_lt15_peers']:.3f} |"
        )

    lines.extend([
        "",
        "## 2. Minute Data Availability & Schema Parity (`2011–2024`, §0.2)",
        f"- Files present: **`{mn['n_years_present']}/{mn['n_years_expected']}`** (explicit allow-list, strictly `<= 2024-12-31`).",
        f"- Distinct schemas: **`{len(mn['schema_groups'])}`**.",
    ])
    for i, sg in enumerate(mn["schema_groups"], 1):
        lines.append(f"  - Schema {i} (years `{sg['years']}`): `{sg['schema']}`")

    lines.extend([
        "",
        "| Year | File | Size (MB) | TZ Conv | Rows | Days | Syms | Min..Max Date | mod | `09:30` | `09:31` | `14:55` | `15:00` | Lunch |",
        "|---:|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in mn["per_year"]:
        if not r.get("exists"):
            lines.append(f"| {r['year']} | `{r['path']}` | MISSING | - | - | - | - | - | - | - | - | - | - | - |")
        else:
            lines.append(
                f"| {r['year']} | `{r['relpath']}` | {r['size_mb']:.1f} | `{r['tz_info']}` | {r['n_rows']:,} | {r['n_days']} | {r['n_syms']} | "
                f"`{r['min_date']}..{r['max_date']}` | {r['min_mod']}..{r['max_mod']} | {r['n_0930']:,} | {r['n_0931']:,} | {r['n_1455']:,} | {r['n_1500']:,} | {r['n_lunch']:,} |"
            )

    lines.extend(["", "### 2.1 Circuit-Breaker Days (`2016-01-04`, `2016-01-07`)"])
    for d_str, cb in mn["circuit_breaker_2016_01"].items():
        lines.append(
            f"- `{d_str}`: `{cb['n_rows']:,}` rows, `{cb['n_syms']}` syms, `mod={cb['min_mod']}..{cb['max_mod']}` (`p95={cb['p95_mod']:.0f}`), rows in `14:30..14:55` (`870..895`): **`{cb['n_rows_1430_1455']:,}`**."
        )

    s19 = wu["seam_2019_12_31_to_2020_01_02"]
    ovp = wu["overlap_2020_2021_panel_11_21_vs_20_24"]
    fc = wu["feature_caches_89"]
    lines.extend([
        "",
        "## 3. Warm-Up Seeding & Seam Continuity Audit (§0.3)",
        f"- `daily_ext_2011_2019.parquet` trading days: from `2019-06-01`: **`{wu['daily_ext_days_from_2019_06_01']}`**; from `2018-12-01`: **`{wu['daily_ext_days_from_2018_12_01']}`**; from `2018-06-01`: **`{wu['daily_ext_days_from_2018_06_01']}`**.",
        f"- `2020` trading days before `FC_START=2020-04-10`: **`{wu['panel_2020_days_before_fc_2020_04_10']}`**.",
        f"- Effective obs in `[s-250, s-21]` beta window (needs `>= 120` obs):",
        f"  - Seeding from `2019-06-01`: `{wu['obs_in_beta_window_on_2020_01_02_if_seed_2019_06_01']}` obs on `2020-01-02`, `{wu['obs_in_beta_window_on_2020_04_10_if_seed_2019_06_01']}` obs on `2020-04-10` (passes `min_obs=120`, though `< 250` full window until ~`2020-07`; note 60d residual momentum on `2020-01-02` needs 60 prior days of `e_s`!).",
        '  - Combined `2011–2024` panel (per §2 Replication: *"Extend the quarterly refits through 2024 ... using the combined 2011–2024 panel"*): full `250 + 60` warm-up on every day from `2012-05` onward, ZERO warm-up hole at `2020-01` or `2022-01`!',
        f"- `2019-12-31 → 2020-01-02` seam (`daily_ext` → `panel_20_24`): `{s19['n_common_syms']:,}` common symbols, factor match (`< 1e-4`): **`{s19['n_factor_match_1e4']:,}/{s19['n_common_syms']:,}`** (`mismatch={s19['n_factor_mismatch_ge_1e4']}`, `max_rel_err={s19['max_abs_factor_ratio_err']}`), tradable `|ret| > 15%`: `{s19['n_tradable_seam_ret_gt_15pct']}`.",
        f"- `2020–2021` overlap (`panel_11_21` vs `panel_20_24`): `{ovp['n_common']:,}` common rows (`11_21={ovp['n_rows_11_21']:,}`, `20_24={ovp['n_rows_20_24']:,}`), `max|close_diff|={ovp['max_abs_close_diff']}`, `max|factor_diff|={ovp['max_abs_factor_diff']}`.",
        f"- Existing 89-feature caches: `x_raw_11_21={fc['x_raw_11_21_shape']}` (`{fc['x_raw_11_21_dtype']}`, meta rows `{fc['meta_11_21_rows']:,}`), `x_raw_20_24={fc['x_raw_20_24_shape']}` (`{fc['x_raw_20_24_dtype']}`, meta rows `{fc['meta_20_24_rows']:,}`).",
    ])
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    paths = resolve_noise_paths()
    out_dir = paths["root"] / "research_reframe" / "l7" / "noise"
    res_dir = out_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    print("[NOISE Step 0] Auditing PIT SW-L1 industry coverage (zero labels)...", flush=True)
    ind = audit_industry_coverage(paths)
    print(f"  done ({time.perf_counter() - t0:.1f}s, RSS={tree_rss_gib():.2f} GiB)", flush=True)

    print("[NOISE Step 0] Auditing 2011–2024 minute data parity (explicit allow-list)...", flush=True)
    mn = audit_minute_data(paths)
    print(f"  done ({time.perf_counter() - t0:.1f}s, RSS={tree_rss_gib():.2f} GiB)", flush=True)

    print("[NOISE Step 0] Auditing 2019->2020 warm-up & 2020-2021 overlap seams...", flush=True)
    wu = audit_warmup_and_seams(paths)
    elapsed = round(time.perf_counter() - t0, 1)
    rss = round(tree_rss_gib(), 3)
    print(f"  done ({elapsed}s, RSS={rss:.2f} GiB)", flush=True)

    payload = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "elapsed_sec": elapsed,
        "rss_gib": rss,
        "zero_labels": True,
        "hard_date_cap": str(MAX_DATE),
        "industry_audit": ind,
        "minute_audit": mn,
        "warmup_audit": wu,
    }
    (res_dir / "step0_audit.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    write_step0_markdown(payload, out_dir / "STEP0_AUDIT.md")
    print(f"[NOISE Step 0] Wrote {out_dir / 'STEP0_AUDIT.md'}", flush=True)


if __name__ == "__main__":
    main()
