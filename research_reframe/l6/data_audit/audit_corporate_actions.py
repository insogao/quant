"""Full pre-2025 corporate-action detector counts and factor-date semantics audit.

Strictly enforces `date <= 2024-12-31` (never reads test years >= 2025-01-01 or sealed >= 2026-10-01).
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ...dataset import OUT
from ...l4.access import public_scan
from ...l5.img.config import MAX_ALLOWED_DATE, PANEL_PATH
from ...l5.img.data import resolve_factor_path
from .corporate_actions import detect_unadjusted_corporate_actions, window_contaminated_by_suspect

RESULTS_DIR = OUT / "l6" / "data_audit" / "results"


def run_audit() -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = (
        public_scan(PANEL_PATH)
        .filter(pl.col("date") <= pl.lit(MAX_ALLOWED_DATE))
        .select(
            "symbol",
            "date",
            "day_id",
            "open",
            "high",
            "low",
            "close",
            "amount",
            "bars",
            "factor",
            "factor_known",
            "suspect_action",
        )
        .collect(engine="streaming")
        .sort(["symbol", "date"])
    )
    assert df["date"].max() <= MAX_ALLOWED_DATE

    min_market_date = df["date"].min()
    n_total = len(df)
    old_suspect = int(df["suspect_action"].sum())
    factor_missing = int((~df["factor_known"]).sum())
    zero_amt = int((df["amount"] <= 0).sum())

    # Run new detector with default tol=0.015 and active amount > 0
    det = detect_unadjusted_corporate_actions(
        df,
        tol=0.015,
        factor_change_eps=1e-6,
        require_contiguous=False,
        exclude_first_n_obs=0,
        min_active_amount=0.0,
    )

    # Add diagnostic columns: obs index, early-IPO indicator, board label, prev raw close, adj open gap, raw gap
    det = det.with_columns(
        pl.col("date").min().over("symbol").alias("sym_first_date"),
        pl.int_range(0, pl.len()).over("symbol").alias("sym_obs_idx"),
        pl.col("date").dt.year().alias("year"),
        pl.when(pl.col("symbol").str.ends_with("XBSE"))
        .then(pl.lit("BSE_30pct"))
        .when(pl.col("symbol").str.starts_with("688") | pl.col("symbol").str.starts_with("689"))
        .then(pl.lit("STAR_20pct"))
        .when(
            (pl.col("symbol").str.starts_with("300") | pl.col("symbol").str.starts_with("301") | pl.col("symbol").str.starts_with("302"))
            & (pl.col("date") >= pl.lit(dt.date(2020, 8, 24)))
        )
        .then(pl.lit("ChiNext_20pct"))
        .when(pl.col("symbol").str.starts_with("300") | pl.col("symbol").str.starts_with("301") | pl.col("symbol").str.starts_with("302"))
        .then(pl.lit("ChiNext_preAug2020_10pct"))
        .otherwise(pl.lit("Main_10pct"))
        .alias("board"),
        pl.when(pl.col("amount") > 0).then(pl.col("close").cast(pl.Float64)).otherwise(None).alias("_act_close"),
        pl.when(pl.col("amount") > 0).then(pl.col("open").cast(pl.Float64) * pl.col("factor").cast(pl.Float64)).otherwise(None).alias("adj_open_calc"),
        pl.when(pl.col("amount") > 0).then(pl.col("day_id")).otherwise(None).alias("_act_day"),
    )
    det = det.with_columns(
        pl.col("_act_close").forward_fill().shift(1).over("symbol").alias("prev_raw_close"),
        pl.col("adj_close_calc").forward_fill().shift(1).over("symbol").alias("prev_adj_close"),
        (pl.col("day_id") - pl.col("_act_day").forward_fill().shift(1).over("symbol")).alias("active_day_gap"),
        ((pl.col("sym_first_date") > pl.lit(min_market_date)) & (pl.col("sym_obs_idx") < 5)).alias("is_early_ipo_5d"),
    )
    det = det.with_columns(
        (pl.col("open").cast(pl.Float64) / pl.col("prev_raw_close") - 1.0).alias("raw_open_gap"),
        (pl.col("close").cast(pl.Float64) / pl.col("prev_raw_close") - 1.0).alias("raw_cc_ret"),
        (pl.col("adj_open_calc") / pl.col("prev_adj_close") - 1.0).alias("adj_open_gap"),
    ).drop(["_act_close", "_act_day"])

    # 1. Tolerance sensitivity counts (both all active rows and seasoned contiguous rows)
    tol_sensitivity: dict[str, dict[str, int]] = {}
    for tol in (0.0, 0.005, 0.015, 0.030, 0.050):
        cond = (
            pl.col("adj_close_gap").is_not_null()
            & pl.col("adj_close_gap").is_finite()
            & (pl.col("adj_close_gap").abs() > (pl.col("board_limit") + tol))
            & pl.col("factor_unchanged")
        )
        sub = det.filter(cond)
        sub_seasoned = sub.filter(~pl.col("is_early_ipo_5d"))
        sub_seasoned_contig = sub_seasoned.filter(pl.col("is_contiguous_day"))
        tol_sensitivity[f"tol_{tol:.3f}"] = {
            "total_flagged": len(sub),
            "unique_symbols": int(sub["symbol"].n_unique()),
            "early_ipo_5d": int(sub["is_early_ipo_5d"].sum()),
            "seasoned_all": len(sub_seasoned),
            "seasoned_contiguous": len(sub_seasoned_contig),
            "seasoned_post_halt": len(sub_seasoned) - len(sub_seasoned_contig),
            "seasoned_negative_drop": int((sub_seasoned["adj_close_gap"] < 0).sum()),
            "seasoned_positive_jump": int((sub_seasoned["adj_close_gap"] > 0).sum()),
        }

    # Detailed breakdown at default tol=0.015
    flagged = det.filter(pl.col("suspect_action_v2"))
    flagged_seasoned = flagged.filter(~pl.col("is_early_ipo_5d"))
    flagged_seasoned_contig = flagged_seasoned.filter(pl.col("is_contiguous_day"))

    by_board = (
        flagged.group_by("board")
        .agg(
            pl.len().alias("total"),
            pl.col("is_early_ipo_5d").sum().alias("early_ipo_5d"),
            (~pl.col("is_early_ipo_5d")).sum().alias("seasoned"),
            ((~pl.col("is_early_ipo_5d")) & pl.col("is_contiguous_day")).sum().alias("seasoned_contiguous"),
            ((~pl.col("is_early_ipo_5d")) & (pl.col("adj_close_gap") < 0)).sum().alias("seasoned_neg"),
            ((~pl.col("is_early_ipo_5d")) & (pl.col("adj_close_gap") > 0)).sum().alias("seasoned_pos"),
        )
        .sort("total", descending=True)
        .to_dicts()
    )
    by_year = (
        flagged.group_by("year")
        .agg(
            pl.len().alias("total"),
            pl.col("is_early_ipo_5d").sum().alias("early_ipo_5d"),
            (~pl.col("is_early_ipo_5d")).sum().alias("seasoned"),
            ((~pl.col("is_early_ipo_5d")) & pl.col("is_contiguous_day")).sum().alias("seasoned_contiguous"),
        )
        .sort("year")
        .to_dicts()
    )

    sample_cols = [
        "symbol", "date", "board", "board_limit", "active_day_gap", "sym_obs_idx",
        "prev_raw_close", "open", "close", "factor", "factor_ratio",
        "raw_open_gap", "adj_open_gap", "adj_close_gap",
    ]
    top_neg_seasoned = (
        flagged_seasoned.sort("adj_close_gap").head(20).select(sample_cols).to_dicts()
    )
    top_pos_seasoned = (
        flagged_seasoned.sort("adj_close_gap", descending=True).head(20).select(sample_cols).to_dicts()
    )

    # Window contamination impact (60d and 250d) on dense [S, T]
    syms = sorted(det["symbol"].unique().to_list())
    s_map = pl.DataFrame({"symbol": syms, "si": np.arange(len(syms), dtype=np.int32)})
    t_cnt = int(det["day_id"].max()) + 1
    det_idx = det.select("symbol", "day_id", "amount", "bars", "suspect_action_v2", "is_early_ipo_5d").join(s_map, on="symbol", how="left")
    si = det_idx["si"].to_numpy()
    di = det_idx["day_id"].to_numpy()
    active_mask = (det_idx["amount"].to_numpy() > 0) & (det_idx["bars"].to_numpy() >= 200)

    sus_all_mat = np.zeros((len(syms), t_cnt), dtype=bool)
    s_flags = det_idx["suspect_action_v2"].to_numpy()
    sus_all_mat[si[s_flags], di[s_flags]] = True

    sus_seas_mat = np.zeros((len(syms), t_cnt), dtype=bool)
    s_seas = s_flags & (~det_idx["is_early_ipo_5d"].to_numpy())
    sus_seas_mat[si[s_seas], di[s_seas]] = True

    window_impact: dict[str, dict[str, float | int]] = {}
    n_active_rows = int(active_mask.sum())
    for label, mat in (("all_flagged", sus_all_mat), ("seasoned_only_flagged", sus_seas_mat)):
        for w in (20, 60, 250):
            contam = window_contaminated_by_suspect(mat, w)
            hit = int(contam[si[active_mask], di[active_mask]].sum())
            window_impact[f"{label}_w{w}"] = {
                "contaminated_active_rows": hit,
                "active_rows_total": n_active_rows,
                "contaminated_rate": hit / max(n_active_rows, 1),
            }

    # 2. Factor-date semantics audit on actual_action days (2020-01-02..2024-12-31)
    actions = det.filter(pl.col("actual_action"))
    actions_contig = actions.filter(pl.col("is_contiguous_day"))
    actions_large = actions_contig.filter((pl.col("factor_ratio") - 1.0).abs() >= 0.15)

    def _action_stats(sub: pl.DataFrame) -> dict[str, Any]:
        if len(sub) == 0:
            return {"count": 0}
        raw_og_ex = (sub["raw_open_gap"].abs() > (sub["board_limit"] + 0.015)).sum()
        adj_og_ex = (sub["adj_open_gap"].abs() > (sub["board_limit"] + 0.015)).sum()
        raw_cc_ex = (sub["raw_cc_ret"].abs() > (sub["board_limit"] + 0.015)).sum()
        adj_cc_ex = (sub["adj_close_gap"].abs() > (sub["board_limit"] + 0.015)).sum()
        return {
            "count": len(sub),
            "unique_symbols": int(sub["symbol"].n_unique()),
            "raw_open_gap_median": float(sub["raw_open_gap"].median()),
            "adj_open_gap_median": float(sub["adj_open_gap"].median()),
            "raw_cc_ret_median": float(sub["raw_cc_ret"].median()),
            "adj_cc_ret_median": float(sub["adj_close_gap"].median()),
            "raw_open_gap_exceed_limit": int(raw_og_ex),
            "adj_open_gap_exceed_limit": int(adj_og_ex),
            "raw_cc_ret_exceed_limit": int(raw_cc_ex),
            "adj_cc_ret_exceed_limit": int(adj_cc_ex),
            "raw_open_gap_exceed_rate": float(raw_og_ex / len(sub)),
            "adj_open_gap_exceed_rate": float(adj_og_ex / len(sub)),
            "raw_cc_ret_exceed_rate": float(raw_cc_ex / len(sub)),
            "adj_cc_ret_exceed_rate": float(adj_cc_ex / len(sub)),
        }

    # Check neighboring days t-1 and t+1 around large actions (factor_ratio >= 1.15) to detect +/-1d shift
    det_neighbors = det.with_columns(
        pl.col("actual_action").shift(-1).over("symbol").fill_null(False).alias("next_is_action"),
        pl.col("factor_ratio").shift(-1).over("symbol").fill_null(1.0).alias("next_factor_ratio"),
        pl.col("actual_action").shift(1).over("symbol").fill_null(False).alias("prev_is_action"),
        pl.col("factor_ratio").shift(1).over("symbol").fill_null(1.0).alias("prev_factor_ratio"),
    )
    large_prev_day = det_neighbors.filter(
        pl.col("next_is_action") & ((pl.col("next_factor_ratio") - 1.0).abs() >= 0.15) & pl.col("is_contiguous_day")
    )
    large_next_day = det_neighbors.filter(
        pl.col("prev_is_action") & ((pl.col("prev_factor_ratio") - 1.0).abs() >= 0.15) & pl.col("is_contiguous_day")
    )

    neighbor_shift_audit = {
        "large_actions_t_minus_1_count": len(large_prev_day),
        "large_actions_t_minus_1_adj_cc_exceed": int((large_prev_day["adj_close_gap"].abs() > (large_prev_day["board_limit"] + 0.015)).sum()),
        "large_actions_t_minus_1_adj_og_exceed": int((large_prev_day["adj_open_gap"].abs() > (large_prev_day["board_limit"] + 0.015)).sum()),
        "large_actions_t_plus_1_count": len(large_next_day),
        "large_actions_t_plus_1_adj_cc_exceed": int((large_next_day["adj_close_gap"].abs() > (large_next_day["board_limit"] + 0.015)).sum()),
        "large_actions_t_plus_1_adj_og_exceed": int((large_next_day["adj_open_gap"].abs() > (large_next_day["board_limit"] + 0.015)).sum()),
    }

    # Inspect any contiguous actual_action day where |adj_open_gap| > board_limit + 0.015 OR |adj_close_gap| > board_limit + 0.015
    bad_actions = actions_contig.filter(
        (pl.col("adj_open_gap").abs() > (pl.col("board_limit") + 0.015))
        | (pl.col("adj_close_gap").abs() > (pl.col("board_limit") + 0.015))
    ).sort(pl.col("adj_close_gap").abs(), descending=True)

    # Sample of known iconic ex-rights events (blue chips + top large splits)
    known_syms = ["300750.XSHE", "600519.XSHG", "601318.XSHG", "000858.XSHE", "002594.XSHE"]
    known_events: list[dict[str, Any]] = []
    for sym in known_syms:
        sub_act = actions_contig.filter(pl.col("symbol") == sym).sort("factor_ratio", descending=True).head(2)
        for row in sub_act.select(sample_cols).to_dicts():
            known_events.append(row)

    top_splits = actions_contig.sort("factor_ratio", descending=True).head(10).select(sample_cols).to_dicts()

    # Verify non-trading-day factor dates (e.g. if a factor date falls on a weekend/holiday, does backward asof apply on next trading day?)
    fp = resolve_factor_path()
    fdf = pl.read_parquet(fp).filter(
        pl.col("d").is_between(dt.date(2020, 1, 2), MAX_ALLOWED_DATE)
    )
    panel_dates = det.select("date").unique()
    f_on_trading = fdf.join(panel_dates, left_on="d", right_on="date", how="inner")
    f_off_trading = fdf.join(panel_dates, left_on="d", right_on="date", how="anti")

    summary = {
        "max_date_audited": str(MAX_ALLOWED_DATE),
        "panel_rows": n_total,
        "old_suspect_action_rows": old_suspect,
        "factor_missing_rows": factor_missing,
        "zero_amount_rows": zero_amt,
        "tolerance_sensitivity": tol_sensitivity,
        "default_tol_0_015_by_board": by_board,
        "default_tol_0_015_by_year": by_year,
        "window_contamination_impact": window_impact,
        "top_20_negative_seasoned_flagged": top_neg_seasoned,
        "top_20_positive_seasoned_flagged": top_pos_seasoned,
        "actual_actions_audit": {
            "all_actual_actions": _action_stats(actions),
            "contiguous_actual_actions": _action_stats(actions_contig),
            "contiguous_large_actions_ge_15pct": _action_stats(actions_large),
            "neighbor_shift_audit_ge_15pct": neighbor_shift_audit,
            "contiguous_actions_exceeding_limit_count": len(bad_actions),
            "contiguous_actions_exceeding_limit_sample": bad_actions.head(20).select(sample_cols).to_dicts(),
            "factor_table_dates_2020_2024": {
                "total_events": len(fdf),
                "on_trading_days": len(f_on_trading),
                "on_non_trading_days": len(f_off_trading),
                "sample_non_trading_events": f_off_trading.head(10).to_dicts(),
            },
            "known_blue_chip_ex_rights_sample": known_events,
            "top_10_largest_splits_sample": top_splits,
        },
    }
    out_path = RESULTS_DIR / "audit_corporate_actions.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"Saved {out_path}")
    print("Tolerance sensitivity:", json.dumps(tol_sensitivity, indent=2))
    print("Window impact:", json.dumps(window_impact, indent=2))
    print("Contiguous actual actions:", json.dumps(summary["actual_actions_audit"]["contiguous_actual_actions"], indent=2))
    print("Large actions (>=15%):", json.dumps(summary["actual_actions_audit"]["contiguous_large_actions_ge_15pct"], indent=2))
    print("Neighbor shift audit:", json.dumps(neighbor_shift_audit, indent=2))
    return summary


if __name__ == "__main__":
    run_audit()
