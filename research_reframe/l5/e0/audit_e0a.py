"""E0'-A Exploratory Audit (post-hoc, NOT part of hypothesis testing).

Explains the paradox on fold 2025 (2024 validation, 224 days) between:
  - 1M L4 orthogonal IC = 0.0517 (Holm p = 0.034)
  - 1M L4 + L3 0.5/0.5 blend gain = +0.0012 (HAC6 t = 0.14)

Reuses the archived 1M L4 validation predictions and L3 audit validation predictions
purely on CPU (no GPU, no test-year access, strictly date < 2025-01-01).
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
from ...l4.common import CODE as L4_CODE, DATA as L4_DATA
from ...l4.engineering_v2 import stage_f_report as R
from ...l4.grid_metrics import execution_mask
from .stats import hac_stats, paired_comparison

FOLD = 2025
VAL_YEAR = 2024
DEFAULT_OUT = OUT / "l5" / "e0" / "results" / "e0a_audit.json"


def _compute_daily_rho_and_residual(
    l4_rank: np.ndarray,
    l3_rank: np.ndarray,
    days: np.ndarray,
) -> tuple[pl.DataFrame, np.ndarray]:
    """Compute daily cross-sectional correlation rho_t(L4, L3) and OLS residual L4 | L3."""
    res = np.empty(len(l4_rank), dtype=np.float64)
    rows: list[dict[str, Any]] = []
    for d in np.unique(days):
        t = np.flatnonzero(days == d)
        x = l3_rank[t] - l3_rank[t].mean()
        y = l4_rank[t] - l4_rank[t].mean()
        xx = float(x @ x)
        yy = float(y @ y)
        xy = float(x @ y)
        beta = xy / xx if xx > 0 else 0.0
        r = y - beta * x
        res[t] = r
        rho = xy / np.sqrt(xx * yy) if (xx > 0 and yy > 0) else float("nan")
        res_var_share = max(0.0, 1.0 - rho * rho) if np.isfinite(rho) else float("nan")
        rows.append(
            dict(
                day=int(d),
                n=int(len(t)),
                rho=float(rho),
                beta=float(beta),
                res_var_share=float(res_var_share),
                res_std_ratio=float(np.sqrt(res_var_share)) if np.isfinite(res_var_share) else float("nan"),
            )
        )
    return pl.DataFrame(rows).sort("day"), res


def _audit_one_measure(
    name: str,
    days: np.ndarray,
    l4_raw: np.ndarray,
    l3_raw: np.ndarray,
    truth: np.ndarray,
) -> dict[str, Any]:
    l4 = R.daily_rank(l4_raw, days)
    l3 = R.daily_rank(l3_raw, days)

    d_l3 = R.mean_ic(days, l3, truth)
    d_l4 = R.mean_ic(days, l4, truth)
    rho_df, res = _compute_daily_rho_and_residual(l4, l3, days)
    d_orth = R.mean_ic(days, res, truth)

    # Join daily tables
    joined = (
        rho_df.join(d_l3.select("day", pl.col("ic").alias("ic_l3")), on="day", how="inner")
        .join(d_l4.select("day", pl.col("ic").alias("ic_l4")), on="day", how="inner")
        .join(d_orth.select("day", pl.col("ic").alias("ic_orth")), on="day", how="inner")
        .sort("day")
    )

    rho_vals = joined["rho"].to_numpy()
    rv_vals = joined["res_var_share"].to_numpy()
    orth_vals = joined["ic_orth"].to_numpy()

    # Quantiles of daily rho_t and residual variance share 1 - rho_t^2
    qs = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
    rho_dist = dict(
        mean=float(np.nanmean(rho_vals)),
        std=float(np.nanstd(rho_vals, ddof=1)),
        quantiles={f"q{int(q*100):02d}": float(np.nanquantile(rho_vals, q)) for q in qs},
    )
    res_var_dist = dict(
        mean=float(np.nanmean(rv_vals)),
        std=float(np.nanstd(rv_vals, ddof=1)),
        quantiles={f"q{int(q*100):02d}": float(np.nanquantile(rv_vals, q)) for q in qs},
    )

    # Stratify orthogonal IC by rho_t quartiles (Q1 lowest rho -> Q4 highest rho)
    edges = np.nanquantile(rho_vals, [0.0, 0.25, 0.5, 0.75, 1.0])
    strata: list[dict[str, Any]] = []
    for q_idx in range(4):
        lo, hi = float(edges[q_idx]), float(edges[q_idx + 1])
        if q_idx < 3:
            mask = (rho_vals >= lo) & (rho_vals < hi)
        else:
            mask = (rho_vals >= lo) & (rho_vals <= hi)
        sub_orth = orth_vals[mask]
        sub_rho = rho_vals[mask]
        sub_rv = rv_vals[mask]
        sub_l3 = joined["ic_l3"].to_numpy()[mask]
        sub_l4 = joined["ic_l4"].to_numpy()[mask]
        # 50/50 blend gain on this stratum
        d_b50 = R.mean_ic(days, 0.5 * l4 + 0.5 * l3, truth).sort("day")
        b50_delta = (d_b50["ic"].to_numpy() - joined["ic_l3"].to_numpy())[mask]
        # Residual-std-weighted orthogonal IC = sqrt(1 - rho_t^2) * orth_ic_t
        w_orth = np.sqrt(sub_rv) * sub_orth
        strata.append(
            dict(
                quartile=f"Q{q_idx + 1}",
                rho_lo=lo,
                rho_hi=hi,
                days=int(mask.sum()),
                mean_rho=float(np.nanmean(sub_rho)),
                mean_res_var_share=float(np.nanmean(sub_rv)),
                mean_ic_l3=float(np.nanmean(sub_l3)),
                mean_ic_l4=float(np.nanmean(sub_l4)),
                mean_orth_ic=float(np.nanmean(sub_orth)),
                orth_hac6_t=float(hac_stats(sub_orth, lags=6)["t"]),
                mean_weighted_orth_ic=float(np.nanmean(w_orth)),
                mean_blend50_delta=float(np.nanmean(b50_delta)),
            )
        )

    # Correlation across days between rho_t and orth_ic_t
    fin = np.isfinite(rho_vals) & np.isfinite(orth_vals)
    corr_rho_orth = float(np.corrcoef(rho_vals[fin], orth_vals[fin])[0, 1])

    # Post-hoc blend weight sweep w in [0.00, 0.05, ..., 1.00]
    sweep: list[dict[str, Any]] = []
    best_row = None
    for w_int in range(0, 101, 5):
        w = w_int / 100.0
        b = R.mean_ic(days, w * l4 + (1.0 - w) * l3, truth)
        cmp = paired_comparison(b, d_l3, key_col="day", lags=6)
        row = dict(
            w=w,
            blend_ic=float(b["ic"].mean()),
            delta_vs_l3=cmp["delta"],
            se=cmp["se"],
            hac6_t=cmp["hac_t"],
            p_two_sided=cmp["p_two_sided"],
            days=cmp["days"],
        )
        sweep.append(row)
        if best_row is None or row["blend_ic"] > best_row["blend_ic"]:
            best_row = row

    # Fine 0.01 grid around best_row for exact post-hoc upper bound
    lo_w = max(0, int(round(best_row["w"] * 100)) - 5)
    hi_w = min(100, int(round(best_row["w"] * 100)) + 5)
    best_fine = best_row
    for w_int in range(lo_w, hi_w + 1):
        w = w_int / 100.0
        b = R.mean_ic(days, w * l4 + (1.0 - w) * l3, truth)
        cmp = paired_comparison(b, d_l3, key_col="day", lags=6)
        cand = dict(
            w=w,
            blend_ic=float(b["ic"].mean()),
            delta_vs_l3=cmp["delta"],
            se=cmp["se"],
            hac6_t=cmp["hac_t"],
            p_two_sided=cmp["p_two_sided"],
            days=cmp["days"],
        )
        if cand["blend_ic"] > best_fine["blend_ic"]:
            best_fine = cand

    return dict(
        measure=name,
        days=int(len(joined)),
        rows=int(len(days)),
        l3_ic=hac_stats(joined["ic_l3"].to_numpy(), lags=6),
        l4_ic=hac_stats(joined["ic_l4"].to_numpy(), lags=6),
        orth_ic=hac_stats(orth_vals, lags=6),
        weighted_orth_ic_mean=float(np.nanmean(np.sqrt(rv_vals) * orth_vals)),
        rho_distribution=rho_dist,
        res_var_share_distribution=res_var_dist,
        corr_rho_vs_orth_ic=corr_rho_orth,
        strata_by_rho_quartile=strata,
        blend_sweep=sweep,
        posthoc_optimal_blend=best_fine,
    )


def run_e0a_audit(out_path: Path | str = DEFAULT_OUT) -> dict[str, Any]:
    """Run E0'-A exploratory audit on fold 2025 (2024 validation, CPU-only)."""
    protocol_valid = L4_DATA / "protocol" / "2025_H5_valid.parquet"
    l3_pred_path = L4_CODE / "engineering_v2" / "results" / "l3_audit" / "H5_validation_predictions.parquet"
    arch_dir = L4_CODE / "runs" / "stage_F" / "archived_1M_predictions"

    va_keys = pl.read_parquet(protocol_valid)
    assert va_keys["date"].max() < dt.date(2025, 1, 1), "Validation keys must be strictly < 2025-01-01"

    # Load market + truth strictly < 2025-01-01
    market = (
        public_scan(OUT / "data" / "panel.parquet")
        .filter(pl.col("date") < pl.lit(dt.date(2025, 1, 1)))
        .select("symbol", "date", "day_id", "open", "close", "factor", "hold_resid5")
        .collect(engine="streaming")
    )

    va = va_keys.join(
        market.select("symbol", "date", pl.col("hold_resid5").alias("truth")),
        on=["symbol", "date"],
        how="left",
        maintain_order="left",
    )
    assert va["truth"].is_finite().all()

    base = pl.read_parquet(l3_pred_path)
    al = va.select("symbol", "date").join(
        base.select("symbol", "date", "prediction"),
        on=["symbol", "date"],
        how="left",
        maintain_order="left",
    )
    assert al["prediction"].null_count() == 0

    days = va["day_id"].to_numpy()
    truth = va["truth"].to_numpy()

    # Reconstruct 3-seed rank-ensembled 1M L4 predictions (exact stage_f_report.py / blend_diag.py logic)
    seed_files = [
        arch_dir / "pre_100_F2.npy",
        arch_dir / "pre_100_F2_s20261129.npy",
        arch_dir / "pre_100_F2_s20261130.npy",
    ]
    seed_ranks = [R.daily_rank(np.load(f), days) for f in seed_files]
    l4_ens = R.daily_rank(np.mean(seed_ranks, axis=0), days)
    l3_raw = al["prediction"].to_numpy()

    # Compute ex_open_limit execution mask using official grid_metrics.execution_mask
    ex_mask = execution_mask(va.select("symbol", "date", "day_id"), market.drop("hold_resid5"))

    result = dict(
        exploratory=True,
        note="Post-hoc exploratory audit on fold 2025 (2024 validation) only; NOT part of hypothesis testing.",
        fold=FOLD,
        validation_year=VAL_YEAR,
        test_access=False,
        holdout_access=False,
        all=_audit_one_measure("all", days, l4_ens, l3_raw, truth),
        ex_open_limit=_audit_one_measure(
            "ex_open_limit", days[ex_mask], l4_ens[ex_mask], l3_raw[ex_mask], truth[ex_mask]
        ),
    )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    res = run_e0a_audit()
    for m in ("all", "ex_open_limit"):
        r = res[m]
        print(
            f"[E0'-A {m}] days={r['days']} L3={r['l3_ic']['mean']:.5f} L4={r['l4_ic']['mean']:.5f} "
            f"orth={r['orth_ic']['mean']:.5f} (t={r['orth_ic']['t']:.2f}) "
            f"mean_rho={r['rho_distribution']['mean']:.3f} std_rho={r['rho_distribution']['std']:.3f} "
            f"opt_w={r['posthoc_optimal_blend']['w']:.2f} opt_delta={r['posthoc_optimal_blend']['delta_vs_l3']:+.5f} "
            f"(t={r['posthoc_optimal_blend']['hac6_t']:+.2f})"
        )
