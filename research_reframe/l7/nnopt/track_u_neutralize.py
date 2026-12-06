"""L7 NNOPT Amendment v0.2b Part 2 — Track U (`l7/nnopt/track_u_neutralize.py`):
Numerai-Style Post-Hoc Partial Neutralization vs DR11 Liquidity-Balanced B & Combination.

All Track U results are strictly DESCRIPTIVE ONLY (v0.2b arrived after v0.2 P1/P2 test results).
Implements every item in Amendment v0.2b §2:
- Cross-sectional partial neutralization per day `d`:
    `p_neut = p - phi * X (X^T X)^+ X^T p`  (with intercept, Moore-Penrose lstsq)
  where `X = [rank amount20, rank vol20, rank IVOL20, rank ret20, rank sg0-beta(60d), board dummies, sw_l1 dummies]`
  plus an `"X without sw_l1"` variant; `phi in {0, 0.25, 0.50, 0.75, 1.00}`.
- Applied to `L1_expanding_M` and best N (`N4_pre_expanding_M`), plus descriptive `B1_50_50_blend`.
- `phi` selected strictly on `2021-07..2021-12` by daily-IC Sharpe (`mean(IC_d) / std(IC_d)`).
- Full `phi` surface on `2022–2024` with parallel `POOL 8` Module B (`M=100, q=30%, h=5d, 1M`) ledgers
  across three lenses (`Full`, `ex-BSE`, `ex-2024-09..11`) + per year (`2022, 2023, 2024`).
- Direct comparison against DR11 Liquidity-Balanced B (`tercile_caps=(33, 33, 34)` from `l7/dr/DR11/run_dr11.py`)
  AND the combination (`Neutralized score + DR11 B_LiqBal`).
- Per-day exposure audit of raw vs neutralized scores to every `X` column + `R²` explained by `X`.
- Exact max-drawdown-window attribution (peak-to-trough dates, `sg0/sg1/sg2` & `BSE` held shares,
  factor exposures, and portfolio `sg0-beta` during MDD window).
- Writes `l7/nnopt/REPORT_v02b.md` combining Part 1 (6+6 parity configs) & Part 2 (Track U).
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=10)

import datetime as dt
import gc
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats as sp_stats

from research_reframe.common.config import (
    EX_EPISODE_END,
    EX_EPISODE_START,
    REFRAME_ROOT,
    assert_max_date_le_2024,
    sha256_file,
)
from research_reframe.common.data import is_bse_expr, load_explicit_predictions, load_truncated_panel, trim_panel_to_work_window
from research_reframe.common.ledger import LoserExitPolicy, prepare_market, run_loser_exit_ledger
from research_reframe.common.logging import log_attempt
from research_reframe.common.report import (
    format_three_lens_returns_table,
    geometric_summary,
    summarize_three_lens_returns,
)
from research_reframe.common.resources import tree_rss_gib
from research_reframe.common.stats import newey_west_mean
from research_reframe.common.walkforward import daily_signal_turnover
from research_reframe.l7.dr.DR11.run_dr11 import build_causal_sg_map, run_tercile_constrained_b_ledger
from research_reframe.l7.dr.dr_utils import precompute_signals_map
from research_reframe.l7.mf.data_build import CANON_SW_TO_IDX, SW_CROSSWALK
from research_reframe.l7.nnopt.data_prep import build_or_load_2020_2024_cache
from research_reframe.l7.nnopt.l1_select import SEL_END, SEL_START
from research_reframe.l7.nnopt.l1_surface_and_report_w import (
    POOL_WORKERS_LEDGER,
    PREDS_DIR,
    PREREG_PATH,
    TEST_END,
    TEST_START,
)
from research_reframe.l7.nnopt.step0_audit import RESULTS_DIR
from research_reframe.l7.nnopt.v02b_parity_configs import V02B_PARITY_JSON
from research_reframe.ranking_v2 import daily_ic

NNOPT_DIR = REFRAME_ROOT / "l7" / "nnopt"
TRACK_U_JSON = RESULTS_DIR / "track_u_summary.json"
REPORT_V02B_MD = NNOPT_DIR / "REPORT_v02b.md"
PHI_GRID: tuple[float, ...] = (0.0, 0.25, 0.50, 0.75, 1.0)
CONT_FACTOR_NAMES: tuple[str, ...] = ("amount20", "vol20", "ivol20", "ret20", "sg0_beta60")
POLICY_B_PRIMARY = LoserExitPolicy(m=100, h=5, exit_mode="percentile", exit_q=0.30, capital=1e6)


def build_causal_exposure_table(meta: pl.DataFrame) -> pl.DataFrame:
    """Build strictly causal (`<= d` close) daily exposure columns aligned to `meta`:
    `rank amount20`, `rank vol20`, `rank IVOL20`, `rank ret20`, `rank sg0-beta(60d)`,
    `board` (int code 0..3), and canonical PIT `sw_l1` (int code 0..27 or -1).
    """
    p = load_truncated_panel(
        use_cache=True,
        columns=["symbol", "date", "adj_close", "amount", "vol20", "size_group", "board", "sw_l1"],
    ).sort(["symbol", "date"])
    assert_max_date_le_2024(p, "track_u_panel")

    # Daily stock return (causal <= d close)
    p = p.with_columns(
        (pl.col("adj_close") / pl.col("adj_close").shift(1).over("symbol") - 1.0).alias("_r1"),
        pl.col("amount").cast(pl.Float64).rolling_mean(window_size=20, min_samples=5).over("symbol").alias("_amt20"),
        (pl.col("adj_close") / pl.col("adj_close").shift(20).over("symbol") - 1.0).alias("_ret20"),
    )

    # Daily EW market return and sg0 (micro-cap size_group==0) EW daily return (causal <= d close)
    mkt_d = (
        p.filter(pl.col("_r1").is_finite() & (pl.col("amount") > 0))
        .group_by("date")
        .agg(
            pl.col("_r1").mean().alias("_r_ew"),
            pl.col("_r1").filter(pl.col("size_group") == 0).mean().alias("_r_sg0"),
        )
        .sort("date")
    )
    p = p.join(mkt_d, on="date", how="left").sort(["symbol", "date"])

    # Causal IVOL20 = trailing 20d std of (r1 - r_ew) and causal sg0-beta(60d) = cov_60(r1, r_sg0) / var_60(r_sg0)
    p = p.with_columns(
        (pl.col("_r1") - pl.col("_r_ew")).rolling_std(window_size=20, min_samples=10).over("symbol").alias("_ivol20"),
        (pl.col("_r1") * pl.col("_r_sg0")).alias("_xy"),
        (pl.col("_r_sg0") * pl.col("_r_sg0")).alias("_xx"),
    ).with_columns(
        pl.col("_xy").rolling_mean(window_size=60, min_samples=20).over("symbol").alias("_m_xy"),
        pl.col("_r1").rolling_mean(window_size=60, min_samples=20).over("symbol").alias("_m_x"),
        pl.col("_r_sg0").rolling_mean(window_size=60, min_samples=20).over("symbol").alias("_m_y"),
        pl.col("_xx").rolling_mean(window_size=60, min_samples=20).over("symbol").alias("_m_yy"),
    ).with_columns(
        (
            (pl.col("_m_xy") - pl.col("_m_x") * pl.col("_m_y"))
            / pl.max_horizontal(pl.col("_m_yy") - pl.col("_m_y") * pl.col("_m_y"), pl.lit(1e-8))
        ).clip(-5.0, 5.0).alias("_sg0_beta60")
    )

    j = meta.select("symbol", "date", "day_id", "eligible", "is_bse", "size_group").join(
        p.select("symbol", "date", "_amt20", "vol20", "_ivol20", "_ret20", "_sg0_beta60", "board", "sw_l1"),
        on=["symbol", "date"], how="left", maintain_order="left",
    )

    # Cross-sectional centered ranks in [-0.5, 0.5] per day over eligible names
    def _rank_col(col: str, alias: str) -> pl.Expr:
        v = pl.when(pl.col("eligible") & pl.col(col).is_finite()).then(pl.col(col).cast(pl.Float64)).otherwise(None)
        rk = v.rank(method="average").over("day_id")
        cnt = v.count().over("day_id")
        return pl.when(cnt > 1).then((rk - 1.0) / (cnt - 1.0) - 0.5).otherwise(0.0).fill_null(0.0).cast(pl.Float32).alias(alias)

    # Canonical board codes (0=MAIN, 1=CHINEXT, 2=STAR, 3=BSE) and canonical sw_l1 (0..27, -1=unknown)
    sw_map = {k: CANON_SW_TO_IDX[v] for k, v in SW_CROSSWALK.items()}
    j = j.with_columns(
        _rank_col("_amt20", "rk_amount20"),
        _rank_col("vol20", "rk_vol20"),
        _rank_col("_ivol20", "rk_ivol20"),
        _rank_col("_ret20", "rk_ret20"),
        _rank_col("_sg0_beta60", "rk_sg0_beta60"),
        pl.col("board").cast(pl.String).fill_null("MAIN").alias("board_str"),
        pl.col("sw_l1").cast(pl.String).replace_strict(sw_map, default=-1).cast(pl.Int16).alias("sw_canon"),
    )
    return j.select(
        "symbol", "date", "day_id", "eligible", "is_bse", "size_group",
        "rk_amount20", "rk_vol20", "rk_ivol20", "rk_ret20", "rk_sg0_beta60",
        "board_str", "sw_canon",
    )


def neutralize_day_vector(
    p: np.ndarray,
    X_cont: np.ndarray,      # (N_d, 5)
    board_code: np.ndarray,  # (N_d,) int in 0..B-1
    sw_code: np.ndarray,     # (N_d,) int in -1..27
    *,
    include_sw_l1: bool = True,
) -> tuple[np.ndarray, float]:
    """Return `(proj_p, r2)` where `proj_p = X (X^T X)^+ X^T p` (with intercept) for one trading day.

    Then for any `phi in [0, 1]`, `p_neut(phi) = p - phi * proj_p` is exact and takes O(1) extra work!
    """
    n = len(p)
    cols: list[np.ndarray] = [np.ones((n, 1), dtype=np.float64), np.nan_to_num(X_cont.astype(np.float64), nan=0.0)]
    # Board dummies
    u_b = np.unique(board_code)
    if len(u_b) > 1:
        b_mat = np.zeros((n, len(u_b)), dtype=np.float64)
        for j, b in enumerate(u_b):
            b_mat[:, j] = (board_code == b).astype(np.float64)
        cols.append(b_mat)
    # sw_l1 dummies
    if include_sw_l1:
        u_s = np.unique(sw_code)
        if len(u_s) > 1:
            s_mat = np.zeros((n, len(u_s)), dtype=np.float64)
            for j, s in enumerate(u_s):
                s_mat[:, j] = (sw_code == s).astype(np.float64)
            cols.append(s_mat)

    X = np.hstack(cols)
    pf = p.astype(np.float64)
    beta, _, _, _ = np.linalg.lstsq(X, pf, rcond=1e-10)
    proj = X @ beta
    p_c = pf - pf.mean()
    sst = float(np.dot(p_c, p_c))
    resid = pf - proj
    sse = float(np.dot(resid, resid))
    r2 = max(0.0, min(1.0, 1.0 - sse / max(sst, 1e-12)))
    return proj, r2


def compute_neutralized_surface(
    preds: np.ndarray,
    exp_df: pl.DataFrame,
    *,
    include_sw_l1: bool = True,
) -> tuple[dict[float, np.ndarray], dict[float, dict[str, float]]]:
    """Compute `{phi: p_neut(phi)}` and per-day exposure stats for all `phi in PHI_GRID`."""
    dids = exp_df["day_id"].to_numpy().astype(np.int32)
    Xc = np.column_stack([
        exp_df["rk_amount20"].to_numpy().astype(np.float32),
        exp_df["rk_vol20"].to_numpy().astype(np.float32),
        exp_df["rk_ivol20"].to_numpy().astype(np.float32),
        exp_df["rk_ret20"].to_numpy().astype(np.float32),
        exp_df["rk_sg0_beta60"].to_numpy().astype(np.float32),
    ])
    b_strs = exp_df["board_str"].to_list()
    u_bmap = {b: i for i, b in enumerate(sorted(set(b_strs)))}
    b_codes = np.array([u_bmap[b] for b in b_strs], dtype=np.int16)
    sw_codes = exp_df["sw_canon"].to_numpy().astype(np.int16)
    is_bse = exp_df["is_bse"].to_numpy().astype(bool)

    n = len(preds)
    proj_all = np.full(n, np.nan, dtype=np.float64)
    r2_days: list[float] = []

    order = np.argsort(dids, kind="mergesort")
    d_ord = dids[order]
    splits = np.flatnonzero(d_ord[1:] != d_ord[:-1]) + 1
    starts = np.r_[0, splits]
    ends = np.r_[splits, n]

    for st, en in zip(starts, ends):
        rows = order[st:en]
        ok = np.isfinite(preds[rows])
        if int(ok.sum()) < 20:
            continue
        r_ok = rows[ok]
        proj, r2 = neutralize_day_vector(
            preds[r_ok], Xc[r_ok], b_codes[r_ok], sw_codes[r_ok], include_sw_l1=include_sw_l1
        )
        proj_all[r_ok] = proj
        r2_days.append(r2)

    out_preds: dict[float, np.ndarray] = {}
    exposures: dict[float, dict[str, float]] = {}

    for phi in PHI_GRID:
        pn = (preds.astype(np.float64) - float(phi) * proj_all).astype(np.float32)
        out_preds[phi] = pn
        # Mean daily cross-sectional correlation with each continuous X column + is_bse + R² of X explaining p_neut
        corrs = {nm: [] for nm in (*CONT_FACTOR_NAMES, "is_bse")}
        r2_rem: list[float] = []
        for st, en in zip(starts, ends):
            rows = order[st:en]
            ok = np.isfinite(pn[rows])
            if int(ok.sum()) < 30:
                continue
            r_ok = rows[ok]
            pv = pn[r_ok].astype(np.float64)
            ps = float(np.std(pv))
            if ps < 1e-12:
                continue
            pv_z = (pv - pv.mean()) / ps
            for ci, nm in enumerate(CONT_FACTOR_NAMES):
                xv = Xc[r_ok, ci].astype(np.float64)
                xs = float(np.std(xv))
                if xs > 1e-12:
                    corrs[nm].append(float(np.mean(pv_z * (xv - xv.mean()) / xs)))
            bv = is_bse[r_ok].astype(np.float64)
            if float(np.std(bv)) > 1e-12:
                corrs["is_bse"].append(float(np.mean(pv_z * (bv - bv.mean()) / float(np.std(bv)))))
            # Remaining variance share explained by X: ((1-phi)^2 * R2) / (1 - R2 + (1-phi)^2 * R2)
        mean_r2_raw = float(np.mean(r2_days)) if r2_days else 0.0
        rem_r2 = ((1.0 - phi) ** 2 * mean_r2_raw) / max(1.0 - mean_r2_raw + (1.0 - phi) ** 2 * mean_r2_raw, 1e-12)
        exposures[phi] = {
            **{f"corr_{k}": round(float(np.mean(v)) if v else 0.0, 4) for k, v in corrs.items()},
            "r2_X_explains_score": round(float(rem_r2), 4),
        }

    return out_preds, exposures


# ---------------------------------------------------------------------------
# Parallel POOL 8 Ledger Worker (Supports Standard B & DR11 B_LiqBal (33/33/34) + MDD Attribution!)
# ---------------------------------------------------------------------------
_TU_STATE: dict[str, Any] = {}


def _tu_worker_init(payload: dict[str, Any]) -> None:
    _TU_STATE.clear()
    _TU_STATE.update(payload)


def _compute_mdd_window_attribution(
    led_df: pd.DataFrame,
    signals: dict[pd.Timestamp, list[int]],
    sid_to_sym: dict[int, str],
    attr_lookup: dict[tuple[pd.Timestamp, str], tuple[int, bool, float, float]],
    sg0_ret_map: dict[pd.Timestamp, float],
) -> dict[str, Any]:
    """Exact peak-to-trough MDD window attribution: dates, drawdown, realized portfolio sg0-beta,
    and mean held-top-100 exposure across `sg0/sg1/sg2`, `BSE`, `rank(amount20)`, and `rank(sg0-beta)`."""
    dates = pd.to_datetime(led_df["date"]).dt.normalize()
    r_col = "return_" if "return_" in led_df.columns else "ret"
    rets = led_df[r_col].to_numpy(dtype=np.float64)
    nav = np.cumprod(1.0 + rets)
    peak = np.maximum.accumulate(np.concatenate(([1.0], nav)))[1:]
    dd = nav / peak - 1.0
    trough_i = int(np.argmin(dd))
    mdd_val = float(dd[trough_i])
    peak_i = int(np.argmax(nav[: trough_i + 1])) if trough_i > 0 else 0
    peak_date = dates.iloc[peak_i]
    trough_date = dates.iloc[trough_i]

    # Realized sg0-beta during MDD window & across full period
    sg0_all = np.array([sg0_ret_map.get(ts, np.nan) for ts in dates], dtype=np.float64)
    ok_all = np.isfinite(sg0_all) & np.isfinite(rets)
    beta_full = float(np.cov(rets[ok_all], sg0_all[ok_all])[0, 1] / max(float(np.var(sg0_all[ok_all])), 1e-12)) if int(ok_all.sum()) > 10 else float("nan")
    sl = slice(peak_i, trough_i + 1)
    ok_w = np.isfinite(sg0_all[sl]) & np.isfinite(rets[sl])
    beta_mdd = float(np.cov(rets[sl][ok_w], sg0_all[sl][ok_w])[0, 1] / max(float(np.var(sg0_all[sl][ok_w])), 1e-12)) if int(ok_w.sum()) > 5 else float("nan")
    sg0_cum_mdd = float(np.prod(1.0 + sg0_all[sl][ok_w]) - 1.0) if int(ok_w.sum()) > 0 else float("nan")

    # Top-100 signal exposure during MDD window (strictly signal dates inside [peak_date, trough_date])
    sg_counts = [0, 0, 0]
    bse_cnt = 0
    tot_cnt = 0
    amt_sum = 0.0
    sbeta_sum = 0.0
    for ts in dates.iloc[peak_i : trough_i + 1]:
        rank_list = signals.get(ts, [])[:100]
        for s_idx in rank_list:
            sym = sid_to_sym.get(s_idx)
            if sym is None:
                continue
            info = attr_lookup.get((ts, sym))
            if info is None:
                continue
            sg, is_b, rk_a, rk_sb = info
            if 0 <= sg <= 2:
                sg_counts[sg] += 1
            if is_b:
                bse_cnt += 1
            amt_sum += rk_a
            sbeta_sum += rk_sb
            tot_cnt += 1

    denom = max(tot_cnt, 1)
    return {
        "peak_date": str(peak_date.date()),
        "trough_date": str(trough_date.date()),
        "mdd_days": int(trough_i - peak_i),
        "mdd": round(mdd_val, 5),
        "sg0_cum_ret_in_mdd": round(sg0_cum_mdd, 4) if np.isfinite(sg0_cum_mdd) else None,
        "port_sg0_beta_full": round(beta_full, 3) if np.isfinite(beta_full) else None,
        "port_sg0_beta_in_mdd": round(beta_mdd, 3) if np.isfinite(beta_mdd) else None,
        "mdd_top100_sg0_share": round(sg_counts[0] / denom, 3),
        "mdd_top100_sg1_share": round(sg_counts[1] / denom, 3),
        "mdd_top100_sg2_share": round(sg_counts[2] / denom, 3),
        "mdd_top100_bse_share": round(bse_cnt / denom, 3),
        "mdd_top100_mean_rk_amt20": round(amt_sum / denom, 3),
        "mdd_top100_mean_rk_sg0beta": round(sbeta_sum / denom, 3),
    }


def _tu_worker_run(item: tuple[str, str, tuple[int, int, int] | None]) -> dict[str, Any]:
    """Run Standard B (`caps=None`) or DR11 `B_LiqBal` (`caps=(33,33,34)`) across Full & ex-BSE."""
    label, pq_path, caps = item
    prepared = _TU_STATE["prepared"]
    sg_map_full = _TU_STATE["sg_map_full"]
    sg_map_exbse = _TU_STATE["sg_map_exbse"]
    sid = prepared[1]
    sid_to_sym = {v: k for k, v in sid.items()}

    pdf = load_explicit_predictions().select("symbol", "date", "prediction") if pq_path == "__L0_C1_POS__" else pl.read_parquet(pq_path).select("symbol", "date", "prediction")
    sig_full = precompute_signals_map(pdf, sid)
    sig_exbse = precompute_signals_map(pdf.filter(~is_bse_expr("symbol")), sid)

    df_full, _ = run_tercile_constrained_b_ledger(prepared, sig_full, sg_map_full, POLICY_B_PRIMARY, tercile_caps=caps)
    df_exbse, _ = run_tercile_constrained_b_ledger(prepared, sig_exbse, sg_map_exbse, POLICY_B_PRIMARY, tercile_caps=caps)

    rows = summarize_three_lens_returns(df_full, df_exbse, variant=label)
    mdd_attr = _compute_mdd_window_attribution(
        df_full, sig_full, sid_to_sym, _TU_STATE["attr_lookup"], _TU_STATE["sg0_ret_map"]
    )
    by_lens = {r["lens"]: r for r in rows}
    return {
        "label": label,
        "caps": caps,
        "three_lens_rows": rows,
        "full": by_lens["Full"],
        "ex_bse": by_lens["ex-BSE"],
        "ex_ep": by_lens["ex-2024-09..11"],
        "mdd_attr": mdd_attr,
    }


def run_track_u_and_write_report() -> dict[str, Any]:
    t0 = time.perf_counter()
    ds24 = build_or_load_2020_2024_cache()
    meta_all = ds24["meta"]

    print("[Track U] Building strictly causal exposure matrix X (amount20, vol20, IVOL20, ret20, sg0-beta60, board, sw_l1)...", flush=True)
    exp_all = build_causal_exposure_table(meta_all)

    # Filter slices for selection span (2021-07..2021-12) and test span (2022-01..2024-12)
    sel_mask = (meta_all["date"] >= pl.lit(SEL_START)) & (meta_all["date"] <= pl.lit(SEL_END)) & meta_all["eligible"]
    test_mask = (meta_all["date"] >= pl.lit(TEST_START)) & (meta_all["date"] <= pl.lit(TEST_END)) & meta_all["eligible"]
    meta_sel = meta_all.filter(sel_mask).select("symbol", "date", "day_id", "hold_resid5")
    exp_sel = exp_all.filter(sel_mask)
    meta_test = meta_all.filter(test_mask).select("symbol", "date", "day_id", "hold_resid5")
    exp_test = exp_all.filter(test_mask)

    u_dir = PREDS_DIR / "track_u"
    u_dir.mkdir(parents=True, exist_ok=True)

    # Models: L1_expanding_M and Best N (N4_pre_expanding_M) + descriptive B1_50_50_blend (test-only bonus)
    sel_results: dict[str, Any] = {}
    chosen_phi: dict[str, float] = {}
    test_ic_table: dict[str, Any] = {}
    exposure_audit: dict[str, Any] = {}
    ledger_jobs: list[tuple[str, str, tuple[int, int, int] | None]] = []

    def _ic_metrics(d_arr: np.ndarray, p_arr: np.ndarray, y_arr: np.ndarray, dates_arr: np.ndarray, syms_arr: np.ndarray) -> dict[str, float]:
        ok = np.isfinite(p_arr) & np.isfinite(y_arr)
        df_ic = daily_ic(d_arr[ok], p_arr[ok], y_arr[ok]).drop_nulls()
        arr = df_ic["ic"].to_numpy()
        nw = newey_west_mean(arr, horizon=6)
        sr = float(np.mean(arr) / max(float(np.std(arr, ddof=1)), 1e-8))
        to = daily_signal_turnover(dates_arr, syms_arr, p_arr)["rank_turnover"]
        return {
            "ic": round(float(nw["mean"]), 6),
            "hac6_t": round(float(nw["t"]), 2),
            "ic_sharpe": round(sr, 4),
            "rank_to": round(float(to), 3),
            "n_days": int(len(arr)),
        }

    for model_key, sel_pq, test_pq in [
        ("L1_expanding_M", PREDS_DIR / "sel_L1_expanding_M.parquet", PREDS_DIR / "L1_expanding_M.parquet"),
        ("N4_pre_expanding_M", PREDS_DIR / "sel_N4_pre_expanding_M.parquet", PREDS_DIR / "N4_pre_expanding_M.parquet"),
    ]:
        # Align selection predictions
        j_sel = meta_sel.join(pl.read_parquet(sel_pq).select("symbol", "date", "prediction"), on=["symbol", "date"], how="left", maintain_order="left")
        p_sel_raw = j_sel["prediction"].to_numpy().astype(np.float64)
        y_sel = j_sel["hold_resid5"].to_numpy().astype(np.float64)
        d_sel = j_sel["day_id"].to_numpy().astype(np.int32)
        dt_sel = j_sel["date"].to_numpy()
        sy_sel = j_sel["symbol"].to_numpy()

        # Align test predictions
        j_test = meta_test.join(pl.read_parquet(test_pq).select("symbol", "date", "prediction"), on=["symbol", "date"], how="left", maintain_order="left")
        p_test_raw = j_test["prediction"].to_numpy().astype(np.float64)
        y_test = j_test["hold_resid5"].to_numpy().astype(np.float64)
        d_test = j_test["day_id"].to_numpy().astype(np.int32)
        dt_test = j_test["date"].to_numpy()
        sy_test = j_test["symbol"].to_numpy()

        for x_tag, inc_sw in [("full_X", True), ("no_sw_l1", False)]:
            combo = f"{model_key}__{x_tag}"
            print(f"\n[Track U] Neutralizing {combo} across phi={PHI_GRID}...", flush=True)
            sel_map, _ = compute_neutralized_surface(p_sel_raw, exp_sel, include_sw_l1=inc_sw)
            sel_rows = {}
            for phi in PHI_GRID:
                sel_rows[str(phi)] = _ic_metrics(d_sel, sel_map[phi], y_sel, dt_sel, sy_sel)
            best_phi_str = max(sel_rows, key=lambda k: sel_rows[k]["ic_sharpe"])
            best_phi = float(best_phi_str)
            sel_results[combo] = {"by_phi": sel_rows, "chosen_phi_by_ic_sharpe": best_phi}
            chosen_phi[combo] = best_phi
            print(f"  [Sel 21H2 {combo}] chosen phi*={best_phi:.2f} (IC_SR={sel_rows[best_phi_str]['ic_sharpe']:.4f}, IC={sel_rows[best_phi_str]['ic']:.5f})", flush=True)

            # Test span neutralization + save parquets + exposure audit
            test_map, exp_stats = compute_neutralized_surface(p_test_raw, exp_test, include_sw_l1=inc_sw)
            exposure_audit[combo] = {str(k): v for k, v in exp_stats.items()}
            test_rows = {}
            for phi in PHI_GRID:
                m_t = _ic_metrics(d_test, test_map[phi], y_test, dt_test, sy_test)
                test_rows[str(phi)] = m_t
                pq_out = u_dir / f"{combo}_phi{int(round(phi*100)):03d}.parquet"
                pl.DataFrame({
                    "symbol": meta_test["symbol"],
                    "date": meta_test["date"],
                    "day_id": meta_test["day_id"],
                    "prediction": test_map[phi],
                }).write_parquet(pq_out, compression="zstd")
                # Standard B ledger for full phi surface
                lbl_std = f"{model_key} [{x_tag}, phi={phi:.2f}] StdB"
                ledger_jobs.append((lbl_std, str(pq_out), None))
                # DR11 B_LiqBal (33/33/34) for Raw (phi=0), chosen phi*, phi=0.50, and phi=1.00 (on full_X; plus phi* on no_sw_l1)
                if (inc_sw and phi in {0.0, best_phi, 0.50, 1.0}) or ((not inc_sw) and phi == best_phi):
                    lbl_lb = f"{model_key} [{x_tag}, phi={phi:.2f}] DR11-LiqBal"
                    ledger_jobs.append((lbl_lb, str(pq_out), (33, 33, 34)))
                print(f"    [Test 22-24 {combo} phi={phi:.2f}] IC={m_t['ic']:.5f} (t={m_t['hac6_t']:5.2f}, IC_SR={m_t['ic_sharpe']:.3f}, TO={m_t['rank_to']:.3f})", flush=True)
            test_ic_table[combo] = test_rows

    # Add DR11 L0_C1_POS reference (StdB & B_LiqBal) and B1_50_50_blend (StdB, B_LiqBal, & Neut phi=0.50 + B_LiqBal)
    ledger_jobs.append(("L0_C1_POS [Ref] StdB", "__L0_C1_POS__", None))
    ledger_jobs.append(("L0_C1_POS [Ref] DR11-LiqBal", "__L0_C1_POS__", (33, 33, 34)))
    if (PREDS_DIR / "B1_50_50_blend.parquet").exists():
        j_b1 = meta_test.join(pl.read_parquet(PREDS_DIR / "B1_50_50_blend.parquet").select("symbol", "date", "prediction"), on=["symbol", "date"], how="left", maintain_order="left")
        b1_map, _ = compute_neutralized_surface(j_b1["prediction"].to_numpy().astype(np.float64), exp_test, include_sw_l1=True)
        pq_b1_50 = u_dir / "B1_50_50_full_X_phi050.parquet"
        pl.DataFrame({"symbol": meta_test["symbol"], "date": meta_test["date"], "day_id": meta_test["day_id"], "prediction": b1_map[0.50]}).write_parquet(pq_b1_50, compression="zstd")
        ledger_jobs.append(("B1_50_50_blend [Raw] StdB", str(PREDS_DIR / "B1_50_50_blend.parquet"), None))
        ledger_jobs.append(("B1_50_50_blend [Raw] DR11-LiqBal", str(PREDS_DIR / "B1_50_50_blend.parquet"), (33, 33, 34)))
        ledger_jobs.append(("B1_50_50_blend [full_X, phi=0.50] StdB", str(pq_b1_50), None))
        ledger_jobs.append(("B1_50_50_blend [full_X, phi=0.50] DR11-LiqBal", str(pq_b1_50), (33, 33, 34)))

    # Deduplicate jobs cleanly
    dedup_jobs: list[tuple[str, str, tuple[int, int, int] | None]] = []
    seen_lbl: set[str] = set()
    for jb in ledger_jobs:
        if jb[0] not in seen_lbl:
            dedup_jobs.append(jb)
            seen_lbl.add(jb[0])

    print(f"\n[Track U] Preparing market & sg_map + running {len(dedup_jobs)} Module B / DR11-LiqBal ledgers in POOL={POOL_WORKERS_LEDGER}...", flush=True)
    mkt_cols = ["date", "symbol", "day_id", "open", "high", "low", "close", "factor", "vol20", "size_proxy", "size_group", "amount", "prev_close", "suspect_action", "adj_close"]
    panel_w = trim_panel_to_work_window(load_truncated_panel(use_cache=True, columns=mkt_cols), dt.date(2021, 11, 1))
    prepared = prepare_market(panel_w)
    sg_map_full = build_causal_sg_map(panel_w, prepared[1], ex_bse=False)
    sg_map_exbse = build_causal_sg_map(panel_w, prepared[1], ex_bse=True)

    # Daily sg0 EW return lookup for MDD-window realized sg0-beta attribution
    p_sg0 = (
        panel_w.sort(["symbol", "date"])
        .with_columns((pl.col("adj_close") / pl.col("adj_close").shift(1).over("symbol") - 1.0).alias("_r1"))
        .filter((pl.col("size_group") == 0) & pl.col("_r1").is_finite() & (pl.col("amount") > 0))
        .group_by("date")
        .agg(pl.col("_r1").mean().alias("r_sg0"))
    )
    sg0_ret_map = {pd.Timestamp(d).normalize(): float(r) for d, r in zip(p_sg0["date"].to_list(), p_sg0["r_sg0"].to_list())}

    # Attribution lookup `(date, symbol) -> (sg, is_bse, rk_amount20, rk_sg0_beta60)` for test span
    attr_lookup: dict[tuple[pd.Timestamp, str], tuple[int, bool, float, float]] = {}
    for d, sym, sg, isb, rka, rksb in zip(
        exp_test["date"].to_list(),
        exp_test["symbol"].to_list(),
        exp_test["size_group"].fill_null(-1).to_list(),
        exp_test["is_bse"].to_list(),
        exp_test["rk_amount20"].to_list(),
        exp_test["rk_sg0_beta60"].to_list(),
    ):
        attr_lookup[(pd.Timestamp(d).normalize(), str(sym))] = (int(sg), bool(isb), float(rka), float(rksb))

    del panel_w
    gc.collect()

    payload = {
        "prepared": prepared,
        "sg_map_full": sg_map_full,
        "sg_map_exbse": sg_map_exbse,
        "attr_lookup": attr_lookup,
        "sg0_ret_map": sg0_ret_map,
    }
    with ProcessPoolExecutor(max_workers=POOL_WORKERS_LEDGER, initializer=_tu_worker_init, initargs=(payload,)) as ex:
        led_results = list(ex.map(_tu_worker_run, dedup_jobs))
    led_by_lbl = {r["label"]: r for r in led_results}

    summary = {
        "selection_21H2": sel_results,
        "chosen_phi": chosen_phi,
        "test_22_24_ic_surface": test_ic_table,
        "exposure_audit": exposure_audit,
        "ledgers": {k: {kk: vv for kk, vv in v.items() if kk != "three_lens_rows"} for k, v in led_by_lbl.items()},
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    TRACK_U_JSON.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    log_attempt("l7_nnopt_v02b_track_u", {"n_ledgers": len(dedup_jobs), "chosen_phi": chosen_phi, "elapsed_sec": summary["elapsed_sec"]}, idea_id="I046", fits=len(dedup_jobs), max_date_read=TEST_END)

    # Write combined REPORT_v02b.md (Part 1 Parity + Part 2 Track U)
    _write_v02b_report(summary, led_by_lbl)
    print(f"\n[Track U DONE] Saved {TRACK_U_JSON} & {REPORT_V02B_MD} in {summary['elapsed_sec']/60.0:.1f} min.", flush=True)
    return summary


def _write_v02b_report(track_u: dict[str, Any], led_by_lbl: dict[str, dict[str, Any]]) -> None:
    p1 = json.loads(V02B_PARITY_JSON.read_text(encoding="utf-8")) if V02B_PARITY_JSON.exists() else None
    prereg_sha = sha256_file(PREREG_PATH)

    # Opening Returns Table: compare Raw StdB vs Selected-phi Neut StdB vs DR11-LiqBal vs Combined (Neut + DR11-LiqBal)
    phi_l1 = track_u["chosen_phi"]["L1_expanding_M__full_X"]
    phi_n4 = track_u["chosen_phi"]["N4_pre_expanding_M__full_X"]
    open_keys = [
        "L0_C1_POS [Ref] StdB",
        "L0_C1_POS [Ref] DR11-LiqBal",
        "L1_expanding_M [full_X, phi=0.00] StdB",
        f"L1_expanding_M [full_X, phi={phi_l1:.2f}] StdB",
        "L1_expanding_M [full_X, phi=0.00] DR11-LiqBal",
        f"L1_expanding_M [full_X, phi={phi_l1:.2f}] DR11-LiqBal",
        "N4_pre_expanding_M [full_X, phi=0.00] StdB",
        f"N4_pre_expanding_M [full_X, phi={phi_n4:.2f}] StdB",
        "N4_pre_expanding_M [full_X, phi=0.00] DR11-LiqBal",
        f"N4_pre_expanding_M [full_X, phi={phi_n4:.2f}] DR11-LiqBal",
        "B1_50_50_blend [Raw] StdB",
        "B1_50_50_blend [Raw] DR11-LiqBal",
        "B1_50_50_blend [full_X, phi=0.50] DR11-LiqBal",
    ]
    seen_ok: list[str] = []
    for k in open_keys:
        if k in led_by_lbl and k not in seen_ok:
            seen_ok.append(k)
    open_rows = [row for k in seen_ok for row in led_by_lbl[k]["three_lens_rows"]]

    lines = [
        "# L7 NNOPT Amendment v0.2b (`I046` / `E046`) — Kaggle/Numerai Parity Configs & Track U Partial Neutralization",
        "",
        f"- **Date:** 2026-12-07 | **Pre-Reg (with Amendment v0.2b):** [`PREREG.md`](file:///D:/quant/research_reframe/l7/nnopt/PREREG.md) (`sha256: {prereg_sha}`) | **Main v0.2 Report:** [`REPORT.md`](file:///D:/quant/research_reframe/l7/nnopt/REPORT.md).",
        "- **Governance / Honesty Status:** Amendment v0.2b arrived **after** v0.2 `2022–2024` P1/P2 test-span results were viewed; therefore **ALL v0.2b results are strictly post-hoc / descriptive only** (primary Holm `m = 3` family `P1, P2, P3` in `REPORT.md` is unchanged). All v0.2b hyperparameters and neutralization `φ*` were still selected strictly on `2021-07..2021-12`. Strictly `<= 2024-12-31`.",
        "",
        "## 1. Opening Returns Table — Track U Neutralization vs DR11 Liquidity-Balanced B & Combination (`Module B M=100, q=30%, h=5d, 1M RMB`, 242-Day Annualisation)",
        "",
        format_three_lens_returns_table(open_rows),
        "",
    ]

    # Section 2: Part 1 — 6 Extra N1 Configs & 6 Matched Extra L1 Configs
    if p1 is not None:
        lines.extend([
            "## 2. Part 1 — 6 Extra `N1` Configs & 6 Matched Extra `L1` Configs (Trial Parity, Selected on `2021-07..2021-12`)",
            "",
            f"- **v0.2 Selection-Span Baselines (`W = expanding`, monthly):** `N1_expanding_M (raw) = {p1['n1_v02_baseline_sel_ic']:.5f}`; `L1_expanding_M (raw) = {p1['l1_v02_baseline_sel_ic']:.5f}`.",
            "",
            "### 2A. Selection Span (`2021-07..2021-12`, `125d`) — 6 Extra `N1` & 6 Matched Extra `L1`",
            "",
            "| Family | Config | Key Spec | `IC_all` (Sel) | `HAC6 t` | `IC Sharpe` | `Δ vs v0.2 Sel Base` |",
            "|---|---|---|---:|---:|---:|---:|",
        ])
        for r in p1["n1_v02b_selection_6"]:
            c = r["config"]
            spec = (
                f"DAE σ={c['dae_sigma']}, rg, mt3 (h10 purge)" if c["dae_sigma"] > 0
                else (f"5-head aux5, κ={c['era_kappa']}, raw (h10 purge)" if c["target_mode"] == "aux5"
                      else f"Era-robust κ={c['era_kappa']}, raw (h5 purge)")
            )
            d_base = r["ic_all"] - p1["n1_v02_baseline_sel_ic"]
            lines.append(f"| **N1 v0.2b** | `{r['name']}` | {spec} | `{r['ic_all']:.5f}` | `{r['hac6_t']:+.2f}` | `{r['ic_sharpe']:.3f}` | `{d_base:+.5f}` |")
        for r in p1["l1_v02b_selection_6"]:
            pm = r["params"]
            spec = f"boost={pm.get('boosting_type','gbdt')}, extra_trees={pm.get('extra_trees',False)}, leaves={pm['num_leaves']}, col={pm['colsample_bytree']}, reg={pm['reg_lambda']}"
            d_base = r["ic_all"] - p1["l1_v02_baseline_sel_ic"]
            lines.append(f"| **L1 v0.2b** | `{r['name']}` | {spec} | `{r['ic_all']:.5f}` | `{r['hac6_t']:+.2f}` | `{r['ic_sharpe']:.3f}` | `{d_base:+.5f}` |")

        lines.extend([
            "",
            "### 2B. Descriptive `2022–2024` (`726d`) Evaluation vs v0.2 `N1_expanding_M` / `L1_expanding_M`",
            "",
            "| Contrast (`2022–2024` Descriptive) | `IC_A` | `IC_B` | **`ΔIC`** | `HAC6 SE` | `HAC6 t` | `p_two` | `TOST p` | Interpretation |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        for lbl, d in p1["paired_vs_v02_baseline"].items():
            lines.append(
                f"| `{lbl}` | `{d['ic_a']:.5f}` | `{d['ic_b']:.5f}` | **`{d['delta']:+.5f}`** | "
                f"`{d['se']:.5f}` | `{d['t']:+.2f}` | `{d['p_two']:.4f}` | `{d['tost_p']:.4f}` | {d['conclusion']} |"
            )
        lines.append("")

    # Section 3: Track U Selection Span (`2021-07..2021-12`) & Full `2022–2024` phi Surface
    lines.extend([
        "## 3. Track U — Numerai-Style Partial Neutralization (`φ` Selection on `2021-07..2021-12` & Full `2022–2024` Surface)",
        "",
        "### 3A. Selection Span (`2021-07..2021-12`) `φ` Choice by Daily-IC Sharpe",
        "",
        "| Model & `X` Variant | `φ=0.00` (IC / SR) | `φ=0.25` (IC / SR) | `φ=0.50` (IC / SR) | `φ=0.75` (IC / SR) | `φ=1.00` (IC / SR) | **Chosen `φ*`** |",
        "|---|---|---|---|---|---|---:|",
    ])
    for combo, sr in track_u["selection_21H2"].items():
        bp = sr["by_phi"]
        cells = [f"`{bp[str(p)]['ic']:.4f} / {bp[str(p)]['ic_sharpe']:.3f}`" for p in PHI_GRID]
        lines.append(f"| **{combo}** | " + " | ".join(cells) + f" | **`{sr['chosen_phi_by_ic_sharpe']:.2f}`** |")

    lines.extend([
        "",
        "### 3B. Full `2022–2024` (`726d`) `φ` Surface — RankIC, IC Sharpe, & Module B Three-Lens Economics",
        "",
        "| Model & `X` Variant | `φ` | `IC` | `IC SR` | Rank TO | StdB Full LogG / MDD / Cal | StdB `ex-BSE` LogG / MDD | StdB `ex-ep` LogG / MDD / Cal |",
        "|---|---:|---:|---:|---:|---|---|---|",
    ])
    for model_key in ("L1_expanding_M", "N4_pre_expanding_M"):
        for x_tag in ("full_X", "no_sw_l1"):
            combo = f"{model_key}__{x_tag}"
            for phi in PHI_GRID:
                m_ic = track_u["test_22_24_ic_surface"][combo][str(phi)]
                lbl = f"{model_key} [{x_tag}, phi={phi:.2f}] StdB"
                lr = led_by_lbl[lbl]
                star = " ★" if abs(phi - track_u["chosen_phi"][combo]) < 1e-6 else ""
                lines.append(
                    f"| **{combo}** | `{phi:.2f}`{star} | `{m_ic['ic']:.5f}` | `{m_ic['ic_sharpe']:.3f}` | `{m_ic['rank_to']:.3f}` | "
                    f"`{lr['full']['log_growth']*100:+.2f}%` / `{lr['full']['max_drawdown']*100:.1f}%` / `{lr['full']['calmar']:+.2f}` | "
                    f"`{lr['ex_bse']['log_growth']*100:+.2f}%` / `{lr['ex_bse']['max_drawdown']*100:.1f}%` | "
                    f"`{lr['ex_ep']['log_growth']*100:+.2f}%` / `{lr['ex_ep']['max_drawdown']*100:.1f}%` / `{lr['ex_ep']['calmar']:+.2f}` |"
                )

    # Section 4: Per-Day Exposure Audit (Raw vs Neutralized across every X column)
    lines.extend([
        "",
        "## 4. Per-Day Cross-Sectional Exposure Audit (`2022–2024`, Mean Daily `corr(score, X_j)` & `R²` Explained by `X`)",
        "",
        "| Model & `X` | `φ` | `corr(amt20)` | `corr(vol20)` | `corr(IVOL20)` | `corr(ret20)` | `corr(sg0-β)` | `corr(BSE)` | `R²(X→score)` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for combo in ("L1_expanding_M__full_X", "L1_expanding_M__no_sw_l1", "N4_pre_expanding_M__full_X", "N4_pre_expanding_M__no_sw_l1"):
        for phi in (0.0, 0.25, 0.50, 0.75, 1.0):
            ea = track_u["exposure_audit"][combo][str(phi)]
            lines.append(
                f"| **{combo}** | `{phi:.2f}` | `{ea['corr_amount20']:+.4f}` | `{ea['corr_vol20']:+.4f}` | `{ea['corr_ivol20']:+.4f}` | "
                f"`{ea['corr_ret20']:+.4f}` | `{ea['corr_sg0_beta60']:+.4f}` | `{ea['corr_is_bse']:+.4f}` | `{ea['r2_X_explains_score']:.4f}` |"
            )

    # Section 5: Max-Drawdown-Window Attribution (Raw vs Neutralized vs DR11-LiqBal vs Combined)
    lines.extend([
        "",
        "## 5. Max-Drawdown-Window Attribution (`2022–2024` Full Curve)",
        "",
        "| Arm | MDD Window (`Peak → Trough`) | Days | **MDD** | `sg0` Ret in MDD | Port `sg0-β` (Full / MDD) | Top-100 `sg0/sg1/sg2` in MDD | Top-100 `BSE` | Mean `rk(amt20)` / `rk(sg0-β)` |",
        "|---|---|---:|---:|---:|---|---|---:|---|",
    ])
    for k in seen_ok:
        ma = led_by_lbl[k]["mdd_attr"]
        sg_r = f"`{ma['sg0_cum_ret_in_mdd']*100:+.1f}%`" if ma["sg0_cum_ret_in_mdd"] is not None else "—"
        lines.append(
            f"| **{k}** | `{ma['peak_date']} → {ma['trough_date']}` | `{ma['mdd_days']}` | **`{ma['mdd']*100:.2f}%`** | {sg_r} | "
            f"`{ma['port_sg0_beta_full']}` / `{ma['port_sg0_beta_in_mdd']}` | "
            f"`{ma['mdd_top100_sg0_share']*100:.0f}%/{ma['mdd_top100_sg1_share']*100:.0f}%/{ma['mdd_top100_sg2_share']*100:.0f}%` | "
            f"`{ma['mdd_top100_bse_share']*100:.1f}%` | `{ma['mdd_top100_mean_rk_amt20']:+.3f}` / `{ma['mdd_top100_mean_rk_sg0beta']:+.3f}` |"
        )

    lines.extend([
        "",
        f"- Track U elapsed: `{track_u['elapsed_sec']:.1f}s`, RSS: `{tree_rss_gib():.2f} GiB`.",
    ])
    REPORT_V02B_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run_track_u_and_write_report()
