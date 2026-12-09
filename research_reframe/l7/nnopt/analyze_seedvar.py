"""E049 Descriptive Seed-Variance Analysis (`l7/nnopt/analyze_seedvar.py`).

Run locally on CPU after Colab L4 bf16 batch `nnopt_seedvar_b1` (`j1..j6`) finishes.
Strictly <= 2024-12-31. ALL results are **DESCRIPTIVE ONLY** (2022-2024 test span is spent;
no re-tuning, no new confirmatory tests, no pass/fail decisions).

Reports for `N2_expanding_M` (j1..j3: s101/202/303 + orig) and `N4_pre_expanding_M` (j4..j6: s101/202/303 + orig):
1. Per-seed RankIC (`Full` / `ex-BSE` / `ex-ep` / per-year), across-seed `sd` (`ddof=1`) for both
   the pure 3-seed L4 bf16 set (`s101/s202/s303`) and 4-seed (`orig + 3 bf16`), across-seed `sd`
   of canonical `EXEC_v2` `StdB` and `DR11-LiqBal` log-growth (`Full` / `ex-BSE` / `ex-ep`), and
   pairwise daily rank correlation across seeds.
2. Context vs E045/E047 effects:
   - `B1_N4dae_L4` blend ΔIC `+0.00481` (`t = +2.00`) vs `L4_pre` (compared against standalone NN
     seed `sd` AND 50/50 blend seed `sd` with `L4_pre` / `L3_warm`).
   - E047 DAE ΔIC (`+0.00224` on `N4_pre_dae`, `-0.00281` on `N2_dae`) vs seed `sd`.
3. 3-seed average ensemble (descriptive only): RankIC and `EXEC_v2` `StdB` / `DR11-LiqBal` returns
   vs single-seed mean (plus 4-seed bag with `orig`).
4. Precision bridge: L4 bf16 `orig` seed refit-1 (`N4_pre_expanding_M_orig_f1.parquet`) and `j4`
   (`s101`) refit-1 vs local RTX 4060 `N4_pre_expanding_M.parquet` refit-1 (`2022-01`).
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=8)

import argparse
import datetime as dt
import gc
import json
from dataclasses import replace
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
)
from research_reframe.common.data import load_truncated_panel, trim_panel_to_work_window
from research_reframe.common.exec_v2 import (
    EXEC_V2_DEFAULT,
    build_exec_v2_aux_arrays,
    is_bse_sym,
    run_exec_v2_ledger,
)
from research_reframe.common.ledger import LoserExitPolicy, prepare_market
from research_reframe.common.report import TRADING_DAYS_PER_YEAR_CN
from research_reframe.common.stats import newey_west_mean, tost_conclusion, tost_stats
from research_reframe.l7.dr.DR11.run_dr11 import build_causal_sg_map
from research_reframe.l7.dr.dr_utils import precompute_signals_map
from research_reframe.l7.nnopt.l1_surface_and_report_w import PREDS_DIR, TEST_END, TEST_START, TOST_BOUND_IC
from research_reframe.l7.nnopt.step0_audit import RESULTS_DIR
from research_reframe.ranking_v2 import daily_ic

DEFAULT_META_PATH = REFRAME_ROOT / "l7" / "nnopt" / "cache" / "meta_2020_2024.parquet"
DEFAULT_FINAL_JSON = RESULTS_DIR / "nnopt_final_summary.json"
DEFAULT_SEEDVAR_DIR = RESULTS_DIR / "seedvar_b1"
DEFAULT_BRIDGE_PQ = Path(r"G:\我的云端硬盘\quant_colab\nnopt_seedvar_b1\results\sanity_colab\N4_pre_expanding_M_orig_f1.parquet")
DEFAULT_OUT_JSON = RESULTS_DIR / "seedvar_e049_summary.json"
DEFAULT_OUT_MD = REFRAME_ROOT / "l7" / "nnopt" / "REPORT_seedvar_E049.md"

POLICY_STDB = LoserExitPolicy(m=100, h=5, exit_mode="percentile", exit_q=0.30, capital=1e6)
LIQBAL_CAPS: tuple[int, int, int] = (33, 33, 34)

# E047 reference effects for context (§2)
E047_REF: dict[str, float] = {
    "B1_N4dae_L4_minus_L4": 0.00481,      # t = +2.00 (E047)
    "N4_pre_dae_minus_N4_pre": 0.00224,   # t = +0.77 (E047)
    "N2_dae_minus_N2": -0.00281,          # t = -0.77 (E047)
}

MODEL_SEED_SPECS: dict[str, list[tuple[str, str, str]]] = {
    "N2_expanding_M": [
        ("orig", "local", "N2_expanding_M.parquet"),
        ("s101 (j1)", "colab", "j1/N2_expanding_M_s101.parquet"),
        ("s202 (j2)", "colab", "j2/N2_expanding_M_s202.parquet"),
        ("s303 (j3)", "colab", "j3/N2_expanding_M_s303.parquet"),
    ],
    "N4_pre_expanding_M": [
        ("orig", "local", "N4_pre_expanding_M.parquet"),
        ("s101 (j4)", "colab", "j4/N4_pre_expanding_M_s101.parquet"),
        ("s202 (j5)", "colab", "j5/N4_pre_expanding_M_s202.parquet"),
        ("s303 (j6)", "colab", "j6/N4_pre_expanding_M_s303.parquet"),
    ],
}


def _cs_rank(vals: np.ndarray, day_ids: np.ndarray) -> np.ndarray:
    """Centered per-day cross-sectional rank in `[-0.5, 0.5]`."""
    out = np.full(len(vals), np.nan, dtype=np.float64)
    order = np.argsort(day_ids, kind="mergesort")
    d_ord = day_ids[order]
    splits = np.flatnonzero(d_ord[1:] != d_ord[:-1]) + 1
    for st, en in zip(np.r_[0, splits], np.r_[splits, len(vals)]):
        rows = order[st:en]
        v = vals[rows]
        ok = np.isfinite(v)
        m = int(ok.sum())
        if m >= 5:
            rk = sp_stats.rankdata(v[ok], method="average")
            out[rows[ok]] = (rk - 1.0) / float(m - 1) - 0.5
    return out


def _eval_daily_ic(
    pred: np.ndarray,
    y: np.ndarray,
    dids: np.ndarray,
    is_bse: np.ndarray,
    ex_ep_mask: np.ndarray,
    did_to_date: dict[int, dt.date],
) -> tuple[pl.DataFrame, dict[str, Any]]:
    ok_all = np.isfinite(pred) & np.isfinite(y)
    ok_exb = ok_all & (~is_bse)
    ok_exep = ok_all & ex_ep_mask

    df_a = (
        daily_ic(dids[ok_all], pred[ok_all], y[ok_all])
        .drop_nulls()
        .select(pl.col("day").alias("day_id"), pl.col("ic").alias("ic"))
        .with_columns(pl.col("day_id").replace_strict(did_to_date).alias("date"))
        .sort("day_id")
    )
    df_b = daily_ic(dids[ok_exb], pred[ok_exb], y[ok_exb]).drop_nulls()
    df_e = daily_ic(dids[ok_exep], pred[ok_exep], y[ok_exep]).drop_nulls()

    nw_a = newey_west_mean(df_a["ic"].to_numpy(), horizon=6)
    nw_b = newey_west_mean(df_b["ic"].to_numpy(), horizon=6)
    nw_e = newey_west_mean(df_e["ic"].to_numpy(), horizon=6)
    by_yr = {
        str(yr): round(float(df_a.filter(pl.col("date").dt.year() == yr)["ic"].mean()), 5)
        for yr in (2022, 2023, 2024)
    }
    stats = {
        "n_days": int(len(df_a)),
        "ic_all": round(float(nw_a["mean"]), 5),
        "hac6_t": round(float(nw_a["t"]), 2),
        "ic_ex_bse": round(float(nw_b["mean"]), 5),
        "ic_ex_ep": round(float(nw_e["mean"]), 5),
        "by_year": by_yr,
    }
    return df_a, stats


def _paired_diff(df_a: pl.DataFrame, df_b: pl.DataFrame) -> dict[str, Any]:
    j = (
        df_a.select("day_id", pl.col("ic").alias("a"))
        .join(df_b.select("day_id", pl.col("ic").alias("b")), on="day_id", how="inner")
        .sort("day_id")
    )
    a = j["a"].to_numpy().astype(np.float64)
    b = j["b"].to_numpy().astype(np.float64)
    nw = newey_west_mean(a - b, horizon=6)
    tt = tost_stats(nw["mean"], nw["se"], eq_bound=TOST_BOUND_IC)
    return {
        "n_days": int(len(a)),
        "ic_a": round(float(np.mean(a)), 5),
        "ic_b": round(float(np.mean(b)), 5),
        "delta": round(float(nw["mean"]), 5),
        "hac6_se": round(float(nw["se"]), 5),
        "hac6_t": round(float(nw["t"]), 2),
        "p_two": round(float(nw["p"]), 4),
        "tost_p": round(float(tt["tost_p"]), 4),
        "conclusion": tost_conclusion(nw["mean"], nw["p"], tt["tost_p"], alpha=0.05, eq_bound=TOST_BOUND_IC),
    }


def _spread_stats(vals: list[float], ndigits: int = 5) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    return {
        "n_seeds": n,
        "mean": round(float(np.mean(arr)), ndigits) if n >= 1 else None,
        "std": round(float(np.std(arr, ddof=1)), ndigits) if n >= 2 else None,
        "min": round(float(np.min(arr)), ndigits) if n >= 1 else None,
        "max": round(float(np.max(arr)), ndigits) if n >= 1 else None,
        "range": round(float(np.max(arr) - np.min(arr)), ndigits) if n >= 2 else None,
    }


def _mean_daily_rank_corr(rk_a: np.ndarray, rk_b: np.ndarray, dids: np.ndarray) -> float:
    ok = np.isfinite(rk_a) & np.isfinite(rk_b)
    corrs: list[float] = []
    order = np.argsort(dids, kind="mergesort")
    d_ord = dids[order]
    splits = np.flatnonzero(d_ord[1:] != d_ord[:-1]) + 1
    for st, en in zip(np.r_[0, splits], np.r_[splits, len(d_ord)]):
        rows = order[st:en]
        m = ok[rows]
        if int(m.sum()) < 50:
            continue
        c = float(sp_stats.pearsonr(rk_a[rows[m]], rk_b[rows[m]]).statistic)
        if np.isfinite(c):
            corrs.append(c)
    return round(float(np.mean(corrs)), 4) if corrs else float("nan")


def _summarize_curve_lenses(df: pd.DataFrame) -> dict[str, Any]:
    dts = pd.to_datetime(df["date"]).dt.date.tolist()
    r = df["return_"].to_numpy(dtype=np.float64)

    def _calc(sub_r: np.ndarray) -> dict[str, float]:
        lr = np.log1p(sub_r)
        lg = float(np.mean(lr) * TRADING_DAYS_PER_YEAR_CN * 100.0)
        nav = np.cumprod(1.0 + sub_r)
        pk = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
        mdd = float(np.min(nav / pk - 1.0) * 100.0)
        cal = lg / abs(mdd) if abs(mdd) > 1e-9 else float("nan")
        return {"logg_pct": round(lg, 3), "mdd_pct": round(mdd, 3), "calmar": round(cal, 3)}

    m_exep = np.array([not (EX_EPISODE_START <= d <= EX_EPISODE_END) for d in dts], dtype=bool)
    return {
        "full": _calc(r),
        "ex_ep": _calc(r[m_exep]),
    }


def _eval_exec_v2_books(
    pred_df: pl.DataFrame,
    prepared: tuple[pd.DatetimeIndex, dict[str, int], dict[str, np.ndarray]],
    sg_map: dict[pd.Timestamp, dict[int, int]],
    aux: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Run canonical EXEC_v2 StdB & DR11-LiqBal (Full, ex-ep, and ex-BSE) on `pred_df`."""
    _, sid, _ = prepared
    sigs_all = precompute_signals_map(pred_df, sid)
    bse_ids = {idx for s, idx in sid.items() if is_bse_sym(s)}
    sigs_exbse = {ts: [s for s in lst if s not in bse_ids] for ts, lst in sigs_all.items()}

    out: dict[str, Any] = {}
    for bk, caps in (("StdB", None), ("LiqBal", LIQBAL_CAPS)):
        cfg = replace(EXEC_V2_DEFAULT, tercile_caps=caps)
        df_full, st_full = run_exec_v2_ledger(prepared, sigs_all, sg_map, POLICY_STDB, cfg=cfg, aux=aux)
        df_exb, _ = run_exec_v2_ledger(prepared, sigs_exbse, sg_map, POLICY_STDB, cfg=cfg, aux=aux)
        s_full = _summarize_curve_lenses(df_full)
        s_exb = _summarize_curve_lenses(df_exb)
        out[bk] = {
            "full": s_full["full"],
            "ex_ep": s_full["ex_ep"],
            "ex_bse": s_exb["full"],
            "annual_turnover": round(float(st_full["annual_turnover"]), 3),
        }
    return out


def _compute_precision_bridge(
    meta: pl.DataFrame,
    local_n4_path: Path,
    bridge_orig_f1_path: Path,
    j4_s101_path: Path,
) -> dict[str, Any]:
    """Compare L4 bf16 smoke (`orig` seed, refit 1 = 2022-01) and `j4` (`s101`, refit 1) vs local fp32 N4."""
    res: dict[str, Any] = {}
    if not local_n4_path.exists():
        return {"error": f"Missing {local_n4_path}"}

    loc = pl.read_parquet(local_n4_path).select("symbol", "date", pl.col("prediction").cast(pl.Float64).alias("p_local"))
    assert_max_date_le_2024(loc, "local_n4")

    def _compare(label: str, path: Path, restrict_dates: list[dt.date] | None = None) -> dict[str, Any]:
        if not path.exists():
            return {"missing": str(path)}
        cand = pl.read_parquet(path).select("symbol", "date", pl.col("prediction").cast(pl.Float64).alias("p_cand"))
        assert_max_date_le_2024(cand, label)
        if restrict_dates is not None:
            cand = cand.filter(pl.col("date").is_in(restrict_dates))
        jn = (
            cand.join(loc, on=["symbol", "date"], how="inner")
            .join(meta.select("symbol", "date", "day_id", "hold_resid5"), on=["symbol", "date"], how="inner")
            .filter(pl.col("p_cand").is_finite() & pl.col("p_local").is_finite() & pl.col("hold_resid5").is_finite())
        )
        dids = jn["day_id"].to_numpy().astype(np.int32)
        pc = jn["p_cand"].to_numpy()
        ploc = jn["p_local"].to_numpy()
        y = jn["hold_resid5"].to_numpy()
        ic_c = float(daily_ic(dids, pc, y).drop_nulls()["ic"].mean())
        ic_l = float(daily_ic(dids, ploc, y).drop_nulls()["ic"].mean())
        rk_c = _cs_rank(pc, dids)
        rk_l = _cs_rank(ploc, dids)
        return {
            "path": str(path),
            "n_rows": int(len(jn)),
            "n_days": int(jn["date"].n_unique()),
            "date_min": str(jn["date"].min()),
            "date_max": str(jn["date"].max()),
            "local_fp32_ic": round(ic_l, 5),
            "cand_bf16_ic": round(ic_c, 5),
            "delta_ic": round(ic_c - ic_l, 5),
            "mean_daily_rank_corr": _mean_daily_rank_corr(rk_c, rk_l, dids),
            "pooled_pearson_corr": round(float(sp_stats.pearsonr(pc, ploc).statistic), 4),
            "mean_abs_diff": round(float(np.mean(np.abs(pc - ploc))), 5),
            "max_abs_diff": round(float(np.max(np.abs(pc - ploc))), 5),
        }

    f1_dates: list[dt.date] | None = None
    if bridge_orig_f1_path.exists():
        b_df = pl.read_parquet(bridge_orig_f1_path).select("date").unique()
        f1_dates = b_df["date"].to_list()
        res["same_seed_orig_bf16_vs_local_fp32_refit1"] = _compare("orig_f1_bf16", bridge_orig_f1_path)
    else:
        res["same_seed_orig_bf16_vs_local_fp32_refit1"] = {"missing": str(bridge_orig_f1_path)}

    if j4_s101_path.exists():
        if f1_dates is None:
            # First monthly refit (2022-01)
            f1_dates = (
                meta.filter((pl.col("date") >= dt.date(2022, 1, 1)) & (pl.col("date") <= dt.date(2022, 1, 31)))
                .select("date").unique()["date"].to_list()
            )
        res["diff_seed_j4_s101_bf16_vs_local_fp32_refit1"] = _compare("j4_s101_refit1", j4_s101_path, restrict_dates=f1_dates)
    return res


def run_analysis(
    *,
    meta_path: Path,
    local_preds_dir: Path,
    colab_results_dir: Path,
    kaggle_results_dir: Path | None,
    final_summary_json: Path,
    bridge_pq: Path,
    out_json: Path,
    out_md: Path,
) -> dict[str, Any]:
    meta = (
        pl.scan_parquet(meta_path)
        .filter((pl.col("date") >= pl.lit(TEST_START)) & (pl.col("date") <= pl.lit(TEST_END)) & pl.col("eligible"))
        .select("symbol", "date", "day_id", "hold_resid5", "is_bse")
        .collect(engine="streaming")
    )
    assert_max_date_le_2024(meta, "seedvar_meta")

    dids = meta["day_id"].to_numpy().astype(np.int32)
    y = meta["hold_resid5"].to_numpy().astype(np.float64)
    is_bse = meta["is_bse"].to_numpy().astype(bool)
    ex_ep_mask = ~((meta["date"] >= EX_EPISODE_START) & (meta["date"] <= EX_EPISODE_END)).to_numpy().astype(bool)
    u_d = meta.select("day_id", "date").unique()
    did_to_date = dict(zip(u_d["day_id"].to_list(), u_d["date"].to_list()))

    # Prepare canonical EXEC_v2 market once for 2022-2024
    print("[E049] Loading canonical EXEC_v2 2022-2024 market...", flush=True)
    panel_cols = [
        "symbol", "date", "open", "high", "low", "close", "amount", "prev_close",
        "factor", "vol20", "size_proxy", "size_group", "suspect_action",
        "st_proxy", "ipo_age_days", "ipo_pre_2020",
    ]
    p_trunc = load_truncated_panel(use_cache=True, columns=panel_cols)
    pw = trim_panel_to_work_window(p_trunc, dt.date(2021, 12, 1))
    prepared = prepare_market(pw)
    dates_m, sid_m, _ = prepared
    sg_map = build_causal_sg_map(pw, sid_m)
    aux = build_exec_v2_aux_arrays(pw, dates_m, sid_m)
    del p_trunc, pw

    def _load_pred(pq_path: Path) -> np.ndarray:
        pdf = pl.read_parquet(pq_path).select("symbol", "date", "prediction")
        assert_max_date_le_2024(pdf, pq_path.name)
        return (
            meta.select("symbol", "date")
            .join(pdf, on=["symbol", "date"], how="left", maintain_order="left")["prediction"]
            .to_numpy()
            .astype(np.float64)
        )

    def _arr_to_pred_df(arr: np.ndarray) -> pl.DataFrame:
        return meta.select("symbol", "date").with_columns(pl.Series("prediction", arr)).filter(pl.col("prediction").is_finite())

    # Reference tree models: best_L (L3_warm_W) and L4_pre_expanding_M (for E047 B1_N4dae_L4 context)
    final_sum = json.loads(final_summary_json.read_text(encoding="utf-8"))
    best_l_name = str(final_sum.get("best_l_selection", "L3_warm_W"))
    p_best_l = _load_pred(local_preds_dir / f"{best_l_name}.parquet")
    rk_best_l = _cs_rank(p_best_l, dids)
    df_best_l, stats_best_l = _eval_daily_ic(p_best_l, y, dids, is_bse, ex_ep_mask, did_to_date)

    p_l4 = _load_pred(local_preds_dir / "L4_pre_expanding_M.parquet")
    rk_l4 = _cs_rank(p_l4, dids)
    df_l4, stats_l4 = _eval_daily_ic(p_l4, y, dids, is_bse, ex_ep_mask, did_to_date)

    model_reports: dict[str, Any] = {}
    kag_dir = kaggle_results_dir if kaggle_results_dir is not None else colab_results_dir

    for model_name, seed_specs in MODEL_SEED_SPECS.items():
        print(f"[E049] Evaluating {model_name}...", flush=True)
        loaded_seeds: list[tuple[str, str, Path, np.ndarray, np.ndarray]] = []
        missing_seeds: list[str] = []
        for lbl, kind, rel in seed_specs:
            p = (local_preds_dir / rel) if kind == "local" else (colab_results_dir / rel if (colab_results_dir / rel).exists() else kag_dir / rel)
            if p.exists():
                arr = _load_pred(p)
                loaded_seeds.append((lbl, kind, p, arr, _cs_rank(arr, dids)))
            else:
                missing_seeds.append(f"{lbl} ({p})")

        per_seed_stats: dict[str, Any] = {}
        per_seed_ic_dfs: dict[str, pl.DataFrame] = {}
        per_seed_exec_v2: dict[str, Any] = {}
        per_seed_b1_l3: dict[str, Any] = {}
        per_seed_b1_l4: dict[str, Any] = {}

        for lbl, kind, pq_path, p_arr, rk_arr in loaded_seeds:
            df_ic, st = _eval_daily_ic(p_arr, y, dids, is_bse, ex_ep_mask, did_to_date)
            per_seed_stats[lbl] = {"source": kind, "path": str(pq_path), **st}
            per_seed_ic_dfs[lbl] = df_ic

            # Canonical EXEC_v2 StdB & DR11-LiqBal
            ev2 = _eval_exec_v2_books(_arr_to_pred_df(p_arr), prepared, sg_map, aux)
            per_seed_exec_v2[lbl] = ev2

            # 50/50 rank blends with L3_warm and L4_pre (for blend seed-sd context)
            p_b1_l3 = 0.5 * rk_arr + 0.5 * rk_best_l
            df_b1_l3, st_b1_l3 = _eval_daily_ic(p_b1_l3, y, dids, is_bse, ex_ep_mask, did_to_date)
            per_seed_b1_l3[lbl] = {**st_b1_l3, "vs_l3": _paired_diff(df_b1_l3, df_best_l)}

            p_b1_l4 = 0.5 * rk_arr + 0.5 * rk_l4
            df_b1_l4, st_b1_l4 = _eval_daily_ic(p_b1_l4, y, dids, is_bse, ex_ep_mask, did_to_date)
            per_seed_b1_l4[lbl] = {**st_b1_l4, "vs_l4": _paired_diff(df_b1_l4, df_l4)}

            print(
                f"  {model_name} [{lbl}]: IC={st['ic_all']:.5f} (exB={st['ic_ex_bse']:.5f}, exEp={st['ic_ex_ep']:.5f}) | "
                f"StdB={ev2['StdB']['full']['logg_pct']}% (exEp={ev2['StdB']['ex_ep']['logg_pct']}%) | "
                f"LiqBal={ev2['LiqBal']['full']['logg_pct']}% (exEp={ev2['LiqBal']['ex_ep']['logg_pct']}%)",
                flush=True,
            )

        bf16_seeds = [x for x in loaded_seeds if x[1] == "colab"]
        all_labels = [x[0] for x in loaded_seeds]
        bf16_labels = [x[0] for x in bf16_seeds]

        def _pack_seed_spreads(lbls: list[str]) -> dict[str, Any]:
            return {
                "ic_all": _spread_stats([per_seed_stats[l]["ic_all"] for l in lbls], 5),
                "ic_ex_bse": _spread_stats([per_seed_stats[l]["ic_ex_bse"] for l in lbls], 5),
                "ic_ex_ep": _spread_stats([per_seed_stats[l]["ic_ex_ep"] for l in lbls], 5),
                "by_year": {yr: _spread_stats([per_seed_stats[l]["by_year"][yr] for l in lbls], 5) for yr in ("2022", "2023", "2024")},
                "b1_l4_delta_ic": _spread_stats([per_seed_b1_l4[l]["vs_l4"]["delta"] for l in lbls], 5),
                "b1_l3_delta_ic": _spread_stats([per_seed_b1_l3[l]["vs_l3"]["delta"] for l in lbls], 5),
                "StdB_full_logg_pp": _spread_stats([per_seed_exec_v2[l]["StdB"]["full"]["logg_pct"] for l in lbls], 3),
                "StdB_ex_bse_logg_pp": _spread_stats([per_seed_exec_v2[l]["StdB"]["ex_bse"]["logg_pct"] for l in lbls], 3),
                "StdB_ex_ep_logg_pp": _spread_stats([per_seed_exec_v2[l]["StdB"]["ex_ep"]["logg_pct"] for l in lbls], 3),
                "LiqBal_full_logg_pp": _spread_stats([per_seed_exec_v2[l]["LiqBal"]["full"]["logg_pct"] for l in lbls], 3),
                "LiqBal_ex_bse_logg_pp": _spread_stats([per_seed_exec_v2[l]["LiqBal"]["ex_bse"]["logg_pct"] for l in lbls], 3),
                "LiqBal_ex_ep_logg_pp": _spread_stats([per_seed_exec_v2[l]["LiqBal"]["ex_ep"]["logg_pct"] for l in lbls], 3),
            }

        spread_3bf16 = _pack_seed_spreads(bf16_labels)
        spread_4all = _pack_seed_spreads(all_labels)

        # Pairwise daily rank correlations
        pair_corrs: dict[str, float] = {}
        bf16_pair_vals: list[float] = []
        orig_vs_bf16_vals: list[float] = []
        for i in range(len(loaded_seeds)):
            for j in range(i + 1, len(loaded_seeds)):
                la, lb = loaded_seeds[i][0], loaded_seeds[j][0]
                c_val = _mean_daily_rank_corr(loaded_seeds[i][4], loaded_seeds[j][4], dids)
                pair_corrs[f"{la} vs {lb}"] = c_val
                if loaded_seeds[i][1] == "colab" and loaded_seeds[j][1] == "colab":
                    bf16_pair_vals.append(c_val)
                elif "orig" in (la, lb):
                    orig_vs_bf16_vals.append(c_val)

        # 3-seed average ensemble (s101/202/303 pure bf16) + 4-seed bag (descriptive only)
        def _build_ensemble(seed_subset: list[tuple[str, str, Path, np.ndarray, np.ndarray]], tag: str) -> dict[str, Any]:
            if len(seed_subset) < 2:
                return {}
            p_raw = np.nanmean(np.vstack([x[3] for x in seed_subset]), axis=0)
            p_rk = np.nanmean(np.vstack([x[4] for x in seed_subset]), axis=0)
            df_raw, st_raw = _eval_daily_ic(p_raw, y, dids, is_bse, ex_ep_mask, did_to_date)
            df_rk, st_rk = _eval_daily_ic(p_rk, y, dids, is_bse, ex_ep_mask, did_to_date)
            ev2_raw = _eval_exec_v2_books(_arr_to_pred_df(p_raw), prepared, sg_map, aux)
            ev2_rk = _eval_exec_v2_books(_arr_to_pred_df(p_rk), prepared, sg_map, aux)

            # 50/50 blend of ensemble with L4_pre
            p_ens_l4 = 0.5 * _cs_rank(p_rk, dids) + 0.5 * rk_l4
            df_ens_l4, st_ens_l4 = _eval_daily_ic(p_ens_l4, y, dids, is_bse, ex_ep_mask, did_to_date)
            return {
                "tag": tag,
                "n_seeds": len(seed_subset),
                "raw_avg_ic": st_raw,
                "raw_avg_exec_v2": ev2_raw,
                "rank_avg_ic": st_rk,
                "rank_avg_exec_v2": ev2_rk,
                "rank_avg_vs_orig": _paired_diff(df_rk, per_seed_ic_dfs["orig"]) if "orig" in per_seed_ic_dfs else None,
                "b1_50_50_with_L4_pre": {**st_ens_l4, "vs_l4": _paired_diff(df_ens_l4, df_l4)},
            }

        ens_3 = _build_ensemble(bf16_seeds, "3_seed_bf16_avg")
        ens_4 = _build_ensemble(loaded_seeds, "4_seed_all_avg")

        # Context ratios vs E047 effects
        sd3_nn = spread_3bf16["ic_all"]["std"]
        sd4_nn = spread_4all["ic_all"]["std"]
        sd3_b1l4 = spread_3bf16["b1_l4_delta_ic"]["std"]
        sd4_b1l4 = spread_4all["b1_l4_delta_ic"]["std"]

        def _ratio(eff: float, sd: float | None) -> float | None:
            return round(abs(eff) / sd, 2) if (sd is not None and sd > 0.0) else None

        dae_eff = E047_REF["N4_pre_dae_minus_N4_pre"] if "N4" in model_name else E047_REF["N2_dae_minus_N2"]
        context = {
            "e047_dae_delta_ic": dae_eff,
            "dae_abs_over_3seed_nn_sd": _ratio(dae_eff, sd3_nn),
            "dae_abs_over_4seed_nn_sd": _ratio(dae_eff, sd4_nn),
            "e047_b1_n4dae_l4_delta_ic": E047_REF["B1_N4dae_L4_minus_L4"],
            "b1_delta_over_3seed_nn_sd": _ratio(E047_REF["B1_N4dae_L4_minus_L4"], sd3_nn),
            "b1_delta_over_3seed_blend_sd": _ratio(E047_REF["B1_N4dae_L4_minus_L4"], sd3_b1l4),
            "b1_delta_over_4seed_blend_sd": _ratio(E047_REF["B1_N4dae_L4_minus_L4"], sd4_b1l4),
        }

        model_reports[model_name] = {
            "descriptive_only": True,
            "loaded_seeds": all_labels,
            "missing_seeds": missing_seeds,
            "per_seed_ic": per_seed_stats,
            "per_seed_exec_v2": per_seed_exec_v2,
            "per_seed_b1_l4": per_seed_b1_l4,
            "per_seed_b1_l3": per_seed_b1_l3,
            "spread_3_bf16_seeds": spread_3bf16,
            "spread_4_all_seeds": spread_4all,
            "pairwise_daily_rank_corr": pair_corrs,
            "mean_pairwise_corr_3_bf16": round(float(np.mean(bf16_pair_vals)), 4) if bf16_pair_vals else None,
            "mean_pairwise_corr_orig_vs_bf16": round(float(np.mean(orig_vs_bf16_vals)), 4) if orig_vs_bf16_vals else None,
            "ensemble_3_bf16": ens_3,
            "ensemble_4_all": ens_4,
            "context_vs_e047": context,
        }
        del loaded_seeds, bf16_seeds, per_seed_ic_dfs
        gc.collect()

    # Precision bridge
    bridge = _compute_precision_bridge(
        meta,
        local_preds_dir / "N4_pre_expanding_M.parquet",
        bridge_pq,
        colab_results_dir / "j4" / "N4_pre_expanding_M_s101.parquet",
    )

    summary = {
        "experiment_id": "E049",
        "batch": "nnopt_seedvar_b1",
        "scope_warning": "DESCRIPTIVE ONLY — 2022-2024 span is spent; no confirmatory claims, no pass/fail decisions, nothing adopted.",
        "created_at": dt.datetime.now().isoformat(),
        "best_l_name": best_l_name,
        "best_l_stats": stats_best_l,
        "l4_pre_stats": stats_l4,
        "e047_ref_effects": E047_REF,
        "precision_bridge": bridge,
        "models": model_reports,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    out_md.write_text(_render_md(summary), encoding="utf-8")
    print(f"[E049] Done -> {out_json} & {out_md}", flush=True)
    return summary


def _render_md(s: dict[str, Any]) -> str:
    lines = [
        "# E049 (`nnopt_seedvar_b1`) — Descriptive Seed-Variance Analysis",
        "",
        "> **DESCRIPTIVE ONLY:** Evaluated on the spent `2022–2024` (`726d`) span, strictly `<= 2024-12-31`, using L4 `bf16` jobs `j1–j6` (`s101/s202/s303`) alongside local `orig` (`fp32`). No new pass/fail decisions; nothing adopted.",
        "",
    ]
    for mname, rep in s["models"].items():
        lines.extend([
            f"## {mname}",
            "",
            "| Seed | `IC Full` | `IC ex-BSE` | `IC ex-ep` | `2022/23/24` | `StdB Full/ex-BSE/ex-ep` (`EXEC_v2`) | `LiqBal Full/ex-BSE/ex-ep` (`EXEC_v2`) | `50/50 + L4 ΔIC` |",
            "|---|---:|---:|---:|---|---|---|---|",
        ])
        for lbl in rep["loaded_seeds"]:
            st = rep["per_seed_ic"][lbl]
            ev = rep["per_seed_exec_v2"][lbl]
            b4 = rep["per_seed_b1_l4"][lbl]["vs_l4"]
            lines.append(
                f"| `{lbl}` | `{st['ic_all']:.5f}` | `{st['ic_ex_bse']:.5f}` | `{st['ic_ex_ep']:.5f}` | "
                f"`{st['by_year']['2022']:.4f}/{st['by_year']['2023']:.4f}/{st['by_year']['2024']:.4f}` | "
                f"`{ev['StdB']['full']['logg_pct']:+.2f}% / {ev['StdB']['ex_bse']['logg_pct']:+.2f}% / {ev['StdB']['ex_ep']['logg_pct']:+.2f}%` | "
                f"`{ev['LiqBal']['full']['logg_pct']:+.2f}% / {ev['LiqBal']['ex_bse']['logg_pct']:+.2f}% / {ev['LiqBal']['ex_ep']['logg_pct']:+.2f}%` | "
                f"`{b4['delta']:+.5f}` (`t={b4['hac6_t']:+.2f}`) |"
            )
        sp3 = rep["spread_3_bf16_seeds"]
        sp4 = rep["spread_4_all_seeds"]
        e3 = rep["ensemble_3_bf16"]
        lines.extend([
            "",
            f"- **3-seed L4 bf16 `sd` (`s101/202/303`):** `IC_all sd = {sp3['ic_all']['std']:.5f}` (range `{sp3['ic_all']['range']:.5f}`), `ex-BSE sd = {sp3['ic_ex_bse']['std']:.5f}`, `ex-ep sd = {sp3['ic_ex_ep']['std']:.5f}`; `EXEC_v2 StdB LogG sd = {sp3['StdB_full_logg_pp']['std']:.2f} pp` (ex-ep `{sp3['StdB_ex_ep_logg_pp']['std']:.2f} pp`), `LiqBal LogG sd = {sp3['LiqBal_full_logg_pp']['std']:.2f} pp` (ex-ep `{sp3['LiqBal_ex_ep_logg_pp']['std']:.2f} pp`); `50/50+L4 ΔIC sd = {sp3['b1_l4_delta_ic']['std']:.5f}`.",
            f"- **4-seed all `sd` (`orig + 3 bf16`):** `IC_all sd = {sp4['ic_all']['std']:.5f}`, `StdB Full sd = {sp4['StdB_full_logg_pp']['std']:.2f} pp`, `LiqBal Full sd = {sp4['LiqBal_full_logg_pp']['std']:.2f} pp`, `50/50+L4 ΔIC sd = {sp4['b1_l4_delta_ic']['std']:.5f}`.",
            f"- **Mean pairwise daily rank correlation:** `3 bf16 seeds = {rep['mean_pairwise_corr_3_bf16']}`, `orig vs bf16 = {rep['mean_pairwise_corr_orig_vs_bf16']}`.",
            f"- **3-seed average (descriptive):** rank-avg `IC = {e3['rank_avg_ic']['ic_all']:.5f}` (ex-BSE `{e3['rank_avg_ic']['ic_ex_bse']:.5f}`, ex-ep `{e3['rank_avg_ic']['ic_ex_ep']:.5f}`), `StdB Full/ex-ep = {e3['rank_avg_exec_v2']['StdB']['full']['logg_pct']:+.2f}% / {e3['rank_avg_exec_v2']['StdB']['ex_ep']['logg_pct']:+.2f}%`, `LiqBal Full/ex-ep = {e3['rank_avg_exec_v2']['LiqBal']['full']['logg_pct']:+.2f}% / {e3['rank_avg_exec_v2']['LiqBal']['ex_ep']['logg_pct']:+.2f}%`.",
            f"- **Context vs E047:** `{rep['context_vs_e047']}`",
            "",
        ])
    lines.extend(["## Precision Bridge (Refit-1 `2022-01`)", f"```json\n{json.dumps(s['precision_bridge'], indent=2)}\n```"])
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="E049 descriptive seed-variance analyzer")
    p.add_argument("--meta-path", type=Path, default=DEFAULT_META_PATH)
    p.add_argument("--local-preds-dir", type=Path, default=PREDS_DIR)
    p.add_argument("--colab-results-dir", type=Path, default=DEFAULT_SEEDVAR_DIR)
    p.add_argument("--kaggle-results-dir", type=Path, default=None)
    p.add_argument("--final-summary-json", type=Path, default=DEFAULT_FINAL_JSON)
    p.add_argument("--bridge-pq", type=Path, default=DEFAULT_BRIDGE_PQ)
    p.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    p.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    args = p.parse_args()
    run_analysis(
        meta_path=args.meta_path,
        local_preds_dir=args.local_preds_dir,
        colab_results_dir=args.colab_results_dir,
        kaggle_results_dir=args.kaggle_results_dir,
        final_summary_json=args.final_summary_json,
        bridge_pq=args.bridge_pq,
        out_json=args.out_json,
        out_md=args.out_md,
    )


if __name__ == "__main__":
    main()
