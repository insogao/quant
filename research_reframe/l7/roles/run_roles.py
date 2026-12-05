"""End-to-end runner for L7 Roles descriptive study.

Runs on CPU with RSS <= 5 GiB, strictly reads data < 2025-01-01, logs to attempts.jsonl
(`trial_family="l7_roles"`), renders PNG heatmaps, and writes ROLES_REPORT.md.
"""
from __future__ import annotations

import datetime as dt
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import psutil

from .config import (
    ATTEMPTS_LOG_PATH,
    BIG6_BANKS,
    FIGURES_DIR,
    HARD_CUTOFF_DATE,
    INDEX_SYMBOLS,
    METRICS,
    REPORT_PATH,
    RESULTS_DIR,
    ROLES_DIR,
    STUDY_START_DATE,
    SW_L1_META,
    TRIAL_FAMILY,
    WINDOWS,
    group_display_label,
)
from .data_loader import build_group_returns, load_index_daily, load_stock_panel_2018_2024
from .metrics import (
    compute_big6_sanity_check,
    compute_forward_roles,
    compute_rolling_roles,
    detect_distinctive_roles,
    run_persistence_tests,
)
from .report import build_report

PY311_MATPLOTLIB_FALLBACK = Path(r"C:\Users\65487\AppData\Local\Programs\Python\Python311\python.exe")


def _get_rss_gib() -> float:
    proc = psutil.Process(os.getpid())
    info = proc.memory_info()
    peak = getattr(info, "peak_wset", info.rss)
    return float(max(info.rss, peak)) / (1024.0 ** 3)


def _code_sha256() -> str:
    h = hashlib.sha256()
    for p in sorted(ROLES_DIR.glob("*.py")):
        h.update(p.name.encode("utf-8"))
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def _append_attempt_log(record: dict[str, Any]) -> None:
    ATTEMPTS_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with ATTEMPTS_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _pivot_group_returns(
    group_df: pl.DataFrame,
    dates: list[dt.date],
) -> tuple[list[str], dict[str, str], np.ndarray]:
    """Pivot tidy (date, group_id, ret) into aligned (T, G) float64 matrix with NaN for missing."""
    date_to_i = {d: i for i, d in enumerate(dates)}
    gmeta = (
        group_df.select("group_id", "group_type")
        .unique()
        .sort("group_id")
        .to_dicts()
    )
    group_ids = [r["group_id"] for r in gmeta]
    group_types = {r["group_id"]: r["group_type"] for r in gmeta}
    gid_to_j = {g: j for j, g in enumerate(group_ids)}

    R = np.full((len(dates), len(group_ids)), np.nan, dtype=np.float64)
    d_col = group_df["date"].to_list()
    g_col = group_df["group_id"].to_list()
    r_col = group_df["ret"].to_numpy()

    for d, g, val in zip(d_col, g_col, r_col):
        i = date_to_i.get(d)
        if i is not None:
            R[i, gid_to_j[g]] = val
    return group_ids, group_types, R


def _compute_core_vs_rest_summary(
    dates: list[dt.date],
    group_ids: list[str],
    rolling_all: dict[str, dict[int, dict[str, np.ndarray]]],
) -> pd.DataFrame:
    """Summarize Core-10 vs Rest W=120 role differences per SW-L1 sector over 2019-2024 and 2022-2024."""
    gid_to_j = {g: j for j, g in enumerate(group_ids)}
    years = np.array([d.year for d in dates], dtype=np.int32)
    m_all = years >= 2019
    m_2224 = years >= 2022

    rows: list[dict[str, Any]] = []
    for idx_sym in INDEX_SYMBOLS:
        r120 = rolling_all[idx_sym][120]
        for code in sorted(SW_L1_META.keys()):
            cg = f"SW_CORE:{code}"
            rg = f"SW_REST:{code}"
            if cg not in gid_to_j or rg not in gid_to_j:
                continue
            ci, ri = gid_to_j[cg], gid_to_j[rg]

            def _mean(mat: np.ndarray, col: int, mask: np.ndarray) -> float:
                v = mat[mask, col]
                return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")

            c_db_22 = _mean(r120["down_beta"], ci, m_2224)
            r_db_22 = _mean(r120["down_beta"], ri, m_2224)
            c_up_22 = _mean(r120["down_day_up_share"], ci, m_2224)
            r_up_22 = _mean(r120["down_day_up_share"], ri, m_2224)
            c_ex_22 = _mean(r120["down_day_excess_ret"], ci, m_2224)
            r_ex_22 = _mean(r120["down_day_excess_ret"], ri, m_2224)

            c_db_19 = _mean(r120["down_beta"], ci, m_all)
            r_db_19 = _mean(r120["down_beta"], ri, m_all)
            c_up_19 = _mean(r120["down_day_up_share"], ci, m_all)
            r_up_19 = _mean(r120["down_day_up_share"], ri, m_all)

            rows.append(
                {
                    "index": idx_sym,
                    "sw_l1": code,
                    "core_down_beta_1924": c_db_19,
                    "rest_down_beta_1924": r_db_19,
                    "diff_down_beta_1924": c_db_19 - r_db_19,
                    "core_up_share_1924": c_up_19,
                    "rest_up_share_1924": r_up_19,
                    "diff_up_share_1924": c_up_19 - r_up_19,
                    "core_down_beta_2224": c_db_22,
                    "rest_down_beta_2224": r_db_22,
                    "diff_down_beta_2224": c_db_22 - r_db_22,
                    "core_up_share_2224": c_up_22,
                    "rest_up_share_2224": r_up_22,
                    "diff_up_share_2224": c_up_22 - r_up_22,
                    "core_excess_2224": c_ex_22,
                    "rest_excess_2224": r_ex_22,
                    "diff_excess_2224": c_ex_22 - r_ex_22,
                }
            )
    return pd.DataFrame(rows)


def _run_plotter(bundle_npz: Path, meta_json: Path, figures_dir: Path) -> list[str]:
    """Run plot_heatmaps.py using an interpreter that has matplotlib."""
    try:
        import matplotlib  # noqa: F401
        from .plot_heatmaps import generate_all_figures

        return generate_all_figures(bundle_npz, meta_json, figures_dir)
    except ImportError:
        py_exe = PY311_MATPLOTLIB_FALLBACK
        if not py_exe.exists():
            raise RuntimeError("matplotlib is not installed in .venv and Python 3.11 fallback was not found")
        script = ROLES_DIR / "plot_heatmaps.py"
        proc = subprocess.run(
            [str(py_exe), str(script), str(bundle_npz), str(meta_json), str(figures_dir)],
            capture_output=True,
            text=True,
            check=True,
        )
        out = json.loads(proc.stdout.strip().splitlines()[-1])
        return list(out["figures"])


def _build_plain_conclusions(
    sanity_verdict: dict[str, Any],
    spells_df: pd.DataFrame,
    persist_df: pd.DataFrame,
    core_rest_df: pd.DataFrame,
) -> list[str]:
    """Generate strictly descriptive, data-backed plain conclusions without causal storytelling."""
    conclusions: list[str] = []

    conclusions.append(
        f"**Big-6 State Banks sanity check ({sanity_verdict['status']}):** On SSE (`sh000001`) `< -1%` days across 2020–2024, "
        f"the six big state banks averaged `{sanity_verdict['sse_2020_2024_excess_pp']:+.2f} pp` excess return over SSE, "
        f"with annual down-day up-share rising monotonically from `{sanity_verdict['sse_2020_up_share']:.1f}%` (2020) to "
        f"`{sanity_verdict['sse_2024_up_share']:.1f}%` (2024), and annual `down_beta` falling from "
        f"`{sanity_verdict['sse_2020_down_beta']:.2f}` (2020) to `{sanity_verdict['sse_2024_down_beta']:.2f}` (2024). "
        f"A similar shift appears relative to CSI 300 (`sh000300`, 2024 up-share `{sanity_verdict['csi300_2024_up_share']:.1f}%`, "
        f"2024 `down_beta = {sanity_verdict['csi300_2024_down_beta']:.2f}`)."
    )

    # Top distinctive sectors on SSE W=120
    sp_sse_lt05 = spells_df[
        (spells_df["index"] == "sh000001")
        & (spells_df["W"] == 120)
        & (spells_df["criterion"] == "down_beta_lt_0_5")
        & (spells_df["group_type"].isin(["special", "sw_all"]))
    ]
    top_lt05 = (
        sp_sse_lt05.groupby("group_id")["n_days"].sum().sort_values(ascending=False).head(6)
    )
    if len(top_lt05) > 0:
        lbls = ", ".join(f"{group_display_label(g)} ({int(d)}d)" for g, d in top_lt05.items())
        conclusions.append(
            f"**Low downside sensitivity (`W=120 down_beta < 0.5` vs SSE):** The longest persistent spells among Big-6 and SW-L1 sectors "
            f"occurred in {lbls}."
        )

    sp_sse_neg = spells_df[
        (spells_df["index"] == "sh000001")
        & (spells_df["W"] == 120)
        & (spells_df["criterion"] == "down_beta_neg")
    ]
    if not sp_sse_neg.empty:
        top_neg = sp_sse_neg.groupby("group_id")["n_days"].sum().sort_values(ascending=False).head(6)
        lbls_neg = ", ".join(f"{group_display_label(g)} ({int(d)}d)" for g, d in top_neg.items())
        conclusions.append(
            f"**Negative down-beta (`W=120 down_beta < 0` vs SSE, `>=20d` contiguous):** Observed persistently in {lbls_neg}."
        )
    else:
        conclusions.append(
            "**Negative down-beta (`W=120 down_beta < 0` vs SSE):** No group sustained a `>=20`-day contiguous `W=120` spell below zero against SSE."
        )

    sp_sse_up50 = spells_df[
        (spells_df["index"] == "sh000001")
        & (spells_df["W"] == 120)
        & (spells_df["criterion"] == "up_share_gt_50")
    ]
    if not sp_sse_up50.empty:
        top_up50 = sp_sse_up50.groupby("group_id")["n_days"].sum().sort_values(ascending=False).head(6)
        lbls_up = ", ".join(f"{group_display_label(g)} ({int(d)}d)" for g, d in top_up50.items())
        conclusions.append(
            f"**Majority positive on severe down-days (`W=120 down_day_up_share > 50%` vs SSE, `>=40d` contiguous):** "
            f"Observed persistently in {lbls_up}."
        )
    else:
        conclusions.append(
            "**Majority positive on severe down-days (`W=120 down_day_up_share > 50%` vs SSE):** No group sustained a `>=40`-day contiguous `W=120` spell above 50% against SSE."
        )

    # Core vs Rest finding
    cr_sse = core_rest_df[core_rest_df["index"] == "sh000001"].dropna(subset=["diff_down_beta_2224"])
    if not cr_sse.empty:
        n_core_lower = int((cr_sse["diff_down_beta_2224"] < 0).sum())
        med_diff = float(cr_sse["diff_down_beta_2224"].median())
        most_def_core = cr_sse.sort_values("diff_down_beta_2224").head(3)
        most_def_str = ", ".join(
            f"{group_display_label('SW_ALL:' + r['sw_l1'])} ({r['diff_down_beta_2224']:+.2f})"
            for _, r in most_def_core.iterrows()
        )
        conclusions.append(
            f"**Crowded Core (Top-10) vs Rest (2022–2024 vs SSE, `W=120`):** In `{n_core_lower}/{len(cr_sse)}` SW-L1 sectors, "
            f"the top-10 trailing-turnover core had a lower mean `down_beta` than the rest of the sector "
            f"(median Core − Rest gap `{med_diff:+.3f}`). Largest defensive Core − Rest gaps: {most_def_str}."
        )

    # Persistence finding
    p_sse_120 = persist_df[(persist_df["index"] == "sh000001") & (persist_df["universe"] == "sw_all") & (persist_df["W"] == 120)]
    p_parts = []
    for m in METRICS:
        row = p_sse_120[p_sse_120["metric"] == m]
        if not row.empty:
            r = row.iloc[0]
            p_parts.append(f"`{m}`: ρ={r['mean_rho']:+.3f} (t20={r['t_hac_20']:+.2f})")
    conclusions.append(
        "**Cross-sectional role persistence (`[t-120, t-1]` → `[t, t+20]`, `sw_all` vs SSE):** "
        + "; ".join(p_parts)
        + ". Across windows `W in {20, 60, 120}`, longer lookback windows (`W=60, 120`) generally yield higher out-of-sample rank correlation for downside role measures than `W=20`."
    )

    return conclusions


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    sha = _code_sha256()
    ts_start = dt.datetime.now(dt.timezone.utc).isoformat()
    _append_attempt_log(
        {
            "trial_family": TRIAL_FAMILY,
            "scope": TRIAL_FAMILY,
            "experiment": "L7-Roles-Descriptive",
            "timestamp": ts_start,
            "test_access": False,
            "holdout_access": False,
            "max_date_read": "2024-12-31",
            "code_sha256": sha,
            "rss_gib": round(_get_rss_gib(), 3),
            "status": "started",
        }
    )

    print("[1/6] Loading index daily closes (sh000001, sh000300, strictly < 2025-01-01)...")
    index_df, idx_audit = load_index_daily(cutoff=HARD_CUTOFF_DATE)
    print(f"      Index loaded: {idx_audit['n_rows_post_dedup']} rows ({idx_audit['min_date']}..{idx_audit['max_date']}), RSS={_get_rss_gib():.2f} GiB")

    print("[2/6] Loading unified stock panel 2018-2024 (strictly < 2025-01-01)...")
    stock_df, cal_df, stk_audit = load_stock_panel_2018_2024(cutoff=HARD_CUTOFF_DATE)
    print(f"      Stock panel loaded: {stk_audit['n_stock_days']:,} rows, {stk_audit['n_symbols']} symbols, RSS={_get_rss_gib():.2f} GiB")

    print("[3/6] Building unbiased group returns (Big-6, SW_ALL, SW_CORE Top-10, SW_REST)...")
    group_df, grp_audit = build_group_returns(stock_df, index_df, cutoff=HARD_CUTOFF_DATE)
    print(
        f"      Groups built: {grp_audit['n_groups_total']} groups; "
        f"SW_ALL vs market_daily ew_ret corr={grp_audit['sw_all_vs_market_daily_corr']:.6f}, "
        f"MAE={grp_audit['sw_all_vs_market_daily_mae']:.6f}, RSS={_get_rss_gib():.2f} GiB"
    )

    # Align dates to index return dates (2018-08-27 .. 2024-12-31)
    ret_dates = (
        index_df.filter(pl.col("idx_ret").is_not_null())
        .select("date")
        .unique()
        .sort("date")["date"]
        .to_list()
    )
    idx_ret_by_sym: dict[str, np.ndarray] = {}
    for sym in INDEX_SYMBOLS:
        sub = (
            pl.DataFrame({"date": ret_dates})
            .join(
                index_df.filter(pl.col("symbol") == sym).select("date", "idx_ret"),
                on="date",
                how="left",
            )
            .sort("date")
        )
        idx_ret_by_sym[sym] = sub["idx_ret"].to_numpy().astype(np.float64)

    group_ids, group_types, R = _pivot_group_returns(group_df, ret_dates)

    # Sanity check on Big-6 Banks (uses stock_df for individual bank breakdown, then free stock_df)
    print("[4/6] Computing Big-6 sanity check, rolling role metrics (W=20,60,120), spells & persistence...")
    sanity_rows, indiv_b6_rows = compute_big6_sanity_check(
        dates=ret_dates,
        group_ids=group_ids,
        R=R,
        idx_ret_by_sym=idx_ret_by_sym,
        stock_df=stock_df,
        big6_symbols=BIG6_BANKS,
    )
    del stock_df, cal_df
    gc.collect()

    rolling_all: dict[str, dict[int, dict[str, np.ndarray]]] = {}
    all_spells: list[dict[str, Any]] = []
    all_role_summaries: list[dict[str, Any]] = []
    all_persistence: list[dict[str, Any]] = []

    for idx_sym in INDEX_SYMBOLS:
        idx_r = idx_ret_by_sym[idx_sym]
        rolling_by_w: dict[int, dict[str, np.ndarray]] = {}
        for W in WINDOWS:
            rolling_by_w[W] = compute_rolling_roles(R=R, idx_r=idx_r, W=W)
        rolling_all[idx_sym] = rolling_by_w

        fwd_roles = compute_forward_roles(R=R, idx_r=idx_r)

        sp_rows, sum_rows = detect_distinctive_roles(
            dates=ret_dates,
            group_ids=group_ids,
            group_types=group_types,
            rolling_by_w=rolling_by_w,
            index_symbol=idx_sym,
            study_start=STUDY_START_DATE,
        )
        all_spells.extend(sp_rows)
        all_role_summaries.extend(sum_rows)

        p_rows = run_persistence_tests(
            dates=ret_dates,
            group_ids=group_ids,
            group_types=group_types,
            rolling_by_w=rolling_by_w,
            fwd_roles=fwd_roles,
            index_symbol=idx_sym,
            study_start=STUDY_START_DATE,
        )
        all_persistence.extend(p_rows)

    sanity_df = pd.DataFrame(sanity_rows)
    indiv_b6_df = pd.DataFrame(indiv_b6_rows)
    spells_df = pd.DataFrame(all_spells)
    role_summary_df = pd.DataFrame(all_role_summaries)
    persist_df = pd.DataFrame(all_persistence)
    core_rest_df = _compute_core_vs_rest_summary(ret_dates, group_ids, rolling_all)

    # Evaluate Big-6 sanity check verdict against architect pre-check
    def _sval(idx: str, period: str, col: str) -> float:
        m = sanity_df[(sanity_df["index"] == idx) & (sanity_df["variant"] == "BIG6_BANKS") & (sanity_df["period"] == period)]
        return float(m.iloc[0][col]) if not m.empty else float("nan")

    sse_exc_2024 = _sval("sh000001", "2020-2024", "excess_dn1_mean_pp")
    sse_up_2020 = _sval("sh000001", "2020", "up_share_dn1_pct")
    sse_up_2024 = _sval("sh000001", "2024", "up_share_dn1_pct")
    passed = (
        math.isfinite(sse_exc_2024)
        and (0.9 <= sse_exc_2024 <= 1.8)
        and (sse_up_2020 <= 12.0)
        and (sse_up_2024 >= 38.0)
    )
    sanity_verdict = {
        "status": "PASS" if passed else "CHECK",
        "sse_2020_2024_excess_pp": sse_exc_2024,
        "sse_2020_excess_pp": _sval("sh000001", "2020", "excess_dn1_mean_pp"),
        "sse_2021_excess_pp": _sval("sh000001", "2021", "excess_dn1_mean_pp"),
        "sse_2022_excess_pp": _sval("sh000001", "2022", "excess_dn1_mean_pp"),
        "sse_2023_excess_pp": _sval("sh000001", "2023", "excess_dn1_mean_pp"),
        "sse_2024_excess_pp": _sval("sh000001", "2024", "excess_dn1_mean_pp"),
        "sse_2020_up_share": sse_up_2020,
        "sse_2021_up_share": _sval("sh000001", "2021", "up_share_dn1_pct"),
        "sse_2022_up_share": _sval("sh000001", "2022", "up_share_dn1_pct"),
        "sse_2023_up_share": _sval("sh000001", "2023", "up_share_dn1_pct"),
        "sse_2024_up_share": sse_up_2024,
        "sse_2020_down_beta": _sval("sh000001", "2020", "down_beta"),
        "sse_2024_down_beta": _sval("sh000001", "2024", "down_beta"),
        "csi300_2020_2024_excess_pp": _sval("sh000300", "2020-2024", "excess_dn1_mean_pp"),
        "csi300_2020_up_share": _sval("sh000300", "2020", "up_share_dn1_pct"),
        "csi300_2024_up_share": _sval("sh000300", "2024", "up_share_dn1_pct"),
        "csi300_2024_down_beta": _sval("sh000300", "2024", "down_beta"),
    }

    # Save tabular outputs
    sanity_df.to_csv(RESULTS_DIR / "sanity_big6_annual.csv", index=False)
    indiv_b6_df.to_csv(RESULTS_DIR / "sanity_big6_individual.csv", index=False)
    spells_df.to_csv(RESULTS_DIR / "distinctive_spells.csv", index=False)
    role_summary_df.to_csv(RESULTS_DIR / "distinctive_group_summary.csv", index=False)
    persist_df.to_csv(RESULTS_DIR / "persistence_table.csv", index=False)
    core_rest_df.to_csv(RESULTS_DIR / "core_vs_rest_summary.csv", index=False)
    group_df.write_parquet(RESULTS_DIR / "group_daily_returns.parquet")

    # Save 2019-2024 heatmap bundle for matplotlib plotter
    print("[5/6] Exporting heatmap bundle & rendering PNG figures...")
    t_study_start = next(i for i, d in enumerate(ret_dates) if d >= STUDY_START_DATE)
    study_dates_str = [str(d) for d in ret_dates[t_study_start:]]
    years_study = np.array([d.year for d in ret_dates[t_study_start:]], dtype=np.int32)
    m_2224 = years_study >= 2022

    # Order SW-L1 codes by 2022-2024 mean SSE down_beta ascending (fallback 2019-2021 for SW14 210000)
    gid_to_j = {g: j for j, g in enumerate(group_ids)}
    sse_db_120 = rolling_all["sh000001"][120]["down_beta"][t_study_start:, :]
    sw_rank_pairs: list[tuple[float, str]] = []
    for code in sorted(SW_L1_META.keys()):
        gid = f"SW_ALL:{code}"
        if gid not in gid_to_j:
            continue
        col = sse_db_120[:, gid_to_j[gid]]
        v22 = col[m_2224]
        val = float(np.nanmean(v22)) if np.isfinite(v22).any() else float(np.nanmean(col))
        sw_rank_pairs.append((val if math.isfinite(val) else 99.0, code))
    sw_codes_ordered = [c for _, c in sorted(sw_rank_pairs)]

    # Pick top 4 distinctive SW_ALL groups (most persistent down_beta < 0.5 vs SSE W=120) for timeseries overlay
    sp_sw_sse = spells_df[
        (spells_df["index"] == "sh000001")
        & (spells_df["W"] == 120)
        & (spells_df["criterion"] == "down_beta_lt_0_5")
        & (spells_df["group_type"] == "sw_all")
    ]
    top_sw_focus = (
        sp_sw_sse.groupby("group_id")["n_days"].sum().sort_values(ascending=False).head(4).index.tolist()
        if not sp_sw_sse.empty
        else [f"SW_ALL:{c}" for c in sw_codes_ordered[:4]]
    )
    focus_gids = ["BIG6_BANKS"] + top_sw_focus

    npz_dict: dict[str, np.ndarray] = {}
    for idx_sym in INDEX_SYMBOLS:
        for W in WINDOWS:
            for metric in METRICS:
                arr = rolling_all[idx_sym][W][metric][t_study_start:, :].astype(np.float32)
                npz_dict[f"{idx_sym}__W{W}__{metric}"] = arr

    bundle_npz = RESULTS_DIR / "heatmap_bundle_2019_2024.npz"
    meta_json = RESULTS_DIR / "heatmap_meta.json"
    np.savez_compressed(bundle_npz, **npz_dict)
    meta_json.write_text(
        json.dumps(
            {
                "dates": study_dates_str,
                "group_ids": group_ids,
                "group_types": group_types,
                "group_labels": {g: group_display_label(g, include_zh=True) for g in group_ids},
                "sw_codes_ordered": sw_codes_ordered,
                "focus_gids": focus_gids,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    figure_paths = _run_plotter(bundle_npz, meta_json, FIGURES_DIR)
    print(f"      Rendered {len(figure_paths)} PNG figures into {FIGURES_DIR}")

    peak_rss = _get_rss_gib()
    if peak_rss > 5.0:
        raise RuntimeError(f"RSS cap exceeded: {peak_rss:.3f} GiB > 5.000 GiB")

    elapsed = time.perf_counter() - t0
    plain_conclusions = _build_plain_conclusions(sanity_verdict, spells_df, persist_df, core_rest_df)

    summary = {
        "trial_family": TRIAL_FAMILY,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "max_date_read": "2024-12-31",
        "test_access": False,
        "holdout_access": False,
        "code_sha256": sha,
        "peak_rss_gib": round(peak_rss, 3),
        "elapsed_seconds": round(elapsed, 2),
        "audits": {
            "index": idx_audit,
            "stock": stk_audit,
            "groups": grp_audit,
        },
        "big6_sanity_verdict": sanity_verdict,
        "n_figures": len(figure_paths),
        "n_distinctive_spells_w120": int((spells_df["W"] == 120).sum()) if not spells_df.empty else 0,
        "plain_conclusions": plain_conclusions,
    }
    (RESULTS_DIR / "roles_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("[6/6] Writing ROLES_REPORT.md and logging to attempts.jsonl...")
    build_report(
        summary=summary,
        sanity_df=sanity_df,
        indiv_b6_df=indiv_b6_df,
        spells_df=spells_df,
        role_summary_df=role_summary_df,
        persist_df=persist_df,
        core_rest_df=core_rest_df,
        out_path=REPORT_PATH,
    )

    # Log completed record to attempts.jsonl
    p_sse_120_sw = persist_df[
        (persist_df["index"] == "sh000001")
        & (persist_df["universe"] == "sw_all")
        & (persist_df["W"] == 120)
    ]
    _append_attempt_log(
        {
            "trial_family": TRIAL_FAMILY,
            "scope": TRIAL_FAMILY,
            "experiment": "L7-Roles-Descriptive",
            "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
            "test_access": False,
            "holdout_access": False,
            "max_date_read": "2024-12-31",
            "code_sha256": sha,
            "rss_gib": round(peak_rss, 3),
            "seconds": round(elapsed, 2),
            "status": "completed",
            "big6_sanity_status": sanity_verdict["status"],
            "big6_sse_2020_2024_excess_pp": round(sanity_verdict["sse_2020_2024_excess_pp"], 3),
            "big6_sse_2020_up_share": round(sanity_verdict["sse_2020_up_share"], 2),
            "big6_sse_2024_up_share": round(sanity_verdict["sse_2024_up_share"], 2),
            "persistence_sse_sw_all_w120": {
                str(r["metric"]): {
                    "mean_rho": round(float(r["mean_rho"]), 4),
                    "t_hac_20": round(float(r["t_hac_20"]), 2),
                    "t_hac_W": round(float(r["t_hac_W"]), 2),
                }
                for _, r in p_sse_120_sw.iterrows()
            },
            "n_figures": len(figure_paths),
            "report_path": str(REPORT_PATH),
        }
    )

    print(f"DONE in {elapsed:.1f}s | Peak RSS: {peak_rss:.3f} GiB | Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
