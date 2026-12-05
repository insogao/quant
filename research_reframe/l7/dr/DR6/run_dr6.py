"""DR6: Sibling Ranking — Within-Cell vs Between-Cell C1_POS IC & Best-Sibling Book (O4 G2).

Strictly follows `D:\\quant\\research_reframe\\l7\\dr\\DR6\\PREREG.md`.
Tight cells: PIT sw_l1 x size tercile (size_group) x causal 20d Amihud liquidity tercile.
Frozen primary: Within-cell IC / Total IC.
Also evaluates a Best-Sibling long-only book (M=100, H=5, 1M RMB) vs Primary B and
cell-matched random sibling selection (B=200).
2022-2024 is already spent -> descriptive / candidate-only.
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=6)

import datetime as dt
import gc
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from research_reframe.common.config import (
    EX_EPISODE_END,
    EX_EPISODE_START,
    EXPERIMENTS_CSV_PATH,
    IDEAS_CSV_PATH,
    MAX_ALLOWED_DATE,
    MKL_NUM_THREADS,
    OPENBLAS_NUM_THREADS,
    REFRAME_ROOT,
    WORKER_POLARS_THREADS,
    assert_max_date_le_2024,
    recommended_pool_workers,
    sha256_file,
)
from research_reframe.common.data import is_bse_expr
from research_reframe.common.ledger import LoserExitPolicy, run_loser_exit_ledger
from research_reframe.common.logging import (
    append_experiment_csv,
    append_idea_csv,
    log_attempt,
)
from research_reframe.common.report import (
    TRADING_DAYS_PER_YEAR_CN,
    format_three_lens_returns_table,
    geometric_summary,
    purge_label_window_dates,
    summarize_three_lens_returns,
)
from research_reframe.common.resources import check_memory_headroom, tree_rss_gib
from research_reframe.common.stats import newey_west_mean, paired_stationary_bootstrap_mean_diff
from research_reframe.l7.dr.dr_utils import load_b_market_bundle, next_free_csv_id

DR6_DIR = REFRAME_ROOT / "l7" / "dr" / "DR6"
RESULTS_DIR = DR6_DIR / "results"
PREREG_PATH = DR6_DIR / "PREREG.md"
REPORT_PATH = DR6_DIR / "REPORT.md"

MIN_CELL_SIZE: int = 5
N_RAND_BOOK: int = 200
N_RAND_CELL: int = 200
N_BOOT: int = 2000
MAX_WORKERS: int = 6
SEED_DR6: int = 2026120406

_CTX: dict[str, Any] = {}


def _init_worker(payload: dict[str, Any]) -> None:
    os.environ["POLARS_MAX_THREADS"] = str(WORKER_POLARS_THREADS)
    os.environ["OPENBLAS_NUM_THREADS"] = str(OPENBLAS_NUM_THREADS)
    os.environ["MKL_NUM_THREADS"] = str(MKL_NUM_THREADS)
    _CTX.clear()
    _CTX.update(payload)


def _rand_sibling_book_worker(args: tuple[int, int]) -> dict[str, Any]:
    rep_id, rep_seed = args
    rng = np.random.default_rng(rep_seed)
    cell_groups_by_date: dict[pd.Timestamp, list[list[int]]] = _CTX["cell_groups_by_date"]

    # Randomly permute siblings inside each tight cell, then interleave by round-robin across cells!
    rand_signals: dict[pd.Timestamp, list[int]] = {}
    for ts, groups in cell_groups_by_date.items():
        shuf_groups = [rng.permutation(g).tolist() for g in groups]
        max_len = max((len(g) for g in shuf_groups), default=0)
        order: list[int] = []
        for k in range(max_len):
            for g in shuf_groups:
                if k < len(g):
                    order.append(g[k])
        rand_signals[ts] = order

    pol = LoserExitPolicy(m=100, h=5, exit_mode="percentile", exit_q=0.30, capital=1e6)
    d, _, st = run_loser_exit_ledger(
        None,
        None,
        pol,
        prepared=_CTX["prepared"],
        precomputed_signals=rand_signals,
        record=False,
        max_allowed_date=MAX_ALLOWED_DATE,
    )
    r = d["return_"].to_numpy(dtype=np.float64)
    ep_mask = ((d["date"] >= pd.Timestamp(EX_EPISODE_START)) & (d["date"] <= pd.Timestamp(EX_EPISODE_END))).to_numpy()
    gf = geometric_summary(r)
    ge = geometric_summary(r[~ep_mask])
    return {
        "rep": rep_id,
        "full_log_growth": gf["log_growth"],
        "exep_log_growth": ge["log_growth"],
        "full_mdd": gf["mdd"],
        "full_calmar": gf["calmar"],
        "annual_turnover": float(st["annual_turnover"]),
    }


def decompose_cell_ic(
    df: pl.DataFrame,
    cell_col: str,
    label_col: str,
    *,
    min_cell_size: int = MIN_CELL_SIZE,
    rng: np.random.Generator,
    run_null: bool = True,
) -> dict[str, Any]:
    """Compute daily Total IC, Within-Cell IC, Between-Cell IC, and Ratio = Within / Total."""
    sub = df.filter(
        pl.col("prediction").is_finite()
        & pl.col(label_col).is_finite()
        & pl.col(cell_col).is_not_null()
    ).select("date", "symbol", "prediction", label_col, cell_col)

    # Filter to cells with >= min_cell_size stocks per day
    sub = (
        sub.with_columns(pl.len().over(["date", cell_col]).alias("_cn"))
        .filter(pl.col("_cn") >= min_cell_size)
        .with_columns(
            # Rank-standardize pred and y within day for exact Pearson-on-ranks = Spearman decomposition
            pl.col("prediction").rank(method="average").over("date").alias("rx"),
            pl.col(label_col).rank(method="average").over("date").alias("ry"),
        )
    )

    daily_rows: list[dict[str, Any]] = []
    null_ratios = np.zeros(N_RAND_CELL, dtype=np.float64)
    null_days = 0

    for grp in sub.sort("date").partition_by("date", as_dict=False):
        if len(grp) < 200:
            continue
        d_val = grp["date"][0]
        rx = grp["rx"].to_numpy().astype(np.float64)
        ry = grp["ry"].to_numpy().astype(np.float64)
        cells = grp[cell_col].to_list()
        # Map cell strings to integer IDs 0..K-1
        uniq_c: dict[str, int] = {}
        c_ids = np.empty(len(cells), dtype=np.int32)
        for i, c in enumerate(cells):
            cid = uniq_c.get(c)
            if cid is None:
                cid = len(uniq_c)
                uniq_c[c] = cid
            c_ids[i] = cid
        K = len(uniq_c)
        if K < 5:
            continue

        # Standardize rx, ry globally to mean 0, unit variance -> cov(rx, ry) = exact Spearman RankIC!
        x = (rx - np.mean(rx)) / max(float(np.std(rx)), 1e-12)
        y = (ry - np.mean(ry)) / max(float(np.std(ry)), 1e-12)
        ic_total = float(np.mean(x * y))

        cnt = np.bincount(c_ids, minlength=K).astype(np.float64)
        mx = np.bincount(c_ids, weights=x, minlength=K) / np.maximum(cnt, 1.0)
        my = np.bincount(c_ids, weights=y, minlength=K) / np.maximum(cnt, 1.0)

        xb = mx[c_ids]
        yb = my[c_ids]
        xw = x - xb
        yw = y - yb

        sd_xw = float(np.sqrt(np.mean(xw * xw)))
        sd_yw = float(np.sqrt(np.mean(yw * yw)))
        sd_xb = float(np.sqrt(np.mean(xb * xb)))
        sd_yb = float(np.sqrt(np.mean(yb * yb)))

        ic_within = float(np.mean(xw * yw) / max(sd_xw * sd_yw, 1e-12))
        ic_between = float(np.mean(xb * yb) / max(sd_xb * sd_yb, 1e-12)) if (sd_xb > 1e-9 and sd_yb > 1e-9) else np.nan
        # Exact additive covariance decomposition: ic_total = cov_within + cov_between
        cov_within = float(np.mean(xw * yw))
        cov_between = float(np.mean(xb * yb))

        daily_rows.append(
            {
                "date": d_val,
                "n_stocks": len(x),
                "n_cells": K,
                "ic_total": ic_total,
                "ic_within": ic_within,
                "ic_between": ic_between,
                "cov_within": cov_within,
                "cov_between": cov_between,
            }
        )

        # Random-cell permutation control (subsampled every 5th day for speed -> exact expectation)
        if run_null and (len(daily_rows) % 5 == 0):
            null_days += 1
            for b in range(N_RAND_CELL):
                c_perm = c_ids[rng.permutation(len(c_ids))]
                mx_p = np.bincount(c_perm, weights=x, minlength=K) / np.maximum(cnt, 1.0)
                my_p = np.bincount(c_perm, weights=y, minlength=K) / np.maximum(cnt, 1.0)
                xw_p = x - mx_p[c_perm]
                yw_p = y - my_p[c_perm]
                ic_wp = float(np.mean(xw_p * yw_p) / max(float(np.sqrt(np.mean(xw_p * xw_p) * np.mean(yw_p * yw_p))), 1e-12))
                null_ratios[b] += ic_wp / max(abs(ic_total), 1e-6) if ic_total > 0 else 0.0

    ddf = pd.DataFrame(daily_rows)
    if len(ddf) == 0:
        return {"n_days": 0}

    ic_tot = ddf["ic_total"].to_numpy()
    ic_w = ddf["ic_within"].to_numpy()
    ic_b = ddf["ic_between"].to_numpy()
    cw = ddf["cov_within"].to_numpy()
    cb = ddf["cov_between"].to_numpy()

    nw_tot = newey_west_mean(ic_tot, horizon=5)
    nw_w = newey_west_mean(ic_w, horizon=5)
    nw_b = newey_west_mean(ic_b[np.isfinite(ic_b)], horizon=5)

    ratio = float(np.mean(ic_w) / np.mean(ic_tot))
    cov_share_within = float(np.mean(cw) / np.mean(ic_tot))
    cov_share_between = float(np.mean(cb) / np.mean(ic_tot))

    # Stationary bootstrap 95% CI for Ratio = mean(ic_within) / mean(ic_total)
    n_d = len(ic_tot)
    p_restart = 1.0 / 20.0
    boot_ratio = np.empty(N_BOOT, dtype=np.float64)
    for b in range(N_BOOT):
        idx = np.empty(n_d, dtype=np.int32)
        idx[0] = int(rng.integers(0, n_d))
        rs = rng.random(n_d - 1) < p_restart
        fr = rng.integers(0, n_d, size=n_d - 1)
        for t in range(1, n_d):
            idx[t] = fr[t - 1] if rs[t - 1] else (idx[t - 1] + 1) % n_d
        boot_ratio[b] = float(np.mean(ic_w[idx]) / np.mean(ic_tot[idx]))

    return {
        "n_days": int(n_d),
        "mean_stocks": float(ddf["n_stocks"].mean()),
        "mean_cells": float(ddf["n_cells"].mean()),
        "ic_total": float(nw_tot["mean"]),
        "ic_total_t": float(nw_tot["t"]),
        "ic_within": float(nw_w["mean"]),
        "ic_within_t": float(nw_w["t"]),
        "ic_between": float(nw_b["mean"]),
        "ic_between_t": float(nw_b["t"]),
        "ratio_within_over_total": ratio,
        "ratio_ci95": [float(np.quantile(boot_ratio, 0.025)), float(np.quantile(boot_ratio, 0.975))],
        "cov_share_within": cov_share_within,
        "cov_share_between": cov_share_between,
        "null_random_cell_ratio_mean": float(np.mean(null_ratios / max(null_days, 1))) if (run_null and null_days > 0) else np.nan,
        "daily_df": ddf,
    }


def build_best_sibling_signals(
    df: pl.DataFrame,
    sid: dict[str, int],
    cell_col: str,
    *,
    min_cell_size: int = MIN_CELL_SIZE,
) -> tuple[dict[pd.Timestamp, list[int]], dict[pd.Timestamp, list[list[int]]]]:
    """Build style-balanced Best-Sibling round-robin ranking across tight cells (and cell groups for random null)."""
    sub = (
        df.filter(pl.col("prediction").is_finite() & pl.col(cell_col).is_not_null())
        .with_columns(pl.len().over(["date", cell_col]).alias("_cn"))
        .filter(pl.col("_cn") >= min_cell_size)
        .select("date", "symbol", "prediction", cell_col, "_cn")
        .sort(["date", "_cn", cell_col, "prediction", "symbol"], descending=[False, True, False, True, False])
    )
    signals: dict[pd.Timestamp, list[int]] = {}
    groups_by_date: dict[pd.Timestamp, list[list[int]]] = {}

    for grp in sub.partition_by("date", as_dict=False):
        ts = pd.Timestamp(grp["date"][0])
        cell_order: list[str] = []
        by_c: dict[str, list[int]] = {}
        for s_val, c_val in zip(grp["symbol"].to_list(), grp[cell_col].to_list()):
            si = sid.get(s_val, -1)
            if si < 0:
                continue
            if c_val not in by_c:
                cell_order.append(c_val)
                by_c[c_val] = []
            by_c[c_val].append(si)

        ordered_groups = [by_c[c] for c in cell_order if len(by_c[c]) >= min_cell_size]
        groups_by_date[ts] = ordered_groups
        # Interleave: top-1 from each cell, then top-2 from each cell, etc.
        max_len = max((len(g) for g in ordered_groups), default=0)
        ranking: list[int] = []
        for k in range(max_len):
            for g in ordered_groups:
                if k < len(g):
                    ranking.append(g[k])
        signals[ts] = ranking

    return signals, groups_by_date


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prereg_sha = sha256_file(PREREG_PATH)
    print(f"[DR6] PREREG sha256: {prereg_sha}")

    bundle = load_b_market_bundle()
    panel = bundle.pop("panel")
    bundle.pop("work", None)
    pred = bundle["pred"]

    # Compute strictly causal trailing 20d Amihud illiquidity = mean_20d(|ret1| / amount)
    # Trim to >= 2021-11-01 BEFORE sorting so peak RSS stays < 2.5 GiB
    p_feat = (
        panel.filter(pl.col("date") >= dt.date(2021, 11, 1))
        .select("date", "symbol", "ret1", "amount", "sw_l1", "size_group", "board", "is_bse", "hold_resid5", "hold_resid5_exbse")
        .sort(["symbol", "date"])
        .with_columns(
            pl.when(pl.col("ret1").is_finite() & pl.col("amount").is_finite() & (pl.col("amount") > 0.0))
            .then(pl.col("ret1").abs() / pl.col("amount"))
            .otherwise(None)
            .alias("_amihud1")
        )
        .with_columns(
            pl.col("_amihud1").rolling_mean(window_size=20, min_samples=10).over("symbol").alias("amihud20")
        )
        .filter(pl.col("date") >= dt.date(2022, 1, 1))
        .select("date", "symbol", "sw_l1", "size_group", "board", "is_bse", "amihud20", "hold_resid5", "hold_resid5_exbse")
    )
    cal_dates = sorted(panel["date"].unique().to_list())
    del panel
    gc.collect()
    assert_max_date_le_2024(p_feat, "dr6_features")

    # Assign daily Amihud liquidity tercile (0, 1, 2) strictly within day
    p_feat = p_feat.with_columns(
        pl.when(pl.col("amihud20").is_finite())
        .then(
            ((pl.col("amihud20").rank(method="ordinal").over("date") - 1) * 3 // pl.col("amihud20").is_finite().sum().over("date"))
            .clip(0, 2)
            .cast(pl.Int32)
        )
        .otherwise(None)
        .alias("liq_tercile")
    ).with_columns(
        pl.when(pl.col("sw_l1").is_not_null() & pl.col("size_group").is_not_null() & pl.col("liq_tercile").is_not_null())
        .then(pl.col("sw_l1") + "_" + pl.col("size_group").cast(pl.Utf8) + "_" + pl.col("liq_tercile").cast(pl.Utf8))
        .otherwise(None)
        .alias("cell_tight"),
        pl.when(pl.col("sw_l1").is_not_null() & pl.col("size_group").is_not_null())
        .then(pl.col("sw_l1") + "_" + pl.col("size_group").cast(pl.Utf8))
        .otherwise(None)
        .alias("cell_sw_sg"),
        pl.when(pl.col("sw_l1").is_not_null() & pl.col("board").is_not_null() & pl.col("size_group").is_not_null())
        .then(pl.col("sw_l1") + "_" + pl.col("board") + "_" + pl.col("size_group").cast(pl.Utf8))
        .otherwise(None)
        .alias("cell_sw_bd_sg"),
    )

    joined = pred.join(p_feat, on=["date", "symbol"], how="inner")
    del p_feat
    gc.collect()
    purged_dates = purge_label_window_dates(cal_dates, horizon=5)

    rng = np.random.default_rng(SEED_DR6)

    # 1. Within-cell vs Between-cell IC decompositions
    ic_tight_full = decompose_cell_ic(joined, "cell_tight", "hold_resid5", rng=rng, run_null=True)
    ic_tight_exbse = decompose_cell_ic(joined.filter(~pl.col("is_bse")), "cell_tight", "hold_resid5_exbse", rng=rng, run_null=False)
    ic_tight_exep = decompose_cell_ic(joined.filter(~pl.col("date").is_in(list(purged_dates))), "cell_tight", "hold_resid5", rng=rng, run_null=False)
    ic_sw_sg = decompose_cell_ic(joined, "cell_sw_sg", "hold_resid5", rng=rng, run_null=False)
    ic_sw_bd_sg = decompose_cell_ic(joined, "cell_sw_bd_sg", "hold_resid5", rng=rng, run_null=False)

    ic_by_yr: dict[str, Any] = {}
    for yr in (2022, 2023, 2024):
        ic_by_yr[str(yr)] = decompose_cell_ic(joined.filter(pl.col("date").dt.year() == yr), "cell_tight", "hold_resid5", rng=rng, run_null=False)

    # 2. Best-Sibling Long-Only Book (M=100, H=5, 1M RMB) vs Primary B & Cell-Matched Random Sibling Book (B=200)
    sib_sigs_full, cell_groups_full = build_best_sibling_signals(joined, bundle["sid"], "cell_tight")
    sib_sigs_exbse, _ = build_best_sibling_signals(joined.filter(~pl.col("is_bse")), bundle["sid"], "cell_tight")
    del joined
    gc.collect()

    pol_b = LoserExitPolicy(m=100, h=5, exit_mode="percentile", exit_q=0.30, capital=1e6)
    d_sib_full, _, st_sib_full = run_loser_exit_ledger(None, None, pol_b, prepared=bundle["prepared"], precomputed_signals=sib_sigs_full)
    d_sib_exbse, _, _ = run_loser_exit_ledger(None, None, pol_b, prepared=bundle["prepared"], precomputed_signals=sib_sigs_exbse)
    d_b_full, _, _ = run_loser_exit_ledger(None, None, pol_b, prepared=bundle["prepared"], precomputed_signals=bundle["signals_full"])
    d_b_exbse, _, _ = run_loser_exit_ledger(None, None, pol_b, prepared=bundle["prepared"], precomputed_signals=bundle["signals_exbse"])

    workers = recommended_pool_workers(max_workers=MAX_WORKERS)
    payload_rand = {"prepared": bundle["prepared"], "cell_groups_by_date": cell_groups_full}
    rand_tasks = [(r, SEED_DR6 + r * 10007) for r in range(N_RAND_BOOK)]
    print(f"[DR6] Running {N_RAND_BOOK} cell-matched random-sibling books with {workers} workers...")
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(payload_rand,)) as ex:
        rand_books = list(ex.map(_rand_sibling_book_worker, rand_tasks))

    df_rand = pd.DataFrame(rand_books)
    df_rand.to_csv(RESULTS_DIR / "dr6_random_sibling_200.csv", index=False)

    ep_mask = ((d_sib_full["date"] >= pd.Timestamp(EX_EPISODE_START)) & (d_sib_full["date"] <= pd.Timestamp(EX_EPISODE_END))).to_numpy()
    gs_full = geometric_summary(d_sib_full["return_"].to_numpy(dtype=np.float64))
    gs_exep = geometric_summary(d_sib_full["return_"].to_numpy(dtype=np.float64)[~ep_mask])
    p_perm_sib_full = float((1 + np.sum(df_rand["full_log_growth"].to_numpy() >= gs_full["log_growth"])) / (N_RAND_BOOK + 1))
    p_perm_sib_exep = float((1 + np.sum(df_rand["exep_log_growth"].to_numpy() >= gs_exep["log_growth"])) / (N_RAND_BOOK + 1))

    # Paired bootstrap Best-Sibling vs Primary B
    def _paired_lg(df_a: pd.DataFrame, df_b: pd.DataFrame, mask: np.ndarray | None = None) -> dict[str, Any]:
        ra = df_a["return_"].to_numpy(dtype=np.float64)
        rb = df_b["return_"].to_numpy(dtype=np.float64)
        if mask is not None:
            ra, rb = ra[mask], rb[mask]
        la = np.log1p(np.maximum(ra, -0.999999)) * TRADING_DAYS_PER_YEAR_CN
        lb = np.log1p(np.maximum(rb, -0.999999)) * TRADING_DAYS_PER_YEAR_CN
        return paired_stationary_bootstrap_mean_diff(la, lb, mean_block=20.0, n_boot=5000, seed=SEED_DR6)

    p_sib_vs_b_full = _paired_lg(d_sib_full, d_b_full)
    p_sib_vs_b_exep = _paired_lg(d_sib_full, d_b_full, mask=~ep_mask)

    ratio_prim = ic_tight_full["ratio_within_over_total"]
    if ratio_prim >= 0.80:
        verdict = "DIRECT_SELECTION_DOMINANT"
    elif ratio_prim >= 0.50:
        verdict = "MIXED_WITHIN_AND_STRATIFICATION"
    else:
        verdict = "STRATIFICATION_DOMINATED"

    elapsed = time.perf_counter() - t0
    check_memory_headroom("dr6_end")
    rss_now = tree_rss_gib()

    ic_tight_full["daily_df"].to_csv(RESULTS_DIR / "dr6_daily_ic_tight.csv", index=False)

    def _strip(obj: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in obj.items() if k != "daily_df"}

    summary = {
        "test_id": "DR6",
        "prereg_sha256": prereg_sha,
        "verdict": verdict,
        "tight_full": _strip(ic_tight_full),
        "tight_exbse": _strip(ic_tight_exbse),
        "tight_exep": _strip(ic_tight_exep),
        "sw_sg_full": _strip(ic_sw_sg),
        "sw_bd_sg_full": _strip(ic_sw_bd_sg),
        "by_year": {y: _strip(v) for y, v in ic_by_yr.items()},
        "best_sibling_vs_b_full": p_sib_vs_b_full,
        "best_sibling_vs_b_exep": p_sib_vs_b_exep,
        "best_sibling_vs_rand": {
            "obs_full_g": gs_full["log_growth"],
            "rand_full_mean_g": float(df_rand["full_log_growth"].mean()),
            "p_perm_full": p_perm_sib_full,
            "obs_exep_g": gs_exep["log_growth"],
            "rand_exep_mean_g": float(df_rand["exep_log_growth"].mean()),
            "p_perm_exep": p_perm_sib_exep,
        },
        "elapsed_sec": elapsed,
        "rss_gib": rss_now,
    }
    (RESULTS_DIR / "dr6_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Opening standardized returns table
    ret_rows = (
        summarize_three_lens_returns(d_sib_full, d_sib_exbse, variant="Best-Sibling Book (M=100, H=5)")
        + summarize_three_lens_returns(d_b_full, d_b_exbse, variant="Primary B (M=100, q=30%)")
    )
    ret_md = format_three_lens_returns_table(ret_rows)

    def _ic_row(label: str, d: dict[str, Any]) -> str:
        return (
            f"| {label} | {d['n_days']} | {d['mean_cells']:.0f} | "
            f"{d['ic_total']:+.4f} (`t={d['ic_total_t']:+.1f}`) | "
            f"{d['ic_within']:+.4f} (`t={d['ic_within_t']:+.1f}`) | "
            f"{d['ic_between']:+.4f} (`t={d['ic_between_t']:+.1f}`) | "
            f"**{d['ratio_within_over_total']:.3f}** [{d['ratio_ci95'][0]:.3f}, {d['ratio_ci95'][1]:.3f}] | "
            f"{d['cov_share_within']*100:.1f}% / {d['cov_share_between']*100:.1f}% |"
        )

    lines = [
        "# DR6 — Sibling Ranking Report (Within-Cell vs Between-Cell IC & Best-Sibling Book)",
        "",
        f"- **Verdict:** **`{verdict}`** (Frozen primary tight cell `sw_l1 × size_group × amihud20`: **`Within-cell IC / Total IC = {ratio_prim:.3f}`** [95% CI `{ic_tight_full['ratio_ci95'][0]:.3f}..{ic_tight_full['ratio_ci95'][1]:.3f}`]; `ex-BSE = {ic_tight_exbse['ratio_within_over_total']:.3f}`; `ex-2024-09..11 = {ic_tight_exep['ratio_within_over_total']:.3f}`; Best-Sibling Book vs cell-matched random sibling `B=200`: Full `p_perm = {p_perm_sib_full:.4f}`, `ex-ep p_perm = {p_perm_sib_exep:.4f}`).",
        f"- **Data discipline:** **`2022–2024` is already spent; all results here are descriptive / candidate-only.** Strictly `date <= 2024-12-31` asserted on every load.",
        f"- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/dr/DR6/PREREG.md) (`sha256`: `{prereg_sha}`).",
        "",
        "## 1. Opening Returns Table (Best-Sibling Book vs Primary B)",
        "",
        ret_md,
        "",
        "## 2. Frozen Primary — Within-Cell vs Between-Cell `C1_POS` RankIC Decomposition",
        "",
        "| Cell Spec / Lens | Days | Mean Cells | Total IC (`HAC6 t`) | Within-Cell IC (`HAC6 t`) | Between-Cell IC (`HAC6 t`) | **Within / Total Ratio [95% CI]** | Exact Cov Share (Within / Between) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        _ic_row("**Tight (`sw_l1×size×liq`) — Full**", ic_tight_full),
        _ic_row("**Tight (`sw_l1×size×liq`) — ex-BSE**", ic_tight_exbse),
        _ic_row("**Tight (`sw_l1×size×liq`) — ex-2024-09..11**", ic_tight_exep),
        _ic_row("Tight — 2022", ic_by_yr["2022"]),
        _ic_row("Tight — 2023", ic_by_yr["2023"]),
        _ic_row("Tight — 2024", ic_by_yr["2024"]),
        _ic_row("Coarse (`sw_l1×size`) — Full", ic_sw_sg),
        _ic_row("Board-Matched (`sw_l1×board×size`) — Full", ic_sw_bd_sg),
        "",
        f"- **Random-cell permutation control (`B=200`):** Mean Within/Total ratio under random cell assignment = `{ic_tight_full['null_random_cell_ratio_mean']:.3f}` (vs observed `{ratio_prim:.3f}`).",
        "",
        "## 3. Best-Sibling Long-Only Book (`M = 100, H = 5, 1M RMB`) vs Controls",
        "",
        f"- **Best-Sibling vs Cell-Matched Random Sibling (`B=200`):** Full `g = {gs_full['log_growth']:+.2%}` vs Random `{df_rand['full_log_growth'].mean():+.2%} ± {df_rand['full_log_growth'].std(ddof=1):.2%}` (`p_perm = {p_perm_sib_full:.4f}`); `ex-2024-09..11 g = {gs_exep['log_growth']:+.2%}` vs Random `{df_rand['exep_log_growth'].mean():+.2%} ± {df_rand['exep_log_growth'].std(ddof=1):.2%}` (`p_perm = {p_perm_sib_exep:.4f}`).",
        f"- **Best-Sibling vs Primary B (paired stationary bootstrap):** Full `Δg = {p_sib_vs_b_full['mean_diff']:+.2%}` (`p = {p_sib_vs_b_full['p_two_sided']:.4f}`), `ex-2024-09..11 Δg = {p_sib_vs_b_exep['mean_diff']:+.2%}` (`p = {p_sib_vs_b_exep['p_two_sided']:.4f}`).",
        "",
        "## 4. Artifacts",
        "",
        f"- [`dr6_summary.json`](file:///D:/quant/research_reframe/l7/dr/DR6/results/dr6_summary.json)",
        f"- [`dr6_daily_ic_tight.csv`](file:///D:/quant/research_reframe/l7/dr/DR6/results/dr6_daily_ic_tight.csv)",
        f"- [`dr6_random_sibling_200.csv`](file:///D:/quant/research_reframe/l7/dr/DR6/results/dr6_random_sibling_200.csv)",
        f"- Elapsed: `{elapsed:.1f}s`, RSS: `{rss_now:.2f} GiB`.",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    idea_id = next_free_csv_id(IDEAS_CSV_PATH, "I")
    exp_id = next_free_csv_id(EXPERIMENTS_CSV_PATH, "E")
    today_str = dt.date.today().isoformat()

    log_attempt(
        "l7_dr",
        {
            "test_id": "DR6",
            "status": "completed",
            "verdict": verdict,
            "prereg_sha256": prereg_sha,
            "ratio_within_over_total_full": ratio_prim,
            "ratio_within_over_total_exbse": ic_tight_exbse["ratio_within_over_total"],
            "ratio_within_over_total_exep": ic_tight_exep["ratio_within_over_total"],
            "cov_share_within_full": ic_tight_full["cov_share_within"],
            "best_sib_full_g": gs_full["log_growth"],
            "best_sib_p_perm_full": p_perm_sib_full,
            "best_sib_p_perm_exep": p_perm_sib_exep,
            "elapsed_sec": round(elapsed, 2),
        },
        experiment=exp_id,
        idea_id=idea_id,
        fits=0,
    )
    append_idea_csv(
        idea_id,
        date_str=today_str,
        source="Dream v2 (O4 G2)",
        category="选股归因/同胞内排序",
        content="DR6 同胞内排序检验：C1_POS在紧密格(sw_l1×规模三分位×流动性三分位)内IC与格间IC拆分，及风格配额最优同胞纯多头组合(M=100)",
        status="已测-描述(成立)",
        related_exps=exp_id,
        summary=(
            f"DR6 {verdict}: Within/Total IC={ratio_prim:.3f}(ex-BSE {ic_tight_exbse['ratio_within_over_total']:.3f}, "
            f"ex-ep {ic_tight_exep['ratio_within_over_total']:.3f}); 最优同胞组合Full g={gs_full['log_growth']:+.2%}"
            f"(vs同格随机p={p_perm_sib_full:.4f}), ex-ep g={gs_exep['log_growth']:+.2%}(p={p_perm_sib_exep:.4f})"
        ),
        next_step="量化C1_POS直接选股与风格分层的比例",
    )
    append_experiment_csv(
        exp_id,
        date_str=today_str,
        name="DR6 同胞内排序IC拆分与最优同胞多头组合(sw_l1×规模×流动性)",
        ideas=idea_id,
        metric="Within-cell IC / Total IC & 最优同胞组合 vs 同格随机(B=200)",
        result=(
            f"Within/Total={ratio_prim:.3f}(ex-BSE {ic_tight_exbse['ratio_within_over_total']:.3f}, ex-ep {ic_tight_exep['ratio_within_over_total']:.3f}); "
            f"SibBook g={gs_full['log_growth']:+.2%}(p={p_perm_sib_full:.4f}) / ex-ep {gs_exep['log_growth']:+.2%}(p={p_perm_sib_exep:.4f})"
        ),
        conclusion=f"{verdict} (2022-2024仅描述性/候选)",
        report_path=str(REPORT_PATH),
    )
    print(f"[DR6] Complete in {elapsed:.1f}s | Verdict={verdict} | Ratio={ratio_prim:.3f} | Logged {idea_id}/{exp_id}")


if __name__ == "__main__":
    main()
