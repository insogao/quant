"""Controlled one-factor-at-a-time decomposition of L1_orig (+17.15%/yr) -> L_V1 (-2.87%/yr) on 2022-24.

Reuses archived predictions (L1_orig, E059 base, E059 test, L_V1_s20261128, L_V1 5-seed) plus
two fast 12-fold quarterly fits on preloaded RAM float16 to isolate:
  - Training window & cadence (2020 monthly -> 2011 quarterly: S0 -> S1)
  - Features 89 -> 107 Block D (S1 -> S2)
  - Float16 + subsample=0.8 HPs (S2 -> S3)
  - PURE label swap y_rank5 -> hold_resid5 (S3 -> S3b)
  - Quarterly -> monthly cadence on hold_resid5 (S3b -> S4)
  - 1-seed -> 5-seed daily rank-avg (S4 -> S5)

Strictly <= 2024-12-31, local CPU only, single process (n_jobs <= 16, RSS <= 12 GiB).
Zero access to >= 2025-01-01; zero outcome metrics on N_V1 predictions.
"""
from __future__ import annotations

import datetime as dt
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from lightgbm import LGBMRegressor
from scipy.stats import spearmanr

from research_reframe.common import reference as ref
from research_reframe.common.exec_v2 import ST_10PCT_DATE
from research_reframe.common.paths import quant_root
from research_reframe.common.resources import tree_rss_gib
from research_reframe.common.walkforward import (
    build_refit_schedule,
    select_pred_indices,
    select_train_indices,
)
from research_reframe.l7.histx.data_histx import load_histx_span, resolve_histx_paths
from research_reframe.l7.noise.study_noise import (
    FC_START,
    L1_N_EST,
    L1_PARAMS,
    REP_CAP,
    assert_date_le,
    resolve_study_paths,
)
from research_reframe.l7.v1_converge.n_v1 import load_2011_2024_107_matrix
from research_reframe.l7.v1_converge.run_preds import L_V1_SEEDS, _daily_rank_average
from research_reframe.l7.v1_converge.study_s0b import (
    _signals_from_pred_parquet,
    summarize_returns,
)
from research_reframe.l7.v1_converge.study_step0_rest import (
    DISC_MAX_DATE,
    DISC_SCORE_START,
    REP_MAX_DATE,
    REP_SCORE_START,
    _run_m30,
    _shift_signals_phase,
)

OUT_DIR = quant_root() / "research_reframe" / "l7" / "v1_converge" / "results" / "lv1_diag"
SEED = 20261128
N_JOBS = 16


def _norm_code6(sym: str) -> str:
    s = str(sym).strip().upper()
    if "." in s:
        return s.split(".")[0]
    if s.startswith(("SH", "SZ", "BJ")) and len(s) == 8:
        return s[2:]
    return s


def _load_stock_st_on_date(target_date: dt.date) -> dict[str, str]:
    """Load Tushare raw stock_st {code6: type} active on target_date (strictly <= 2024-12-31)."""
    assert target_date <= REP_CAP
    fp = quant_root() / "datahub" / "_raw" / "tushare" / "stock_st" / f"{target_date.year}.parquet"
    if not fp.exists():
        return {}
    df = pl.read_parquet(fp)
    t_str = target_date.strftime("%Y%m%d")
    sub = df.filter(pl.col("trade_date").cast(pl.Utf8) == t_str)
    out: dict[str, str] = {}
    for r in sub.select(["ts_code", "type"]).iter_rows(named=True):
        out[_norm_code6(r["ts_code"])] = str(r["type"])
    return out


def _board_of(sym: str) -> str:
    code = _norm_code6(sym)
    if sym.upper().endswith(".BJ") or sym.lower().startswith("bj") or code.startswith(("8", "4", "92")):
        return "BSE"
    if code.startswith(("300", "301")):
        return "ChiNext"
    if code.startswith(("688", "689")):
        return "STAR"
    return "Main"


def _load_e059_arm(arm: str, fold_lo: int, fold_hi: int) -> pl.DataFrame:
    shard_map = {"base": "quant-e059-s0/E059_shard0of5", "test": "quant-e059-s1/E059_shard1of5"}
    ck_dir = quant_root() / "research_reframe" / "l7" / "noise" / "results" / "e059" / "_kaggle" / shard_map[arm] / "out" / "ckpts" / arm
    dfs = [
        pl.read_parquet(ck_dir / f"fold_{fi:02d}.parquet").select(["symbol", pl.col("date").cast(pl.Date), pl.col("prediction").cast(pl.Float32)])
        for fi in range(fold_lo, fold_hi + 1)
    ]
    out = pl.concat(dfs, how="vertical")
    assert_date_le(out["date"], f"e059_{arm}", REP_CAP)
    return out


def _eval_pred_df(
    pred_df: pl.DataFrame,
    meta_rep: pl.DataFrame,
    span_rep: dict[str, Any],
    st_hist_0603: set[str],
    stock_st_0603: dict[str, str],
    delist_map: dict[str, dt.date | None],
) -> dict[str, Any]:
    jn = pred_df.select(["symbol", pl.col("date").cast(pl.Date), pl.col("prediction").cast(pl.Float64)]).join(
        meta_rep, on=["symbol", "date"], how="inner"
    )
    ics_by_yr: dict[int, list[float]] = {2022: [], 2023: [], 2024: []}
    all_ics: list[float] = []
    for (d_val,), g in jn.group_by("date"):
        p = g["prediction"].to_numpy()
        y = g["hold_resid5"].to_numpy()
        ok = np.isfinite(p) & np.isfinite(y)
        if int(ok.sum()) >= 30:
            r = float(spearmanr(p[ok], y[ok]).statistic)
            if np.isfinite(r):
                all_ics.append(r)
                if d_val.year in ics_by_yr:
                    ics_by_yr[d_val.year].append(r)

    tmp_p = OUT_DIR / "_tmp_pred.parquet"
    pred_df.write_parquet(tmp_p)
    sigs = _signals_from_pred_parquet(tmp_p, span_rep, REP_MAX_DATE)
    tmp_p.unlink(missing_ok=True)

    phase_logs: list[float] = []
    phase_mdds: list[float] = []
    p0_yrs: dict[int, float] = {}
    p0_all: dict[str, Any] = {}
    for ph in range(5):
        df_b, _, _ = _run_m30(span_rep, _shift_signals_phase(sigs, ph), score_start=REP_SCORE_START, max_date=REP_MAX_DATE)
        sm = summarize_returns(df_b["return_"].to_numpy())
        phase_logs.append(float(sm["log_growth_pct"]))
        phase_mdds.append(float(sm["mdd_pct"]))
        if ph == 0:
            p0_all = sm
            for yr in (2022, 2023, 2024):
                sub = df_b[df_b["d"].apply(lambda x: x.year == yr)]
                p0_yrs[yr] = float(summarize_returns(sub["return_"].to_numpy())["log_growth_pct"])

    d0603 = dt.date(2024, 6, 3)
    top30 = (
        pred_df.filter(pl.col("date").cast(pl.Date) == d0603)
        .sort("prediction", descending=True)
        .head(30)
    )
    t30_rows = []
    n_st_hist = 0
    n_st_raw = 0
    n_delist = 0
    n_chinext = 0
    for rk, r in enumerate(top30.iter_rows(named=True), 1):
        sym = str(r["symbol"])
        c6 = _norm_code6(sym)
        is_sth = c6 in st_hist_0603
        st_type = stock_st_0603.get(c6, "")
        is_str = bool(st_type)
        dd = delist_map.get(c6)
        brd = _board_of(sym)
        n_st_hist += int(is_sth)
        n_st_raw += int(is_str)
        n_delist += int(dd is not None)
        n_chinext += int(brd == "ChiNext")
        t30_rows.append({
            "rank": rk,
            "symbol": sym,
            "pred": round(float(r["prediction"]), 5),
            "board": brd,
            "st_history": is_sth,
            "stock_st": st_type if is_str else "",
            "delist_date": str(dd) if dd is not None else "",
        })

    return {
        "ic_all": round(float(np.mean(all_ics)), 5),
        "ic_2022": round(float(np.mean(ics_by_yr[2022])), 5),
        "ic_2023": round(float(np.mean(ics_by_yr[2023])), 5),
        "ic_2024": round(float(np.mean(ics_by_yr[2024])), 5),
        "p0_log_g": round(float(p0_all["log_growth_pct"]), 2),
        "p0_mdd": round(float(p0_all["mdd_pct"]), 2),
        "p0_2022": round(p0_yrs[2022], 2),
        "p0_2023": round(p0_yrs[2023], 2),
        "p0_2024": round(p0_yrs[2024], 2),
        "phase5_mean_log_g": round(float(np.mean(phase_logs)), 2),
        "phase5_sd_log_g": round(float(np.std(phase_logs, ddof=1)), 2),
        "phase5_mean_mdd": round(float(np.mean(phase_mdds)), 2),
        "top30_0603_st_hist": n_st_hist,
        "top30_0603_stock_st": n_st_raw,
        "top30_0603_delist": n_delist,
        "top30_0603_chinext": n_chinext,
        "top30_0603_max_pred": round(float(top30["prediction"].max()), 5) if top30.height else None,
        "top30_0603": t30_rows,
    }


def _fit_12_quarterly_folds(
    *,
    name: str,
    meta: pl.DataFrame,
    x_all: np.ndarray,
    row_dates: np.ndarray,
    led: np.ndarray,
    elig: np.ndarray,
    y_target: np.ndarray,
    y_ok: np.ndarray,
) -> pl.DataFrame:
    """Fast 12-fold quarterly fit on 2022-24 using preloaded RAM float16 matrix + L_V1 HPs."""
    t0 = time.perf_counter()
    cal = [dt.date.fromisoformat(str(d)) for d in np.unique(row_dates)]
    folds = build_refit_schedule(cal, start_date=dt.date(2022, 1, 1), end_date=REP_CAP, step="quarterly")
    preds_full = np.full(len(row_dates), np.nan, dtype=np.float32)

    for fi, fold in enumerate(folds):
        tr_idx, tr_w = select_train_indices(
            row_dates, led, elig, y_ok, fold.t_k, "expanding", fc_start=FC_START
        )
        pr_idx = select_pred_indices(row_dates, elig, fold.t_k, fold.t_next)
        mcs = max(200, int(round(L1_PARAMS["min_child_frac"] * len(tr_idx))))
        mdl = LGBMRegressor(
            n_estimators=L1_N_EST,
            num_leaves=L1_PARAMS["num_leaves"],
            min_child_samples=mcs,
            learning_rate=0.05,
            colsample_bytree=L1_PARAMS["colsample_bytree"],
            subsample=0.8,
            subsample_freq=1,
            reg_lambda=L1_PARAMS["reg_lambda"],
            n_jobs=N_JOBS,
            random_state=SEED,
            feature_fraction_seed=SEED,
            bagging_seed=SEED,
            data_random_seed=SEED,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
        x_tr = np.asarray(x_all[tr_idx], dtype=np.float32)
        mdl.fit(x_tr, y_target[tr_idx], sample_weight=tr_w)
        del x_tr
        x_pr = np.asarray(x_all[pr_idx], dtype=np.float32)
        preds_full[pr_idx] = mdl.predict(x_pr).astype(np.float32)
        del x_pr, mdl
        if (fi + 1) % 4 == 0 or fi == len(folds) - 1:
            gc.collect()
            print(
                f"  [{name}] fold {fi+1:2d}/{len(folds)} ({fold.t_k}) "
                f"elapsed={time.perf_counter()-t0:.1f}s rss={tree_rss_gib():.2f}GiB",
                flush=True,
            )

    mask = (row_dates >= np.datetime64("2022-01-01")) & (row_dates <= np.datetime64("2024-12-31")) & np.isfinite(preds_full)
    idx = np.flatnonzero(mask)
    return pl.DataFrame({
        "symbol": meta["symbol"].gather(idx.tolist()),
        "date": meta["date"].gather(idx.tolist()),
        "prediction": preds_full[idx].astype(np.float32),
    })


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = resolve_study_paths()
    hp = resolve_histx_paths(quant_root())

    # Load 107-feature float16 matrix ONCE in RAM (2.4 GiB) + y_rank5
    meta, x_all, y_raw5, row_dates, led, elig = load_2011_2024_107_matrix()
    m11_r = pl.read_parquet(paths["meta_11_21"], columns=["y_rank5"])
    m20_r = pl.read_parquet(paths["meta_20_24"], columns=["date", "y_rank5"]).filter(pl.col("date") >= dt.date(2022, 1, 1))
    y_rank5 = np.concatenate([m11_r["y_rank5"].to_numpy(), m20_r["y_rank5"].to_numpy()]).astype(np.float32)
    assert len(y_rank5) == len(meta)
    y_ok = np.isfinite(y_rank5) & np.isfinite(y_raw5)

    meta_rep = (
        meta.filter((pl.col("date") >= dt.date(2022, 1, 1)) & pl.col("eligible"))
        .select(["symbol", pl.col("date").cast(pl.Date), "hold_resid5"])
    )

    # ST & delisting reference (<= 2024-12-31)
    d0603 = dt.date(2024, 6, 3)
    st_hist = ref.load_st_history(max_date="2025-01-01")
    st_hist_0603 = {
        _norm_code6(s)
        for s in st_hist.filter((pl.col("start_date") <= d0603) & (pl.col("end_date") >= d0603))["symbol"].to_list()
    }
    stock_st_0603 = _load_stock_st_on_date(d0603)
    sm_ref = ref.load_securities_master()
    delist_map = {
        _norm_code6(r["symbol"]): r["delist_date"]
        for r in sm_ref.select(["symbol", "delist_date"]).iter_rows(named=True)
    }

    # Check tail stats of hold_resid5 vs y_rank5
    y_fin = y_raw5[elig & np.isfinite(y_raw5)]
    tail_stats = {
        "n_elig_finite": int(len(y_fin)),
        "min": round(float(np.min(y_fin)), 4),
        "p01": round(float(np.percentile(y_fin, 1)), 4),
        "p99": round(float(np.percentile(y_fin, 99)), 4),
        "p999": round(float(np.percentile(y_fin, 99.9)), 4),
        "max": round(float(np.max(y_fin)), 4),
        "std": round(float(np.std(y_fin)), 5),
        "n_gt_0p5": int(np.sum(y_fin > 0.5)),
        "n_gt_1p0": int(np.sum(y_fin > 1.0)),
        "y_rank5_min": round(float(np.nanmin(y_rank5[elig])), 4),
        "y_rank5_max": round(float(np.nanmax(y_rank5[elig])), 4),
        "y_rank5_std": round(float(np.nanstd(y_rank5[elig])), 5),
    }
    print("[Tail stats]:", json.dumps(tail_stats), flush=True)

    span_rep = load_histx_span("replication", hp, include_secondaries_aux=False)
    preds_dir = quant_root() / "research_reframe" / "l7" / "v1_converge" / "results" / "preds"

    # Archived steps
    df_s0 = pl.read_parquet(hp["preds_22_24"]).select(["symbol", pl.col("date").cast(pl.Date), pl.col("prediction").cast(pl.Float32)])
    df_s1 = _load_e059_arm("base", 36, 47)
    df_s2 = _load_e059_arm("test", 36, 47)
    df_s4 = pl.read_parquet(preds_dir / "L_V1_s20261128.parquet").filter(pl.col("date") >= dt.date(2022, 1, 1))
    seed_dfs = [
        pl.read_parquet(preds_dir / f"L_V1_s{sd}.parquet")
        .filter(pl.col("date") >= dt.date(2022, 1, 1))
        .sort(["date", "symbol"])
        for sd in L_V1_SEEDS
    ]
    bag_preds = _daily_rank_average(
        seed_dfs[0]["date"].to_numpy().astype("datetime64[D]"),
        [d["prediction"].to_numpy().astype(np.float32) for d in seed_dfs],
    )
    df_s5 = seed_dfs[0].select(["symbol", "date"]).with_columns(pl.Series("prediction", bag_preds, dtype=pl.Float32))

    # Row-count parity check on 2022-24
    c0 = df_s0.group_by("date").len().rename({"len": "n_orig"})
    c4 = df_s4.group_by("date").len().rename({"len": "n_lv1_s28"})
    c5 = df_s5.group_by("date").len().rename({"len": "n_lv1_bag"})
    ce = meta_rep.group_by("date").len().rename({"len": "n_elig"})
    cj = (
        c0.join(c4, on="date", how="full", coalesce=True)
        .join(c5, on="date", how="full", coalesce=True)
        .join(ce, on="date", how="full", coalesce=True)
    )
    row_parity = {
        "n_dates": int(cj.height),
        "orig_eq_lv1_s28_days": int((cj["n_orig"] == cj["n_lv1_s28"]).sum()),
        "orig_eq_lv1_bag_days": int((cj["n_orig"] == cj["n_lv1_bag"]).sum()),
        "orig_eq_elig_days": int((cj["n_orig"] == cj["n_elig"]).sum()),
        "min_rows_day": int(cj["n_orig"].min()),
        "max_rows_day": int(cj["n_orig"].max()),
        "median_rows_day": float(cj["n_orig"].median()),
    }
    print("[Row parity]:", json.dumps(row_parity), flush=True)

    # Fit ONLY the two fast 12-fold quarterly steps (S3: y_rank5, S3b: hold_resid5)
    print("[Fit] S3_exp2011_107f_f16_sub08_Q_yrank5 ...", flush=True)
    df_s3 = _fit_12_quarterly_folds(
        name="S3_yrank5",
        meta=meta, x_all=x_all, row_dates=row_dates, led=led, elig=elig, y_target=y_rank5, y_ok=y_ok,
    )
    print("[Fit] S3b_exp2011_107f_f16_sub08_Q_hold_resid5 ...", flush=True)
    df_s3b = _fit_12_quarterly_folds(
        name="S3b_hold_resid5",
        meta=meta, x_all=x_all, row_dates=row_dates, led=led, elig=elig, y_target=y_raw5, y_ok=y_ok,
    )

    results: dict[str, Any] = {
        "st_10pct_date": str(ST_10PCT_DATE),
        "tail_stats": tail_stats,
        "row_parity": row_parity,
        "steps": {},
    }
    ordered = [
        ("S0_L1_orig_2020_89f_M_yrank5", df_s0),
        ("S1_E059base_2011_89f_Q_yrank5", df_s1),
        ("S2_E059test_2011_107f_Q_yrank5", df_s2),
        ("S3_2011_107f_f16_sub08_Q_yrank5", df_s3),
        ("S3b_2011_107f_f16_sub08_Q_hold_resid5", df_s3b),
        ("S4_L_V1_s28_2011_107f_f16_sub08_M_hold_resid5", df_s4),
        ("S5_L_V1_5seed_M_hold_resid5", df_s5),
    ]
    for k, df in ordered:
        print(f"[Eval] {k} ...", flush=True)
        results["steps"][k] = _eval_pred_df(df, meta_rep, span_rep, st_hist_0603, stock_st_0603, delist_map)
        s = results["steps"][k]
        print(
            f"  -> IC={s['ic_all']:.5f} (22:{s['ic_2022']:.4f} 23:{s['ic_2023']:.4f} 24:{s['ic_2024']:.4f}) | "
            f"Book p0={s['p0_log_g']:+.2f}% (5ph {s['phase5_mean_log_g']:+.2f}±{s['phase5_sd_log_g']:.2f}%, MDD {s['p0_mdd']:.2f}%) | "
            f"0603 ST={s['top30_0603_st_hist']}/30 (stock_st {s['top30_0603_stock_st']}/30, delist {s['top30_0603_delist']}/30)",
            flush=True,
        )

    # Also evaluate E059 test (107f, y_rank5, expanding 2011) on Discovery 2013-04..2021-12 for context
    print("[Eval] E059 test (y_rank5, 107f) on Discovery 2013-04..2021-12 ...", flush=True)
    span_disc = load_histx_span("discovery", hp, include_secondaries_aux=False)
    df_e059_disc = _load_e059_arm("test", 0, 35)
    tmp_d = OUT_DIR / "_tmp_disc.parquet"
    df_e059_disc.write_parquet(tmp_d)
    sigs_d = _signals_from_pred_parquet(tmp_d, span_disc, DISC_MAX_DATE)
    tmp_d.unlink(missing_ok=True)
    d_logs, d_mdds = [], []
    for ph in range(5):
        dfb, _, _ = _run_m30(span_disc, _shift_signals_phase(sigs_d, ph), score_start=DISC_SCORE_START, max_date=DISC_MAX_DATE)
        sm = summarize_returns(dfb["return_"].to_numpy())
        d_logs.append(float(sm["log_growth_pct"]))
        d_mdds.append(float(sm["mdd_pct"]))
    results["e059_test_disc_5phase"] = {
        "p0_log_g": round(d_logs[0], 2),
        "p0_mdd": round(d_mdds[0], 2),
        "phase5_mean_log_g": round(float(np.mean(d_logs)), 2),
        "phase5_sd_log_g": round(float(np.std(d_logs, ddof=1)), 2),
        "phase5_mean_mdd": round(float(np.mean(d_mdds)), 2),
    }
    print("  -> E059 test Disc 5-phase:", results["e059_test_disc_5phase"], flush=True)

    out_json = OUT_DIR / "lv1_diag_summary.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
