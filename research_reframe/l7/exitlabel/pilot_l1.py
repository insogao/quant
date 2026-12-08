"""EXITLABEL Stage 0 CPU pilot (spec v0.2 §4): L1_expanding_M (frozen LightGBM) trained on y_base (A0)
vs y_real (A1) over 42 monthly refits 2021-07..2024-12, identical rows/purge (label_end_hcap).

Runs on a Kaggle/Colab CPU session (NOT the local PC). Inputs:
  --x      x_raw_2020_2024.npy (NNOPT cache, row-aligned with labels)
  --labels labels_2020_2024.parquet (build_labels.py)
Outputs (--out): preds_A0.parquet, preds_A1.parquet, pilot_summary.json, PILOT_REPORT.md

Descriptive outputs for the pre-declared stop rule (§4): ΔRankIC (A1−A0 vs y_real), H0-exit
(A0: E* vs no-stop), the 2×2 {A0,A1}×{E*,no-stop} top-20 trade table, MDE80 from 2021-07..12.
Portfolio numbers are a TRADE-LEVEL approximation (per signal day, equal-weight top-N net trade
log return from the labels, incl. costs/skips/haircuts); full cohort ledger is left to the final run.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl

from research_reframe.common.config import assert_max_date_le_2024
from research_reframe.common.stats import newey_west_mean
from research_reframe.common.walkforward import FC_START_DEFAULT, build_refit_schedule, select_pred_indices, select_train_indices

L1_PARAMS = {"num_leaves": 63, "min_child_frac": 0.001, "colsample_bytree": 0.7, "reg_lambda": 20.0}  # l1_selection.json
L1_N_EST = 100      # frozen_n_estimators["expanding"]
SEED = 20261128
SPAN = (dt.date(2021, 7, 1), dt.date(2024, 12, 31))
MDE_SPAN = (dt.date(2021, 7, 1), dt.date(2021, 12, 31))
MAIN_SPAN = (dt.date(2022, 1, 1), dt.date(2024, 12, 31))
EP = (dt.date(2024, 9, 1), dt.date(2024, 11, 30))
TOP_N = 20
HOLD_DAYS = 5  # cohorts -> annualisation of per-trade means: x 252 / 5


def fit_predict(X, y_tr, tr_idx, tr_w, pr_idx, n_jobs):
    from lightgbm import LGBMRegressor
    mcs = max(200, int(round(L1_PARAMS["min_child_frac"] * len(tr_idx))))
    m = LGBMRegressor(n_estimators=L1_N_EST, num_leaves=L1_PARAMS["num_leaves"], min_child_samples=mcs, learning_rate=0.05,
                      colsample_bytree=L1_PARAMS["colsample_bytree"], reg_lambda=L1_PARAMS["reg_lambda"], n_jobs=n_jobs,
                      random_state=SEED, deterministic=True, force_col_wise=True, verbosity=-1)
    m.fit(np.asarray(X[tr_idx], dtype=np.float32), y_tr, sample_weight=tr_w)
    return m.predict(np.asarray(X[pr_idx], dtype=np.float32)).astype(np.float32)


def daily_rank_ic(df: pl.DataFrame, score: str, target: str) -> pl.DataFrame:
    return (df.filter(pl.col(score).is_finite() & pl.col(target).is_finite())
              .group_by("date").agg(pl.corr(pl.col(score).rank(), pl.col(target).rank()).alias("ic"), pl.len().alias("n"))
              .filter(pl.col("n") >= 30).sort("date"))


def topn_daily(df: pl.DataFrame, score: str, ret: str) -> pl.DataFrame:
    return (df.filter(pl.col(score).is_finite())
              .with_columns(pl.col(score).rank("ordinal", descending=True).over("date").alias("_r"))
              .filter(pl.col("_r") <= TOP_N)
              .group_by("date").agg(pl.col(ret).fill_nan(None).mean().alias("r")).sort("date"))


def hac(x: np.ndarray) -> dict:
    x = x[np.isfinite(x)]
    r = newey_west_mean(x, horizon=HOLD_DAYS)
    return {k: (float(r[k]) if k in r else None) for k in ("mean", "se", "t", "p", "mde_80", "n")}


def span_filter(df: pl.DataFrame, a: dt.date, b: dt.date) -> pl.DataFrame:
    return df.filter((pl.col("date") >= a) & (pl.col("date") <= b))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--max-refits", type=int, default=0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    lab = pl.read_parquet(a.labels)
    assert_max_date_le_2024(lab, "pilot_labels")
    X = np.load(a.x, mmap_mode="r")
    assert X.shape[0] == lab.height, (X.shape, lab.height)
    rd = lab["date"].to_numpy().astype("datetime64[D]")
    led = lab["label_end_hcap"].to_numpy().astype("datetime64[D]")
    el = lab["eligible_k2"].to_numpy().astype(bool)
    targets = {"A0": lab["t_base"].to_numpy().astype(np.float32), "A1": lab["t_real"].to_numpy().astype(np.float32)}
    y_ok = np.isfinite(targets["A0"]) & np.isfinite(targets["A1"])  # identical rows for both arms
    folds = build_refit_schedule(np.unique(rd), *SPAN, step="monthly")
    if a.max_refits:
        folds = folds[: a.max_refits]
    print(f"rows={lab.height:,} eligible={el.sum():,} folds={len(folds)} n_jobs={a.n_jobs}", flush=True)

    preds = {k: np.full(lab.height, np.nan, dtype=np.float32) for k in targets}
    fold_log = []
    for fi, f in enumerate(folds):
        tf = time.perf_counter()
        tr_idx, tr_w = select_train_indices(rd, led, el, y_ok, f.t_k, "expanding", fc_start=FC_START_DEFAULT)
        pr_idx = select_pred_indices(rd, el, f.t_k, f.t_next)
        for arm, y in targets.items():
            preds[arm][pr_idx] = fit_predict(X, y[tr_idx], tr_idx, tr_w, pr_idx, a.n_jobs)
        fold_log.append({"fi": fi, "t_k": f.t_k.isoformat(), "n_train": int(len(tr_idx)), "n_pred": int(len(pr_idx)),
                         "sec": round(time.perf_counter() - tf, 1)})
        print(f"refit {fi+1}/{len(folds)} t_k={f.t_k} n_train={len(tr_idx):,} {time.perf_counter()-tf:.0f}s", flush=True)

    df = lab.select("symbol", "date", "is_bse", "eligible_k2", "y_real", "y_base", "ret_estar", "ret_nostop",
                    "ret_norise3", "ret_breakeven", "ret_structural").with_columns(
        pl.Series("s_A0", preds["A0"]), pl.Series("s_A1", preds["A1"])).filter(pl.col("eligible_k2") & pl.col("s_A0").is_finite())
    for arm in targets:
        df.select("symbol", "date", pl.col(f"s_{arm}").alias("prediction")).write_parquet(a.out / f"preds_{arm}.parquet")

    lenses = {"full": df, "ex_bse": df.filter(~pl.col("is_bse")),
              "ex_ep": df.filter(~((pl.col("date") >= EP[0]) & (pl.col("date") <= EP[1])))}
    summ: dict = {"spec": "L7_EXITLABEL_SYNTHESIS_v0.2 §4 Stage 0", "folds": fold_log, "top_n": TOP_N,
                  "approximation": "trade-level top-N equal-weight per signal day; annualised x252/5"}
    for ln, d0 in lenses.items():
        out: dict = {}
        for span_name, (sa, sb) in (("main_2022_2024", MAIN_SPAN), ("mde_2021h2", MDE_SPAN)):
            d = span_filter(d0, sa, sb)
            ic = {arm: daily_rank_ic(d, f"s_{arm}", "y_real") for arm in targets}
            j = ic["A0"].join(ic["A1"], on="date", suffix="_A1")
            res = {"ic_A0_real": hac(j["ic"].to_numpy()), "ic_A1_real": hac(j["ic_A1"].to_numpy()),
                   "dIC_A1_A0": hac((j["ic_A1"] - j["ic"]).to_numpy())}
            ic_b = {arm: daily_rank_ic(d, f"s_{arm}", "y_base") for arm in targets}
            res["ic_A0_base"] = hac(ic_b["A0"]["ic"].to_numpy())
            res["ic_A1_base"] = hac(ic_b["A1"]["ic"].to_numpy())
            cells = {}
            for arm in targets:
                for ex_name in ("estar", "nostop", "norise3", "breakeven", "structural"):
                    cells[f"{arm}_{ex_name}"] = topn_daily(d, f"s_{arm}", f"ret_{ex_name}")
            def diff(a_, b_):
                jj = cells[a_].join(cells[b_], on="date", suffix="_b")
                return hac((jj["r"] - jj["r_b"]).to_numpy())
            res["cells_mean_logret_per_trade"] = {k: hac(v["r"].to_numpy()) for k, v in cells.items()}
            res["H1_A1E_minus_A0E"] = diff("A1_estar", "A0_estar")
            res["H0exit_A0E_minus_A0nostop"] = diff("A0_estar", "A0_nostop")
            res["A1E_minus_A0nostop"] = diff("A1_estar", "A0_nostop")
            res["A1nostop_minus_A0nostop"] = diff("A1_nostop", "A0_nostop")
            jj = (cells["A1_estar"].join(cells["A0_estar"], on="date", suffix="_0")
                  .join(cells["A1_nostop"], on="date", suffix="_1n").join(cells["A0_nostop"], on="date", suffix="_0n"))
            res["interaction"] = hac(((jj["r"] - jj["r_0"]) - (jj["r_1n"] - jj["r_0n"])).to_numpy())
            out[span_name] = res
        if ln == "full":
            per_year = {}
            for yr in (2022, 2023, 2024):
                d = span_filter(d0, dt.date(yr, 1, 1), dt.date(yr, 12, 31))
                ic = {arm: daily_rank_ic(d, f"s_{arm}", "y_real") for arm in targets}
                jy = ic["A0"].join(ic["A1"], on="date", suffix="_A1")
                ca, cb = topn_daily(d, "s_A1", "ret_estar"), topn_daily(d, "s_A0", "ret_estar")
                c0n = topn_daily(d, "s_A0", "ret_nostop")
                per_year[yr] = {"dIC": hac((jy["ic_A1"] - jy["ic"]).to_numpy()),
                                "H1": hac((ca.join(cb, on="date", suffix="_b").select(pl.col("r") - pl.col("r_b"))).to_series().to_numpy()),
                                "H0exit": hac((cb.join(c0n, on="date", suffix="_b").select(pl.col("r") - pl.col("r_b"))).to_series().to_numpy())}
            out["per_year"] = per_year
        summ[ln] = out

    m = summ["full"]["main_2022_2024"]
    mde = summ["full"]["mde_2021h2"]
    n_main = len(daily_rank_ic(span_filter(df, *MAIN_SPAN), "s_A0", "y_real"))
    n_mde = max(1, len(daily_rank_ic(span_filter(df, *MDE_SPAN), "s_A0", "y_real")))
    scale = np.sqrt(n_mde / max(n_main, 1))
    proj = {"H1_return_mde80_per_trade": mde["H1_A1E_minus_A0E"]["mde_80"] * scale if mde["H1_A1E_minus_A0E"]["mde_80"] else None,
            "dIC_mde80": mde["dIC_A1_A0"]["mde_80"] * scale if mde["dIC_A1_A0"]["mde_80"] else None}
    if proj["H1_return_mde80_per_trade"] is not None:
        proj["H1_return_mde80_pct_per_yr"] = 100 * proj["H1_return_mde80_per_trade"] * 252 / HOLD_DAYS
    summ["mde80_projected_to_726d"] = proj
    stop = (m["dIC_A1_A0"]["mean"] <= 0) and (m["H0exit_A0E_minus_A0nostop"]["mean"] < 0)
    summ["stop_rule"] = {"dIC_mean": m["dIC_A1_A0"]["mean"], "H0exit_mean": m["H0exit_A0E_minus_A0nostop"]["mean"],
                         "STOP": bool(stop), "rule": "STOP iff tree dRankIC<=0 AND H0-exit negative (2022-2024 full)"}
    summ["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    (a.out / "pilot_summary.json").write_text(json.dumps(summ, indent=1, default=str), encoding="utf-8")

    def f(x, k="mean", s=1e4):
        return "nan" if x.get(k) is None or not np.isfinite(x[k]) else f"{x[k]*s:+.1f}"
    lines = ["# EXITLABEL Stage 0 pilot (L1_expanding_M, CPU) — descriptive", "",
             f"Folds {len(folds)} (2021-07..2024-12), top-N {TOP_N}, trade-level approximation (bp per trade, net log).", "",
             "| lens | dRankIC(A1-A0) mean / t | H1 A1E−A0E bp / t | H0-exit A0: E*−nostop bp / t | A1E−A0nostop bp / t | interaction bp / t |",
             "|---|---|---|---|---|---|"]
    for ln in lenses:
        r = summ[ln]["main_2022_2024"]
        lines.append(f"| {ln} | {r['dIC_A1_A0']['mean']:+.4f} / {r['dIC_A1_A0']['t']:+.2f} | {f(r['H1_A1E_minus_A0E'])} / {r['H1_A1E_minus_A0E']['t']:+.2f} | "
                     f"{f(r['H0exit_A0E_minus_A0nostop'])} / {r['H0exit_A0E_minus_A0nostop']['t']:+.2f} | {f(r['A1E_minus_A0nostop'])} / {r['A1E_minus_A0nostop']['t']:+.2f} | "
                     f"{f(r['interaction'])} / {r['interaction']['t']:+.2f} |")
    lines += ["", "2×2 (full, 2022–2024), mean net log return per trade (bp):", "", "| arm | E* | no-stop | norise3 | breakeven | structural |", "|---|---|---|---|---|---|"]
    c = m["cells_mean_logret_per_trade"]
    for arm in targets:
        lines.append(f"| {arm} | " + " | ".join(f(c[f'{arm}_{e}']) for e in ("estar", "nostop", "norise3", "breakeven", "structural")) + " |")
    lines += ["", f"IC vs y_real: A0 {m['ic_A0_real']['mean']:.4f}, A1 {m['ic_A1_real']['mean']:.4f}; IC vs y_base: A0 {m['ic_A0_base']['mean']:.4f}, A1 {m['ic_A1_base']['mean']:.4f}",
              f"MDE80 projected to 726d (from 2021H2): dIC {proj['dIC_mde80']}, H1 return {proj.get('H1_return_mde80_pct_per_yr')} %/yr",
              f"**Stop rule:** {summ['stop_rule']}"]
    (a.out / "PILOT_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
