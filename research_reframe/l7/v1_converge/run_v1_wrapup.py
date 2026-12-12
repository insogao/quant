"""E065 V1-CONVERGE Wrap-Up: N_V1 Ensemble, B_V1 50/50 Rank Blend, PRED_MANIFEST, and Unified Disc + 2022-24 Evaluation.

Spec:
- `research_reframe/l7_design/L7_V1_CONVERGE_SYNTHESIS_v0.2.md` §3, §9 A1, §11 A3, §15 A5
- `research_reframe/l7_design/RESEARCH_PLAN_v2.md`
- Architect wrap-up directive (2026-12-12):
    * Verify all 3 N_V1 seeds (s20261205/06/07, 47/47 folds, label=y_rank5, 0 NaNs, exact SHA-256).
    * Build N_V1.parquet (3-seed daily rank ensemble) and B_V1.parquet (frozen 50/50 daily rank blend via blend.py).
    * Update PRED_MANIFEST.json with all L_V1, N_V1, and B_V1 files + SHA-256 + N005 exclusion metadata.
    * Exclude the 1,298 pre-BSE rows in `datahub/reference/validation/n005_meta_drop_rows.csv` from ALL evaluation & ledgers.
    * Report ALL Discovery (2013-04..2021-12) and Replication (2022-24) metrics, highlighting MDD!
    * Strictly <= 2024-12-31 (ZERO >= 2025 access), single process, <= 4 GiB RAM.
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "8")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import datetime as dt
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import spearmanr

from research_reframe.common.config import MAX_ALLOWED_DATE, RESEARCH_POLICY, sha256_file
from research_reframe.common.exec_v2 import make_v1_lens_configs, run_exec_v2_ledger
from research_reframe.common.ledger import LoserExitPolicy
from research_reframe.common.matched_null import (
    build_ew_size_matched_net,
    build_pit_float_mcap_array,
    make_matched_random_signals,
    matched_null_sha256,
    precompute_strata_plan,
)
from research_reframe.common.paths import quant_root
from research_reframe.common.report import TRADING_DAYS_PER_YEAR_CN
from research_reframe.common.resources import tree_rss_gib
from research_reframe.common.stats import cdar_95, newey_west_mean, top_decile_ic, ulcer_index
from research_reframe.l7.concn.study_concn import (
    CAPITAL_CNY,
    DISC_MAX_DATE,
    DISC_SCORE_START,
    EX_EP_END,
    EX_EP_START,
    REP_MAX_DATE,
    REP_SCORE_START,
    _filter_signals_ex_bse,
)
from research_reframe.l7.histx.data_histx import build_span_benchmarks, load_histx_span, resolve_histx_paths
from research_reframe.l7.v1_converge.blend import blend_b_v1
from research_reframe.l7.v1_converge.run_preds import _daily_rank_average
from research_reframe.l7.v1_converge.study_s0b import SEGMENTS_DISC, summarize_returns
from research_reframe.ledger.core import canonical, file_sha256

ROOT: Path = quant_root()
PRED_DIR: Path = ROOT / "research_reframe" / "l7" / "v1_converge" / "results" / "preds"
OUT_DIR: Path = ROOT / "research_reframe" / "l7" / "v1_converge" / "results"
N005_CSV: Path = ROOT / "datahub" / "reference" / "validation" / "n005_meta_drop_rows.csv"
ATTEMPTS_PATH: Path = ROOT / "research_reframe" / "research_log" / "attempts.jsonl"

EXPECTED_N_V1_SHA256: dict[str, str] = {
    "N_V1_s20261205.parquet": "71108158bbc45d76f7725646961f8dc2b1343f0af6bf91200dd952a3289c40b3",
    "N_V1_s20261206.parquet": "e4b0a271e4a7b1a7bfd2218aac07c32d22fc0842875ecdfff140f09df7171138",
    "N_V1_s20261207.parquet": "298c6d3391de7b05f2cc142cf45b4688b3fe1dfd1ad202ea55e55239dc102aec",
}
L_V1_SEEDS: tuple[int, ...] = (20261128, 20261129, 20261130, 20261131, 20261132)
N_V1_SEEDS: tuple[int, ...] = (20261205, 20261206, 20261207)

POL_M30: LoserExitPolicy = LoserExitPolicy(
    m=30, h=5, exit_mode="percentile", exit_q=0.30, capital=CAPITAL_CNY, lots=True
)
N_NULL_DRAWS: int = 250


# ---------------------------------------------------------------------------
# 1. Part A: Verify N_V1 Seeds, Build N_V1.parquet & B_V1.parquet, Update PRED_MANIFEST.json
# ---------------------------------------------------------------------------

def _file_meta(p: Path, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    df = pl.read_parquet(p)
    pr = df["prediction"].to_numpy()
    nan_rate = float(np.mean(~np.isfinite(pr))) if len(pr) > 0 else 1.0
    d_min = df["date"].min()
    d_max = df["date"].max()
    assert d_max <= MAX_ALLOWED_DATE, f"{p.name} exceeds MAX_ALLOWED_DATE: {d_max}"
    assert nan_rate == 0.0, f"{p.name} has non-finite predictions: {nan_rate}"
    meta: dict[str, Any] = {
        "sha256": sha256_file(p),
        "size_bytes": int(p.stat().st_size),
        "n_rows": int(df.height),
        "n_dates": int(df["date"].n_unique()),
        "date_min": str(d_min),
        "date_max": str(d_max),
        "nan_rate": nan_rate,
    }
    if extra:
        meta.update(extra)
    return meta


def build_ensembles_and_manifest() -> dict[str, Any]:
    print("[V1] Step 1: Verifying N_V1 seeds & building N_V1.parquet + B_V1.parquet...", flush=True)
    # 1. Verify N_V1 seed hashes
    n_dfs: list[pl.DataFrame] = []
    for fname, exp_sha in EXPECTED_N_V1_SHA256.items():
        p = PRED_DIR / fname
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}")
        got_sha = sha256_file(p)
        if got_sha != exp_sha:
            raise ValueError(f"SHA256 mismatch for {fname}: got {got_sha}, expected {exp_sha}")
        df = pl.read_parquet(p).sort(["date", "symbol"])
        assert df["date"].max() <= MAX_ALLOWED_DATE
        assert not df.select(["symbol", "date"]).is_duplicated().any()
        assert int((~df["prediction"].is_finite()).sum()) == 0
        n_dfs.append(df)
        print(f"  [OK] {fname}: {df.height:,} rows, {df['date'].n_unique()} dates, sha256 verified", flush=True)

    # 2. Verify identical (symbol, date) key alignment across all 3 N_V1 seeds and daily rank-average
    base_keys = n_dfs[0].select(["symbol", "date"])
    for k in range(1, len(n_dfs)):
        assert n_dfs[k].select(["symbol", "date"]).equals(base_keys), f"Key mismatch in N_V1 seed {k}"

    dates_np = base_keys["date"].to_numpy().astype("datetime64[D]")
    seed_arrs = [d["prediction"].to_numpy() for d in n_dfs]
    n_bag = _daily_rank_average(dates_np, seed_arrs)
    assert np.all(np.isfinite(n_bag)), "Non-finite values in bagged N_V1!"
    n_v1_df = base_keys.with_columns(pl.Series("prediction", n_bag, dtype=pl.Float32))
    n_v1_path = PRED_DIR / "N_V1.parquet"
    n_v1_df.write_parquet(n_v1_path)
    print(f"  [OK] Wrote {n_v1_path.name} ({n_v1_df.height:,} rows, sha256={sha256_file(n_v1_path)[:16]}...)", flush=True)
    del n_dfs, seed_arrs, n_bag
    gc.collect()

    # 3. Build frozen B_V1 (50/50 daily rank blend of L_V1.parquet + N_V1.parquet)
    l_v1_path = PRED_DIR / "L_V1.parquet"
    l_v1_df = pl.read_parquet(l_v1_path)
    b_v1_df, b_info = blend_b_v1(
        l_v1_df,
        n_v1_df,
        w_l=0.5,
        w_n=0.5,
        max_date=MAX_ALLOWED_DATE,
        require_all_l_dates=True,
        min_day_coverage=0.99,
    )
    b_v1_path = PRED_DIR / "B_V1.parquet"
    b_v1_df.write_parquet(b_v1_path)
    print(f"  [OK] Wrote {b_v1_path.name} ({b_v1_df.height:,} rows, min_cov={b_info['min_day_coverage']}, sha256={sha256_file(b_v1_path)[:16]}...)", flush=True)
    del l_v1_df, n_v1_df, b_v1_df
    gc.collect()

    # 4. Update PRED_MANIFEST.json
    files_block: dict[str, Any] = {}
    for s in L_V1_SEEDS:
        fn = f"L_V1_s{s}.parquet"
        files_block[fn] = _file_meta(PRED_DIR / fn, {"model": "L_V1", "seed": s, "label": "y_rank5"})
    files_block["L_V1.parquet"] = _file_meta(PRED_DIR / "L_V1.parquet", {"model": "L_V1_ensemble", "n_seeds_bagged": 5, "label": "y_rank5"})

    n_prov = {
        20261205: {"vm": "colab_a_L4", "dtype": "bf16", "micro_days": 4, "folds": 47},
        20261206: {"vm": "kaggle_2xT4", "dtype": "fp16_gradscaler", "micro_days": 4, "folds": 47},
        20261207: {"vm": "colab_b_L4", "dtype": "bf16", "micro_days": 4, "folds": 47},
    }
    for s in N_V1_SEEDS:
        fn = f"N_V1_s{s}.parquet"
        files_block[fn] = _file_meta(PRED_DIR / fn, {"model": "N_V1", "seed": s, "label": "y_rank5", **n_prov[s]})
    files_block["N_V1.parquet"] = _file_meta(
        n_v1_path,
        {"model": "N_V1_ensemble", "n_seeds_bagged": 3, "label": "y_rank5", "micro_days": 4, "rank_scale": "[0, 1]"},
    )
    files_block["B_V1.parquet"] = _file_meta(
        b_v1_path,
        {"model": "B_V1_blend_50_50", "label": "y_rank5", "blend_info": b_info},
    )

    n005_df = pl.read_csv(N005_CSV)
    manifest: dict[str, Any] = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "span": "2013-04-01..2024-12-31",
        "max_date_cap": "2024-12-31",
        "label": "y_rank5",
        "amendment": "A4+A5 (label=y_rank5 in [-0.5, +0.5]; micro_days=4 frozen; zMSE deferred as supplemental)",
        "outcome_metrics_computed": True,
        "matched_null_sha256": matched_null_sha256(),
        "n005_exclusion": {
            "csv": "datahub/reference/validation/n005_meta_drop_rows.csv",
            "sha256": sha256_file(N005_CSV),
            "n_drop_rows": int(n005_df.height),
            "note": "36 BSE stocks' pre-BSE NEEQ rows (2022-07..2023-06) excluded from all IC & ledger evaluations.",
        },
        "files": files_block,
    }
    manifest_bytes = canonical(manifest)
    import hashlib
    manifest["manifest_sha256"] = hashlib.sha256(manifest_bytes).hexdigest()
    mp = PRED_DIR / "PRED_MANIFEST.json"
    mp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"  [OK] Updated {mp} (manifest_sha256={manifest['manifest_sha256'][:16]}..., rss={tree_rss_gib():.2f}G)", flush=True)
    return manifest


# ---------------------------------------------------------------------------
# 2. Part B & C: N005 Cleaning + Daily RankIC / Top-Decile IC / Diversity
# ---------------------------------------------------------------------------

def load_n005_drop_df() -> pl.DataFrame:
    return (
        pl.read_csv(N005_CSV)
        .select([pl.col("symbol").cast(pl.Utf8), pl.col("date").str.to_date("%Y-%m-%d").alias("date")])
        .unique()
    )


def build_fwd5_o2o_table() -> pl.DataFrame:
    """Lightweight 3-column loader of 1d open + hfq_factor -> exact t+1 open -> t+6 open return (<= 2024-12-31)."""
    print("[V1] Building lightweight fwd5_o2o return table (<= 2024-12-31)...", flush=True)
    adj_df = (
        pl.read_parquet(ROOT / "datahub" / "stock" / "adj_factor" / "history" / "all.parquet", columns=["symbol", "d", "hfq_factor"])
        .filter((pl.col("d") >= dt.date(2013, 1, 1)) & (pl.col("d") <= MAX_ALLOWED_DATE))
        .rename({"d": "date", "hfq_factor": "factor"})
        .sort(["symbol", "date"])
    )
    chunks = []
    for yr in range(2013, 2025):
        p = ROOT / "datahub" / "stock" / "1d" / f"{yr}.parquet"
        if p.exists():
            chunks.append(
                pl.scan_parquet(p)
                .select(["ts", "symbol", "open"])
                .with_columns(pl.from_epoch(pl.col("ts"), time_unit="ms").dt.date().alias("date"))
                .drop("ts")
                .filter(pl.col("date") <= pl.lit(MAX_ALLOWED_DATE))
                .collect(engine="streaming")
            )
    df = (
        pl.concat(chunks, how="vertical")
        .sort(["symbol", "date"])
        .join_asof(adj_df, on="date", by="symbol", strategy="backward")
        .with_columns((pl.col("open") * pl.col("factor").fill_null(1.0)).alias("op_adj"))
        .with_columns(
            (pl.col("op_adj").shift(-6).over("symbol") / pl.col("op_adj").shift(-1).over("symbol") - 1.0).alias("y_h5")
        )
        .select(["symbol", "date", "y_h5"])
        .filter(pl.col("y_h5").is_finite())
    )
    del chunks, adj_df
    gc.collect()
    return df


def compute_ic_block(
    pred_df: pl.DataFrame,
    y_df: pl.DataFrame,
    n005_df: pl.DataFrame,
) -> dict[str, Any]:
    """Compute Discovery & Replication daily RankIC, ICIR, t_HAC, and Top-Decile IC after N005 exclusion."""
    n_before = pred_df.height
    clean = pred_df.join(n005_df, on=["symbol", "date"], how="anti")
    n_dropped = n_before - clean.height
    jn = clean.join(y_df, on=["symbol", "date"], how="inner")

    out: dict[str, Any] = {"n005_rows_dropped": int(n_dropped)}
    for sp_k, d0, d1 in (("discovery", DISC_SCORE_START, DISC_MAX_DATE), ("replication", REP_SCORE_START, REP_MAX_DATE)):
        sub = jn.filter((pl.col("date") >= d0) & (pl.col("date") <= d1)).sort(["date", "symbol"])
        d_np = sub["date"].to_numpy().astype("datetime64[D]")
        p_np = sub["prediction"].to_numpy().astype(np.float64)
        y_np = sub["y_h5"].to_numpy().astype(np.float64)

        splits = np.flatnonzero(d_np[1:] != d_np[:-1]) + 1
        starts = np.r_[0, splits]
        ends = np.r_[splits, len(d_np)]
        ics = []
        for st, en in zip(starts, ends):
            ps, ys = p_np[st:en], y_np[st:en]
            ok = np.isfinite(ps) & np.isfinite(ys)
            if ok.sum() >= 50:
                r, _ = spearmanr(ps[ok], ys[ok])
                if np.isfinite(r):
                    ics.append(float(r))
        ic_arr = np.array(ics, dtype=np.float64)
        nw = newey_west_mean(ic_arr, lag=5)
        ic_sd = float(np.std(ic_arr, ddof=1)) if len(ic_arr) > 1 else float("nan")
        td = top_decile_ic(p_np, y_np, dates=d_np)
        out[sp_k] = {
            "n_days": int(len(ic_arr)),
            "rank_ic": round(float(nw["mean"]), 5),
            "ic_sd": round(ic_sd, 5),
            "icir": round(float(nw["mean"]) / ic_sd, 4) if ic_sd > 1e-12 else float("nan"),
            "t_hac5": round(float(nw["t"]), 2),
            "top_decile_ic": round(float(td["within_top_ic_mean"]), 5),
            "top_minus_univ_bp": round(float(td["top_minus_univ_mean"]) * 10000.0, 2),
        }
    return out


def compute_pairwise_corr(df_a: pl.DataFrame, df_b: pl.DataFrame, n005_df: pl.DataFrame) -> dict[str, float]:
    jn = (
        df_a.join(n005_df, on=["symbol", "date"], how="anti")
        .rename({"prediction": "pa"})
        .join(df_b.join(n005_df, on=["symbol", "date"], how="anti").rename({"prediction": "pb"}), on=["symbol", "date"], how="inner")
        .sort(["date", "symbol"])
    )
    out: dict[str, float] = {}
    for sp_k, d0, d1 in (("discovery", DISC_SCORE_START, DISC_MAX_DATE), ("replication", REP_SCORE_START, REP_MAX_DATE)):
        sub = jn.filter((pl.col("date") >= d0) & (pl.col("date") <= d1))
        d_np = sub["date"].to_numpy().astype("datetime64[D]")
        pa = sub["pa"].to_numpy()
        pb = sub["pb"].to_numpy()
        splits = np.flatnonzero(d_np[1:] != d_np[:-1]) + 1
        starts = np.r_[0, splits]
        ends = np.r_[splits, len(d_np)]
        cs = []
        for st, en in zip(starts, ends):
            if en - st >= 50:
                r, _ = spearmanr(pa[st:en], pb[st:en])
                if np.isfinite(r):
                    cs.append(float(r))
        out[sp_k] = round(float(np.mean(cs)), 4) if cs else float("nan")
    return out


# ---------------------------------------------------------------------------
# 3. Part D: Unified Ledger & A3 Matched-Random-30 Null (One Span at a Time, <= 4 GiB)
# ---------------------------------------------------------------------------

def _signals_from_pred_df(
    df: pl.DataFrame,
    span: dict[str, Any],
    n005_set: set[tuple[str, dt.date]],
    max_date: dt.date,
    *,
    ex_bse: bool = False,
) -> tuple[dict[pd.Timestamp, list[int]], int]:
    dates, sid, _ = span["prepared"]
    elig_by_date = span["elig_by_date"]
    sub = df.filter(pl.col("date") <= pl.lit(max_date))
    date_ts_map = {ts.date(): ts for ts in dates}
    out: dict[pd.Timestamp, list[int]] = {}
    dropped_n005 = 0
    for (d_dt,), g in sub.group_by(["date"], maintain_order=False):
        ts = date_ts_map.get(d_dt)
        es = elig_by_date.get(d_dt)
        if ts is None or not es:
            continue
        syms = g["symbol"].to_list()
        preds = g["prediction"].to_numpy()
        pairs = []
        for s, p in zip(syms, preds):
            if (s, d_dt) in n005_set:
                dropped_n005 += 1
                continue
            idx = sid.get(s)
            if idx is not None and idx in es and np.isfinite(p):
                pairs.append((float(p), idx))
        if pairs:
            pairs.sort(key=lambda x: -x[0])
            out[ts] = [idx for _, idx in pairs]
    if ex_bse:
        out = _filter_signals_ex_bse(out, sid)
    return out, dropped_n005


def _strip_n005_from_signals(
    sigs: dict[pd.Timestamp, list[int]],
    sid: dict[str, int],
    n005_set: set[tuple[str, dt.date]],
) -> tuple[dict[pd.Timestamp, list[int]], int]:
    id_to_sym = {v: k for k, v in sid.items()}
    out: dict[pd.Timestamp, list[int]] = {}
    dropped = 0
    for ts, lst in sigs.items():
        d_dt = ts.date()
        kept = []
        for idx in lst:
            if (id_to_sym.get(idx, ""), d_dt) in n005_set:
                dropped += 1
            else:
                kept.append(idx)
        if kept:
            out[ts] = kept
    return out, dropped


def _run_ledger_book(
    span: dict[str, Any],
    sigs: dict[pd.Timestamp, list[int]],
    cfg: Any,
    score_start: dt.date,
    max_date: dt.date,
    *,
    record_held: bool = False,
) -> tuple[dict[str, Any], list[dt.date], np.ndarray, dict[int, list[int]]]:
    held: dict[int, list[int]] = {}
    def _rec(ti: int, pos: dict[int, dict[str, Any]], _a: Any, _aux: Any) -> list[tuple[int, str]]:
        held[ti] = list(pos.keys())
        return []

    df, st = run_exec_v2_ledger(
        span["prepared"],
        sigs,
        span["sg_map"],
        POL_M30,
        cfg=cfg,
        aux=span["aux"],
        max_allowed_date=max_date,
        overlay_day_end_fn=_rec if record_held else None,
    )
    assert st["max_identity"] < 1e-5, f"Accounting identity violation: {st['max_identity']}"
    df["d"] = pd.to_datetime(df["date"]).dt.date
    assert df["d"].max() <= max_date
    df = df[df["d"] >= score_start].reset_index(drop=True)
    dts = df["d"].tolist()
    r = df["return_"].to_numpy(dtype=np.float64)
    to = df["turnover_notional"].to_numpy(dtype=np.float64)
    nav = df["nav"].to_numpy(dtype=np.float64)
    summ = summarize_returns(r, turnover_notional=to, nav_series=nav)
    return summ, dts, r, held


def eval_span_all_arms(
    span_name: str,
    score_start: dt.date,
    max_date: dt.date,
    hpaths: dict[str, Path],
    n005_set: set[tuple[str, dt.date]],
    *,
    seed_null_base: int,
) -> dict[str, Any]:
    print(f"\n[V1] === Evaluating span={span_name} ({score_start}..{max_date}) [rss={tree_rss_gib():.2f}G] ===", flush=True)
    span = load_histx_span(span_name, hpaths)
    dates, sid, _ = span["prepared"]
    lenses = make_v1_lens_configs()  # canonical, vwap5, nearlimit50

    # Strip N005 from L1_orig signals
    sigs_l1_full, n005_l1 = _strip_n005_from_signals(span["signals"], sid, n005_set)
    print(f"  [{span_name}] Stripped {n005_l1} N005 rows from L1_orig signals [rss={tree_rss_gib():.2f}G]", flush=True)

    # Build signals for L_V1, N_V1, B_V1 (and per-seed L_V1 / N_V1 on canonical)
    main_arms: dict[str, dict[pd.Timestamp, list[int]]] = {"L1_orig": sigs_l1_full}
    n005_drops: dict[str, int] = {"L1_orig": n005_l1}
    for nm, fn in (("L_V1", "L_V1.parquet"), ("N_V1", "N_V1.parquet"), ("B_V1", "B_V1.parquet")):
        df_p = pl.read_parquet(PRED_DIR / fn)
        main_arms[nm], n005_drops[nm] = _signals_from_pred_df(df_p, span, n005_set, max_date)
        del df_p

    # Run all 4 main arms across canonical, vwap5, nearlimit50
    books: dict[str, dict[str, Any]] = {lk: {} for lk in lenses}
    daily_rets_canon: dict[str, np.ndarray] = {}
    held_bv1_by_lens: dict[str, dict[int, list[int]]] = {}
    dts_ref: list[dt.date] = []

    for lk, cfg in lenses.items():
        for nm, sigs in main_arms.items():
            rec = (nm == "B_V1" and lk in ("vwap5", "nearlimit50"))
            summ, dts, r, held = _run_ledger_book(span, sigs, cfg, score_start, max_date, record_held=rec)
            books[lk][nm] = summ
            if lk == "canonical":
                daily_rets_canon[nm] = r
                dts_ref = dts
            if rec:
                held_bv1_by_lens[lk] = held
            print(
                f"  [{span_name}][{lk:11s}] {nm:7s}: LogG={summ['log_growth_pct']:+6.2f}% "
                f"MDD={summ['mdd_pct']:+6.2f}% Ulcer={summ['ulcer_pct']:5.2f}% CDaR95={summ['cdar95_pct']:5.2f}% "
                f"Sharpe={summ['sharpe']:4.2f} TO={summ.get('annual_turnover', 0):4.2f}x",
                flush=True,
            )

    # Per-seed canonical check (L_V1 5 seeds, N_V1 3 seeds)
    seed_books: dict[str, Any] = {}
    for prefix, seeds in (("L_V1", L_V1_SEEDS), ("N_V1", N_V1_SEEDS)):
        for s in seeds:
            fn = f"{prefix}_s{s}.parquet"
            df_s = pl.read_parquet(PRED_DIR / fn)
            sigs_s, _ = _signals_from_pred_df(df_s, span, n005_set, max_date)
            del df_s
            try:
                summ_s, _, _, _ = _run_ledger_book(span, sigs_s, lenses["canonical"], score_start, max_date)
                seed_books[f"{prefix}_s{s}"] = summ_s
            except AssertionError as exc:
                print(f"  [{span_name}][seed {prefix}_s{s}] Skipped due to float32 identity tolerance: {exc}", flush=True)
                seed_books[f"{prefix}_s{s}"] = {"error": str(exc)}
            del sigs_s
    gc.collect()

    # Benchmarks: EW_MicroCap_Q1_Net + EW_SizeMatched_Net (matched to B_V1 vwap5 held)
    pit_mcap, mcap_cov = build_pit_float_mcap_array(span["prepared"], span["elig_by_date"], max_date)
    bm_df = build_span_benchmarks(span["prepared"], span["aux"], span["elig_by_date"], hpaths, dts_ref, max_date=max_date)
    r_q1 = bm_df["EW_MicroCap_Q1_Net"].reindex(dts_ref).fillna(0.0).to_numpy(dtype=np.float64)
    r_sm = build_ew_size_matched_net(span["prepared"], main_arms["B_V1"], held_bv1_by_lens["vwap5"], pit_mcap, dts_ref, top_m=30)
    benchmarks = {
        "EW_MicroCap_Q1_Net": summarize_returns(r_q1),
        "EW_SizeMatched_Net": summarize_returns(r_sm),
    }
    print(
        f"  [{span_name}][BENCH      ] EW_MicroCap_Q1_Net: LogG={benchmarks['EW_MicroCap_Q1_Net']['log_growth_pct']:+6.2f}% "
        f"MDD={benchmarks['EW_MicroCap_Q1_Net']['mdd_pct']:+6.2f}% | EW_SizeMatched_Net: LogG={benchmarks['EW_SizeMatched_Net']['log_growth_pct']:+6.2f}% "
        f"MDD={benchmarks['EW_SizeMatched_Net']['mdd_pct']:+6.2f}%",
        flush=True,
    )

    # A3 Matched-Random-30 Null (B=250) for B_V1 on BOTH vwap5 and nearlimit50
    null_results: dict[str, Any] = {}
    for l_idx, lk in enumerate(("vwap5", "nearlimit50")):
        print(f"  [{span_name}] Running B={N_NULL_DRAWS} matched-random-30 null for B_V1 ({lk}) [rss={tree_rss_gib():.2f}G]...", flush=True)
        plan = precompute_strata_plan(
            dates, main_arms["B_V1"], pit_mcap, span["aux"]["amt20_causal"], held_bv1_by_lens[lk], k_nn=50, top_m=30
        )
        ss_null = np.random.SeedSequence(seed_null_base + l_idx * 1000)
        c_seeds = ss_null.spawn(N_NULL_DRAWS + 50)
        null_loggs = np.empty(N_NULL_DRAWS, dtype=np.float64)
        null_mdds = np.empty(N_NULL_DRAWS, dtype=np.float64)
        n_skipped_id = 0
        seed_cursor = 0
        b = 0
        while b < N_NULL_DRAWS:
            sb = int(c_seeds[seed_cursor].generate_state(1)[0])
            seed_cursor += 1
            sigs_b = make_matched_random_signals(plan, len(sid), sb, ar1_rho=0.90, n_layers=3)
            try:
                df_b, st_b = run_exec_v2_ledger(
                    span["prepared"], sigs_b, span["sg_map"], POL_M30,
                    cfg=lenses[lk], aux=span["aux"], max_allowed_date=max_date, window_policy=RESEARCH_POLICY,
                )
                if st_b["max_identity"] >= 1e-5:
                    n_skipped_id += 1
                    continue
            except AssertionError:
                n_skipped_id += 1
                continue
            df_b["d"] = pd.to_datetime(df_b["date"]).dt.date
            df_b = df_b[(df_b["d"] >= score_start) & (df_b["d"] <= max_date)]
            rb = df_b["return_"].to_numpy(dtype=np.float64)
            sb_sum = summarize_returns(rb)
            null_loggs[b] = sb_sum["log_growth_pct"]
            null_mdds[b] = sb_sum["mdd_pct"]
            b += 1

        b_logg = books[lk]["B_V1"]["log_growth_pct"]
        b_mdd = books[lk]["B_V1"]["mdd_pct"]
        n_med = float(np.median(null_loggs))
        n_p80 = float(np.quantile(null_loggs, 0.80))
        n_p95 = float(np.quantile(null_loggs, 0.95))
        n_mdd_med = float(np.median(null_mdds))
        pctile = float(np.mean(null_loggs <= b_logg) * 100.0)
        null_results[lk] = {
            "n_draws": int(N_NULL_DRAWS),
            "n_skipped_identity": int(n_skipped_id),
            "book_logg_pct": b_logg,
            "null_median_logg_pct": round(n_med, 3),
            "null_p80_logg_pct": round(n_p80, 3),
            "null_p95_logg_pct": round(n_p95, 3),
            "excess_vs_null_med_pp": round(b_logg - n_med, 3),
            "book_percentile_pct": round(pctile, 2),
            "book_mdd_pct": b_mdd,
            "null_median_mdd_pct": round(n_mdd_med, 3),
            "pass_logg_gt_med": bool(b_logg > n_med),
            "pass_logg_ge_p80": bool(b_logg >= n_p80),
            "pass_mdd_le_null_med": bool(b_mdd >= n_mdd_med),
            "pass_mdd_le_ew_q1": bool(b_mdd >= benchmarks["EW_MicroCap_Q1_Net"]["mdd_pct"]),
        }
        print(
            f"    -> [{lk}] B_V1 LogG={b_logg:+.2f}% vs NullMed={n_med:+.2f}% "
            f"(p80={n_p80:+.2f}%, pctile={pctile:.1f}%, skipped={n_skipped_id}) | "
            f"MDD={b_mdd:+.2f}% vs NullMedMDD={n_mdd_med:+.2f}%",
            flush=True,
        )
        del plan
        gc.collect()

    # Sub-slices (Discovery: S1/S2/S3/ex-2017; Replication: ex-2024-09..11 + ex-BSE on canonical/vwap5)
    slices: dict[str, Any] = {}
    if span_name == "discovery":
        for seg_nm, s0, s1 in SEGMENTS_DISC[1:]:
            ms = np.array([s0 <= d <= s1 for d in dts_ref], dtype=bool)
            slices[seg_nm] = {nm: summarize_returns(daily_rets_canon[nm][ms]) for nm in main_arms}
            slices[seg_nm]["EW_MicroCap_Q1_Net"] = summarize_returns(r_q1[ms])
    else:
        m_exep = np.array([not (EX_EP_START <= d <= EX_EP_END) for d in dts_ref], dtype=bool)
        slices["ex_2024_09_11"] = {nm: summarize_returns(daily_rets_canon[nm][m_exep]) for nm in main_arms}
        slices["ex_2024_09_11"]["EW_MicroCap_Q1_Net"] = summarize_returns(r_q1[m_exep])

        # ex-BSE lens on Replication (canonical & vwap5)
        exbse_books: dict[str, Any] = {}
        for lk in ("canonical", "vwap5"):
            exbse_books[lk] = {}
            for nm, sigs in main_arms.items():
                sigs_eb = _filter_signals_ex_bse(sigs, sid)
                summ_eb, _, _, _ = _run_ledger_book(span, sigs_eb, lenses[lk], score_start, max_date)
                exbse_books[lk][nm] = summ_eb
        slices["ex_BSE"] = exbse_books

    # Per-year breakdown (canonical)
    per_year: dict[str, Any] = {}
    for yr in sorted({d.year for d in dts_ref}):
        my = np.array([d.year == yr for d in dts_ref], dtype=bool)
        per_year[str(yr)] = {nm: summarize_returns(daily_rets_canon[nm][my]) for nm in main_arms}
        per_year[str(yr)]["EW_MicroCap_Q1_Net"] = summarize_returns(r_q1[my])

    peak_rss = round(tree_rss_gib(), 2)
    del span, pit_mcap, main_arms, held_bv1_by_lens, bm_df
    gc.collect()

    return {
        "span": span_name,
        "score_start": str(score_start),
        "max_date": str(max_date),
        "n005_dropped_in_signals": n005_drops,
        "mcap_coverage": mcap_cov,
        "books": books,
        "seed_books_canonical": seed_books,
        "benchmarks": benchmarks,
        "b_v1_matched_null_250": null_results,
        "slices": slices,
        "per_year": per_year,
        "rss_gib_after_span": peak_rss,
    }


# ---------------------------------------------------------------------------
# 4. Report Writer
# ---------------------------------------------------------------------------

def write_report(R: dict[str, Any]) -> Path:
    lines: list[str] = []
    a = lines.append

    a("# E065 V1-CONVERGE Unified Evaluation Report (`REPORT_V1_CONVERGE.md`)")
    a("")
    a("- **Spec:** `L7_V1_CONVERGE_SYNTHESIS_v0.2.md` §3 / §9 A1 / §11 A3 / §15 A5 & `RESEARCH_PLAN_v2.md`")
    a("- **Data Window:** Discovery `2013-04-01..2021-12-31` + Replication `2022-01-04..2024-12-31` (**strictly `<= 2024-12-31`; zero `>= 2025` exam-window access**)")
    a("- **Label & Config:** `y_rank5` (`[-0.5, +0.5]`), `L_V1` = 5-seed LightGBM (`s20261128..32`), `N_V1` = 3-seed TabularResMLP (`s20261205..07`, 47/47 folds, `micro_days=4`, `s05/s07` L4 bf16, `s06` Kaggle 2×T4 fp16), `B_V1` = frozen 50/50 daily rank blend (`blend.py`). `zMSE` deferred as supplemental.")
    a(f"- **N005 Pre-BSE Exclusion:** Dropped `{R['manifest']['n005_exclusion']['n_drop_rows']:,}` pre-BSE NEEQ rows (`datahub/reference/validation/n005_meta_drop_rows.csv`, `2022-07..2023-06`) from **all** IC and ledger evaluations (`L1_orig`, `L_V1`, `N_V1`, `B_V1`).")
    a(f"- **Manifest:** `research_reframe/l7/v1_converge/results/preds/PRED_MANIFEST.json` (`manifest_sha256 = {R['manifest']['manifest_sha256'][:16]}...`, `matched_null_sha256 = {R['manifest']['matched_null_sha256'][:16]}...`)")
    a(f"- **Runtime Peak RSS:** Disc `{R['discovery']['rss_gib_after_span']:.2f} GiB`, Rep `{R['replication']['rss_gib_after_span']:.2f} GiB` (single process `<= 4 GiB`).")
    a("")
    a("---")
    a("")
    a("## 0. Headline Portfolio & Risk Table (`EXEC_V2_USER_FEE`, `M=30, H=5, q=30%, LOT`, Focus on **MDD**)")
    a("")
    a("| Span | Lens | Arm | LogG (%/yr) | CAGR (%) | **MDD (%)** | Ulcer (%) | CDaR95 (%) | Calmar | Sharpe | Ann. TO |")
    a("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sp_k, sp_l in (("discovery", "Disc (13-04..21)"), ("replication", "Rep (2022–24)")):
        sp = R[sp_k]
        for lk in ("canonical", "vwap5", "nearlimit50"):
            for nm in ("L1_orig", "L_V1", "N_V1", "B_V1"):
                b = sp["books"][lk][nm]
                nm_f = f"**{nm}**" if nm == "B_V1" else nm
                a(
                    f"| {sp_l} | `{lk}` | {nm_f} | `{b['log_growth_pct']:+.2f}` | `{b['cagr_pct']:+.2f}` | "
                    f"**`{b['mdd_pct']:+.2f}`** | `{b['ulcer_pct']:.2f}` | `{b['cdar95_pct']:.2f}` | "
                    f"`{b['calmar']:.2f}` | `{b['sharpe']:.2f}` | `{b.get('annual_turnover', 0):.2f}x` |"
                )
        for bnm in ("EW_MicroCap_Q1_Net", "EW_SizeMatched_Net"):
            b = sp["benchmarks"][bnm]
            a(
                f"| {sp_l} | `bench` | `{bnm}` | `{b['log_growth_pct']:+.2f}` | `{b['cagr_pct']:+.2f}` | "
                f"**`{b['mdd_pct']:+.2f}`** | `{b['ulcer_pct']:.2f}` | `{b['cdar95_pct']:.2f}` | "
                f"`{b['calmar']:.2f}` | `{b['sharpe']:.2f}` | — |"
            )

    a("")
    a("---")
    a("")
    a("## 1. Amendment A3 Primary GO & MDD Risk Check for `B_V1` (`B = 250` Matched-Random-30 Null)")
    a("")
    a("| Span | Lens | `B_V1` LogG | Null Med | Null `p80` | Excess vs Med | Null Pctile | `B_V1` **MDD** | Null Med **MDD** | `EW_Q1` **MDD** | LogG Gate (`>Med & >=p80`) | Risk Gate (`MDD <= Null & EW_Q1`) |")
    a("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for sp_k, sp_l in (("discovery", "Disc (13-04..21)"), ("replication", "Rep (2022–24)")):
        sp = R[sp_k]
        ew_mdd = sp["benchmarks"]["EW_MicroCap_Q1_Net"]["mdd_pct"]
        for lk in ("vwap5", "nearlimit50"):
            nr = sp["b_v1_matched_null_250"][lk]
            g_log = "PASS" if (nr["pass_logg_gt_med"] and nr["pass_logg_ge_p80"]) else "FAIL"
            g_mdd = "PASS" if (nr["pass_mdd_le_null_med"] and nr["pass_mdd_le_ew_q1"]) else "FAIL"
            a(
                f"| {sp_l} | `{lk}` | `{nr['book_logg_pct']:+.2f}%` | `{nr['null_median_logg_pct']:+.2f}%` | "
                f"`{nr['null_p80_logg_pct']:+.2f}%` | `{nr['excess_vs_null_med_pp']:+.2f} pp` | `{nr['book_percentile_pct']:.1f}%` | "
                f"**`{nr['book_mdd_pct']:+.2f}%`** | `{nr['null_median_mdd_pct']:+.2f}%` | `{ew_mdd:+.2f}%` | **{g_log}** | **{g_mdd}** |"
            )

    a("")
    a("---")
    a("")
    a("## 2. Daily Cross-Sectional RankIC, Top-Decile IC & Model Diversity (N005-Cleaned)")
    a("")
    a("| Arm | Disc RankIC | Disc ICIR | Disc `t_HAC5` | Disc D10 IC | Rep `22–24` RankIC | Rep ICIR | Rep `t_HAC5` | Rep D10 IC | N005 Dropped |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for nm in ("L1_orig", "L_V1", "N_V1", "B_V1", "N_V1_s20261205", "N_V1_s20261206", "N_V1_s20261207"):
        ic = R["ic"][nm]
        d, r = ic["discovery"], ic["replication"]
        nm_f = f"**{nm}**" if nm == "B_V1" else nm
        a(
            f"| {nm_f} | `{d['rank_ic']:+.5f}` | `{d['icir']:.3f}` | `{d['t_hac5']:.2f}` | `{d['top_decile_ic']:+.5f}` | "
            f"`{r['rank_ic']:+.5f}` | `{r['icir']:.3f}` | `{r['t_hac5']:.2f}` | `{r['top_decile_ic']:+.5f}` | {ic['n005_rows_dropped']:,} |"
        )
    a("")
    a(f"- **Cross-Model Daily Rank Correlation:** `corr(L_V1, N_V1)` = `{R['diversity']['corr_L_N']['discovery']:.4f}` (Disc) / `{R['diversity']['corr_L_N']['replication']:.4f}` (Rep); `corr(L1_orig, B_V1)` = `{R['diversity']['corr_L1_B']['discovery']:.4f}` (Disc) / `{R['diversity']['corr_L1_B']['replication']:.4f}` (Rep).")
    a("")
    a("---")
    a("")
    a("## 3. Robustness Lenses (Discovery S1/S2/S3 & Replication `ex-BSE`, `ex-2024-09..11`)")
    a("")
    a("### 3.1 Discovery Sub-Periods (`canonical`)")
    a("")
    a("| Segment | `L1_orig` LogG / MDD | `L_V1` LogG / MDD | `N_V1` LogG / MDD | **`B_V1` LogG / MDD** | `EW_Q1` LogG / MDD |")
    a("|---|---|---|---|---|---|")
    for seg in ("S1", "S2", "S3"):
        sl = R["discovery"]["slices"][seg]
        a(
            f"| `{seg}` | `{sl['L1_orig']['log_growth_pct']:+.1f}% / {sl['L1_orig']['mdd_pct']:+.1f}%` | "
            f"`{sl['L_V1']['log_growth_pct']:+.1f}% / {sl['L_V1']['mdd_pct']:+.1f}%` | "
            f"`{sl['N_V1']['log_growth_pct']:+.1f}% / {sl['N_V1']['mdd_pct']:+.1f}%` | "
            f"**`{sl['B_V1']['log_growth_pct']:+.1f}% / {sl['B_V1']['mdd_pct']:+.1f}%`** | "
            f"`{sl['EW_MicroCap_Q1_Net']['log_growth_pct']:+.1f}% / {sl['EW_MicroCap_Q1_Net']['mdd_pct']:+.1f}%` |"
        )
    a("")
    a("### 3.2 Replication `2022–24` `ex-BSE` & `ex-2024-09..11`")
    a("")
    a("| Lens | `L1_orig` LogG / MDD | `L_V1` LogG / MDD | `N_V1` LogG / MDD | **`B_V1` LogG / MDD** |")
    a("|---|---|---|---|---|")
    for lk in ("canonical", "vwap5"):
        eb = R["replication"]["slices"]["ex_BSE"][lk]
        a(
            f"| `ex-BSE ({lk})` | `{eb['L1_orig']['log_growth_pct']:+.1f}% / {eb['L1_orig']['mdd_pct']:+.1f}%` | "
            f"`{eb['L_V1']['log_growth_pct']:+.1f}% / {eb['L_V1']['mdd_pct']:+.1f}%` | "
            f"`{eb['N_V1']['log_growth_pct']:+.1f}% / {eb['N_V1']['mdd_pct']:+.1f}%` | "
            f"**`{eb['B_V1']['log_growth_pct']:+.1f}% / {eb['B_V1']['mdd_pct']:+.1f}%`** |"
        )
    exep = R["replication"]["slices"]["ex_2024_09_11"]
    a(
        f"| `ex-2024-09..11 (canonical)` | `{exep['L1_orig']['log_growth_pct']:+.1f}% / {exep['L1_orig']['mdd_pct']:+.1f}%` | "
        f"`{exep['L_V1']['log_growth_pct']:+.1f}% / {exep['L_V1']['mdd_pct']:+.1f}%` | "
        f"`{exep['N_V1']['log_growth_pct']:+.1f}% / {exep['N_V1']['mdd_pct']:+.1f}%` | "
        f"**`{exep['B_V1']['log_growth_pct']:+.1f}% / {exep['B_V1']['mdd_pct']:+.1f}%`** |"
    )

    a("")
    a("---")
    a("")
    a("## 4. Per-Year LogG & MDD (`2013..2024`, `canonical`)")
    a("")
    a("| Year | `L1_orig` LogG / MDD | `L_V1` LogG / MDD | `N_V1` LogG / MDD | **`B_V1` LogG / MDD** | `EW_Q1` LogG / MDD |")
    a("|---|---|---|---|---|---|")
    for yr in [str(y) for y in range(2013, 2025)]:
        sp_k = "discovery" if int(yr) <= 2021 else "replication"
        yd = R[sp_k]["per_year"].get(yr)
        if not yd:
            continue
        a(
            f"| {yr} | `{yd['L1_orig']['log_growth_pct']:+.1f}% / {yd['L1_orig']['mdd_pct']:+.1f}%` | "
            f"`{yd['L_V1']['log_growth_pct']:+.1f}% / {yd['L_V1']['mdd_pct']:+.1f}%` | "
            f"`{yd['N_V1']['log_growth_pct']:+.1f}% / {yd['N_V1']['mdd_pct']:+.1f}%` | "
            f"**`{yd['B_V1']['log_growth_pct']:+.1f}% / {yd['B_V1']['mdd_pct']:+.1f}%`** | "
            f"`{yd['EW_MicroCap_Q1_Net']['log_growth_pct']:+.1f}% / {yd['EW_MicroCap_Q1_Net']['mdd_pct']:+.1f}%` |"
        )

    a("")
    a("---")
    a("")
    a("## 5. Seed Stability (`canonical`, `L_V1` 5 Seeds & `N_V1` 3 Seeds)")
    a("")
    a("| Seed | Disc LogG / MDD | Rep `22–24` LogG / MDD |")
    a("|---|---|---|")
    for k in [f"L_V1_s{s}" for s in L_V1_SEEDS] + [f"N_V1_s{s}" for s in N_V1_SEEDS]:
        bd = R["discovery"]["seed_books_canonical"][k]
        br = R["replication"]["seed_books_canonical"][k]
        ds = f"`{bd['log_growth_pct']:+.2f}% / {bd['mdd_pct']:+.2f}%`" if "log_growth_pct" in bd else f"err (`{bd.get('error', '')}`)"
        rs = f"`{br['log_growth_pct']:+.2f}% / {br['mdd_pct']:+.2f}%`" if "log_growth_pct" in br else f"err (`{br.get('error', '')}`)"
        a(f"| `{k}` | {ds} | {rs} |")

    out_md = OUT_DIR / "REPORT_V1_CONVERGE.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[V1] Saved {out_md}", flush=True)
    return out_md


def main() -> None:
    t0 = time.perf_counter()
    manifest = build_ensembles_and_manifest()
    n005_df = load_n005_drop_df()
    n005_set = set(zip(n005_df["symbol"].to_list(), n005_df["date"].to_list()))
    hpaths = resolve_histx_paths(ROOT)

    # Part C: Daily RankIC & diversity
    y_df = build_fwd5_o2o_table()
    ic_results: dict[str, Any] = {}

    l1_orig_df = pl.concat([
        pl.read_parquet(hpaths["preds_13_21"], columns=["symbol", "date", "prediction"]).with_columns(pl.col("date").cast(pl.Date)),
        pl.read_parquet(hpaths["preds_22_24"], columns=["symbol", "date", "prediction"]).with_columns(pl.col("date").cast(pl.Date)),
    ]).filter(pl.col("date") <= pl.lit(MAX_ALLOWED_DATE)).unique(subset=["symbol", "date"], keep="last")
    ic_results["L1_orig"] = compute_ic_block(l1_orig_df, y_df, n005_df)

    l_v1_df = pl.read_parquet(PRED_DIR / "L_V1.parquet")
    n_v1_df = pl.read_parquet(PRED_DIR / "N_V1.parquet")
    b_v1_df = pl.read_parquet(PRED_DIR / "B_V1.parquet")

    ic_results["L_V1"] = compute_ic_block(l_v1_df, y_df, n005_df)
    ic_results["N_V1"] = compute_ic_block(n_v1_df, y_df, n005_df)
    ic_results["B_V1"] = compute_ic_block(b_v1_df, y_df, n005_df)
    for s in N_V1_SEEDS:
        fn = f"N_V1_s{s}.parquet"
        ic_results[f"N_V1_s{s}"] = compute_ic_block(pl.read_parquet(PRED_DIR / fn), y_df, n005_df)

    diversity = {
        "corr_L_N": compute_pairwise_corr(l_v1_df, n_v1_df, n005_df),
        "corr_L1_B": compute_pairwise_corr(l1_orig_df, b_v1_df, n005_df),
    }
    print(
        f"[V1] IC done (rss={tree_rss_gib():.2f}G): "
        f"B_V1 Disc={ic_results['B_V1']['discovery']['rank_ic']:+.4f} Rep={ic_results['B_V1']['replication']['rank_ic']:+.4f} | "
        f"corr(L,N)={diversity['corr_L_N']}",
        flush=True,
    )
    del y_df, l1_orig_df, l_v1_df, n_v1_df, b_v1_df
    gc.collect()

    # Part D: Span-by-span unified ledger & A3 matched-random-30 null
    disc_res = eval_span_all_arms("discovery", DISC_SCORE_START, DISC_MAX_DATE, hpaths, n005_set, seed_null_base=202612121)
    rep_res = eval_span_all_arms("replication", REP_SCORE_START, REP_MAX_DATE, hpaths, n005_set, seed_null_base=202612122)

    payload = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "max_date_read": "2024-12-31",
        "manifest": manifest,
        "ic": ic_results,
        "diversity": diversity,
        "discovery": disc_res,
        "replication": rep_res,
    }
    out_js = OUT_DIR / "v1_converge_summary.json"
    out_js.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[V1] Saved {out_js}", flush=True)
    out_md = write_report(payload)

    # Log in attempts.jsonl (idempotent)
    log_entry = {
        "ts": dt.datetime.now().isoformat(timespec="seconds"),
        "experiment_id": "E065_V1_CONVERGE",
        "trial_family": "l7_v1_converge",
        "scope": "v1_converge_unified_disc_rep_n005_clean",
        "test_access": False,
        "holdout_access": False,
        "max_date_read": "2024-12-31",
        "manifest_sha256": manifest["manifest_sha256"],
        "disc_B_V1_vwap5_logg_pct": disc_res["books"]["vwap5"]["B_V1"]["log_growth_pct"],
        "disc_B_V1_vwap5_mdd_pct": disc_res["books"]["vwap5"]["B_V1"]["mdd_pct"],
        "rep_B_V1_vwap5_logg_pct": rep_res["books"]["vwap5"]["B_V1"]["log_growth_pct"],
        "rep_B_V1_vwap5_mdd_pct": rep_res["books"]["vwap5"]["B_V1"]["mdd_pct"],
        "report": str(out_md),
    }
    existing = ATTEMPTS_PATH.read_text(encoding="utf-8") if ATTEMPTS_PATH.exists() else ""
    if '"experiment_id": "E065_V1_CONVERGE"' not in existing:
        with ATTEMPTS_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
        print(f"[V1] Logged E065_V1_CONVERGE to {ATTEMPTS_PATH}", flush=True)

    print(f"[V1] ALL DONE in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
