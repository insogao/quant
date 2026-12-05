"""CPU scaling benchmarks on Ryzen 9 7945HX (16C/32T, 31 GB RAM) for `research_reframe/common`.

Measures (strictly <= 2024-12-31, zero test/holdout data touched):
  (a) Polars panel load + groupby + window workload at POLARS_MAX_THREADS in {3, 8, 16, 24, 32}
  (b) LightGBM C1_POS-size fit (~490k x 89) at n_jobs in {6, 8, 12, 16, 24} (deterministic=True;
      checks exact prediction identity across thread counts)
  (c) ProcessPool permutation-null ledger workload (32 decision_v3 runs) at workers in {4, 8, 12, 16}
      with continuous process-tree RSS and available RAM sampling via l4.engineering_v2.resources.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import psutil

ROOT = Path(r"D:\quant")
REFRAME = ROOT / "research_reframe"
PANEL_PATH = REFRAME / "data" / "panel.parquet"
PRED_DIR = REFRAME / "l5" / "img" / "results" / "predictions"
OUT_JSON = REFRAME / "common" / "bench_results.json"
MAX_DATE = dt.date(2024, 12, 31)
PYTHON = str(ROOT / ".venv" / "Scripts" / "python.exe")


def _sample_tree_rss_gib() -> tuple[float, float]:
    from research_reframe.l4.engineering_v2.resources import tree_memory
    m = tree_memory()
    return m["tree_rss"] / (2**30), m["available"] / (2**30)


class _RSSSampler:
    def __init__(self, interval: float = 0.2) -> None:
        self.interval = interval
        self.stop = threading.Event()
        self.peak_rss = 0.0
        self.min_avail = 999.0

    def __enter__(self) -> "_RSSSampler":
        def _loop() -> None:
            while not self.stop.is_set():
                rss, av = _sample_tree_rss_gib()
                self.peak_rss = max(self.peak_rss, rss)
                self.min_avail = min(self.min_avail, av)
                self.stop.wait(self.interval)

        rss, av = _sample_tree_rss_gib()
        self.peak_rss, self.min_avail = rss, av
        self.th = threading.Thread(target=_loop, daemon=True)
        self.th.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.stop.set()
        self.th.join()


# ---------------------------------------------------------------------------
# (a) Polars benchmark worker (run in fresh subprocess per thread count)
# ---------------------------------------------------------------------------

def bench_polars_one(threads: int) -> dict[str, Any]:
    import polars as pl

    assert pl.thread_pool_size() == threads, f"Expected {threads}, got {pl.thread_pool_size()}"
    cols = [
        "symbol", "date", "open", "high", "low", "close", "volume", "amount",
        "prev_close", "factor", "suspect_action", "ret1", "ret5", "vol20", "size_proxy", "size_group",
    ]
    with _RSSSampler(0.1) as mon:
        t0 = time.perf_counter()
        df = (
            pl.scan_parquet(PANEL_PATH)
            .filter((pl.col("date") >= pl.lit(dt.date(2020, 1, 2))) & (pl.col("date") <= pl.lit(MAX_DATE)))
            .select(cols)
            .collect(engine="streaming")
        )
        assert df["date"].max() <= MAX_DATE
        t_load = time.perf_counter() - t0

        # Representative feature + label + cross-sectional groupby workload
        t1 = time.perf_counter()
        cal_dates = df["date"].unique().sort().to_list()
        cal = pl.DataFrame({"date": cal_dates, "day_id": np.arange(len(cal_dates), dtype=np.int32)})
        df = df.join(cal, on="date", how="left").sort(["symbol", "date"])
        df = df.with_columns(
            (pl.col("open").cast(pl.Float64) * pl.col("factor").cast(pl.Float64)).alias("adj_open"),
            pl.col("ret1").rolling_mean(20, min_samples=10).over("symbol").alias("ret1_ma20"),
            pl.col("ret1").rolling_std(20, min_samples=10).over("symbol").alias("ret1_sd20"),
            pl.col("amount").rolling_mean(20, min_samples=10).over("symbol").alias("amt_ma20"),
        )
        valid5 = (
            (pl.col("day_id").shift(-6).over("symbol") - pl.col("day_id") == 6)
            & ~pl.any_horizontal([pl.col("suspect_action").shift(-k).over("symbol").fill_null(True) for k in range(1, 7)])
        )
        df = df.with_columns(
            pl.when(valid5)
            .then(pl.col("adj_open").shift(-6).over("symbol") / pl.col("adj_open").shift(-1).over("symbol") - 1.0)
            .otherwise(None)
            .alias("hold_exec5")
        ).with_columns(
            (pl.col("hold_exec5") - pl.col("hold_exec5").mean().over("date")).alias("hold_resid5")
        )
        agg = (
            df.group_by(["date", "size_group"])
            .agg(
                pl.len().alias("n"),
                pl.col("hold_resid5").mean().alias("m_hr5"),
                pl.corr(pl.col("ret5").rank(), pl.col("hold_resid5").rank()).alias("ic"),
            )
            .sort(["date", "size_group"])
        )
        t_work = time.perf_counter() - t1
        total = time.perf_counter() - t0

    return {
        "threads": threads,
        "rows": int(len(df)),
        "agg_rows": int(len(agg)),
        "load_sec": round(t_load, 3),
        "compute_sec": round(t_work, 3),
        "total_sec": round(total, 3),
        "peak_rss_gib": round(mon.peak_rss, 3),
        "min_avail_gib": round(mon.min_avail, 2),
    }


# ---------------------------------------------------------------------------
# (b) LightGBM C1_POS-size benchmark (490k x 89, deterministic=True)
# ---------------------------------------------------------------------------

def _build_lgbm_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build representative C1_POS-size dataset strictly <= 2024-12-31 (~490k train x 89 features, ~200k valid)."""
    import polars as pl
    from research_reframe.dataset import CLASSIC, FILTERS, add_filters
    from research_reframe.ranking_v2 import SEED, cross_rank, impute, sample_rows

    base_cols = list(dict.fromkeys(CLASSIC + [
        "ret1", "log_amount", "rv", "date", "symbol", "day_id", "bars", "amount", "open", "factor", "suspect_action",
    ]))
    df = (
        pl.scan_parquet(PANEL_PATH)
        .filter((pl.col("date") >= pl.lit(dt.date(2020, 1, 2))) & (pl.col("date") <= pl.lit(MAX_DATE)))
        .select(base_cols)
        .collect(engine="streaming")
    )
    assert df["date"].max() <= MAX_DATE

    # Recompute hold_resid5 strictly on truncated panel (no leakage)
    cal_dates = df["date"].unique().sort().to_list()
    cal = pl.DataFrame({"date": cal_dates, "day_id_t": np.arange(len(cal_dates), dtype=np.int32)})
    df = df.join(cal, on="date", how="left").sort(["symbol", "date"])
    df = df.with_columns((pl.col("open").cast(pl.Float64) * pl.col("factor").cast(pl.Float64)).alias("_ao"))
    valid5 = (
        (pl.col("day_id_t").shift(-6).over("symbol") - pl.col("day_id_t") == 6)
        & ~pl.any_horizontal([pl.col("suspect_action").shift(-k).over("symbol").fill_null(True) for k in range(1, 7)])
    )
    df = df.with_columns(
        pl.when(valid5)
        .then(pl.col("_ao").shift(-6).over("symbol") / pl.col("_ao").shift(-1).over("symbol") - 1.0)
        .otherwise(None)
        .alias("_he5")
    ).with_columns(
        (pl.col("_he5") - pl.col("_he5").mean().over("date")).cast(pl.Float32).alias("hr5"),
        (pl.col("day_id_t") + 6).alias("le_t"),
    )

    # Add 54 multiscale filters -> 74 features, plus 15 rolling close-position/range proxies -> 89 features (exact C1_POS width!)
    filt = add_filters(df.select("date", "symbol", "ret1", "log_amount", "rv")).select(FILTERS)
    pos_exprs = []
    for w in (5, 20, 60, 120, 250):
        pos_exprs.extend([
            pl.col("ret1").rolling_mean(w, min_samples=max(3, w // 4)).over("symbol").cast(pl.Float32).alias(f"pos_m_{w}"),
            pl.col("ret1").rolling_std(w, min_samples=max(3, w // 4)).over("symbol").cast(pl.Float32).alias(f"pos_s_{w}"),
            pl.col("log_amount").rolling_mean(w, min_samples=max(3, w // 4)).over("symbol").cast(pl.Float32).alias(f"pos_a_{w}"),
        ])
    pos_df = df.with_columns(pos_exprs).select([f"pos_{k}_{w}" for w in (5, 20, 60, 120, 250) for k in ("m", "s", "a")])

    feat_df = pl.concat([df.select(CLASSIC), filt, pos_df], how="horizontal")
    del filt, pos_df

    day = df["day_id_t"].to_numpy()
    yrs = df["date"].dt.year().to_numpy()
    qual = (df["bars"].to_numpy() >= 200) & (df["amount"].to_numpy() > 0)
    raw = df["hr5"].to_numpy()
    rank = cross_rank(day, raw, qual)
    elig = qual & np.isfinite(raw)
    hashes = df.select(pl.struct("date", "symbol").hash(seed=SEED)).to_series().to_numpy()

    max_day_2023 = int(day[yrs <= 2023].max())
    tr_mask = (yrs <= 2023) & (df["le_t"].to_numpy() <= max_day_2023) & (day % 2 == 0) & elig
    va_mask = (yrs == 2024) & elig

    it = sample_rows(day, hashes, tr_mask, cap=1024)
    iv = np.flatnonzero(va_mask)
    # Use a 250k validation slice for fast repeatable eval while keeping exact ~490k training matrix
    if len(iv) > 250_000:
        iv = iv[:250_000]

    X_tr = feat_df[it].to_numpy(writable=True).astype(np.float32, copy=False)
    X_va = feat_df[iv].to_numpy(writable=True).astype(np.float32, copy=False)
    y_tr = rank[it].astype(np.float32, copy=True)
    y_va = rank[iv].astype(np.float32, copy=True)
    impute(X_tr, X_va, X_va[:1].copy())
    return X_tr, y_tr, X_va, y_va


def bench_lgbm_all(n_jobs_list: tuple[int, ...] = (6, 8, 12, 16, 24)) -> list[dict[str, Any]]:
    from lightgbm import LGBMRegressor, early_stopping, log_evaluation
    from research_reframe.ranking_v2 import SEED

    X_tr, y_tr, X_va, y_va = _build_lgbm_dataset()
    print(f"[BENCH-LGBM] Matrix: X_tr={X_tr.shape}, X_va={X_va.shape}", flush=True)
    ref_pred: np.ndarray | None = None
    rows: list[dict[str, Any]] = []

    for nj in n_jobs_list:
        gc.collect()
        with _RSSSampler(0.1) as mon:
            t0 = time.perf_counter()
            model = LGBMRegressor(
                objective="regression",
                num_leaves=63,
                min_child_samples=2000,
                n_estimators=300,
                learning_rate=0.05,
                colsample_bytree=0.7,
                reg_lambda=10.0,
                verbosity=-1,
                n_jobs=nj,
                random_state=SEED,
                device_type="cpu",
                deterministic=True,
                force_col_wise=True,
            )
            model.fit(
                X_tr, y_tr,
                eval_set=[(X_va, y_va)],
                eval_metric="l2",
                callbacks=[early_stopping(30, first_metric_only=True, verbose=False), log_evaluation(0)],
            )
            fit_sec = time.perf_counter() - t0
            pred = model.predict(X_va)

        if ref_pred is None:
            ref_pred = pred
            max_abs_diff = 0.0
            exact_equal = True
        else:
            max_abs_diff = float(np.max(np.abs(pred - ref_pred)))
            exact_equal = bool(np.array_equal(pred, ref_pred))

        row = {
            "n_jobs": nj,
            "train_rows": int(X_tr.shape[0]),
            "n_features": int(X_tr.shape[1]),
            "best_iteration": int(model.best_iteration_),
            "fit_sec": round(fit_sec, 3),
            "peak_rss_gib": round(mon.peak_rss, 3),
            "min_avail_gib": round(mon.min_avail, 2),
            "exact_equal_to_n6": exact_equal,
            "max_abs_pred_diff_vs_n6": max_abs_diff,
        }
        print(f"  n_jobs={nj:2d}: {fit_sec:.2f}s | trees={model.best_iteration_} | diff={max_abs_diff:.2e} | peak_rss={mon.peak_rss:.2f}GiB", flush=True)
        rows.append(row)
        del model, pred
        gc.collect()

    return rows


# ---------------------------------------------------------------------------
# (c) ProcessPool permutation-null ledger benchmark at workers in {4, 8, 12, 16}
# ---------------------------------------------------------------------------

_POOL_CTX: dict[str, Any] = {}


def _pool_init(payload: dict[str, Any]) -> None:
    os.environ["POLARS_MAX_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _POOL_CTX.clear()
    _POOL_CTX.update(payload)


def _pool_task(rep_id: int) -> float:
    from research_reframe.decision_v3 import PolicyV3, run_ledger
    from research_reframe.l7.diag.shapley_nulls import make_null_b_permuted_pred

    rng = np.random.default_rng(20261204 + rep_id * 10007)
    p_perm = make_null_b_permuted_pred(_POOL_CTX["pred"], _POOL_CTX["strata"], rng)
    pol = PolicyV3(
        n=50, h=10, structure="single", buffer=True, lots=True, costfree=False,
        buy_blocks=True, sell_blocks=True, stale_days=None, capital=1e6,
        adjust_limit_reference=True, limit_mode="price_band", sort_sell_cashflows=True,
        last_known_cost_fallback=True, block_opening_limit=True, spread_mode="tick",
        execution_mode="buffer", buffer_mult=2.0, exposure_band=0.20,
    )
    d, _, _ = run_ledger(None, p_perm, pol, prepared=_POOL_CTX["prepared"], record=False, max_allowed_date=MAX_DATE)
    return float(d["nav"].iloc[-1])


def bench_pool_one(workers: int, n_tasks: int = 32) -> dict[str, Any]:
    import polars as pl
    from research_reframe.decision_v2 import prepare_market
    from research_reframe.l7.diag.data_loader import load_explicit_predictions, load_truncated_panel, trim_panel_to_work_window
    from research_reframe.l7.diag.shapley_nulls import build_fold_strata

    panel = trim_panel_to_work_window(load_truncated_panel(), dt.date(2021, 11, 1))
    pred = load_explicit_predictions().select("date", "symbol", "prediction")
    strata = build_fold_strata(pred, panel)
    mkt_cols = ["date", "symbol", "day_id", "open", "high", "low", "close", "factor", "vol20", "size_proxy", "amount", "prev_close", "suspect_action"]
    prepared = prepare_market(panel.select(mkt_cols))
    del panel
    gc.collect()

    payload = {"prepared": prepared, "pred": pred, "strata": strata}
    with _RSSSampler(0.15) as mon:
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=workers, initializer=_pool_init, initargs=(payload,)) as ex:
            vals = list(ex.map(_pool_task, range(n_tasks)))
        wall = time.perf_counter() - t0

    return {
        "workers": workers,
        "n_tasks": n_tasks,
        "wall_sec": round(wall, 3),
        "runs_per_sec": round(n_tasks / wall, 3),
        "peak_tree_rss_gib": round(mon.peak_rss, 3),
        "min_avail_gib": round(mon.min_avail, 2),
        "sample_terminal_nav_mean": round(float(np.mean(vals)), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["all", "polars", "lgbm", "pool"], default="all")
    ap.add_argument("--param", type=int, default=0)
    args = ap.parse_args()

    if args.mode == "polars":
        print(json.dumps(bench_polars_one(args.param)))
        return
    if args.mode == "lgbm":
        print(json.dumps(bench_lgbm_all()))
        return
    if args.mode == "pool":
        print(json.dumps(bench_pool_one(args.param, n_tasks=32)))
        return

    # Full orchestrator spawning isolated subprocesses for clean RSS & thread-pool measurement
    vm = psutil.virtual_memory()
    hw = {
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_threads": os.cpu_count(),
        "total_ram_gib": round(vm.total / (2**30), 2),
        "start_avail_gib": round(vm.available / (2**30), 2),
    }
    print(f"[BENCH] Hardware: {hw}", flush=True)

    polars_res = []
    for t in (3, 8, 16, 24, 32):
        env = os.environ.copy()
        env["POLARS_MAX_THREADS"] = str(t)
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        out = subprocess.check_output(
            [PYTHON, "-m", "research_reframe.common.bench_cpu", "--mode", "polars", "--param", str(t)],
            env=env, text=True, cwd=str(ROOT),
        )
        rec = json.loads(out.strip().splitlines()[-1])
        print(f"[POLARS t={t:2d}] total={rec['total_sec']:.2f}s (load={rec['load_sec']:.2f}s, compute={rec['compute_sec']:.2f}s) | peak_rss={rec['peak_rss_gib']:.2f}GiB", flush=True)
        polars_res.append(rec)

    print("[LGBM] Running deterministic fit scaling...", flush=True)
    lgbm_res = bench_lgbm_all((6, 8, 12, 16, 24))

    pool_res = []
    for w in (4, 8, 12, 16):
        env = os.environ.copy()
        env["POLARS_MAX_THREADS"] = "2"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        p = subprocess.run(
            [PYTHON, "-m", "research_reframe.common.bench_cpu", "--mode", "pool", "--param", str(w)],
            env=env, capture_output=True, text=True, cwd=str(ROOT),
        )
        if p.returncode == 0:
            rec = json.loads(p.stdout.strip().splitlines()[-1])
            print(f"[POOL w={w:2d}] wall={rec['wall_sec']:.2f}s ({rec['runs_per_sec']:.2f} runs/s) | peak_tree_rss={rec['peak_tree_rss_gib']:.2f}GiB | min_avail={rec['min_avail_gib']:.2f}GiB", flush=True)
            pool_res.append(rec)
        else:
            err_msg = (p.stdout + "\n" + p.stderr).strip()[-300:]
            print(f"[POOL w={w:2d}] FAILED (rc={p.returncode}): {err_msg}", flush=True)
            pool_res.append({"workers": w, "error": err_msg, "returncode": p.returncode})

    results = {"hardware": hw, "polars": polars_res, "lightgbm": lgbm_res, "process_pool": pool_res}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[BENCH DONE] Wrote {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
