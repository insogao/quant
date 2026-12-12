"""L7 V1.1 §3.1 (`l7_design/L7_V1_1_NN_SPEC_v0.1.md`): export the B6 feature block on the daily `elig_base` grid.

Output (one row per `(symbol, date)` with `elig_base == True`, date <= 2024-12-31):
`results/b6_features_2012_2024.parquet` with columns `(symbol, date, V0 float32, TOPRED int8, pre_bse bool)`.

Definitions (identical to the B6 study, `study_b6_level.py`):
  - `V0`: last NON-ZERO EOD brick value, strictly <= t-1 (zero day-t information);
  - `TOPRED`: day-t EOD *first red brick* (`eod_first_red`) AND the B4 high-position/high-volume state
    (`top_high_vol`, pos250[t] >= 80% and amount[t] >= 2 x med20_amt[t-1]).

Everything is reused from the frozen B family, no logic is copied:
  `_load_daily_matrices`, `compute_1455_brick_and_states` (only `brick_eod` + `eod_first_red` are read),
  `compute_b4_states_2d` (`top_high_vol`), `compute_b6_level_matrices` (`V0`).
Those files are sha-pinned in OPS job J007 and must not be modified.

`pre_bse` follows N005 (`common.reference.pre_bse_flag`, same call as the B7 export) and is metadata only:
it is NOT a feature; `features_v11.load_block("B6")` drops it from the feature columns.

Heavy (~6.5 GB peak, full daily matrices + the cached 14:55 table), same scale as the B7 export:
run it on the J007 CPU machine after J007, under `tools/ops/heavy_lock.py`.
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "12")
os.environ.setdefault("OMP_NUM_THREADS", "12")

import argparse
import datetime as dt
import gc
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from research_reframe.common.config import MAX_ALLOWED_DATE
from research_reframe.common.paths import quant_root
from research_reframe.common.reference import load_pre_bse_cutoffs, pre_bse_flag
from research_reframe.l7.patterns.run_patterns import _load_daily_matrices
from research_reframe.l7.patterns.study_b3_swing import (
    OUT_DIR,
    compute_1455_brick_and_states,
    load_or_build_1455_table,
)
from research_reframe.l7.patterns.study_b4_state import compute_b4_states_2d
from research_reframe.l7.patterns.study_b6_level import compute_b6_level_matrices

ROOT = quant_root()
DEFAULT_OUT = OUT_DIR / "b6_features_2012_2024.parquet"


# ---------------------------------------------------------------------------
# 1. Pure building blocks (unit-testable, no IO)
# ---------------------------------------------------------------------------

def map_1455_onto_grid(
    df1455: pl.DataFrame,
    dates: list[dt.date],
    symbols: list[str],
    d2i: dict[dt.date, int],
    s2i: dict[str, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scatter the cached 14:55 OHLC table onto the `(T, S)` daily grid (same as B6 / B7)."""
    T, S = len(dates), len(symbols)
    hi1455 = np.full((T, S), np.nan, dtype=np.float64)
    lo1455 = np.full((T, S), np.nan, dtype=np.float64)
    px1455 = np.full((T, S), np.nan, dtype=np.float64)
    f = df1455.filter(pl.col("date").is_in(dates) & pl.col("symbol").is_in(symbols))
    di = f["date"].replace_strict(d2i).to_numpy().astype(np.int32)
    si = f["symbol"].replace_strict(s2i).to_numpy().astype(np.int32)
    hi1455[di, si] = f["high_1455"].to_numpy()
    lo1455[di, si] = f["low_1455"].to_numpy()
    px1455[di, si] = f["px_1455"].to_numpy()
    return hi1455, lo1455, px1455


def combine_b6(eod_first_red: np.ndarray, top_high_vol: np.ndarray) -> np.ndarray:
    """`TOPRED` = day-t EOD first red brick AND B4 high-position/high-volume state, elementwise."""
    a = np.asarray(eod_first_red, dtype=bool)
    b = np.asarray(top_high_vol, dtype=bool)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: eod_first_red {a.shape} vs top_high_vol {b.shape}")
    return a & b


def compute_b6_features(
    D: dict[str, Any],
    hi1455: np.ndarray,
    lo1455: np.ndarray,
    px1455: np.ndarray,
) -> dict[str, np.ndarray]:
    """Run the frozen B-family functions on `D` and return the two B6 features (+ their components).

    `V0[t]` depends only on EOD bricks 0..t-1; `TOPRED[t]` uses day-t EOD + B4 state through day t.
      1455 OHLC is passed to `compute_1455_brick_and_states` only to reuse the exact B6 code path;
      the features read from it are `brick_eod` and `eod_first_red`, neither of which depends on 14:55.
    """
    fac = D["factor"]
    bs = compute_1455_brick_and_states(
        D["hi_adj"], D["lo_adj"], D["cl_adj"],
        hi1455 * fac, lo1455 * fac, px1455 * fac,
    )
    st_b4 = compute_b4_states_2d(D["hi_adj"], D["lo_adj"], D["cl_adj"], D["amount"])
    lvl = compute_b6_level_matrices(bs["brick_eod"], bs["brick_1455"], D["elig_base"])
    return {
        "V0": lvl["V0"],
        "TOPRED": combine_b6(bs["eod_first_red"], st_b4["top_high_vol"]),
        "brick_eod": bs["brick_eod"],
        "eod_first_red": bs["eod_first_red"],
        "top_high_vol": st_b4["top_high_vol"],
    }


def build_table(
    D: dict[str, Any],
    feats: dict[str, np.ndarray],
    *,
    cutoffs: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Flatten the `(T, S)` features onto `elig_base` rows: (symbol, date, V0 float32, TOPRED int8, pre_bse)."""
    elig = np.asarray(D["elig_base"], dtype=bool)
    ts, ss = np.nonzero(elig)
    dates96 = np.asarray(D["dates"], dtype="datetime64[D]")
    sym_arr = np.asarray(D["symbols"], dtype=object)
    v0 = np.asarray(feats["V0"], dtype=np.float64)[ts, ss].astype(np.float32)
    topred = np.asarray(feats["TOPRED"], dtype=bool)[ts, ss].astype(np.int8)
    tbl = pl.DataFrame({
        "symbol": pl.Series(sym_arr[ss], dtype=pl.String),
        "date": pl.Series(dates96[ts]).cast(pl.Date),
        "V0": v0,
        "TOPRED": topred,
    })
    if cutoffs is None:
        cutoffs = load_pre_bse_cutoffs()
    tbl = tbl.with_columns(pre_bse_flag(tbl, cutoffs=cutoffs).alias("pre_bse"))
    dmax = tbl["date"].max()
    assert dmax is not None and dmax <= MAX_ALLOWED_DATE, f"date cap violated: max date {dmax}"
    return tbl.sort(["symbol", "date"])


# ---------------------------------------------------------------------------
# 2. Heavy export
# ---------------------------------------------------------------------------

def build(out_path: Path | None = None) -> dict[str, Any]:
    t0 = time.time()
    D = _load_daily_matrices()
    df1455 = load_or_build_1455_table()
    hi1455, lo1455, px1455 = map_1455_onto_grid(
        df1455, D["dates"], D["symbols"], D["d2i"], D["s2i"],
    )
    del df1455
    gc.collect()
    print("[V1.1 B6] Computing EOD bricks / B4 states / V0 ...", flush=True)
    feats = compute_b6_features(D, hi1455, lo1455, px1455)
    del hi1455, lo1455, px1455
    gc.collect()
    tbl = build_table(D, feats)
    out = Path(out_path) if out_path is not None else DEFAULT_OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    tbl.write_parquet(out)
    meta = {
        "path": str(out),
        "n_rows": int(tbl.height),
        "n_topred": int(tbl["TOPRED"].sum()),
        "n_v0_finite": int(tbl["V0"].is_not_null().sum()),
        "n_rows_pre_bse": int(tbl["pre_bse"].sum()),
        "date_min": str(tbl["date"].min()),
        "date_max": str(tbl["date"].max()),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[V1.1 B6] wrote {tbl.height:,} rows -> {out} ({meta['elapsed_s']}s)", flush=True)
    return meta


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    m = build(a.out)
    print(f"[V1.1 B6] export done: {m}", flush=True)


if __name__ == "__main__":
    from tools.ops.heavy_lock import heavy_job

    with heavy_job("E072_V11_B6_export", session=os.environ.get("QUANT_SESSION"), job=os.environ.get("QUANT_JOB")):
        main()
