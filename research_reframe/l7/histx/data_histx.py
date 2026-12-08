"""Portable data loader for L7 HISTX (I061 + I057) via `common/paths.py` (`QUANT_DATA_ROOT`).

Strict guarantees:
- ZERO hardcoded Windows drive paths; every input resolves through `quant_root()`.
- NEVER loads `x_raw_2011_2021.npy` (8.2M x 89 feature matrix is never needed).
- Discovery span (`2013-2021`) loads `panel_2011_2021.parquet` from `2011-01-04` for a full
  2-year causal warm-up (`st_proxy`, `ipo_age_days`, `white_line_adj`, `low5_adj`, `amt20`,
  `vol20`) and asserts `max(date) <= 2021-12-31` on EVERY frame.
- Replication span (`2022-2024`) loads `panel_trunc_2024-12-31_*.parquet` and asserts
  `max(date) <= 2024-12-31` on EVERY frame.
"""
from __future__ import annotations

import datetime as dt
import gc
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from research_reframe.common.config import MAX_ALLOWED_DATE, assert_max_date_le_2024
from research_reframe.common.data import is_b_share_expr, is_bse_expr
from research_reframe.common.exec_v2 import (
    BSE_LAUNCH_DATE,
    build_exec_v2_aux_arrays,
    classify_board_sym,
)
from research_reframe.common.ledger import prepare_market
from research_reframe.common.paths import quant_root
from research_reframe.decision_v3 import compute_fees

HIST_MAX_DATE: dt.date = dt.date(2021, 12, 31)
HIST_START_WARMUP: dt.date = dt.date(2011, 1, 4)
HIST_BOOK_START: dt.date = dt.date(2012, 10, 1)
HIST_SCORE_START: dt.date = dt.date(2013, 1, 4)
REP_MAX_DATE: dt.date = dt.date(2024, 12, 31)


def resolve_histx_paths(data_root: Path | None = None) -> dict[str, Path]:
    """Resolve every HISTX input path strictly relative to `QUANT_DATA_ROOT`."""
    root = Path(data_root) if data_root is not None else quant_root()
    reframe = root / "research_reframe"
    cache_dir = reframe / "data" / "cache"

    panel_20_24: Path | None = None
    if cache_dir.exists():
        cands: list[tuple[float, Path]] = []
        for meta_p in sorted(cache_dir.glob("panel_trunc_2024-12-31_*.meta.json")):
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                if meta.get("schema_version") == "common_trunc_panel_v2_no_prebse":
                    pq = meta_p.with_name(meta_p.name.replace(".meta.json", ".parquet"))
                    if pq.exists():
                        cands.append((pq.stat().st_mtime, pq))
            except Exception:
                continue
        if cands:
            cands.sort(key=lambda x: -x[0])
            panel_20_24 = cands[0][1]
    if panel_20_24 is None:
        panel_20_24 = cache_dir / "panel_trunc_2024-12-31_2f47f427f8ef.parquet"

    return {
        "root": root,
        "prereg_histx": Path(__file__).resolve().parent / "PREREG_HISTX.md",
        "panel_11_21": reframe / "data" / "hist_oos" / "panel_2011_2021.parquet",
        "preds_13_21": reframe / "data" / "hist_oos" / "preds" / "L1_expanding_M_hist.parquet",
        "panel_20_24": panel_20_24,
        "preds_22_24": reframe / "l7" / "nnopt" / "results" / "preds" / "L1_expanding_M.parquet",
        "m5_vwap_13_19": reframe / "l7" / "rearview" / "results" / "m5_vwap_2013_2019.parquet",
        "m5_vwap_20_21": reframe / "l7" / "ind1" / "results" / "m5_vwap_2020_2021.parquet",
        "m5_vwap_22_24": reframe / "l7" / "ind1" / "results" / "open_auction_2022_2024.parquet",
        "i060b_flags": reframe / "l7" / "rearview" / "results" / "i060b_flags_2013_2024.parquet",
        "vwap_1455_opt": reframe / "l7" / "histx" / "cache" / "vwap_1455_2013_2024.parquet",
        "index_daily_dir": root / "cb_quant_db" / "data" / "parquet" / "index_daily" / "source=pytdxdata",
    }


def _add_causal_st_and_ipo(df: pl.DataFrame) -> pl.DataFrame:
    """Derive strictly causal `st_proxy`, `ipo_age_days`, and `ipo_pre_2020` on a panel starting at `2011-01-04`.

    Matches `l7/diag/data_loader.py` exact rule (Main board, >=1 exact +-5% limit close in [t-60, t-1]
    and max |ret1| <= 5.5% in [t-20, t-1]), using `day_id` over the full warm-up panel so 2013-Q1 has
    full 2-year warm-up and 2019 STAR IPO days 0-4 get proper `ipo_pre_2020=False`.
    """
    df = df.sort(["symbol", "date"])
    if "day_id" not in df.columns:
        dts = df.select("date").unique().sort("date").with_row_index("day_id")
        df = df.join(dts, on="date", how="left")
    else:
        # Ensure contiguous 0-based day_id on this panel
        dts = df.select("date").unique().sort("date").with_row_index("_did0")
        df = df.join(dts, on="date", how="left").drop("day_id").rename({"_did0": "day_id"})

    if "st_proxy" not in df.columns:
        ref_c = (
            pl.col("prev_close").cast(pl.Float64)
            * pl.col("factor").shift(1).over("symbol").cast(pl.Float64)
            / pl.col("factor").cast(pl.Float64)
        )
        board_expr = (
            pl.when(is_bse_expr("symbol"))
            .then(pl.lit("bse"))
            .when(pl.col("symbol").str.starts_with("688") | pl.col("symbol").str.starts_with("689"))
            .then(pl.lit("star"))
            .when(
                pl.col("symbol").str.starts_with("300")
                | pl.col("symbol").str.starts_with("301")
                | pl.col("symbol").str.starts_with("302")
            )
            .then(pl.lit("chinext"))
            .otherwise(pl.lit("main"))
        )
        lim5_up = (ref_c * 1.05 * 100.0 + 0.500000001).floor() / 100.0
        lim5_dn = (ref_c * 0.95 * 100.0 + 0.500000001).floor() / 100.0
        contig_prev = (pl.col("day_id") - pl.col("day_id").shift(1).over("symbol")) == 1
        ret1_c = (
            pl.col("ret1").cast(pl.Float64)
            if "ret1" in df.columns
            else (pl.col("close").cast(pl.Float64) / ref_c - 1.0)
        )
        hit_5pct = (
            (board_expr == "main")
            & contig_prev
            & (~pl.col("suspect_action").fill_null(True).cast(pl.Boolean))
            & ref_c.is_finite()
            & (ref_c > 0.0)
            & (
                ((pl.col("close").cast(pl.Float64) - lim5_up).abs() < 0.0051)
                | ((pl.col("close").cast(pl.Float64) - lim5_dn).abs() < 0.0051)
            )
            & (ret1_c.abs() <= 0.055)
        ).fill_null(False)
        df = (
            df.with_columns(
                board_expr.alias("_board"),
                hit_5pct.cast(pl.Int32).alias("_hit5"),
                ret1_c.abs().alias("_abs_r1"),
            )
            .with_columns(
                pl.col("_hit5").shift(1).rolling_sum(60, min_samples=1).over("symbol").alias("_hits5_60d"),
                pl.col("_abs_r1").shift(1).rolling_max(20, min_samples=1).over("symbol").alias("_max_r20"),
            )
            .with_columns(
                (
                    (pl.col("_board") == "main")
                    & (pl.col("_hits5_60d").fill_null(0) >= 1)
                    & (pl.col("_max_r20").fill_null(0.0) <= 0.055)
                ).alias("st_proxy")
            )
            .drop(["_board", "_hit5", "_abs_r1", "_hits5_60d", "_max_r20"])
        )

    if "ipo_age_days" not in df.columns or "ipo_pre_2020" not in df.columns:
        df = df.with_columns(pl.col("day_id").min().over("symbol").alias("_first_did")).with_columns(
            (pl.col("day_id") - pl.col("_first_did")).cast(pl.Float32).alias("ipo_age_days"),
            (pl.col("_first_did") == 0).alias("ipo_pre_2020"),
        ).drop("_first_did")

    return df


def _add_causal_p1_and_filter_features(df: pl.DataFrame) -> pl.DataFrame:
    """Compute strictly causal adjusted P1 indicators (`low5_adj`, `white_line_adj`, `S_p1a_adj`)
    and `amt20` / `vol20` tercile / `mcap_proxy` decile over the full warm-up panel.

    All P1 indicators use split/dividend-adjusted prices (`raw * factor`) computed strictly up to
    close of `t`. Zero-volume suspended rows carry forward prior tradable adjusted prices for the
    EMA so suspensions do not inject NaNs or fake flat-line drops into `white_line_adj`.
    """
    df = df.sort(["symbol", "date"])
    c_adj_raw = pl.col("close").cast(pl.Float64) * pl.col("factor").cast(pl.Float64)
    l_adj_raw = pl.col("low").cast(pl.Float64) * pl.col("factor").cast(pl.Float64)
    trad = (pl.col("amount").cast(pl.Float64) > 0.0) & c_adj_raw.is_finite() & l_adj_raw.is_finite()

    df = (
        df.with_columns(
            pl.when(trad).then(c_adj_raw).otherwise(None).forward_fill().over("symbol").alias("_c_adj_ff"),
            pl.when(trad).then(l_adj_raw).otherwise(None).forward_fill().over("symbol").alias("_l_adj_ff"),
            pl.col("amount").cast(pl.Float64).rolling_mean(20, min_samples=1).over("symbol").alias("amt20_causal"),
        )
        .with_columns(
            pl.col("_l_adj_ff").rolling_min(5, min_samples=1).over("symbol").alias("low5_adj"),
            pl.col("_c_adj_ff").ewm_mean(span=10, adjust=False, min_samples=1).over("symbol").alias("_ema10"),
        )
        .with_columns(
            pl.col("_ema10").ewm_mean(span=10, adjust=False, min_samples=1).over("symbol").alias("white_line_adj"),
        )
        .with_columns(
            pl.min_horizontal("low5_adj", "white_line_adj").alias("S_p1a_adj"),
        )
        .drop(["_c_adj_ff", "_l_adj_ff", "_ema10"])
    )
    return df


def build_signals_and_sg_map(
    pred_df: pl.DataFrame,
    panel_w: pl.DataFrame,
    sid: dict[str, int],
) -> tuple[dict[pd.Timestamp, list[int]], dict[pd.Timestamp, dict[int, int]], dict[dt.date, set[int]]]:
    """Build daily ranked `signals` dict, causal `sg_map`, and scored `eligible_by_date` set."""
    p_clean = (
        pred_df.filter(pl.col("prediction").is_finite() & pl.col("symbol").is_in(list(sid.keys())))
        .with_columns(pl.col("date").cast(pl.Date))
        .sort(["date", "prediction", "symbol"], descending=[False, True, False])
    )
    signals: dict[pd.Timestamp, list[int]] = {}
    elig_by_date: dict[dt.date, set[int]] = {}
    for g in p_clean.partition_by("date", maintain_order=True):
        d_val = g["date"][0]
        s_list = [sid[s] for s in g["symbol"].to_list()]
        signals[pd.Timestamp(d_val)] = s_list
        elig_by_date[d_val] = set(s_list)

    sg_df = panel_w.select("date", "symbol", "size_group").filter(pl.col("size_group").is_not_null())
    sg_map: dict[pd.Timestamp, dict[int, int]] = {}
    for g in sg_df.partition_by("date", maintain_order=True):
        ts = pd.Timestamp(g["date"][0]).normalize()
        sg_map[ts] = {sid[s]: int(v) for s, v in zip(g["symbol"].to_list(), g["size_group"].to_list()) if s in sid}

    return signals, sg_map, elig_by_date


def _load_m5_vwap(paths: dict[str, Path], span: str, max_date: dt.date) -> pl.DataFrame | None:
    parts: list[pl.DataFrame] = []
    keys = ("m5_vwap_13_19", "m5_vwap_20_21") if span == "discovery" else ("m5_vwap_22_24",)
    for k in keys:
        p = paths[k]
        if p.exists():
            d = (
                pl.scan_parquet(p)
                .select(
                    pl.col("date").cast(pl.Date),
                    pl.col("symbol").cast(pl.Utf8),
                    pl.col("m5_vwap").cast(pl.Float64),
                )
                .filter((pl.col("date") <= pl.lit(max_date)) & pl.col("m5_vwap").is_finite())
                .collect(engine="streaming")
            )
            assert_max_date_le_2024(d, f"m5_vwap:{k}", "date", max_date=max_date)
            parts.append(d)
    if not parts:
        return None
    return pl.concat(parts, how="vertical").unique(subset=["date", "symbol"], keep="last")


def load_histx_span(
    span: str,
    paths: dict[str, Path],
    *,
    include_secondaries_aux: bool = True,
) -> dict[str, Any]:
    """Load one complete span (`'discovery'` 2013-2021 or `'replication'` 2022-2024) with warm-up.

    Strictly asserts `max(date) <= 2021-12-31` for `'discovery'` and `<= 2024-12-31` for `'replication'`.
    Never touches `x_raw_2011_2021.npy`.
    """
    if span not in ("discovery", "replication"):
        raise ValueError(f"Unknown span: {span!r}")

    if span == "discovery":
        max_date = HIST_MAX_DATE
        panel_path = paths["panel_11_21"]
        pred_path = paths["preds_13_21"]
        work_start = dt.date(2012, 9, 1)  # keeps >= 20d buffer before 2012-10-01 / 2013-01-04
    else:
        max_date = REP_MAX_DATE
        panel_path = paths["panel_20_24"]
        pred_path = paths["preds_22_24"]
        work_start = dt.date(2021, 11, 1)

    assert panel_path.exists(), f"Missing panel: {panel_path}"
    assert pred_path.exists(), f"Missing predictions: {pred_path}"

    base_cols = [
        "symbol", "date", "open", "high", "low", "close", "amount",
        "prev_close", "factor", "vol20", "size_proxy", "size_group", "suspect_action",
    ]
    sc = pl.scan_parquet(panel_path).collect_schema().names()
    opt_cols = [c for c in ("ret1", "day_id", "st_proxy", "ipo_age_days", "ipo_pre_2020") if c in sc]
    sel_cols = list(dict.fromkeys(base_cols + opt_cols))

    pf = (
        pl.scan_parquet(panel_path)
        .select(sel_cols)
        .with_columns(pl.col("date").cast(pl.Date))
        .filter(
            (pl.col("date") <= pl.lit(max_date))
            & (~is_b_share_expr("symbol"))
            & (~(is_bse_expr("symbol") & (pl.col("date") < pl.lit(BSE_LAUNCH_DATE))))
        )
        .collect(engine="streaming")
    )
    assert_max_date_le_2024(pf, f"histx_panel_{span}", "date", max_date=max_date)
    if span == "discovery":
        assert pf["date"].max() <= HIST_MAX_DATE, f"Discovery panel exceeded {HIST_MAX_DATE}"
        assert pf["date"].min() <= dt.date(2011, 1, 10), f"Warm-up must start 2011-01-04, got {pf['date'].min()}"

    # Derive causal ST proxy, IPO age, and adjusted P1 indicators over FULL warm-up panel
    pf = _add_causal_st_and_ipo(pf)
    pf = _add_causal_p1_and_filter_features(pf)

    # Trim to work window after 2-year warm-up to keep RAM slim (~1.5-2.0 GiB on Colab 12.7 GB)
    pw = pf.filter(pl.col("date") >= pl.lit(work_start))
    del pf
    gc.collect()

    # Load predictions strictly <= max_date
    pred = (
        pl.scan_parquet(pred_path)
        .select(pl.col("symbol").cast(pl.Utf8), pl.col("date").cast(pl.Date), pl.col("prediction").cast(pl.Float64))
        .filter(pl.col("date") <= pl.lit(max_date))
        .collect(engine="streaming")
    )
    assert_max_date_le_2024(pred, f"histx_preds_{span}", "date", max_date=max_date)
    if span == "discovery":
        assert pred["date"].max() <= HIST_MAX_DATE

    prepared = prepare_market(pw)
    dates, sid, arrays = prepared
    signals, sg_map, elig_by_date = build_signals_and_sg_map(pred, pw, sid)
    auc_df = _load_m5_vwap(paths, span, max_date)
    aux = build_exec_v2_aux_arrays(pw, dates, sid, auc_df=auc_df)
    del auc_df

    # Attach HISTX-specific aligned (T, S) arrays to `aux`
    did = {d.date(): idx for idx, d in enumerate(dates)}
    di = np.array([did[d] for d in pw["date"].to_list()], dtype=np.int32)
    si = np.array([sid[s] for s in pw["symbol"].to_list()], dtype=np.int32)
    shape = (len(dates), len(sid))

    s_p1a_arr = np.full(shape, np.nan, dtype=np.float64)
    s_p1a_arr[di, si] = pw["S_p1a_adj"].to_numpy()
    aux["S_p1a_adj"] = s_p1a_arr

    amt20_arr = np.full(shape, np.nan, dtype=np.float32)
    amt20_arr[di, si] = pw["amt20_causal"].to_numpy().astype(np.float32, copy=False)
    aux["amt20_causal"] = amt20_arr

    # Eligible-universe causal amt20 decile (0..9), quintile (0..4), vol20 tercile (0..2), mcap_proxy decile (0..9)
    elig_amt_dec = np.full(shape, -1, dtype=np.int8)
    elig_amt_q5 = np.full(shape, -1, dtype=np.int8)
    vol_terc = np.full(shape, -1, dtype=np.int8)
    mcap_dec = np.full(shape, -1, dtype=np.int8)

    for t_idx, d_ts in enumerate(dates):
        d_dt = d_ts.date()
        es = elig_by_date.get(d_dt)
        if not es:
            continue
        e_arr = np.fromiter(es, dtype=np.int32)
        # Eligible amt20 ranks (strictly within scored eligible universe on day t)
        av = amt20_arr[t_idx, e_arr]
        ok_a = np.isfinite(av) & (av > 0.0)
        if ok_a.sum() >= 10:
            s_ok = e_arr[ok_a]
            v_ok = av[ok_a]
            order = np.argsort(v_ok, kind="mergesort")
            ranks = np.empty(len(v_ok), dtype=np.float64)
            ranks[order] = np.arange(len(v_ok), dtype=np.float64) / float(len(v_ok))
            elig_amt_dec[t_idx, s_ok] = np.clip((ranks * 10.0).astype(np.int8), 0, 9)
            elig_amt_q5[t_idx, s_ok] = np.clip((ranks * 5.0).astype(np.int8), 0, 4)

        vv = arrays["vol20"][t_idx, e_arr]
        ok_v = np.isfinite(vv) & (vv > 0.0)
        if ok_v.sum() >= 6:
            s_ok = e_arr[ok_v]
            v_ok = vv[ok_v]
            order = np.argsort(v_ok, kind="mergesort")
            ranks = np.empty(len(v_ok), dtype=np.float64)
            ranks[order] = np.arange(len(v_ok), dtype=np.float64) / float(len(v_ok))
            vol_terc[t_idx, s_ok] = np.clip((ranks * 3.0).astype(np.int8), 0, 2)

        mv = arrays["size_proxy"][t_idx, e_arr]
        ok_m = np.isfinite(mv) & (mv > 0.0)
        if ok_m.sum() >= 10:
            s_ok = e_arr[ok_m]
            v_ok = mv[ok_m]
            order = np.argsort(v_ok, kind="mergesort")
            ranks = np.empty(len(v_ok), dtype=np.float64)
            ranks[order] = np.arange(len(v_ok), dtype=np.float64) / float(len(v_ok))
            mcap_dec[t_idx, s_ok] = np.clip((ranks * 10.0).astype(np.int8), 0, 9)

    aux["elig_amt_decile"] = elig_amt_dec
    aux["elig_amt_quintile"] = elig_amt_q5
    aux["vol20_tercile"] = vol_terc
    aux["mcap_proxy_decile"] = mcap_dec

    if include_secondaries_aux:
        # Optional frozen REARVIEW C_b_QuietPullbackJ13 flag (no new parameters!)
        cb_arr = np.zeros(shape, dtype=np.uint8)
        if paths["i060b_flags"].exists():
            fl = (
                pl.scan_parquet(paths["i060b_flags"])
                .select(pl.col("date").cast(pl.Date), pl.col("symbol").cast(pl.Utf8), pl.col("i060b_C").fill_null(False))
                .filter((pl.col("date") >= pl.lit(work_start)) & (pl.col("date") <= pl.lit(max_date)))
                .collect(engine="streaming")
            )
            assert_max_date_le_2024(fl, f"i060b_flags_{span}", "date", max_date=max_date)
            for d_v, s_v, c_v in zip(fl["date"].to_list(), fl["symbol"].to_list(), fl["i060b_C"].to_list()):
                if c_v and d_v in did and s_v in sid:
                    cb_arr[did[d_v], sid[s_v]] = 1
        aux["cb_quiet_pullback_j13"] = cb_arr

        # Optional 14:55 close & 14:55-15:00 VWAP cache
        if paths["vwap_1455_opt"].exists():
            v14 = (
                pl.scan_parquet(paths["vwap_1455_opt"])
                .with_columns(pl.col("date").cast(pl.Date))
                .filter((pl.col("date") >= pl.lit(work_start)) & (pl.col("date") <= pl.lit(max_date)))
                .collect(engine="streaming")
            )
            assert_max_date_le_2024(v14, f"vwap_1455_{span}", "date", max_date=max_date)
            px1455 = np.full(shape, np.nan, dtype=np.float64)
            vw1455 = np.full(shape, np.nan, dtype=np.float64)
            for d_v, s_v, p_v, w_v in zip(
                v14["date"].to_list(), v14["symbol"].to_list(),
                v14["px_1455"].to_list(), v14["vwap_1455_1500"].to_list(),
            ):
                if d_v in did and s_v in sid:
                    px1455[did[d_v], sid[s_v]] = float(p_v) if p_v is not None else np.nan
                    vw1455[did[d_v], sid[s_v]] = float(w_v) if w_v is not None else np.nan
            aux["px_1455"] = px1455
            aux["vwap_1455_1500"] = vw1455

    del pw, pred
    gc.collect()

    return {
        "span": span,
        "max_date": max_date,
        "prepared": prepared,
        "signals": signals,
        "sg_map": sg_map,
        "elig_by_date": elig_by_date,
        "aux": aux,
        "pred_min_date": min(signals).date(),
        "pred_max_date": max(signals).date(),
    }


def build_span_benchmarks(
    prepared: tuple[pd.DatetimeIndex, dict[str, int], dict[str, np.ndarray]],
    aux: dict[str, np.ndarray],
    elig_by_date: dict[dt.date, set[int]],
    paths: dict[str, Path],
    eval_dates: list[dt.date],
    *,
    max_date: dt.date,
) -> dict[str, pd.Series]:
    """Build daily benchmark & factor return series aligned on `eval_dates`:
    - `EW_Universe_Net`: equal-weight tradable universe rebalanced every 5d with EXEC_v2 fee drag.
    - `EW_MicroCap_Q1_Net`: bottom quintile of `size_proxy` (`mcap_proxy_decile in {0, 1}`) with fee drag.
    - `Vol_Low_Minus_High`: low-vol20 tercile (T0) minus high-vol20 tercile (T2) daily open-to-open spread.
    - `CSI300`, `CSI500`, `CSI1000`: price index c2c returns strictly `<= max_date`.
    """
    dates, sid, a = prepared
    did = {d.date(): i for i, d in enumerate(dates)}
    c_adj = a["close"].astype(np.float64) * a["factor"].astype(np.float64)
    o_adj = a["open"].astype(np.float64) * a["factor"].astype(np.float64)
    amt = a["amount"]
    vol_t = aux["vol20_tercile"]
    mc_d = aux["mcap_proxy_decile"]

    ew_u = np.full(len(eval_dates), np.nan, dtype=np.float64)
    ew_mc = np.full(len(eval_dates), np.nan, dtype=np.float64)
    vol_sp = np.full(len(eval_dates), np.nan, dtype=np.float64)

    for k, d_dt in enumerate(eval_dates):
        idx = did.get(d_dt)
        if idx is None or idx <= 0:
            continue
        prev_idx = idx - 1
        es = elig_by_date.get(dates[prev_idx].date())
        if not es:
            continue
        e_arr = np.fromiter(es, dtype=np.int32)
        c0 = c_adj[prev_idx, e_arr]
        c1 = c_adj[idx, e_arr]
        ok = np.isfinite(c0) & (c0 > 0.0) & np.isfinite(c1) & (c1 > 0.0) & (amt[idx, e_arr] > 0.0)
        if ok.sum() < 20:
            continue
        s_ok = e_arr[ok]
        ret = np.clip(c1[ok] / c0[ok] - 1.0, -0.35, 0.35)
        # Approximate steady-state 5d EW turnover fee drag (~0.78%/yr EW universe, ~2.26%/yr MicroCap Q1 per E048)
        ew_u[k] = float(np.mean(ret)) - 0.0078 / 242.0
        mc_m = (mc_d[prev_idx, s_ok] == 0) | (mc_d[prev_idx, s_ok] == 1)
        if mc_m.sum() >= 10:
            ew_mc[k] = float(np.mean(ret[mc_m])) - 0.0226 / 242.0
        vt0 = vol_t[prev_idx, s_ok] == 0
        vt2 = vol_t[prev_idx, s_ok] == 2
        if vt0.sum() >= 10 and vt2.sum() >= 10:
            vol_sp[k] = float(np.mean(ret[vt0]) - np.mean(ret[vt2]))

    out: dict[str, pd.Series] = {
        "EW_Universe_Net": pd.Series(ew_u, index=eval_dates),
        "EW_MicroCap_Q1_Net": pd.Series(ew_mc, index=eval_dates),
        "MicroCap_Minus_Univ": pd.Series(ew_mc - ew_u, index=eval_dates),
        "Vol_Low_Minus_High": pd.Series(vol_sp, index=eval_dates),
    }

    idx_dir = paths["index_daily_dir"]
    if idx_dir.exists():
        files = [
            f for f in sorted(idx_dir.rglob("*.parquet"))
            if not any(part.startswith("year=") and int(part.split("=", 1)[1]) > max_date.year for part in f.parts if part.startswith("year=") and part.split("=", 1)[1].isdigit())
        ]
        sym_map = {"sh000300": "CSI300", "sh000905": "CSI500", "sh000852": "CSI1000"}
        parts = []
        for f in files:
            sc_f = pl.scan_parquet(f).collect_schema().names()
            dcol = "trading_date" if "trading_date" in sc_f else "date"
            df_i = (
                pl.scan_parquet(f)
                .filter(pl.col("symbol").is_in(list(sym_map.keys())))
                .select(pl.col("symbol").cast(pl.Utf8), pl.col(dcol).cast(pl.Date).alias("date"), pl.col("close").cast(pl.Float64))
                .filter(pl.col("date") <= pl.lit(max_date))
                .collect(engine="streaming")
            )
            if len(df_i) > 0:
                parts.append(df_i)
        if parts:
            all_i = pl.concat(parts, how="vertical").unique(subset=["symbol", "date"], keep="last").sort(["symbol", "date"])
            assert_max_date_le_2024(all_i, "histx_index_daily", "date", max_date=max_date)
            for sym, nm in sym_map.items():
                sub = all_i.filter(pl.col("symbol") == sym).sort("date").with_columns(
                    (pl.col("close") / pl.col("close").shift(1) - 1.0).alias("ret_c2c")
                ).to_pandas()
                if len(sub) > 0:
                    sub["date"] = pd.to_datetime(sub["date"]).dt.date
                    rmap = dict(zip(sub["date"], sub["ret_c2c"].fillna(0.0)))
                    out[nm] = pd.Series([rmap.get(d, np.nan) for d in eval_dates], index=eval_dates)
    return out
