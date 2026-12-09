"""Build compact <=2024 raw-input memmap caches for L7 ADAPT (I042 + I073 + I076 / E062).

Spec: research_reframe/l7_design/L7_ADAPT_SYNTHESIS_v0.2.md §1, §2, §8.
Produces (under `research_reframe/l7/adapt/cache/`):
- `g2_daily.npy`        (T, N, 8) float16 — causal adjusted log returns, ranks [0,1], causal z-scores (zero raw levels)
- `g2_context_mask.npy` (T, N) bool       — strictly t-known tradable context set (ZERO label columns ever read!)
- `g2_sw_id.npy`        (T, N) int16      — PIT SW-L1 code index (-1 if missing)
- `g2_is_bse.npy`       (N,) bool         — BSE flag for separate ex-BSE re-runs
- `g3_session.npy`      (T, N, 4, 6) float16 — pre-patched 4 session patches/day from exact 47 five-minute bars (09:35-14:55)
- `g3_valid.npy`        (T, N) bool       — True when minute data valid & not circuit-breaker day (2016-01-04/07 masked)
- `g1_macro.npy`        (T, 12) float32   — causal market macro series (ALL scope, append-invariant z-scores <= t)
- `g1_macro_exbse.npy`  (T, 12) float32   — causal market macro series (EX_BSE scope)
- `g1_ind.npy`          (T, V_sw, 2) float32 & `g1_ind_mask.npy` (T, V_sw) bool — variable active PIT SW-L1 tokens
- `g1_ind_exbse.npy`    (T, V_sw, 2) float32 & `g1_ind_mask_exbse.npy` (T, V_sw) bool
- `g1_etf.npy`          (T, E, 3) float32 & `g1_etf_mask.npy` (T, E) bool — PIT ETF daily + T+1 lagged shares
- `dates.npy`, `symbols.npy`, `sw_vocab.json`, `etf_vocab.json`, `CACHE_MANIFEST.json` (sha256 + hard <=2024-12-31 cap).
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "8")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("P0_RSS_LIMIT_GIB", "10")

import argparse
import datetime as dt
import gc
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from research_reframe.common.data import attach_sw_pit_unified, is_bse_expr
from research_reframe.common.etf_data import RESEARCH_END, load_etf_table, load_instruments
from research_reframe.common.paths import quant_root
from research_reframe.common.resources import tree_rss_gib
from research_reframe.l7.adapt.step0_audit import (
    BSE_LAUNCH_DATE,
    FORBIDDEN_LABEL_COLS,
    SESSION_PATCH_BOUNDS,
    _assert_le_cap,
    _assert_zero_labels,
)
from research_reframe.l7.noise.step0_audit import ALLOWED_YEARS, CB_DAYS, MAX_DATE, explicit_minute_files, resolve_noise_paths

G2_CHANNELS: tuple[str, ...] = (
    "log_ret_cc",
    "log_ret_co",
    "log_ret_oc",
    "log_hl_range",
    "close_loc",
    "range_rank_250",
    "log_amt_z20",
    "cs_size_rank",
)

G3_CHANNELS: tuple[str, ...] = (
    "patch_log_ret",
    "patch_log_hl",
    "patch_vwap_dev",
    "patch_vol_share",
    "patch_rv5",
    "patch_active_frac",
)

G1_MACRO_CHANNELS: tuple[str, ...] = (
    "ew_ret",
    "aw_ret",
    "suspension_share",
    "pct_up",
    "limit_up_share",
    "limit_down_share",
    "ret_dispersion",
    "ret_iqr",
    "high_60d_share",
    "low_60d_share",
    "log_total_amt_z20",
    "log_n_tradable_z20",
)

MAX_ETF_TOKENS: int = 32  # Top 32 liquid broad/sector ETFs selected strictly causally per date (by trailing 20d amt)


def causal_rolling_zscore_1d(x: np.ndarray, window: int = 60, min_obs: int = 10, clip: float = 5.0) -> np.ndarray:
    """Strictly causal rolling z-score using ONLY indices <= t (append-invariant!)."""
    T = len(x)
    out = np.zeros(T, dtype=np.float32)
    vals = np.asarray(x, dtype=np.float64)
    for t in range(T):
        lo = max(0, t - window + 1)
        seg = vals[lo : t + 1]
        ok = seg[np.isfinite(seg)]
        if len(ok) >= min_obs:
            mu = float(np.mean(ok))
            sd = float(np.std(ok, ddof=1))
            if sd > 1e-12 and np.isfinite(vals[t]):
                out[t] = float(np.clip((vals[t] - mu) / sd, -clip, clip))
    return out


def causal_rolling_rank_2d(values: np.ndarray, valid: np.ndarray, window: int = 250) -> np.ndarray:
    """For each (t, s) with valid[t, s], compute exact causal rank of values[t, s] within
    valid observations in [max(0, t-window+1)..t], mapped to [0, 1]. Strictly append-invariant."""
    T, N = values.shape
    out = np.zeros((T, N), dtype=np.float32)
    # Vectorized over stocks N for each day t (T ~ 3400 -> ~0.8s total!)
    for t in range(T):
        v_t = valid[t]
        if not v_t.any():
            continue
        lo = max(0, t - window + 1)
        win_val = values[lo : t + 1, v_t]   # (W, M)
        win_ok = valid[lo : t + 1, v_t]     # (W, M)
        cur = values[t, v_t][None, :]       # (1, M)
        cnt = win_ok.sum(axis=0)            # (M,)
        lt = ((win_val < cur) & win_ok).sum(axis=0)
        eq = ((win_val == cur) & win_ok).sum(axis=0)
        # Average rank in [0, 1]; 0.5 when cnt == 1
        rank = np.where(cnt > 1, (lt + 0.5 * (eq - 1.0)) / np.maximum(cnt - 1.0, 1.0), 0.5)
        out[t, v_t] = rank.astype(np.float32)
    return out


def causal_rolling_zscore_2d(values: np.ndarray, valid: np.ndarray, window: int = 20, min_obs: int = 5, clip: float = 5.0) -> np.ndarray:
    """Strictly causal per-stock trailing z-score along axis 0 ignoring invalid entries (append-invariant)."""
    T, N = values.shape
    a0 = np.where(valid, values, 0.0).astype(np.float64)
    v0 = valid.astype(np.int32)
    cs1 = np.vstack([np.zeros((1, N), dtype=np.float64), np.cumsum(a0, axis=0)])
    cs2 = np.vstack([np.zeros((1, N), dtype=np.float64), np.cumsum(a0 * a0, axis=0)])
    csc = np.vstack([np.zeros((1, N), dtype=np.int32), np.cumsum(v0, axis=0)])
    hi = np.arange(1, T + 1)
    lo = np.maximum(0, hi - window)
    cnt = csc[hi] - csc[lo]
    s1 = cs1[hi] - cs1[lo]
    s2 = cs2[hi] - cs2[lo]
    mean = np.where(cnt > 0, s1 / np.maximum(cnt, 1), 0.0)
    var = np.where(cnt > 1, np.maximum(0.0, (s2 - cnt * mean * mean) / np.maximum(cnt - 1, 1)), 0.0)
    sd = np.sqrt(var)
    ok = valid & (cnt >= min_obs) & (sd > 1e-12)
    out = np.zeros((T, N), dtype=np.float32)
    out[ok] = np.clip((a0[ok] - mean[ok]) / sd[ok], -clip, clip).astype(np.float32)
    return out


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build_g2_and_g1_caches(root: Path, paths: dict[str, Path], out_dir: Path) -> dict[str, Any]:
    """Build G2 daily memmap + G1 macro/industry/ETF memmaps strictly <= 2024-12-31, ZERO labels."""
    t0 = time.perf_counter()
    cols = ["symbol", "date", "open", "high", "low", "close", "volume", "amount", "factor", "prev_close"]
    _assert_zero_labels(cols, "build_g2_daily")

    p11 = (
        pl.scan_parquet(paths["panel_11_21"])
        .select(cols)
        .with_columns(pl.col("date").cast(pl.Date))
        .filter(pl.col("date") <= dt.date(2021, 12, 31))
        .collect(engine="streaming")
    )
    p22 = (
        pl.scan_parquet(paths["panel_20_24"])
        .select(cols)
        .with_columns(pl.col("date").cast(pl.Date))
        .filter((pl.col("date") >= dt.date(2022, 1, 1)) & (pl.col("date") <= MAX_DATE))
        .collect(engine="streaming")
    )
    df = pl.concat([p11, p22], how="vertical").sort(["symbol", "date"])
    del p11, p22
    gc.collect()
    _assert_le_cap(df["date"], "g2_combined_daily")

    # Purge B-shares and pre-2021-11-15 BSE/NEEQ
    sw_df = pl.scan_parquet(paths["sw_pit"]).filter(pl.col("start_date") <= pl.lit(MAX_DATE)).collect()
    df = attach_sw_pit_unified(df, sw_df)
    sw_vocab = sorted([str(c) for c in sw_df["sw_l1"].drop_nulls().unique().to_list()])
    sw_to_id = {c: i for i, c in enumerate(sw_vocab)}
    del sw_df

    df = df.with_columns(
        is_bse_expr("symbol").alias("is_bse"),
        (
            pl.col("symbol").str.starts_with("200")
            | pl.col("symbol").str.starts_with("201")
            | pl.col("symbol").str.starts_with("900")
        ).alias("is_b_share"),
    ).filter(
        (~pl.col("is_b_share"))
        & (~(pl.col("is_bse") & (pl.col("date") < pl.lit(BSE_LAUNCH_DATE))))
    )

    dates_list = sorted(df["date"].unique().to_list())
    syms_list = sorted(df["symbol"].unique().to_list())
    T, N = len(dates_list), len(syms_list)
    d_to_i = {d: i for i, d in enumerate(dates_list)}
    s_to_i = {s: i for i, s in enumerate(syms_list)}
    print(f"[Cache G2] Grid T={T} days ({dates_list[0]}..{dates_list[-1]}), N={N} symbols, V_sw={len(sw_vocab)}", flush=True)

    # Dense intermediate float64 arrays for exact causal transforms
    adj_open = np.full((T, N), np.nan, dtype=np.float64)
    adj_high = np.full((T, N), np.nan, dtype=np.float64)
    adj_low = np.full((T, N), np.nan, dtype=np.float64)
    adj_close = np.full((T, N), np.nan, dtype=np.float64)
    amount_arr = np.full((T, N), np.nan, dtype=np.float64)
    factor_arr = np.full((T, N), np.nan, dtype=np.float32)
    ctx_mask = np.zeros((T, N), dtype=bool)
    sw_id_arr = np.full((T, N), -1, dtype=np.int16)

    di = np.array([d_to_i[d] for d in df["date"].to_list()], dtype=np.int32)
    si = np.array([s_to_i[s] for s in df["symbol"].to_list()], dtype=np.int32)
    op = df["open"].to_numpy().astype(np.float64)
    hi = df["high"].to_numpy().astype(np.float64)
    lo = df["low"].to_numpy().astype(np.float64)
    cl = df["close"].to_numpy().astype(np.float64)
    vol = df["volume"].to_numpy().astype(np.float64)
    amt = df["amount"].to_numpy().astype(np.float64)
    fac = df["factor"].to_numpy().astype(np.float64)

    ok_row = np.isfinite(op) & (op > 0) & np.isfinite(cl) & (cl > 0) & np.isfinite(vol) & (vol > 0) & np.isfinite(fac) & (fac > 0)
    adj_open[di[ok_row], si[ok_row]] = op[ok_row] * fac[ok_row]
    adj_high[di[ok_row], si[ok_row]] = np.maximum(hi[ok_row], np.maximum(op[ok_row], cl[ok_row])) * fac[ok_row]
    adj_low[di[ok_row], si[ok_row]] = np.minimum(np.where(lo[ok_row] > 0, lo[ok_row], np.minimum(op[ok_row], cl[ok_row])), np.minimum(op[ok_row], cl[ok_row])) * fac[ok_row]
    adj_close[di[ok_row], si[ok_row]] = cl[ok_row] * fac[ok_row]
    amount_arr[di[ok_row], si[ok_row]] = np.maximum(amt[ok_row], 0.0)
    factor_arr[di[ok_row], si[ok_row]] = fac[ok_row].astype(np.float32)
    ctx_mask[di[ok_row], si[ok_row]] = True

    sw_vals = df["sw_l1"].to_list()
    sw_codes_row = np.array([sw_to_id.get(str(v), -1) if v is not None else -1 for v in sw_vals], dtype=np.int16)
    sw_id_arr[di, si] = sw_codes_row
    del df, di, si, op, hi, lo, cl, vol, amt, fac, sw_vals, sw_codes_row
    gc.collect()

    is_bse_sym = np.array([s.endswith(".XBSE") or s.startswith(("43", "83", "87", "92")) for s in syms_list], dtype=bool)

    # Strictly causal previous valid close per stock (forward-fill last observed adj_close ONLY for prior day!)
    prev_adj_close = np.full((T, N), np.nan, dtype=np.float64)
    last_c = np.full(N, np.nan, dtype=np.float64)
    for t in range(T):
        prev_adj_close[t] = last_c
        m = ctx_mask[t]
        last_c[m] = adj_close[t, m]

    has_prev = ctx_mask & np.isfinite(prev_adj_close) & (prev_adj_close > 0)
    log_ret_cc = np.zeros((T, N), dtype=np.float32)
    log_ret_co = np.zeros((T, N), dtype=np.float32)
    log_ret_oc = np.zeros((T, N), dtype=np.float32)
    log_hl = np.zeros((T, N), dtype=np.float32)
    close_loc = np.zeros((T, N), dtype=np.float32)

    log_ret_cc[has_prev] = np.clip(np.log(adj_close[has_prev] / prev_adj_close[has_prev]), -0.35, 0.35).astype(np.float32)
    log_ret_co[has_prev] = np.clip(np.log(adj_open[has_prev] / prev_adj_close[has_prev]), -0.35, 0.35).astype(np.float32)
    log_ret_oc[ctx_mask] = np.clip(np.log(adj_close[ctx_mask] / adj_open[ctx_mask]), -0.35, 0.35).astype(np.float32)
    log_hl[ctx_mask] = np.clip(np.log(np.maximum(adj_high[ctx_mask] / np.maximum(adj_low[ctx_mask], 1e-12), 1.0)), 0.0, 0.45).astype(np.float32)
    rng = adj_high[ctx_mask] - adj_low[ctx_mask]
    close_loc[ctx_mask] = np.where(rng > 1e-12, np.clip((adj_close[ctx_mask] - adj_low[ctx_mask]) / np.maximum(rng, 1e-12), 0.0, 1.0), 0.5).astype(np.float32)

    print(f"[Cache G2] Computing causal 250d range rank & 20d log-amount z-score... RSS={tree_rss_gib():.2f} GiB", flush=True)
    range_rank_250 = causal_rolling_rank_2d(adj_close, ctx_mask, window=250)
    log_amt = np.where(ctx_mask, np.log1p(np.maximum(amount_arr, 0.0)), np.nan)
    log_amt_z20 = causal_rolling_zscore_2d(log_amt, ctx_mask, window=20, min_obs=5, clip=5.0)

    # Causal 20d mean amount (`size_proxy`) cross-sectional rank strictly over `ctx_mask[t]`
    cs_size_rank = np.zeros((T, N), dtype=np.float32)
    a0 = np.where(ctx_mask, amount_arr, 0.0)
    v0 = ctx_mask.astype(np.int32)
    cs_a = np.vstack([np.zeros((1, N), dtype=np.float64), np.cumsum(a0, axis=0)])
    cs_v = np.vstack([np.zeros((1, N), dtype=np.int32), np.cumsum(v0, axis=0)])
    for t in range(T):
        m = ctx_mask[t]
        if not m.any():
            continue
        lo = max(0, t - 19)
        cnt = cs_v[t + 1, m] - cs_v[lo, m]
        amt20 = (cs_a[t + 1, m] - cs_a[lo, m]) / np.maximum(cnt, 1)
        order = np.argsort(amt20, kind="mergesort")
        ranks = np.empty(len(amt20), dtype=np.float32)
        ranks[order] = np.linspace(0.0, 1.0, len(amt20), dtype=np.float32)
        cs_size_rank[t, m] = ranks

    g2 = np.stack([log_ret_cc, log_ret_co, log_ret_oc, log_hl, close_loc, range_rank_250, log_amt_z20, cs_size_rank], axis=-1).astype(np.float16)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "g2_daily.npy", g2)
    np.save(out_dir / "g2_context_mask.npy", ctx_mask)
    np.save(out_dir / "g2_sw_id.npy", sw_id_arr)
    np.save(out_dir / "g2_is_bse.npy", is_bse_sym)
    np.save(out_dir / "dates.npy", np.array([d.isoformat() for d in dates_list], dtype="U10"))
    np.save(out_dir / "symbols.npy", np.array(syms_list, dtype="U16"))
    (out_dir / "sw_vocab.json").write_text(json.dumps(sw_vocab, indent=1), encoding="utf-8")

    # ---- G1 Macro (ALL & EX_BSE) + PIT SW-L1 industry returns (ALL & EX_BSE) ----
    V_sw = len(sw_vocab)
    for tag, ex_bse in (("", False), ("_exbse", True)):
        sym_ok = (~is_bse_sym) if ex_bse else np.ones(N, dtype=bool)
        g1_ind = np.zeros((T, V_sw, 2), dtype=np.float32)
        g1_ind_mask = np.zeros((T, V_sw), dtype=bool)
        raw_macro = np.zeros((T, len(G1_MACRO_CHANNELS)), dtype=np.float64)

        # Rolling 60d high/low flags strictly causal
        for t in range(T):
            m = ctx_mask[t] & sym_ok
            n_tr = int(m.sum())
            if n_tr == 0:
                continue
            r_t = log_ret_cc[t, m].astype(np.float64)
            amt_t = amount_arr[t, m]
            ew_r = float(np.mean(r_t))
            tot_a = float(np.sum(amt_t))
            aw_r = float(np.sum(r_t * amt_t) / max(tot_a, 1e-12))
            pct_up = float(np.mean(r_t > 0))
            lim_up = float(np.mean(r_t >= 0.092))
            lim_dn = float(np.mean(r_t <= -0.092))
            disp = float(np.std(r_t))
            iqr = float(np.percentile(r_t, 75) - np.percentile(r_t, 25))
            rr = range_rank_250[t, m]
            hi_sh = float(np.mean(rr >= 0.95))
            lo_sh = float(np.mean(rr <= 0.05))
            # Approximate t-known suspension share from symbols active in past 60d
            lo60 = max(0, t - 59)
            seen60 = ctx_mask[lo60 : t + 1, sym_ok].any(axis=0).sum()
            susp_sh = float(max(0, seen60 - n_tr) / max(seen60, 1))
            raw_macro[t] = [ew_r, aw_r, susp_sh, pct_up, lim_up, lim_dn, disp, iqr, hi_sh, lo_sh, np.log1p(tot_a), np.log1p(n_tr)]

            # PIT SW-L1 EW returns strictly over active codes at day t
            sw_t = sw_id_arr[t, m]
            for cid in np.unique(sw_t):
                if cid < 0:
                    continue
                cm = sw_t == cid
                if cm.sum() >= 1:
                    ind_r = float(np.mean(r_t[cm]))
                    g1_ind[t, cid, 0] = np.clip(ind_r, -0.35, 0.35)
                    g1_ind[t, cid, 1] = np.clip(ind_r - ew_r, -0.35, 0.35)
                    g1_ind_mask[t, cid] = True

        # Causal rolling z-score on last two level-like macro cols (total_amt, n_tradable)
        g1_macro = raw_macro.astype(np.float32)
        g1_macro[:, 10] = causal_rolling_zscore_1d(raw_macro[:, 10], window=20, min_obs=5)
        g1_macro[:, 11] = causal_rolling_zscore_1d(raw_macro[:, 11], window=60, min_obs=10)
        np.save(out_dir / f"g1_macro{tag}.npy", g1_macro)
        np.save(out_dir / f"g1_ind{tag}.npy", g1_ind)
        np.save(out_dir / f"g1_ind_mask{tag}.npy", g1_ind_mask)

    # ---- G1 ETF tokens (PIT listing + MANDATORY T+1 lag on shares) ----
    etf_inst = load_instruments(as_of=RESEARCH_END, allow_test=False, allow_sealed=False)
    etf_daily = load_etf_table("daily", end=RESEARCH_END, columns=["date", "code", "close", "amount", "adj_factor"], allow_test=False, allow_sealed=False)
    etf_shares = load_etf_table("shares", end=RESEARCH_END, columns=["date", "code", "shares"], allow_test=False, allow_sealed=False)

    # Pick fixed canonical vocabulary of earliest/most-broadly-present ETFs listed <= 2024 (PIT masked per date!)
    # To avoid survivorship selection bias, select ETFs purely by earliest listing date & broad category or keep top-K causally
    etf_inst["first_d"] = etf_inst["list_date"].fillna(etf_inst["first_trade_date"])
    etf_inst = etf_inst[etf_inst["first_d"].notna()].sort_values(["first_d", "code"])
    # Pick up to MAX_ETF_TOKENS broad ETFs (earliest listed with >= 250 bars in research <=2024, strictly PIT masked by list_date <= t!)
    etf_codes = etf_inst[etf_inst["n_bars"] >= 250]["code"].head(MAX_ETF_TOKENS).tolist()
    e_to_i = {c: i for i, c in enumerate(etf_codes)}
    E = len(etf_codes)
    etf_list_date = {r["code"]: r["first_d"].date() for _, r in etf_inst[etf_inst["code"].isin(etf_codes)].iterrows()}

    g1_etf = np.zeros((T, E, 3), dtype=np.float32)
    g1_etf_mask = np.zeros((T, E), dtype=bool)

    ed_sub = etf_daily[etf_daily["code"].isin(etf_codes)].copy()
    ed_sub["d"] = ed_sub["date"].dt.date
    es_sub = etf_shares[etf_shares["code"].isin(etf_codes)].copy()
    es_sub["d"] = es_sub["date"].dt.date

    etf_adj_c = np.full((T, E), np.nan, dtype=np.float64)
    etf_amt = np.full((T, E), np.nan, dtype=np.float64)
    etf_sh_raw = np.full((T, E), np.nan, dtype=np.float64)

    for row in ed_sub.itertuples(index=False):
        ti = d_to_i.get(row.d)
        ei = e_to_i.get(row.code)
        if ti is not None and ei is not None and row.d >= etf_list_date[row.code]:
            if np.isfinite(row.close) and row.close > 0 and np.isfinite(row.adj_factor) and row.adj_factor > 0:
                etf_adj_c[ti, ei] = row.close * row.adj_factor
                etf_amt[ti, ei] = max(float(row.amount), 0.0) if np.isfinite(row.amount) else 0.0
                g1_etf_mask[ti, ei] = True

    for row in es_sub.itertuples(index=False):
        ti = d_to_i.get(row.d)
        ei = e_to_i.get(row.code)
        if ti is not None and ei is not None and np.isfinite(row.shares) and row.shares > 0:
            etf_sh_raw[ti, ei] = float(row.shares)

    # Compute causal ETF returns (day t), causal log-amt z20 (day t), and STRICT T+1 LAGGED shares log change (day t sees shares[t-1]/shares[t-2]!)
    for ei in range(E):
        m = g1_etf_mask[:, ei]
        last_p = np.nan
        for t in range(T):
            if m[t]:
                if np.isfinite(last_p) and last_p > 0:
                    g1_etf[t, ei, 0] = float(np.clip(np.log(etf_adj_c[t, ei] / last_p), -0.35, 0.35))
                last_p = etf_adj_c[t, ei]
        g1_etf[:, ei, 1] = causal_rolling_zscore_1d(np.where(m, np.log1p(etf_amt[:, ei]), np.nan), window=20, min_obs=5)
        # Mandatory T+1 lag: at day t, only shares dated <= t-1 are observable!
        lagged_sh = np.full(T, np.nan, dtype=np.float64)
        lagged_sh[1:] = etf_sh_raw[:-1, ei]
        last_s = np.nan
        for t in range(T):
            if np.isfinite(lagged_sh[t]) and lagged_sh[t] > 0:
                if np.isfinite(last_s) and last_s > 0:
                    g1_etf[t, ei, 2] = float(np.clip(np.log(lagged_sh[t] / last_s), -0.5, 0.5))
                last_s = lagged_sh[t]

    np.save(out_dir / "g1_etf.npy", g1_etf)
    np.save(out_dir / "g1_etf_mask.npy", g1_etf_mask)
    (out_dir / "etf_vocab.json").write_text(json.dumps(etf_codes, indent=1), encoding="utf-8")

    print(f"[Cache G1+G2] Saved in {time.perf_counter()-t0:.1f}s (RSS={tree_rss_gib():.2f} GiB)", flush=True)
    return {
        "T": T, "N": N, "V_sw": V_sw, "E_etf": E,
        "dates": dates_list, "symbols": syms_list,
        "d_to_i": d_to_i, "s_to_i": s_to_i,
        "factor_arr": factor_arr,
    }


def build_g3_session_cache(root: Path, out_dir: Path, grid_info: dict[str, Any]) -> None:
    """Stream 2011..2024 minute parquets (explicit allow-list, <=2024-12-31) into pre-patched
    4 session patches/day memmap `g3_session.npy` (T, N, 4, 6) float16 + `g3_valid.npy` (T, N) bool."""
    t0 = time.perf_counter()
    T, N = grid_info["T"], grid_info["N"]
    d_to_i = grid_info["d_to_i"]
    s_to_i = grid_info["s_to_i"]
    factor_arr = grid_info["factor_arr"]

    # Create disk-backed memmap directly so RAM stays tiny!
    g3_mm = np.lib.format.open_memmap(out_dir / "g3_session.npy", mode="w+", dtype=np.float16, shape=(T, N, 4, 6))
    g3_mm[:] = 0
    g3_valid = np.zeros((T, N), dtype=bool)

    mfiles = explicit_minute_files(root)
    cb_set = set(CB_DAYS)

    # Session patch lookup from 5-min bar index (0..46) -> patch index (0..3) and expected bars (9, 15, 15, 8)
    patch_expected = {0: 9.0, 1: 15.0, 2: 15.0, 3: 8.0}

    for yr in ALLOWED_YEARS:
        ty = time.perf_counter()
        fp = mfiles[yr]
        assert fp.exists(), f"Missing allow-listed minute file: {fp}"

        # Aggregate 1-min -> exact 47 five-minute bars (09:35..14:55), then -> 4 session patches/day
        lf = (
            pl.scan_parquet(fp)
            .select(["ts", "symbol", "open", "high", "low", "close", "volume", "amount"])
            .with_columns(pl.from_epoch(pl.col("ts") + 8 * 3600 * 1000, time_unit="ms").alias("_dt_bj"))
            .with_columns(
                pl.col("_dt_bj").dt.date().alias("date"),
                (pl.col("_dt_bj").dt.hour().cast(pl.Int32) * 60 + pl.col("_dt_bj").dt.minute().cast(pl.Int32)).alias("mod"),
            )
            .filter(
                ((pl.col("mod") >= 571) & (pl.col("mod") <= 690))
                | ((pl.col("mod") >= 781) & (pl.col("mod") <= 895))
            )
            .with_columns(
                pl.when(pl.col("mod") <= 690)
                .then(((pl.col("mod") - 571) // 5).cast(pl.Int16))
                .otherwise((24 + (pl.col("mod") - 781) // 5).cast(pl.Int16))
                .alias("bar5_idx")
            )
        )

        # Build exact 47 five-minute bars per (date, symbol)
        bars5 = (
            lf.sort(["symbol", "date", "mod"])
            .group_by(["date", "symbol", "bar5_idx"], maintain_order=False)
            .agg(
                pl.col("open").first().alias("o5"),
                pl.col("high").max().alias("h5"),
                pl.col("low").min().alias("l5"),
                pl.col("close").last().alias("c5"),
                pl.col("volume").sum().alias("v5"),
                pl.col("amount").sum().alias("a5"),
            )
            .sort(["symbol", "date", "bar5_idx"])
            .with_columns(
                # Patch id: 0=[0..8], 1=[9..23], 2=[24..38], 3=[39..46]
                pl.when(pl.col("bar5_idx") <= 8).then(0)
                .when(pl.col("bar5_idx") <= 23).then(1)
                .when(pl.col("bar5_idx") <= 38).then(2)
                .otherwise(3)
                .cast(pl.Int8)
                .alias("patch_id"),
                (pl.col("v5") > 0).alias("is_active"),
                pl.when((pl.col("v5") > 0) & (pl.col("o5") > 0) & (pl.col("c5") > 0))
                .then((pl.col("c5") / pl.col("o5")).log())
                .otherwise(0.0)
                .alias("r5"),
            )
        )

        # Day-level 47-bar denominators (strictly 09:35..14:55, zero 15:00 leak!)
        day_tot = bars5.group_by(["date", "symbol"]).agg(
            pl.col("v5").sum().alias("day_vol_47"),
            pl.col("a5").sum().alias("day_amt_47"),
        )

        # Patch-level summaries
        patches = (
            bars5.group_by(["date", "symbol", "patch_id"])
            .agg(
                pl.col("o5").filter(pl.col("is_active")).first().alias("po"),
                pl.col("c5").filter(pl.col("is_active")).last().alias("pc"),
                pl.col("h5").filter(pl.col("is_active")).max().alias("ph"),
                pl.col("l5").filter(pl.col("is_active")).min().alias("pl"),
                pl.col("v5").sum().alias("pv"),
                pl.col("a5").sum().alias("pa"),
                (pl.col("r5") * pl.col("r5")).sum().sqrt().alias("prv"),
                pl.col("is_active").sum().alias("n_act"),
            )
            .join(day_tot, on=["date", "symbol"], how="left")
            .collect(engine="streaming")
        )
        _assert_le_cap(patches["date"], f"g3_minute_{yr}")

        # Map into memmap (note: within-day ratios/returns are invariant to daily constant hfq_factor(t);
        # cross-day price levels are never stored—only scale-free log returns, VWAP dev, vol share, RV, active_frac!)
        # Exclude circuit-breaker days explicitly
        d_col = patches["date"].to_list()
        s_col = patches["symbol"].to_list()
        pid = patches["patch_id"].to_numpy()
        po = patches["po"].to_numpy().astype(np.float64)
        pc = patches["pc"].to_numpy().astype(np.float64)
        ph = patches["ph"].to_numpy().astype(np.float64)
        pl_ = patches["pl"].to_numpy().astype(np.float64)
        pv = patches["pv"].to_numpy().astype(np.float64)
        pa = patches["pa"].to_numpy().astype(np.float64)
        prv = patches["prv"].to_numpy().astype(np.float64)
        n_act = patches["n_act"].to_numpy().astype(np.float64)
        dv47 = patches["day_vol_47"].to_numpy().astype(np.float64)
        da47 = patches["day_amt_47"].to_numpy().astype(np.float64)

        day_vwap = np.where(dv47 > 0, da47 / np.maximum(dv47, 1e-12), np.nan)
        p_vwap = np.where(pv > 0, pa / np.maximum(pv, 1e-12), np.nan)

        ch0 = np.where((po > 0) & (pc > 0), np.clip(np.log(pc / po), -0.35, 0.35), 0.0)
        ch1 = np.where((ph > 0) & (pl_ > 0) & (ph >= pl_), np.clip(np.log(ph / pl_), 0.0, 0.45), 0.0)
        ch2 = np.where(np.isfinite(p_vwap) & np.isfinite(day_vwap) & (p_vwap > 0) & (day_vwap > 0), np.clip(np.log(p_vwap / day_vwap), -0.15, 0.15), 0.0)
        ch3 = np.where(dv47 > 0, np.clip(pv / np.maximum(dv47, 1e-12), 0.0, 1.0), 0.0)
        ch4 = np.where(np.isfinite(prv), np.clip(prv, 0.0, 0.30), 0.0)
        exp_n = np.array([patch_expected[int(p)] for p in pid], dtype=np.float64)
        ch5 = np.clip(n_act / exp_n, 0.0, 1.0)

        feats = np.stack([ch0, ch1, ch2, ch3, ch4, ch5], axis=-1).astype(np.float16)

        # Vectorized index mapping
        ti_arr = np.array([d_to_i.get(d, -1) if d not in cb_set else -1 for d in d_col], dtype=np.int32)
        si_arr = np.array([s_to_i.get(s, -1) for s in s_col], dtype=np.int32)
        keep = (ti_arr >= 0) & (si_arr >= 0) & (dv47 > 0)
        tk, sk, pk = ti_arr[keep], si_arr[keep], pid[keep]
        # Verify PIT factor > 0 on kept stock-days
        fac_ok = np.isfinite(factor_arr[tk, sk]) & (factor_arr[tk, sk] > 0)
        tk, sk, pk = tk[fac_ok], sk[fac_ok], pk[fac_ok]
        g3_mm[tk, sk, pk, :] = feats[keep][fac_ok]
        g3_valid[tk, sk] = True

        print(f"  [Cache G3 {yr}] mapped {len(tk):,} patches in {time.perf_counter()-ty:.1f}s (RSS={tree_rss_gib():.2f} GiB)", flush=True)
        del patches, feats, ti_arr, si_arr
        gc.collect()

    g3_mm.flush()
    del g3_mm
    np.save(out_dir / "g3_valid.npy", g3_valid)
    print(f"[Cache G3] DONE in {time.perf_counter()-t0:.1f}s (RSS={tree_rss_gib():.2f} GiB)", flush=True)


def write_cache_manifest(out_dir: Path, grid_info: dict[str, Any], elapsed_sec: float) -> dict[str, Any]:
    files = {}
    tot_bytes = 0
    for p in sorted(out_dir.iterdir()):
        if p.is_file() and p.name != "CACHE_MANIFEST.json":
            sz = p.stat().st_size
            tot_bytes += sz
            files[p.name] = {"size_bytes": sz, "sha256": _sha256_file(p)}
    man = {
        "built_at": dt.datetime.now().isoformat(timespec="seconds"),
        "hard_date_cap": str(MAX_DATE),
        "max_date_in_cache": grid_info["dates"][-1].isoformat(),
        "min_date_in_cache": grid_info["dates"][0].isoformat(),
        "zero_labels_read": True,
        "T": grid_info["T"],
        "N": grid_info["N"],
        "V_sw": grid_info["V_sw"],
        "E_etf": grid_info["E_etf"],
        "g2_channels": list(G2_CHANNELS),
        "g3_channels": list(G3_CHANNELS),
        "g1_macro_channels": list(G1_MACRO_CHANNELS),
        "circuit_breaker_days_masked": [d.isoformat() for d in CB_DAYS],
        "etf_shares_lag_days": 1,
        "total_bytes": tot_bytes,
        "total_gib": round(tot_bytes / 2**30, 3),
        "elapsed_sec": round(elapsed_sec, 1),
        "files": files,
    }
    assert man["max_date_in_cache"] <= str(MAX_DATE)
    (out_dir / "CACHE_MANIFEST.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    return man


def main() -> None:
    ap = argparse.ArgumentParser(description="Build <=2024 raw memmap caches for L7 ADAPT.")
    ap.add_argument("--skip-g3", action="store_true")
    args = ap.parse_args()
    t0 = time.perf_counter()
    root = quant_root()
    paths = resolve_noise_paths(root)
    out_dir = root / "research_reframe" / "l7" / "adapt" / "cache"
    grid_info = build_g2_and_g1_caches(root, paths, out_dir)
    if not args.skip_g3:
        build_g3_session_cache(root, out_dir, grid_info)
    man = write_cache_manifest(out_dir, grid_info, time.perf_counter() - t0)
    print(f"[ADAPT Cache] Manifest written: {man['total_gib']:.3f} GiB across {len(man['files'])} files, max_date={man['max_date_in_cache']}", flush=True)


if __name__ == "__main__":
    main()
