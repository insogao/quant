"""L7 V1-CONVERGE Assumption-Audit §E Realism Studies: Action 7 (Transparent Rule) & Action 6 (Auction Limit).

Strictly <= 2024-12-31, official PIT st_history (`EXEC_V2_USER_CANONICAL`), local CPU single process.
Outputs:
  - `research_reframe/l7/v1_converge/results/realism/realism_summary.json`
  - `research_reframe/l7/v1_converge/results/realism/REPORT_REALISM.md`
Logs 1 look each for Action 7 and Action 6 in `research_reframe/research_log/attempts.jsonl`.
"""
from __future__ import annotations

import datetime as dt
import gc
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from research_reframe.common.config import MAX_ALLOWED_DATE
from research_reframe.common.exec_v2 import (
    EXEC_V2_USER_CANONICAL,
    ExecV2Config,
    make_v1_lens_configs,
    run_exec_v2_ledger,
)
from research_reframe.common.ledger import LoserExitPolicy
from research_reframe.common.matched_null import build_pit_float_mcap_array
from research_reframe.common.paths import quant_root
from research_reframe.common.report import TRADING_DAYS_PER_YEAR_CN
from research_reframe.common.stats import cdar_95, ulcer_index
from research_reframe.l7.histx.data_histx import load_histx_span, resolve_histx_paths

ROOT = quant_root()
OUT_DIR = ROOT / "research_reframe" / "l7" / "v1_converge" / "results" / "realism"
ATTEMPTS_PATH = ROOT / "research_reframe" / "research_log" / "attempts.jsonl"
LV1_PRED_PATH = ROOT / "research_reframe" / "l7" / "v1_converge" / "results" / "preds" / "L_V1.parquet"
S0B_SUMMARY_PATH = ROOT / "research_reframe" / "l7" / "v1_converge" / "results" / "s0b" / "s0b_summary.json"

DISC_START = dt.date(2013, 4, 1)
DISC_END = dt.date(2021, 12, 31)
REP_START = dt.date(2022, 1, 4)
REP_END = MAX_ALLOWED_DATE  # 2024-12-31

POL_M30 = LoserExitPolicy(m=30, h=5, exit_mode="percentile", exit_q=0.30, capital=300_000.0, lots=True)


# ---------------------------------------------------------------------------
# Action 7: Transparent-rule composite (CH-4 spirit: fixed equal-weight z-scores)
# ---------------------------------------------------------------------------

def build_ch4_transparent_signals(
    prepared: tuple,
    elig_by_date: dict[dt.date, set[int]],
    pit_mcap: np.ndarray,
) -> dict[pd.Timestamp, list[int]]:
    """Build strictly causal daily rankings from fixed equal-weight z-scores of:
      1. Small float mcap:      -log(pit_float_mcap_t)
      2. 20-day reversal:       -(adj_close_t / adj_close_{t-20} - 1)
      3. Low 20-day volatility: -vol20_t  (20d std of daily adj_close returns up to t)
      4. Low 20-day turnover:   -log(mean_{k=t-19..t}(amount_k / pit_float_mcap_k))
    Fixed weights (0.25 each), winsorized at +/-3 SD cross-sectionally, zero tuning.
    """
    dates, _sid, a = prepared
    T, S = a["close"].shape
    adj_close = a["close"].astype(np.float64) * a["factor"].astype(np.float64)
    amt = a["amount"].astype(np.float64)

    # 1. Daily return & causal 20-day reversal + 20-day vol
    ret1 = np.full((T, S), np.nan, dtype=np.float64)
    prev_c = adj_close[:-1]
    curr_c = adj_close[1:]
    ok_r = np.isfinite(prev_c) & np.isfinite(curr_c) & (prev_c > 0.0)
    ret1[1:][ok_r] = curr_c[ok_r] / prev_c[ok_r] - 1.0

    ret20 = np.full((T, S), np.nan, dtype=np.float64)
    if T > 20:
        c0 = adj_close[:-20]
        c1 = adj_close[20:]
        ok20 = np.isfinite(c0) & np.isfinite(c1) & (c0 > 0.0)
        ret20[20:][ok20] = c1[ok20] / c0[ok20] - 1.0

    # Daily turnover = amount / pit_float_mcap (strictly <= t)
    daily_to = np.full((T, S), np.nan, dtype=np.float64)
    ok_to = np.isfinite(amt) & (amt > 0.0) & np.isfinite(pit_mcap) & (pit_mcap > 0.0)
    daily_to[ok_to] = amt[ok_to] / pit_mcap[ok_to]

    # Rolling 20-day std of ret1 and rolling 20-day mean of daily_to (purely causal pandas rolling)
    vol20 = pd.DataFrame(ret1).rolling(20, min_periods=10).std(ddof=1).to_numpy(dtype=np.float64)
    turn20 = pd.DataFrame(daily_to).rolling(20, min_periods=10).mean().to_numpy(dtype=np.float64)

    log_mcap = np.full((T, S), np.nan, dtype=np.float64)
    ok_m = np.isfinite(pit_mcap) & (pit_mcap > 0.0)
    log_mcap[ok_m] = np.log(pit_mcap[ok_m])

    log_turn20 = np.full((T, S), np.nan, dtype=np.float64)
    ok_lt = np.isfinite(turn20) & (turn20 > 0.0)
    log_turn20[ok_lt] = np.log(turn20[ok_lt])

    # Sign convention: higher = better
    f_size = -log_mcap
    f_rev = -ret20
    f_vol = -vol20
    f_to = -log_turn20

    def _xs_z(vals: np.ndarray) -> np.ndarray:
        out = np.full_like(vals, np.nan, dtype=np.float64)
        fin = np.isfinite(vals)
        if int(fin.sum()) < 20:
            return out
        v = vals[fin]
        mu = float(np.mean(v))
        sd = float(np.std(v, ddof=1))
        if sd <= 1e-12:
            return out
        z = np.clip((v - mu) / sd, -3.0, 3.0)
        # Re-standardize after winsorization so each factor has equal dispersion
        sd2 = float(np.std(z, ddof=1))
        out[fin] = (z - float(np.mean(z))) / sd2 if sd2 > 1e-12 else z
        return out

    signals: dict[pd.Timestamp, list[int]] = {}
    for ti, ts in enumerate(dates):
        es = elig_by_date.get(ts.date())
        if not es or len(es) < 30:
            continue
        idx = np.array(sorted(es), dtype=np.int32)
        zs = np.vstack([
            _xs_z(f_size[ti, idx]),
            _xs_z(f_rev[ti, idx]),
            _xs_z(f_vol[ti, idx]),
            _xs_z(f_to[ti, idx]),
        ])  # (4, M)
        n_fin = np.sum(np.isfinite(zs), axis=0)
        # Require all 4 factors finite (falls back to >=3 only if <30 stocks have all 4)
        ok_all = n_fin == 4
        if int(ok_all.sum()) < 30:
            ok_all = n_fin >= 3
        if int(ok_all.sum()) < 30:
            continue
        comp = np.nanmean(zs[:, ok_all], axis=0)
        idx_ok = idx[ok_all]
        order = np.argsort(-comp, kind="mergesort")
        signals[ts] = [int(idx_ok[k]) for k in order]
    return signals


def _signals_from_pred_parquet(
    pq_path: Path,
    span: dict[str, Any],
    max_date: dt.date,
) -> dict[pd.Timestamp, list[int]]:
    dates, sid, _a = span["prepared"]
    elig_by_date = span["elig_by_date"]
    df = (
        pl.scan_parquet(pq_path)
        .select(["symbol", pl.col("date").cast(pl.Date), pl.col("prediction").cast(pl.Float64)])
        .filter(pl.col("date") <= pl.lit(max_date))
        .collect(engine="streaming")
    )
    out: dict[pd.Timestamp, list[int]] = {}
    date_ts_map = {ts.date(): ts for ts in dates}
    for (d_dt,), g in df.group_by(["date"], maintain_order=False):
        ts = date_ts_map.get(d_dt)
        es = elig_by_date.get(d_dt)
        if ts is None or not es:
            continue
        pairs = []
        for s, p in zip(g["symbol"].to_list(), g["prediction"].to_numpy()):
            idx = sid.get(s)
            if idx is not None and idx in es and np.isfinite(p):
                pairs.append((float(p), idx))
        if pairs:
            pairs.sort(key=lambda x: (-x[0], x[1]))
            out[ts] = [idx for _, idx in pairs]
    return out


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------

def _summarize_returns(df: pd.DataFrame, start: dt.date, end: dt.date) -> dict[str, Any]:
    sub = df.loc[(df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))].reset_index(drop=True)
    r = sub["return_"].to_numpy(dtype=np.float64)
    n = len(r)
    if n < 5:
        return {"n_days": n}
    lr = np.log1p(np.clip(r, -0.999999, None))
    logg = float(np.mean(lr) * TRADING_DAYS_PER_YEAR_CN)
    cagr = float(math.expm1(logg))
    vol = float(np.std(r, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR_CN))
    sharpe = float(np.mean(r) * TRADING_DAYS_PER_YEAR_CN / vol) if vol > 1e-12 else 0.0
    nav = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.r_[1.0, nav])[1:]
    mdd = float(np.min(nav / peak - 1.0))
    prev_nav = np.r_[float(sub["nav"].iloc[0]) / max(1e-9, 1.0 + r[0]), sub["nav"].to_numpy(dtype=np.float64)[:-1]]
    ann_to = float((0.5 * sub["turnover_notional"].to_numpy(dtype=np.float64) / np.maximum(prev_nav, 1e-6)).mean() * TRADING_DAYS_PER_YEAR_CN)
    return {
        "n_days": int(n),
        "logg_pct": round(logg * 100.0, 3),
        "cagr_pct": round(cagr * 100.0, 3),
        "mdd_pct": round(mdd * 100.0, 3),
        "sharpe": round(sharpe, 3),
        "ulcer_pct": round(float(ulcer_index(r)) * 100.0, 3),
        "cdar95_pct": round(float(cdar_95(r)) * 100.0, 3),
        "ann_turnover": round(ann_to, 2),
        "mean_cash_pct": round(float(sub["cash_frac"].mean()) * 100.0, 2),
        "mean_positions": round(float(sub["positions"].mean()), 2),
    }


def _per_year_summary(df: pd.DataFrame, start: dt.date, end: dt.date) -> dict[str, dict[str, Any]]:
    sub = df.loc[(df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))].copy()
    sub["yr"] = pd.to_datetime(sub["date"]).dt.year
    out: dict[str, dict[str, Any]] = {}
    for yr, g in sub.groupby("yr"):
        out[str(int(yr))] = _summarize_returns(g, dt.date(int(yr), 1, 1), dt.date(int(yr), 12, 31))
    return out


def _compute_missed_vs_filled_returns(
    events: list[tuple[int, int, bool, bool]],
    prepared: tuple,
    start: dt.date,
    end: dt.date,
    horizon: int = 5,
) -> dict[str, Any]:
    """Compute 5-day forward returns of missed-by-limit vs filled buy candidates (opportunity cost)."""
    dates, _sid, a = prepared
    T = len(dates)
    adj_open = a["open"].astype(np.float64) * a["factor"].astype(np.float64)
    adj_close = a["close"].astype(np.float64) * a["factor"].astype(np.float64)

    missed_o2o: list[float] = []
    missed_c2c: list[float] = []
    filled_o2o: list[float] = []
    filled_c2c: list[float] = []
    n_missed_limit = 0
    n_filled = 0

    for ti, si, filled, missed_by_limit in events:
        d = dates[ti].date()
        if not (start <= d <= end):
            continue
        if ti + horizon >= T or ti < 1:
            continue
        o0, o5 = adj_open[ti, si], adj_open[ti + horizon, si]
        c_prev, c5 = adj_close[ti - 1, si], adj_close[ti + horizon, si]
        r_o2o = float(o5 / o0 - 1.0) if (np.isfinite(o0) and np.isfinite(o5) and o0 > 0.0) else float("nan")
        r_c2c = float(c5 / c_prev - 1.0) if (np.isfinite(c_prev) and np.isfinite(c5) and c_prev > 0.0) else float("nan")
        if missed_by_limit:
            n_missed_limit += 1
            if np.isfinite(r_o2o):
                missed_o2o.append(r_o2o)
            if np.isfinite(r_c2c):
                missed_c2c.append(r_c2c)
        elif filled:
            n_filled += 1
            if np.isfinite(r_o2o):
                filled_o2o.append(r_o2o)
            if np.isfinite(r_c2c):
                filled_c2c.append(r_c2c)

    def _agg(xs: list[float]) -> dict[str, Any]:
        if not xs:
            return {"n": 0, "mean_pct": None, "median_pct": None}
        arr = np.asarray(xs, dtype=np.float64)
        return {"n": int(len(arr)), "mean_pct": round(float(np.mean(arr)) * 100.0, 3), "median_pct": round(float(np.median(arr)) * 100.0, 3)}

    return {
        "n_missed_by_limit": n_missed_limit,
        "n_filled": n_filled,
        "missed_5d_open_to_open": _agg(missed_o2o),
        "missed_5d_prevclose_to_close": _agg(missed_c2c),
        "filled_5d_open_to_open": _agg(filled_o2o),
        "filled_5d_prevclose_to_close": _agg(filled_c2c),
    }


def _run_span_studies(
    span_name: str,
    start: dt.date,
    end: dt.date,
    hpaths: dict[str, Path],
) -> dict[str, Any]:
    print(f"\n[Realism] Loading {span_name} span (<= {end})...", flush=True)
    span = load_histx_span(span_name, hpaths, include_secondaries_aux=False)
    pit_mcap, mcap_cov = build_pit_float_mcap_array(span["prepared"], span["elig_by_date"], end)

    print(f"[{span_name}] Building Action 7 CH-4 transparent-rule signals...", flush=True)
    ch4_sigs = build_ch4_transparent_signals(span["prepared"], span["elig_by_date"], pit_mcap)
    lv1_sigs = _signals_from_pred_parquet(LV1_PRED_PATH, span, end)
    l1_sigs = span["signals"]

    arms = {
        "CH4_Rule_M30": ch4_sigs,
        "L1_orig_M30": l1_sigs,
        "L_V1_yrank5_M30": lv1_sigs,
    }

    # --- Action 7: 3 V1 lenses + 5-phase band + per-year ---
    lenses = make_v1_lens_configs(tercile_caps=None)  # PIT ST default
    action7: dict[str, Any] = {"mcap_coverage": mcap_cov, "arms": {}}
    for arm_name, sigs in arms.items():
        print(f"[{span_name}][Action 7] Running {arm_name} (3 lenses + 5-phase)...", flush=True)
        lens_res: dict[str, Any] = {}
        per_year_canon: dict[str, Any] = {}
        for lname, lcfg in lenses.items():
            df_l, st_l = run_exec_v2_ledger(
                span["prepared"], sigs, span["sg_map"], POL_M30,
                cfg=lcfg, aux=span["aux"], max_allowed_date=end,
            )
            assert st_l["max_identity"] < 1e-5
            lens_res[lname] = _summarize_returns(df_l, start, end)
            if lname == "canonical":
                per_year_canon = _per_year_summary(df_l, start, end)
        # 5-phase band on canonical lens
        phase_loggs: list[float] = []
        phase_mdds: list[float] = []
        for ph in range(5):
            df_p, st_p = run_exec_v2_ledger(
                span["prepared"], sigs, span["sg_map"], POL_M30,
                cfg=replace(EXEC_V2_USER_CANONICAL, phase_offset=ph),
                aux=span["aux"], max_allowed_date=end,
            )
            assert st_p["max_identity"] < 1e-5
            mp = _summarize_returns(df_p, start, end)
            phase_loggs.append(float(mp["logg_pct"]))
            phase_mdds.append(float(mp["mdd_pct"]))
        action7["arms"][arm_name] = {
            "lenses": lens_res,
            "per_year_canonical": per_year_canon,
            "phase5_canonical": {
                "logg_pcts": phase_loggs,
                "mean_logg_pct": round(float(np.mean(phase_loggs)), 3),
                "sd_logg_pct": round(float(np.std(phase_loggs, ddof=1)), 3),
                "min_logg_pct": round(float(np.min(phase_loggs)), 3),
                "max_logg_pct": round(float(np.max(phase_loggs)), 3),
                "mean_mdd_pct": round(float(np.mean(phase_mdds)), 3),
            },
        }

    # --- Action 6: Auction limit-price grid on L1_orig and L_V1 ---
    buy_grid: list[tuple[str, float | None]] = [
        ("buy_lim_1pct", 0.01),
        ("buy_lim_2pct", 0.02),
        ("buy_lim_3pct", 0.03),
        ("buy_lim_5pct", 0.05),
        ("buy_limit_up", None),
    ]
    sell_grid: list[tuple[str, float | None]] = [
        ("sell_mkt_open", None),
        ("sell_lim_m3pct", 0.03),
    ]
    action6: dict[str, Any] = {}
    for arm_name in ("L1_orig_M30", "L_V1_yrank5_M30"):
        sigs = arms[arm_name]
        print(f"[{span_name}][Action 6] Running 10-cell auction-limit grid for {arm_name}...", flush=True)
        grid_res: dict[str, Any] = {}
        for s_tag, s_lim in sell_grid:
            for b_tag, b_lim in buy_grid:
                cell_key = f"{b_tag}__{s_tag}"
                cfg_c = replace(
                    EXEC_V2_USER_CANONICAL,
                    buy_limit_above_prev_close=b_lim,
                    sell_limit_below_prev_close=s_lim,
                )
                df_c, st_c = run_exec_v2_ledger(
                    span["prepared"], sigs, span["sg_map"], POL_M30,
                    cfg=cfg_c, aux=span["aux"], max_allowed_date=end,
                )
                assert st_c["max_identity"] < 1e-5
                m_c = _summarize_returns(df_c, start, end)
                b_sub = int(st_c["auction_limit_buy_submitted"])
                b_fil = int(st_c["auction_limit_buy_filled"])
                b_mis = int(st_c["auction_limit_buy_misses"])
                s_sub = int(st_c["auction_limit_sell_submitted"])
                s_fil = int(st_c["auction_limit_sell_filled"])
                s_mis = int(st_c["auction_limit_sell_misses"])
                opp = (
                    _compute_missed_vs_filled_returns(st_c.get("auction_buy_events", []), span["prepared"], start, end)
                    if b_lim is not None
                    else None
                )
                grid_res[cell_key] = {
                    "buy_limit": b_lim,
                    "sell_limit": s_lim,
                    "metrics": m_c,
                    "buy_submitted": b_sub,
                    "buy_filled": b_fil,
                    "buy_misses_by_limit": b_mis,
                    "buy_fill_rate_pct": round(100.0 * b_fil / b_sub, 2) if b_sub > 0 else 100.0,
                    "sell_submitted": s_sub,
                    "sell_filled": s_fil,
                    "sell_misses_by_limit": s_mis,
                    "sell_fill_rate_pct": round(100.0 * s_fil / s_sub, 2) if s_sub > 0 else 100.0,
                    "opportunity_cost": opp,
                }
        action6[arm_name] = grid_res

    del span, pit_mcap, ch4_sigs, lv1_sigs
    gc.collect()
    return {"action7": action7, "action6": action6}


def _write_report(payload: dict[str, Any], s0b: dict[str, Any]) -> None:
    lines: list[str] = []
    a = lines.append
    a("# L7 V1-CONVERGE — Realism Report: Action 7 (Transparent Rule) & Action 6 (Auction Limit)")
    a("")
    a(f"**Date:** {payload['timestamp']}  ")
    a("**Scope:** Local CPU only, strictly `<= 2024-12-31`, official PIT `st_history` (`EXEC_V2_USER_CANONICAL`, `M=30, H=5, q=30%, LOT`, user fees).  ")
    a("**Artifacts:** [realism_summary.json](file:///d:/quant/research_reframe/l7/v1_converge/results/realism/realism_summary.json) · [s0b_summary.json](file:///d:/quant/research_reframe/l7/v1_converge/results/s0b/s0b_summary.json)")
    a("")
    a("---")
    a("")
    a("## 1. Executive Returns Table (Disc `2013-04..2021-12` & Rep `2022–24` × Arm, PIT ST)")
    a("")
    a("| Span | Arm | Canonical LogG | VWAP5 LogG | NearLimit50 LogG | Canonical MDD | 5-Phase Mean ± SD | 5-Phase [Min, Max] | Sharpe | Ann TO |")
    a("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")

    s0b_disc_null = s0b["discovery"]["slices"]["ALL"]["MatchedRandom30_Null"]
    s0b_rep_null = s0b["replication_full"]["slices"]["ALL"]["MatchedRandom30_Null"]

    for span_key, span_lbl, null_d in (
        ("discovery", "Disc (2013-04..21)", s0b_disc_null),
        ("replication", "Rep (2022–24)", s0b_rep_null),
    ):
        arms_d = payload[span_key]["action7"]["arms"]
        for arm_name in ("CH4_Rule_M30", "L1_orig_M30", "L_V1_yrank5_M30"):
            ad = arms_d[arm_name]
            c = ad["lenses"]["canonical"]
            v = ad["lenses"]["vwap5"]
            nl = ad["lenses"]["nearlimit50"]
            p5 = ad["phase5_canonical"]
            a(
                f"| {span_lbl} | **{arm_name}** | `{c['logg_pct']:+.2f}%` | `{v['logg_pct']:+.2f}%` | `{nl['logg_pct']:+.2f}%` | "
                f"`{c['mdd_pct']:.2f}%` | `{p5['mean_logg_pct']:+.2f} ± {p5['sd_logg_pct']:.2f}%` | "
                f"`[{p5['min_logg_pct']:+.2f}, {p5['max_logg_pct']:+.2f}]%` | `{c['sharpe']:.2f}` | `{c['ann_turnover']:.2f}x` |"
            )
        a(
            f"| {span_lbl} | *S0b MatchedRandom30 Null (med)* | `{null_d['logg_median_pct']:+.2f}%` *(p80 `{null_d['logg_p80_pct']:+.2f}%`)* | — | — | "
            f"`{null_d['mdd_median_pct']:.2f}%` | — | — | — | — |"
        )

    # Compute ML value-add over CH4_Rule_M30
    d_ch4 = payload["discovery"]["action7"]["arms"]["CH4_Rule_M30"]["phase5_canonical"]["mean_logg_pct"]
    d_l1 = payload["discovery"]["action7"]["arms"]["L1_orig_M30"]["phase5_canonical"]["mean_logg_pct"]
    d_lv1 = payload["discovery"]["action7"]["arms"]["L_V1_yrank5_M30"]["phase5_canonical"]["mean_logg_pct"]
    r_ch4 = payload["replication"]["action7"]["arms"]["CH4_Rule_M30"]["phase5_canonical"]["mean_logg_pct"]
    r_l1 = payload["replication"]["action7"]["arms"]["L1_orig_M30"]["phase5_canonical"]["mean_logg_pct"]
    r_lv1 = payload["replication"]["action7"]["arms"]["L_V1_yrank5_M30"]["phase5_canonical"]["mean_logg_pct"]

    a("")
    a("### Action 7 Answer — How much does ML add over the transparent CH-4 rule?")
    a(f"- **Discovery (`2013-04..21`, 5-phase mean LogG):** `L_V1 (y_rank5)` adds **`{d_lv1 - d_ch4:+.2f} pp/yr`** (`{d_lv1:+.2f}%` vs `{d_ch4:+.2f}%`); `L1_orig` adds **`{d_l1 - d_ch4:+.2f} pp/yr`** (`{d_l1:+.2f}%` vs `{d_ch4:+.2f}%`).")
    a(f"- **Replication (`2022–24`, 5-phase mean LogG):** `L_V1 (y_rank5)` adds **`{r_lv1 - r_ch4:+.2f} pp/yr`** (`{r_lv1:+.2f}%` vs `{r_ch4:+.2f}%`); `L1_orig` adds **`{r_l1 - r_ch4:+.2f} pp/yr`** (`{r_l1:+.2f}%` vs `{r_ch4:+.2f}%`).")
    a("- Fixed rule specification (zero tuning): equal-weight `0.25` cross-sectional z-score composite (winsorized `±3σ`) of `-log(pit_float_mcap)`, `-ret20`, `-vol20`, `-log(turnover20)`.")
    a("")

    # Per-year table for Action 7
    a("## 2. Action 7 Per-Year Comparison (Canonical Lens, PIT ST)")
    a("")
    a("| Year | `CH4_Rule_M30` LogG (MDD) | `L1_orig_M30` LogG (MDD) | `L_V1_yrank5_M30` LogG (MDD) | `L_V1 − CH4` (pp) |")
    a("|---|---:|---:|---:|---:|")
    for span_key in ("discovery", "replication"):
        ad = payload[span_key]["action7"]["arms"]
        yrs = sorted(ad["CH4_Rule_M30"]["per_year_canonical"].keys())
        for yr in yrs:
            c0 = ad["CH4_Rule_M30"]["per_year_canonical"][yr]
            c1 = ad["L1_orig_M30"]["per_year_canonical"][yr]
            c2 = ad["L_V1_yrank5_M30"]["per_year_canonical"][yr]
            diff = c2["logg_pct"] - c0["logg_pct"]
            a(
                f"| {yr} | `{c0['logg_pct']:+.2f}%` (`{c0['mdd_pct']:.1f}%`) | "
                f"`{c1['logg_pct']:+.2f}%` (`{c1['mdd_pct']:.1f}%`) | "
                f"`{c2['logg_pct']:+.2f}%` (`{c2['mdd_pct']:.1f}%`) | **`{diff:+.2f}`** |"
            )

    a("")
    a("---")
    a("")
    a("## 3. Action 6 — Auction Limit-Price Rule Full Grid (No Winner Chosen)")
    a("")
    a("Buy limit placed before auction at `prev_close × (1 + x)` (unfilled slots stay in cash until next rebalance; no cascade to rank 31). Sells at market-at-open (`sell_mkt_open`) or limit `prev_close × (1 - 3%)` (`sell_lim_m3pct`, unfilled retries next open). Opportunity cost = 5-day forward `open(t) → open(t+5)` return of missed-by-limit names vs filled names.")
    a("")

    for span_key, span_lbl in (("discovery", "Discovery (2013-04..2021-12)"), ("replication", "Replication (2022–24)")):
        a(f"### 3.{1 if span_key == 'discovery' else 2} {span_lbl}")
        a("")
        for arm_name in ("L1_orig_M30", "L_V1_yrank5_M30"):
            a(f"#### {arm_name}")
            a("")
            a("| Buy Limit | Sell Rule | LogG | MDD | Cash % | Buy Fill % (`miss`) | Sell Fill % | Missed 5d O→O (mean / med) | Filled 5d O→O (mean / med) | Opp Cost (Missed − Filled) |")
            a("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            grid = payload[span_key]["action6"][arm_name]
            for s_tag, s_lbl in (("sell_mkt_open", "Mkt Open"), ("sell_lim_m3pct", "Lim -3%")):
                for b_tag, b_lbl in (
                    ("buy_lim_1pct", "+1%"),
                    ("buy_lim_2pct", "+2%"),
                    ("buy_lim_3pct", "+3%"),
                    ("buy_lim_5pct", "+5%"),
                    ("buy_limit_up", "Limit-Up"),
                ):
                    cell = grid[f"{b_tag}__{s_tag}"]
                    m = cell["metrics"]
                    opp = cell["opportunity_cost"]
                    if opp is not None and opp["missed_5d_open_to_open"]["n"] > 0 and opp["filled_5d_open_to_open"]["n"] > 0:
                        mm = opp["missed_5d_open_to_open"]
                        fm = opp["filled_5d_open_to_open"]
                        m_str = f"`{mm['mean_pct']:+.2f}%` / `{mm['median_pct']:+.2f}%` (n={mm['n']})"
                        f_str = f"`{fm['mean_pct']:+.2f}%` / `{fm['median_pct']:+.2f}%`"
                        oc_str = f"`{mm['mean_pct'] - fm['mean_pct']:+.2f}%`"
                    else:
                        m_str, f_str, oc_str = "—", "—", "—"
                    sf_str = f"`{cell['sell_fill_rate_pct']:.1f}%`" if cell["sell_limit"] is not None else "100% (mkt)"
                    bf_str = f"`{cell['buy_fill_rate_pct']:.1f}%` ({cell['buy_misses_by_limit']})" if cell["buy_limit"] is not None else "baseline"
                    a(
                        f"| {b_lbl} | {s_lbl} | `{m['logg_pct']:+.2f}%` | `{m['mdd_pct']:.2f}%` | `{m['mean_cash_pct']:.1f}%` | "
                        f"{bf_str} | {sf_str} | {m_str} | {f_str} | {oc_str} |"
                    )
            a("")

    out_md = OUT_DIR / "REPORT_REALISM.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {out_md}", flush=True)


def _log_looks(payload: dict[str, Any]) -> None:
    ts = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    d7 = payload["discovery"]["action7"]["arms"]
    r7 = payload["replication"]["action7"]["arms"]
    entry_a7 = {
        "trial_family": "l7_v1_converge",
        "scope": "v1_converge_action7_transparent_rule",
        "timestamp": ts,
        "test_access": False,
        "holdout_access": False,
        "max_date_read": "2024-12-31",
        "exp_id": "E065",
        "idea_id": "I077",
        "st_source": "pit_st_history",
        "disc_ch4_p5_logg_pct": d7["CH4_Rule_M30"]["phase5_canonical"]["mean_logg_pct"],
        "disc_l1_p5_logg_pct": d7["L1_orig_M30"]["phase5_canonical"]["mean_logg_pct"],
        "disc_lv1_p5_logg_pct": d7["L_V1_yrank5_M30"]["phase5_canonical"]["mean_logg_pct"],
        "rep_ch4_p5_logg_pct": r7["CH4_Rule_M30"]["phase5_canonical"]["mean_logg_pct"],
        "rep_l1_p5_logg_pct": r7["L1_orig_M30"]["phase5_canonical"]["mean_logg_pct"],
        "rep_lv1_p5_logg_pct": r7["L_V1_yrank5_M30"]["phase5_canonical"]["mean_logg_pct"],
        "report": "research_reframe/l7/v1_converge/results/realism/REPORT_REALISM.md",
    }
    entry_a6 = {
        "trial_family": "l7_v1_converge",
        "scope": "v1_converge_action6_auction_limit",
        "timestamp": ts,
        "test_access": False,
        "holdout_access": False,
        "max_date_read": "2024-12-31",
        "exp_id": "E065",
        "idea_id": "I077",
        "st_source": "pit_st_history",
        "grid_cells_per_arm": 10,
        "arms": ["L1_orig_M30", "L_V1_yrank5_M30"],
        "winner_selected": None,
        "report": "research_reframe/l7/v1_converge/results/realism/REPORT_REALISM.md",
    }
    with ATTEMPTS_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry_a7, ensure_ascii=False) + "\n")
        fh.write(json.dumps(entry_a6, ensure_ascii=False) + "\n")
    print(f"Logged 2 looks (Action 7 & Action 6) to {ATTEMPTS_PATH}", flush=True)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--no-log-look", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hpaths = resolve_histx_paths(ROOT)
    s0b = json.loads(S0B_SUMMARY_PATH.read_text(encoding="utf-8"))

    disc = _run_span_studies("discovery", DISC_START, DISC_END, hpaths)
    rep = _run_span_studies("replication", REP_START, REP_END, hpaths)

    payload = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "max_date_read": "2024-12-31",
        "st_source": EXEC_V2_USER_CANONICAL.st_source,
        "discovery": disc,
        "replication": rep,
    }
    out_js = OUT_DIR / "realism_summary.json"
    out_js.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_js}", flush=True)

    _write_report(payload, s0b)
    if not args.no_log_look:
        _log_looks(payload)


if __name__ == "__main__":
    main()
