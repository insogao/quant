"""Frozen Size- & Liquidity-Matched Random-30 Null Benchmark for L7 V1-CONVERGE (Amendment A3).

Extracted from `l7/v1_converge/study_s0b.py` and frozen by SHA-256 (`matched_null_sha256()`).
Spec: `research_reframe/l7_design/L7_V1_CONVERGE_SYNTHESIS_v0.2.md` §1 (S0b) & §11 (Amendment A3).

- PIT float-mcap = raw unadjusted `close` * PIT `float_shares` (fallback `total_shares`),
  joined strictly causally via `common/reference.load_share_capital` + `common/fund_data.shares_asof`.
- Matches the actual HELD positions of the target M=30 book via `K=50` nearest eligible twins
  in `(pit_mcap_pct, amt20_pct)` rank space across 3 consecutive matched layers (`~90` twins/day),
  with AR(1) pure-noise persistence (`ar1_rho=0.90`) for realistic `H=5, q=30%` rank-buffer turnover.
- Strictly deterministic given `seed`.
"""
from __future__ import annotations

import datetime as dt
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from research_reframe.common import reference as ref
from research_reframe.common.config import RESEARCH_POLICY, WindowPolicy
from research_reframe.common.exec_v2 import ExecV2Config, run_exec_v2_ledger
from research_reframe.common.fund_data import shares_asof
from research_reframe.common.ledger import LoserExitPolicy
from research_reframe.common.report import TRADING_DAYS_PER_YEAR_CN
from research_reframe.common.stats import Z_MDE_80, cdar_95, ulcer_index
from research_reframe.ledger.core import file_sha256

MIN_EXAM_NULL_DRAWS: int = 250
DEFAULT_AR1_RHO: float = 0.90
DEFAULT_KNN: int = 50
DEFAULT_N_LAYERS: int = 3
Z_80_ONE_SIDED: float = 0.8416212335729143


def matched_null_sha256() -> str:
    """Return SHA-256 hex digest of this frozen matched_null.py module."""
    return file_sha256(Path(__file__).resolve())


def build_pit_float_mcap_array(
    prepared: tuple[Any, ...],
    elig_by_date: dict[dt.date, set[int]],
    max_date: dt.date,
) -> tuple[np.ndarray, dict[str, float]]:
    """Build `(T, S)` float64 array of PIT float market cap = raw_close * PIT float_shares.

    Strictly respects `max_date` (uses `load_share_capital(max_date=max_date + 1 day)` capped by
    the holdout guard inside `common/reference.py`, and `shares_asof` with `available_date <= date`).
    """
    dates, sid, arrays = prepared
    inv_sid = {idx: sym for sym, idx in sid.items()}
    close_arr = arrays["close"]
    T, S = close_arr.shape

    cap_bound = max_date + dt.timedelta(days=1)
    cap_pl = ref.load_share_capital(max_date=cap_bound)
    cap_pd = cap_pl.to_pandas()
    cap_pd["available_date"] = pd.to_datetime(cap_pd["available_date"]).astype("datetime64[ns]")

    ti_list, si_list = [], []
    for t_idx, ts in enumerate(dates):
        d_dt = ts.date()
        if d_dt > max_date:
            continue
        es = elig_by_date.get(d_dt)
        if not es:
            continue
        e_arr = np.fromiter(es, dtype=np.int32)
        ok = np.isfinite(close_arr[t_idx, e_arr]) & (close_arr[t_idx, e_arr] > 0.0)
        e_ok = e_arr[ok]
        if len(e_ok) > 0:
            ti_list.append(np.full(len(e_ok), t_idx, dtype=np.int32))
            si_list.append(e_ok)

    ti_all = np.concatenate(ti_list)
    si_all = np.concatenate(si_list)
    panel_pd = pd.DataFrame(
        {
            "date": pd.to_datetime([dates[t] for t in ti_all]).astype("datetime64[ns]"),
            "symbol": [inv_sid[s] for s in si_all],
            "_ti": ti_all,
            "_si": si_all,
        }
    )
    joined = shares_asof(panel_pd, cap_pd, date_col="date", symbol_col="symbol")
    fsh = joined["float_shares"].to_numpy(dtype=np.float64)
    tsh = joined["total_shares"].to_numpy(dtype=np.float64)
    sh = np.where(np.isfinite(fsh) & (fsh > 0.0), fsh, np.where(np.isfinite(tsh) & (tsh > 0.0), tsh, np.nan))

    mcap = np.full((T, S), np.nan, dtype=np.float64)
    ti_j = joined["_ti"].to_numpy(dtype=np.int32)
    si_j = joined["_si"].to_numpy(dtype=np.int32)
    mcap[ti_j, si_j] = close_arr[ti_j, si_j].astype(np.float64) * sh

    cov_float = float(np.mean(np.isfinite(fsh) & (fsh > 0.0)))
    cov_any = float(np.mean(np.isfinite(sh)))
    return mcap, {
        "float_shares_cov": round(cov_float, 5),
        "any_shares_cov": round(cov_any, 5),
        "n_elig_pairs": int(len(ti_all)),
    }


def precompute_strata_plan(
    dates: list[pd.Timestamp] | pd.DatetimeIndex,
    signals: dict[pd.Timestamp, list[int]],
    pit_mcap: np.ndarray,
    amt20: np.ndarray,
    held_by_day: dict[int, list[int]],
    *,
    k_nn: int = DEFAULT_KNN,
    top_m: int = 30,
) -> dict[pd.Timestamp, dict[str, Any]]:
    """Match each stock actually HELD by the target M=30 book to its `k_nn` nearest eligible twins
    in cross-sectional `(pit_mcap_pct, amt20_pct)` rank space.
    """
    did = {ts: idx for idx, ts in enumerate(dates)}
    plan: dict[pd.Timestamp, dict[str, Any]] = {}

    for ts in sorted(signals.keys()):
        rk = signals[ts]
        t_idx = did.get(ts)
        if t_idx is None or len(rk) < top_m:
            continue
        e_arr = np.asarray(rk, dtype=np.int32)
        N = len(e_arr)
        mv = pit_mcap[t_idx, e_arr]
        av = amt20[t_idx, e_arr]

        m_med = float(np.nanmedian(mv)) if np.any(np.isfinite(mv)) else 1.0
        a_med = float(np.nanmedian(av)) if np.any(np.isfinite(av)) else 1.0
        mv_f = np.where(np.isfinite(mv) & (mv > 0.0), mv, m_med)
        av_f = np.where(np.isfinite(av) & (av > 0.0), av, a_med)

        u_m = np.argsort(np.argsort(mv_f)).astype(np.float32) / float(max(N - 1, 1))
        u_a = np.argsort(np.argsort(av_f)).astype(np.float32) / float(max(N - 1, 1))

        sym_to_pos = {int(s): i for i, s in enumerate(e_arr)}
        h_syms = held_by_day.get(t_idx, [])
        h_pos = [sym_to_pos[int(s)] for s in h_syms if int(s) in sym_to_pos]
        if len(h_pos) < 5:
            h_pos = list(range(min(top_m, N)))

        hm = u_m[h_pos][:, None]
        ha = u_a[h_pos][:, None]
        dist2 = 4.0 * (u_m[None, :] - hm) ** 2 + (u_a[None, :] - ha) ** 2
        k_eff = min(k_nn, N)
        nn_pos = np.argpartition(dist2, k_eff - 1, axis=1)[:, :k_eff]
        nn_syms = e_arr[nn_pos]

        plan[ts] = {
            "e_arr": e_arr,
            "nn_syms": nn_syms,
            "t_idx": t_idx,
        }

    return plan


def make_matched_random_signals(
    plan: dict[pd.Timestamp, dict[str, Any]],
    n_syms: int,
    seed: int,
    *,
    ar1_rho: float = DEFAULT_AR1_RHO,
    n_layers: int = DEFAULT_N_LAYERS,
) -> dict[pd.Timestamp, list[int]]:
    """Generate one strictly deterministic size- & liquidity-matched random-30 ranking series."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n_syms).astype(np.float64)
    innov_sd = math.sqrt(max(1.0 - ar1_rho * ar1_rho, 1e-6))

    out: dict[pd.Timestamp, list[int]] = {}
    for ts in sorted(plan.keys()):
        z = ar1_rho * z + innov_sd * rng.standard_normal(n_syms)
        p = plan[ts]
        e_arr = p["e_arr"]
        nn_syms = p["nn_syms"]

        picked: list[int] = []
        picked_set: set[int] = set()
        z_nn = z[nn_syms]
        ord_nn = np.argsort(-z_nn, axis=1)
        H, K = nn_syms.shape
        ptrs = np.zeros(H, dtype=np.int32)

        for _layer in range(n_layers):
            slot_order = rng.permutation(H)
            for j in slot_order:
                ptr = int(ptrs[j])
                while ptr < K:
                    cand = int(nn_syms[j, ord_nn[j, ptr]])
                    ptr += 1
                    if cand not in picked_set:
                        picked.append(cand)
                        picked_set.add(cand)
                        break
                ptrs[j] = ptr

        rest = np.asarray([int(s) for s in e_arr if int(s) not in picked_set], dtype=np.int32)
        rest_sorted = rest[np.argsort(-z[rest])].tolist()
        out[ts] = picked + rest_sorted

    return out


def build_ew_size_matched_net(
    prepared: tuple[Any, ...],
    signals: dict[pd.Timestamp, list[int]],
    held_by_day: dict[int, list[int]],
    pit_mcap: np.ndarray,
    dts_scored: list[dt.date],
    *,
    top_m: int = 30,
) -> np.ndarray:
    """EW_SizeMatched_Net: daily return matching actual held PIT-mcap decile weights, net of 20bp/yr."""
    dates, sid, arrays = prepared
    close_arr = arrays["close"]
    factor_arr = arrays["factor"]
    hfq = close_arr * factor_arr
    did = {ts.date(): idx for idx, ts in enumerate(dates)}

    rets = np.zeros(len(dts_scored), dtype=np.float64)
    for k, d_dt in enumerate(dts_scored):
        t_idx = did.get(d_dt)
        if t_idx is None or t_idx == 0:
            continue
        prev_ts = dates[t_idx - 1]
        rk = signals.get(prev_ts)
        if not rk or len(rk) < top_m:
            continue
        e_arr = np.asarray(rk, dtype=np.int32)
        mv = pit_mcap[t_idx - 1, e_arr]
        ok = (
            np.isfinite(mv)
            & (mv > 0.0)
            & np.isfinite(hfq[t_idx - 1, e_arr])
            & np.isfinite(hfq[t_idx, e_arr])
            & (hfq[t_idx - 1, e_arr] > 0.0)
        )
        if ok.sum() < 50:
            continue
        e_ok = e_arr[ok]
        mv_ok = mv[ok]
        r_ok = np.clip((hfq[t_idx, e_ok] / hfq[t_idx - 1, e_ok]) - 1.0, -0.35, 0.35)
        dec = np.minimum((np.argsort(np.argsort(mv_ok)) * 10) // len(e_ok), 9)

        h_syms = held_by_day.get(t_idx - 1) or rk[:top_m]
        top_set = set(h_syms)
        top_mask = np.array([int(s) in top_set for s in e_ok], dtype=bool)
        if top_mask.sum() == 0:
            continue
        w_dec = np.bincount(dec[top_mask], minlength=10).astype(np.float64)
        w_dec /= w_dec.sum()

        day_r = 0.0
        for dc in range(10):
            if w_dec[dc] > 0:
                m_dc = dec == dc
                if np.any(m_dc):
                    day_r += w_dec[dc] * float(np.mean(r_ok[m_dc]))
        rets[k] = day_r - (0.0020 / TRADING_DAYS_PER_YEAR_CN)
    return rets


def run_matched_random_null(
    prepared: tuple[Any, ...],
    plan: dict[pd.Timestamp, dict[str, Any]],
    sg_map: dict[pd.Timestamp, dict[int, int]],
    policy: LoserExitPolicy,
    cfg: ExecV2Config,
    aux: dict[str, np.ndarray],
    *,
    score_start: dt.date,
    score_end: dt.date,
    max_allowed_date: dt.date,
    book_ann_logg: float,
    book_mdd: float,
    n_draws: int = MIN_EXAM_NULL_DRAWS,
    seed: int = 202612110,
    ar1_rho: float = DEFAULT_AR1_RHO,
    window_policy: WindowPolicy = RESEARCH_POLICY,
) -> dict[str, Any]:
    """Run `n_draws` matched-random-30 books under `cfg` and evaluate book vs null distribution.

    F11 fail-closed: any exec_v2 accounting identity AssertionError raises immediately (n_skipped == 0).
    """
    dates, sid, _ = prepared
    n_syms = len(sid)
    ss = np.random.SeedSequence(seed)
    c_seeds = ss.spawn(n_draws)

    null_loggs = np.empty(n_draws, dtype=np.float64)
    null_mdds = np.empty(n_draws, dtype=np.float64)
    null_ulcs = np.empty(n_draws, dtype=np.float64)
    null_cd95 = np.empty(n_draws, dtype=np.float64)
    for b in range(n_draws):
        sb = int(c_seeds[b].generate_state(1)[0])
        sigs_b = make_matched_random_signals(plan, n_syms, sb, ar1_rho=ar1_rho, n_layers=DEFAULT_N_LAYERS)
        df_b, _ = run_exec_v2_ledger(
            prepared,
            sigs_b,
            sg_map,
            policy,
            cfg=cfg,
            aux=aux,
            max_allowed_date=max_allowed_date,
            window_policy=window_policy,
        )
        sub = df_b.loc[
            (df_b["date"] >= pd.Timestamp(score_start)) & (df_b["date"] <= pd.Timestamp(score_end))
        ]
        r = sub["return_"].to_numpy(dtype=np.float64)
        lr = np.log1p(np.clip(r, -0.999999, None))
        null_loggs[b] = float(np.mean(lr) * TRADING_DAYS_PER_YEAR_CN)
        nav = np.cumprod(1.0 + r)
        peak = np.maximum.accumulate(np.r_[1.0, nav])[1:]
        null_mdds[b] = float(np.min(nav / peak - 1.0))
        null_ulcs[b] = float(ulcer_index(r))
        null_cd95[b] = float(cdar_95(r))
    n_skipped = 0

    med_logg = float(np.median(null_loggs))
    p80_logg = float(np.percentile(null_loggs, 80))
    p95_logg = float(np.percentile(null_loggs, 95))
    sd_logg = float(np.std(null_loggs, ddof=1))
    med_mdd = float(np.median(null_mdds))
    pctile = float(np.mean(null_loggs <= book_ann_logg) * 100.0)

    return {
        "matched_null_sha256": matched_null_sha256(),
        "n_draws": int(n_draws),
        "n_skipped_identity": int(n_skipped),
        "seed": int(seed),
        "ar1_rho": float(ar1_rho),
        "null_ann_logg_median": round(med_logg, 6),
        "null_ann_logg_sd": round(sd_logg, 6),
        "null_ann_logg_p80": round(p80_logg, 6),
        "null_ann_logg_p95": round(p95_logg, 6),
        "null_mdd_median": round(med_mdd, 6),
        "null_ulcer_median": round(float(np.median(null_ulcs)), 6),
        "null_cdar95_median": round(float(np.median(null_cd95)), 6),
        "book_ann_logg": round(float(book_ann_logg), 6),
        "book_excess_vs_null_median": round(float(book_ann_logg - med_logg), 6),
        "book_null_percentile": round(pctile, 2),
        "book_mdd": round(float(book_mdd), 6),
        "pass_logg_gt_median": bool(book_ann_logg > med_logg),
        "pass_pctile_ge_80": bool(pctile >= 80.0),
        "pass_mdd_le_null_median": bool(book_mdd >= med_mdd),  # MDD is negative; >= means shallower
    }


def compute_a3_power_statement(
    *,
    s0b_summary_path: Path | None = None,
    s0b_disc_sd_ann: float | None = None,
    s0b_disc_days: int | None = None,
    s0b_rep_sd_ann: float | None = None,
    s0b_rep_days: int | None = None,
    exam_days: int = 420,
) -> dict[str, Any]:
    """Compute Amendment A3 420-day MDE80 power statement from S0b null dispersion (F24: reads s0b_summary.json)."""
    import json
    from research_reframe.common.paths import quant_root

    sp = s0b_summary_path or (quant_root() / "research_reframe/l7/v1_converge/results/s0b/s0b_summary.json")
    s0b_sha: str | None = None
    if sp.exists() and (s0b_disc_sd_ann is None or s0b_rep_sd_ann is None):
        s0b_sha = file_sha256(sp)
        raw = json.loads(sp.read_text(encoding="utf-8"))
        d_all = raw["discovery"]["slices"]["ALL"]
        rep_k = "replication_full" if "replication_full" in raw else [k for k in raw if "rep" in k.lower()][0]
        r_all = raw[rep_k]["slices"]["ALL"]
        if s0b_disc_sd_ann is None:
            s0b_disc_sd_ann = float(d_all["MatchedRandom30_Null"]["logg_sd_pct"]) / 100.0
        if s0b_disc_days is None:
            s0b_disc_days = int(d_all["L1_M30"]["n_days"])
        if s0b_rep_sd_ann is None:
            s0b_rep_sd_ann = float(r_all["MatchedRandom30_Null"]["logg_sd_pct"]) / 100.0
        if s0b_rep_days is None:
            s0b_rep_days = int(r_all["L1_M30"]["n_days"])

    if s0b_disc_sd_ann is None or s0b_rep_sd_ann is None or s0b_disc_days is None or s0b_rep_days is None:
        raise FileNotFoundError(f"S0b summary missing at {sp} and explicit null SDs were not supplied (F24).")

    sd_420_from_disc = float(s0b_disc_sd_ann) * math.sqrt(float(s0b_disc_days) / float(exam_days))
    sd_420_from_rep = float(s0b_rep_sd_ann) * math.sqrt(float(s0b_rep_days) / float(exam_days))
    # For the p80 gate (threshold = null_med + z_0.80 * sd_420), 80% power requires true excess = 2 * z_0.80 * sd_420
    # Standard two-sided alpha=5%, 80% power requires Z_MDE_80 * sd_420
    return {
        "exam_window_days": int(exam_days),
        "s0b_summary_sha256": s0b_sha,
        "from_s0b_discovery_2132d": {
            "source_null_sd_ann_pct": round(s0b_disc_sd_ann * 100.0, 3),
            "scaled_420d_sd_ann_pct": round(sd_420_from_disc * 100.0, 3),
            "mde80_p80_gate_ann_pp": round(2.0 * Z_80_ONE_SIDED * sd_420_from_disc * 100.0, 2),
            "mde80_twosided_5pct_ann_pp": round(Z_MDE_80 * sd_420_from_disc * 100.0, 2),
        },
        "from_s0b_replication_726d": {
            "source_null_sd_ann_pct": round(s0b_rep_sd_ann * 100.0, 3),
            "scaled_420d_sd_ann_pct": round(sd_420_from_rep * 100.0, 3),
            "mde80_p80_gate_ann_pp": round(2.0 * Z_80_ONE_SIDED * sd_420_from_rep * 100.0, 2),
            "mde80_twosided_5pct_ann_pp": round(Z_MDE_80 * sd_420_from_rep * 100.0, 2),
        },
    }
