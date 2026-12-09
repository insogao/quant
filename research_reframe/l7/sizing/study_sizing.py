"""Portable Cloud/Local CPU runner for L7 SIZING v0.2 (I070 / E060):
Discrete `p/b` Kelly Tilt (Leg A) + Descriptive Exposure Leg (Leg B, FAILED at Stage 0).

Spec: `research_reframe/l7_design/L7_SIZING_SYNTHESIS_v0.2.md` & frozen `PREREG_SIZING.md`.
STRICT GUARANTEES:
- Portable via `common/paths.py` (`QUANT_DATA_ROOT`); zero hardcoded Windows paths.
- Hard date cap `<= 2024-12-31` asserted on every input, trade ledger, calibration, and output.
- Sharded by variant group: `--group core`, `--group leg_b`, `--group sec_kelly`, `--group sec_rebal_models`,
  plus `--aggregate-only`.
- Pre-unblinding Gate 2 decisions locked in PREREG_SIZING.md:
  * Stage 0 FAILED -> Leg B (B1/B2) counts as FAILED_STAGE0; Holm stays fixed at m = 3 (B1/B2 spent); A1 is sole primary.
  * Cost unit locked to `exact_net_payoff` (`b_net = (w - c)/(l + c)`); `literal_minus_c` is descriptive secondary S12.
"""
from __future__ import annotations

import os

_DEF_THREADS = int(os.environ.get("SIZING_THREADS", os.environ.get("POLARS_MAX_THREADS", "4")))
os.environ.setdefault("POLARS_MAX_THREADS", str(_DEF_THREADS))
os.environ.setdefault("OMP_NUM_THREADS", str(_DEF_THREADS))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import datetime as dt
import gc
import hashlib
import json
import math
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats as sp_stats

from research_reframe.common.config import MAX_ALLOWED_DATE, assert_max_date_le_2024
from research_reframe.common.exec_v2 import (
    EXEC_V2_DEFAULT,
    EXEC_V2_USER_FEE,
    ExecV2Config,
    at_limit_exec_v2,
    classify_board_sym,
    compute_stale_exit_cashflow,
    compute_user_buy_value,
    compute_user_fees,
    is_bse_sym,
    is_near_limit_exec_v2,
    near_limit_crn_u,
)
from research_reframe.common.ledger import LoserExitPolicy
from research_reframe.common.paths import quant_root
from research_reframe.common.report import TRADING_DAYS_PER_YEAR_CN
from research_reframe.decision_v3 import COMPONENTS, compute_buy_value, compute_fees
from research_reframe.l7.histx.data_histx import build_span_benchmarks, load_histx_span, resolve_histx_paths
from research_reframe.l7.histx.overlays import compute_size_vol_adjusted_alpha
from research_reframe.l7.sizing.calibration import (
    DEFAULT_POLICY,
    DISC_EVAL_START,
    DISC_MAX_DATE,
    PBCellModel,
    REP_MAX_DATE,
    REP_START,
    _build_score_and_vol_tercile_arrays,
    build_quarterly_refit_dates,
    build_v0_span_artifacts,
    compute_causal_stock_costs,
    compute_cost_adjusted_fstar,
    fit_pb_cells,
    project_kelly_weights,
)

SEED_BOOT: int = 20261210
SEED_SHUF: int = 20261211
EX_EP_START: dt.date = dt.date(2024, 9, 1)
EX_EP_END: dt.date = dt.date(2024, 11, 30)

PROTOCOL_SENTENCE: str = (
    "2022–2024 is used as a development set, but 44 prior results on this period were visible to the "
    "architect, so it is not a blind validation of those earlier conclusions."
)

DRAWDOWN_WINDOWS: tuple[tuple[str, dt.date, dt.date], ...] = (
    ("2015-06..09", dt.date(2015, 6, 1), dt.date(2015, 9, 30)),
    ("2016-01", dt.date(2016, 1, 1), dt.date(2016, 1, 31)),
    ("2018", dt.date(2018, 1, 1), dt.date(2018, 12, 31)),
)

ALL_GROUPS: tuple[str, ...] = ("core", "leg_b", "sec_kelly", "sec_rebal_models")
SEC_IDS: tuple[str, ...] = (
    "S01_k20",
    "S02_k100",
    "S03_cap2",
    "S04_cap5",
    "S05_sunk_exit",
    "S06_addon_dip",
    "S07_addon_dip_noband",
    "S08_n2_only",
    "S09_l1_n2_avg",
    "S10_floor0",
    "S11_floor50",
    "S12_literal_c",
    "S13_half_kelly_ew",
    "S14_cap300k",
)


@dataclass(frozen=True)
class SizingVariantSpec:
    """Declarative specification for one SIZING portfolio variant."""

    name: str
    weight_mode: str = "kelly"  # "ew_parity" | "kelly" | "invvar" | "half_kelly_ew"
    k_shrink: float = 50.0
    cap: float = 0.03
    floor: float = 0.0025
    cost_mode: str = "exact_net_payoff"  # "exact_net_payoff" | "literal_minus_c"
    rebalance_mode: str = "drift"  # "drift" | "target_rebal"
    rebal_band: float = 0.25  # relative band for target_rebal; 0.0 = strict
    rebal_every: int = 5  # days between target rebalances
    exit_rule: str = "rank_buffer"  # "rank_buffer" | "sunk_cost_model"
    exposure_mode: str = "full"  # "full" | "dynamic" | "const"
    exposure_floor: float = 0.30
    const_exposure: float = 1.0
    capital: float = 1_000_000.0
    fee_lens: str = "user_fee"  # "user_fee" | "canonical" | "vwap5" | "nearlimit50"
    score_source: str = "l1"  # "l1" | "n2" | "l1_n2_avg"
    ex_bse: bool = False  # used for replication ex-BSE ledger lens


def _make_exec_cfg(fee_lens: str) -> ExecV2Config:
    if fee_lens == "user_fee":
        return EXEC_V2_USER_FEE
    if fee_lens == "canonical":
        return EXEC_V2_DEFAULT
    if fee_lens == "vwap5":
        return replace(EXEC_V2_USER_FEE, use_vwap5_fill=True)
    if fee_lens == "nearlimit50":
        return replace(EXEC_V2_USER_FEE, near_limit_fill_prob=0.50, near_limit_seed=20261207)
    raise ValueError(f"Unknown fee_lens: {fee_lens!r}")


def project_invvar_weights(
    vol20: np.ndarray,
    vol20_q10_floor: float,
    *,
    cap: float = 0.03,
    floor: float = 0.0025,
) -> np.ndarray:
    """Inverse-variance control weighting `w_i ∝ 1 / max(vol20_i, floor)^2` projected onto `[floor, cap]`."""
    v = np.asarray(vol20, dtype=np.float64)
    v_med = float(np.nanmedian(v)) if np.any(np.isfinite(v)) else 0.025
    v_clean = np.where(np.isfinite(v) & (v > 0.0), v, v_med)
    v_eff = np.maximum(v_clean, max(vol20_q10_floor, 1e-4))
    inv_v = 1.0 / (v_eff * v_eff)
    w, _ = project_kelly_weights(inv_v, cap=cap, floor=floor)
    return w


def run_weighted_exec_v2_ledger(
    prepared: tuple[pd.DatetimeIndex, dict[str, int], dict[str, np.ndarray]],
    signals: dict[pd.Timestamp, list[int]],
    sg_map: dict[pd.Timestamp, dict[int, int]],
    raw_score: np.ndarray,
    vol_terc: np.ndarray,
    pb_models_by_date: dict[dt.date, PBCellModel],
    spec: SizingVariantSpec,
    *,
    policy: LoserExitPolicy = DEFAULT_POLICY,
    aux: dict[str, np.ndarray] | None = None,
    max_allowed_date: dt.date = MAX_ALLOWED_DATE,
    active_start_date: dt.date | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run weighted EXEC_v2 portfolio ledger supporting EW parity, Kelly tilt, InvVar, drift vs add-on-dip,
    sunk-cost model exit, and dynamic/constant exposure scaling, with exact daily NAV/cash identity (`< 1e-5`).

    During warm-up (`date < active_start_date`), uses standard V0 equal-weight Module B rules so every variant
    begins its scoring window from the exact same realistic steady-state book without day-1 startup shock.
    """
    assert max_allowed_date <= MAX_ALLOWED_DATE
    dates, sid, a = prepared
    max_ts = pd.Timestamp(max_allowed_date)
    assert dates.max() <= max_ts
    assert max(signals) <= max_ts

    cfg = _make_exec_cfg(spec.fee_lens)
    symbols = np.array(list(sid))
    boards = np.array([classify_board_sym(str(s)) for s in symbols])
    bse_mask = np.array([is_bse_sym(str(s)) for s in symbols], dtype=bool)
    date_strs = [d.strftime("%Y-%m-%d") for d in dates]

    aux = aux or {}
    st_arr = aux.get("st_proxy")
    ipo_age_arr = aux.get("ipo_age_days")
    ipo_pre_arr = aux.get("ipo_pre_2020")
    vwap5_arr = aux.get("vwap_5m")

    use_crn_near_limit = cfg.near_limit_fill_prob < 1.0
    crn_seed = int(cfg.near_limit_seed)
    _fee_fn = compute_user_fees if cfg.fee_mode == "user" else compute_fees
    _buy_val_fn = compute_user_buy_value if cfg.fee_mode == "user" else compute_buy_value

    first = int(dates.get_indexer([min(signals)])[0])
    capital = float(spec.capital)
    sleeve: dict[str, Any] = {"cash": capital, "pos": {}}
    n_syms = len(sid)
    last = np.zeros(n_syms, dtype=np.float64)
    last_sigma = np.full(n_syms, 0.02, dtype=np.float64)
    last_amount = np.full(n_syms, 1e7, dtype=np.float64)
    seen = np.full(n_syms, -100000, dtype=int)

    # Causal rolling O_t history for dynamic exposure e_t = clip(O_t / O_ref, floor, 1.0)
    ot_hist: list[float] = []
    # Pending target instructions computed strictly at close of day (i-1) for execution at open(i)
    pending_rebal_trims: dict[int, float] = {}  # sym -> target dollar reduction
    pending_rebal_adds: dict[int, float] = {}  # sym -> target dollar addition
    pending_entry_weights: dict[int, float] = {}  # sym -> target dollar budget on new entry
    pending_exposure: float = 1.0
    pending_ot: float = float("nan")
    pending_topup_loser_syms: set[int] = set()

    rows: list[dict[str, Any]] = []
    topup_events: list[dict[str, Any]] = []
    prev_nav = capital
    max_identity = 0.0
    total_fee_acc = 0.0
    total_turnover_acc = 0.0
    n_trades = 0
    n_topups = 0
    n_topup_losers = 0
    n_stale = 0

    for i in range(first, len(dates)):
        date = dates[i]
        d_val = date.date()
        date_str = date_strs[i]
        prior = dates[i - 1] if i > 0 else None
        prior_d = prior.date() if prior is not None else None
        ranking = signals.get(prior) if prior is not None else None
        if ranking is not None and spec.ex_bse:
            ranking = [s for s in ranking if not bse_mask[s]]
        prior_sg = sg_map.get(prior.normalize(), {}) if prior is not None else {}

        # Active scoring/sizing mode begins once active_start_date is reached (and pb model exists)
        in_active_mode = (
            spec.weight_mode != "ew_parity"
            and (active_start_date is None or d_val >= active_start_date)
            and (prior_d is not None and (spec.weight_mode == "invvar" or prior_d in pb_models_by_date))
        )

        def px(symbol: int, col: str) -> float:
            p_raw = float(a[col][i, symbol])
            fac = float(a["factor"][i, symbol])
            return p_raw * fac if (np.isfinite(p_raw) and np.isfinite(fac)) else float(last[symbol])

        def exec_raw_px(symbol: int) -> float:
            if cfg.use_vwap5_fill and vwap5_arr is not None:
                v5 = float(vwap5_arr[i, symbol])
                if np.isfinite(v5) and v5 > 0.0:
                    return v5
            return float(a["open"][i, symbol])

        def _check_at_limit(sym: int, px_raw: float, ref_px: float, up: bool) -> bool:
            st_flag = bool(st_arr[i, sym]) if st_arr is not None else False
            age = float(ipo_age_arr[i, sym]) if ipo_age_arr is not None else 999.0
            pre = bool(ipo_pre_arr[sym]) if ipo_pre_arr is not None else True
            return at_limit_exec_v2(
                str(symbols[sym]), date, px_raw, ref_px, up, is_st=st_flag, ipo_age_days=age, ipo_pre_2020=pre
            )

        def get_cost_inputs(sym: int, pos: dict[str, Any] | None = None) -> tuple[float, float]:
            sig = float(last_sigma[sym])
            amt = float(last_amount[sym])
            if pos is not None:
                if not np.isfinite(sig) or sig <= 0.0:
                    sig = float(pos["sigma"])
                if not np.isfinite(amt) or amt <= 0.0:
                    amt = float(pos["amount"])
            return (sig if np.isfinite(sig) and sig > 0.0 else 0.02), (amt if np.isfinite(amt) and amt > 0.0 else 1e7)

        def is_buy_blocked(sym: int) -> bool:
            op = float(a["open"][i, sym])
            oneprice = float(a["high"][i, sym]) == float(a["low"][i, sym])
            ref_col = "reference_close" if policy.adjust_limit_reference else "prev_close"
            ref_px = float(a[ref_col][i, sym])
            upper = _check_at_limit(sym, op, ref_px, True)
            suspect = a["suspect_action"][i, sym] == 1
            if cfg.buy_blocks and (((oneprice or cfg.block_opening_limit_buy) and upper) or suspect):
                return True
            if use_crn_near_limit:
                st_flag = bool(st_arr[i, sym]) if st_arr is not None else False
                age = float(ipo_age_arr[i, sym]) if ipo_age_arr is not None else 999.0
                pre = bool(ipo_pre_arr[sym]) if ipo_pre_arr is not None else True
                if is_near_limit_exec_v2(str(symbols[sym]), date, op, ref_px, True, is_st=st_flag, ipo_age_days=age, ipo_pre_2020=pre):
                    if near_limit_crn_u(date_str, str(symbols[sym]), "buy", crn_seed) >= cfg.near_limit_fill_prob:
                        return True
            return False

        def is_sell_blocked(sym: int) -> tuple[bool, bool]:
            """Returns `(blocked, untradable)`."""
            op = float(a["open"][i, sym])
            fac = float(a["factor"][i, sym])
            tradable = np.isfinite(op) and np.isfinite(fac) and float(a["amount"][i, sym]) > 0.0
            if not tradable:
                return True, True
            oneprice = float(a["high"][i, sym]) == float(a["low"][i, sym])
            ref_col = "reference_close" if policy.adjust_limit_reference else "prev_close"
            ref_px = float(a[ref_col][i, sym])
            lower_open = _check_at_limit(sym, op, ref_px, False)
            suspect = a["suspect_action"][i, sym] == 1
            if cfg.sell_blocks and (((oneprice or cfg.block_opening_limit_sell) and lower_open) or suspect):
                return True, False
            if use_crn_near_limit:
                st_flag = bool(st_arr[i, sym]) if st_arr is not None else False
                age = float(ipo_age_arr[i, sym]) if ipo_age_arr is not None else 999.0
                pre = bool(ipo_pre_arr[sym]) if ipo_pre_arr is not None else True
                if is_near_limit_exec_v2(str(symbols[sym]), date, op, ref_px, False, is_st=st_flag, ipo_age_days=age, ipo_pre_2020=pre):
                    if near_limit_crn_u(date_str, str(symbols[sym]), "sell", crn_seed) >= cfg.near_limit_fill_prob:
                        return True, False
            return False, False

        open_before = sleeve["cash"] + sum(p["qty"] * px(s, "open") for s, p in sleeve["pos"].items())
        day_fee = 0.0
        day_turnover = 0.0
        writeoff = 0.0
        slip_total = 0.0

        def force_stale_exit(sym: int) -> None:
            nonlocal writeoff, n_stale
            pos = sleeve["pos"][sym]
            val_last = float(pos["qty"]) * float(last[sym])
            rec, loss = compute_stale_exit_cashflow(val_last, cfg.stale_haircut)
            sleeve["cash"] = float(sleeve["cash"] + rec)
            writeoff += loss
            n_stale += 1
            del sleeve["pos"][sym]

        def execute_sell_full(sym: int) -> bool:
            nonlocal day_fee, day_turnover, slip_total, n_trades
            pos = sleeve["pos"][sym]
            if i <= int(pos["entry_i"]):
                return False  # T+1 strict
            blk, untrad = is_sell_blocked(sym)
            if blk:
                pos["pending_exit"] = True
                if untrad and cfg.stale_days is not None and (i - int(seen[sym])) >= cfg.stale_days:
                    force_stale_exit(sym)
                return False
            op = float(a["open"][i, sym])
            fac = float(a["factor"][i, sym])
            fill_px = exec_raw_px(sym)
            value = float(pos["qty"]) * fill_px * fac
            mark_open = float(pos["qty"]) * op * fac
            sig, amt = get_cost_inputs(sym, pos)
            cost = dict.fromkeys(COMPONENTS, 0.0) if policy.costfree else _fee_fn(value, sig, amt, True, date, fill_px, policy.spread_mode)
            fee = sum(cost.values())
            if fee > value + sleeve["cash"]:
                return False
            sleeve["cash"] = float(sleeve["cash"] + value - fee)
            day_fee += fee
            day_turnover += value
            slip_total += value - mark_open
            n_trades += 1
            del sleeve["pos"][sym]
            return True

        def execute_sell_partial(sym: int, sell_dollar: float) -> bool:
            """Trim an existing T+1-eligible holding by ~`sell_dollar` (lot-rounded)."""
            nonlocal day_fee, day_turnover, slip_total, n_trades
            pos = sleeve["pos"].get(sym)
            if pos is None or i <= int(pos["entry_i"]) or sell_dollar <= 1.0:
                return False
            blk, _ = is_sell_blocked(sym)
            if blk:
                return False
            op = float(a["open"][i, sym])
            fac = float(a["factor"][i, sym])
            fill_px = exec_raw_px(sym)
            if fill_px <= 0 or fac <= 0:
                return False
            cur_val = float(pos["qty"]) * fill_px * fac
            if sell_dollar >= 0.95 * cur_val:
                return execute_sell_full(sym)
            lot = 200 if boards[sym] == "star" else 100
            raw_sh = sell_dollar / (fill_px * fac)
            # Round down to lot; keep at least 1 lot remaining
            max_sh = float(pos["qty"]) - lot
            if max_sh < lot:
                return False
            sh_sell = float(min(max_sh, math.floor(raw_sh / lot) * lot))
            if sh_sell < lot:
                return False
            value = sh_sell * fill_px * fac
            mark_open = sh_sell * op * fac
            sig, amt = get_cost_inputs(sym, pos)
            cost = dict.fromkeys(COMPONENTS, 0.0) if policy.costfree else _fee_fn(value, sig, amt, True, date, fill_px, policy.spread_mode)
            fee = sum(cost.values())
            if fee > value + sleeve["cash"]:
                return False
            sleeve["cash"] = float(sleeve["cash"] + value - fee)
            pos["qty"] = float(pos["qty"]) - sh_sell
            day_fee += fee
            day_turnover += value
            slip_total += value - mark_open
            n_trades += 1
            return True

        def execute_buy(sym: int, ticket_budget: float, sg_entry: int, *, allow_add: bool = False) -> bool:
            nonlocal day_fee, day_turnover, slip_total, n_trades, n_topups, n_topup_losers
            if ticket_budget <= 1.0 or sleeve["cash"] <= 1.0:
                return False
            op = float(a["open"][i, sym])
            fac = float(a["factor"][i, sym])
            if not np.isfinite(op) or not np.isfinite(fac) or float(a["amount"][i, sym]) <= 0.0:
                return False
            if is_buy_blocked(sym):
                return False
            fill_px = exec_raw_px(sym)
            if not np.isfinite(fill_px) or fill_px <= 0.0:
                return False
            sig, amt = get_cost_inputs(sym, None)
            avail = min(float(ticket_budget), float(sleeve["cash"]))
            value = _buy_val_fn(avail, sig, amt, policy.costfree, fill_px, policy.spread_mode)
            lot = 200 if boards[sym] == "star" else 100
            if policy.lots:
                sh = math.floor(value / (fill_px * fac) / lot) * lot
                if sh < lot:
                    return False
                value = float(sh * fill_px * fac)
            else:
                sh = value / (fill_px * fac)
            if value <= 0.0:
                return False
            cost = dict.fromkeys(COMPONENTS, 0.0) if policy.costfree else _fee_fn(value, sig, amt, False, date, fill_px, policy.spread_mode)
            fee = sum(cost.values())
            if value + fee > sleeve["cash"] + 1e-8:
                if policy.lots:
                    sh = sh - lot
                    if sh < lot:
                        return False
                    value = float(sh * fill_px * fac)
                    cost = dict.fromkeys(COMPONENTS, 0.0) if policy.costfree else _fee_fn(value, sig, amt, False, date, fill_px, policy.spread_mode)
                    fee = sum(cost.values())
                    if value + fee > sleeve["cash"] + 1e-8:
                        return False
                else:
                    return False

            mark_open = float(sh * op * fac)
            sleeve["cash"] = float(sleeve["cash"] - value - fee)
            day_fee += fee
            day_turnover += value
            slip_total += mark_open - value
            n_trades += 1

            if sym in sleeve["pos"] and allow_add:
                pos = sleeve["pos"][sym]
                old_qty = float(pos["qty"])
                old_cost = old_qty * float(pos["entry_fill_adj"])
                new_qty = old_qty + float(sh)
                pos["qty"] = new_qty
                pos["entry_fill_adj"] = (old_cost + float(sh) * fill_px * fac) / max(new_qty, 1e-9)
                n_topups += 1
                if sym in pending_topup_loser_syms:
                    n_topup_losers += 1
                    # Record post-top-up forward 5d and 20d adjusted returns (diagnostic only!)
                    px0 = fill_px * fac
                    r5 = (float(a["close"][min(i + 5, len(dates) - 1), sym]) * float(a["factor"][min(i + 5, len(dates) - 1), sym]) / px0 - 1.0) if (i + 5 < len(dates) and px0 > 0) else float("nan")
                    r20 = (float(a["close"][min(i + 20, len(dates) - 1), sym]) * float(a["factor"][min(i + 20, len(dates) - 1), sym]) / px0 - 1.0) if (i + 20 < len(dates) and px0 > 0) else float("nan")
                    topup_events.append(
                        {"date": date_str, "symbol": str(symbols[sym]), "add_value": round(value, 2), "fwd5": r5, "fwd20": r20}
                    )
            else:
                sleeve["pos"][sym] = dict(
                    qty=float(sh),
                    due=i + int(policy.h),
                    pending_exit=False,
                    sigma=sig,
                    amount=amt,
                    entry_sg=int(sg_entry),
                    entry_i=int(i),
                    entry_fill_adj=float(fill_px * fac),
                )
                seen[sym] = i
            return True

        review = i > first and ((i - first - 1) % int(policy.h) == 0) and bool(ranking)

        # --- Step 0: Force-exit any non-pending held position exceeding stale_days ---
        if cfg.stale_days is not None:
            for sym in list(sleeve["pos"].keys()):
                if not sleeve["pos"][sym]["pending_exit"]:
                    op_s = float(a["open"][i, sym])
                    fac_s = float(a["factor"][i, sym])
                    trad_s = np.isfinite(op_s) and np.isfinite(fac_s) and float(a["amount"][i, sym]) > 0.0
                    if (not trad_s) and (i - int(seen[sym]) >= cfg.stale_days):
                        force_stale_exit(sym)

        # --- Step 1: Pending exits & review-day exits (exact EXEC_v2 Module B cadence & (1-exit_q) buffer!) ---
        for sym in list(sleeve["pos"].keys()):
            pos = sleeve["pos"][sym]
            if pos["pending_exit"]:
                if i >= int(pos["due"]):
                    execute_sell_full(sym)

        if review:
            n_scored = len(ranking)
            rank_pos = {s: r + 1 for r, s in enumerate(ranking)}
            rank_cut = (1.0 - float(policy.exit_q)) * n_scored
            for sym in list(sleeve["pos"].keys()):
                pos = sleeve["pos"][sym]
                if pos["pending_exit"] or i < int(pos["due"]):
                    continue
                should_exit = False
                if in_active_mode and spec.exit_rule == "sunk_cost_model" and prior_d in pb_models_by_date:
                    mod = pb_models_by_date[prior_d]
                    lu = mod.lookup(np.array([raw_score[i - 1, sym]]), np.array([vol_terc[i - 1, sym]]))
                    e_gross = float(lu["p"][0] * lu["w_win"][0] - (1.0 - lu["p"][0]) * lu["l_loss"][0])
                    _, cs = compute_causal_stock_costs(
                        np.array([a["close"][i - 1, sym]]),
                        np.array([a["vol20"][i - 1, sym]]),
                        np.array([a["size_proxy"][i - 1, sym]]),
                        prior_d,
                        slot_value=max(open_before / float(policy.m), 1000.0),
                    )
                    if e_gross < -float(cs[0]):
                        should_exit = True
                    else:
                        pos["due"] = i + int(policy.h)
                else:
                    rv = rank_pos.get(sym, None)
                    if rv is None or rv > rank_cut:
                        should_exit = True
                    else:
                        pos["due"] = i + int(policy.h)
                # In active Kelly mode, also exit on review if target weight dropped to 0 (f*_net <= 0)!
                if (
                    not should_exit
                    and in_active_mode
                    and spec.weight_mode in ("kelly", "half_kelly_ew")
                    and sym in pending_rebal_trims
                    and pending_rebal_trims[sym] >= 1e11
                ):
                    should_exit = True
                if should_exit:
                    pos["pending_exit"] = True
                    execute_sell_full(sym)

        # --- Step 2: Partial trims (cap overflow in drift, or target rebalance / exposure reduction) ---
        if in_active_mode:
            for sym, trim_val in list(pending_rebal_trims.items()):
                if sym in sleeve["pos"] and 0.0 < trim_val < 1e11:
                    execute_sell_partial(sym, trim_val)

        # --- Step 3: Target-rebalance adds (add-on-dip mode only) ---
        if in_active_mode and spec.rebalance_mode == "target_rebal":
            for sym, add_val in list(pending_rebal_adds.items()):
                if sym in sleeve["pos"] and add_val > 1.0 and sleeve["cash"] > 1.0:
                    execute_buy(sym, add_val, int(prior_sg.get(sym, -1)), allow_add=True)

        # --- Step 4: New candidate entries up to m=100 (on review days, respecting tercile caps 33/33/34) ---
        if review and ranking and sleeve["cash"] > 1e-6:
            effective_m = min(int(policy.m), len(ranking))
            caps = cfg.tercile_caps
            held_counts = [0, 0, 0]
            for s_h, p_h in sleeve["pos"].items():
                g_cur = prior_sg.get(s_h, p_h.get("entry_sg", -1))
                if g_cur in (0, 1, 2):
                    held_counts[int(g_cur)] += 1

            cur_eq_open = sum(p["qty"] * px(s, "open") for s, p in sleeve["pos"].items())
            nav_open = float(sleeve["cash"]) + cur_eq_open
            max_invest_add = max(0.0, nav_open * pending_exposure - cur_eq_open)
            avail_for_entries = min(float(sleeve["cash"]), max_invest_add)

            if avail_for_entries > 1.0:
                if not in_active_mode:
                    ticket = nav_open / max(effective_m, 1)
                    for sym in ranking:
                        if len(sleeve["pos"]) >= effective_m or sleeve["cash"] <= 1.0:
                            break
                        if sym in sleeve["pos"]:
                            continue
                        g = prior_sg.get(sym, None)
                        if caps is not None:
                            if g not in (0, 1, 2) or held_counts[int(g)] >= caps[int(g)]:
                                continue
                        if execute_buy(sym, min(ticket, float(sleeve["cash"])), int(g) if g in (0, 1, 2) else -1):
                            if caps is not None and g in (0, 1, 2):
                                held_counts[int(g)] += 1
                else:
                    cands: list[tuple[int, int, float]] = []
                    rem_slots = effective_m - len(sleeve["pos"])
                    tmp_counts = list(held_counts)
                    for sym in ranking:
                        if len(cands) >= rem_slots:
                            break
                        if sym in sleeve["pos"]:
                            continue
                        g = prior_sg.get(sym, None)
                        if caps is not None:
                            if g not in (0, 1, 2) or tmp_counts[int(g)] >= caps[int(g)]:
                                continue
                        wt_budget = pending_entry_weights.get(sym, 0.0)
                        if wt_budget <= 0.0:
                            continue
                        cands.append((sym, int(g) if g in (0, 1, 2) else -1, wt_budget))
                        if caps is not None and g in (0, 1, 2):
                            tmp_counts[int(g)] += 1

                    sum_b = sum(b for _, _, b in cands)
                    scale = min(1.0, avail_for_entries / sum_b) if sum_b > 1e-9 else 1.0
                    cap_dollar = nav_open * spec.cap * pending_exposure
                    for sym, g_i, b_val in cands:
                        if sleeve["cash"] <= 1.0:
                            break
                        bud = min(b_val * scale, cap_dollar, float(sleeve["cash"]))
                        execute_buy(sym, bud, g_i)

        # --- Exact daily NAV/cash identity assertion ---
        open_after = sleeve["cash"] + sum(p["qty"] * px(s, "open") for s, p in sleeve["pos"].items())
        identity = open_after - open_before + day_fee + writeoff - slip_total
        max_identity = max(max_identity, abs(identity))
        assert abs(identity) < max(1e-5, abs(open_before) * 1e-9), (date_str, identity)

        valid_sigma = np.isfinite(a["vol20"][i])
        valid_amount = np.isfinite(a["size_proxy"][i])
        last_sigma[valid_sigma] = a["vol20"][i, valid_sigma]
        last_amount[valid_amount] = a["size_proxy"][i, valid_amount]

        mark = a["close"][i].astype(np.float64) * a["factor"][i].astype(np.float64)
        good = np.isfinite(mark)
        last[good] = mark[good]
        tradable_close = good & np.isfinite(a["amount"][i]) & (a["amount"][i] > 0.0)
        seen[tradable_close] = i

        cash_eod = float(sleeve["cash"])
        eq_eod = sum(float(p["qty"]) * float(last[s]) for s, p in sleeve["pos"].items())
        nav = cash_eod + eq_eod
        assert cash_eod >= -1e-8 and nav >= -1e-8
        day_ret = nav / prev_nav - 1.0 if prev_nav > 0.0 else 0.0
        exp_actual = eq_eod / nav if nav > 0.0 else 0.0
        prev_nav = nav
        total_fee_acc += day_fee
        total_turnover_acc += day_turnover

        rows.append(
            {
                "date": date,
                "return_": day_ret,
                "nav": nav,
                "cash": cash_eod,
                "exposure": exp_actual,
                "target_exposure": pending_exposure,
                "O_t": pending_ot,
                "n_pos": len(sleeve["pos"]),
                "turnover": day_turnover,
                "fee": day_fee,
            }
        )

        # --- Step 5: Close-of-day `i` causal planning for `open(i+1)` (ZERO i+1 lookahead!) ---
        pending_rebal_trims = {}
        pending_rebal_adds = {}
        pending_entry_weights = {}
        pending_topup_loser_syms = set()
        pending_exposure = 1.0
        pending_ot = float("nan")

        today_ranking = signals.get(date)
        if today_ranking is not None and spec.ex_bse:
            today_ranking = [s for s in today_ranking if not bse_mask[s]]
        next_d = dates[i + 1].date() if (i + 1 < len(dates)) else None
        next_active = (
            spec.weight_mode != "ew_parity"
            and next_d is not None
            and (active_start_date is None or next_d >= active_start_date)
            and (spec.weight_mode == "invvar" or d_val in pb_models_by_date)
        )
        if not next_active or not today_ranking:
            continue

        today_rank_pos = {s: r + 1 for r, s in enumerate(today_ranking)}
        today_rank_cut = (1.0 - float(policy.exit_q)) * len(today_ranking)
        today_sg = sg_map.get(date.normalize(), {})

        # Assemble close-of-`i` planned base book: surviving held positions + top candidates up to m=100
        kept_syms: list[int] = []
        tmp_hc = [0, 0, 0]
        for s_h, p_h in sleeve["pos"].items():
            if p_h["pending_exit"]:
                continue
            if spec.exit_rule == "rank_buffer" and (i + 1) >= int(p_h["due"]):
                rv_h = today_rank_pos.get(s_h, None)
                if rv_h is None or rv_h > today_rank_cut:
                    continue
            kept_syms.append(s_h)
            g = today_sg.get(s_h, p_h.get("entry_sg", -1))
            if g in (0, 1, 2):
                tmp_hc[int(g)] += 1

        kept_set = set(kept_syms)
        cand_syms: list[int] = []
        caps = cfg.tercile_caps
        for s_c in today_ranking:
            if len(kept_syms) + len(cand_syms) >= int(policy.m):
                break
            if s_c in kept_set:
                continue
            g = today_sg.get(s_c, None)
            if caps is not None:
                if g not in (0, 1, 2) or tmp_hc[int(g)] >= caps[int(g)]:
                    continue
                tmp_hc[int(g)] += 1
            cand_syms.append(s_c)

        book_syms = kept_syms + cand_syms
        if not book_syms:
            continue
        b_idx = np.array(book_syms, dtype=np.int32)
        is_held_arr = np.array([True] * len(kept_syms) + [False] * len(cand_syms), dtype=bool)

        if spec.weight_mode == "invvar":
            v_all = a["vol20"][i, today_ranking]
            v_fin = v_all[np.isfinite(v_all) & (v_all > 0.0)]
            q10_v = float(np.quantile(v_fin, 0.10)) if len(v_fin) >= 10 else 0.015
            w_tgt = project_invvar_weights(a["vol20"][i, b_idx], q10_v, cap=spec.cap, floor=spec.floor)
            f_net = np.ones(len(book_syms), dtype=np.float64)
        else:
            mod = pb_models_by_date[d_val]
            lu = mod.lookup(raw_score[i, b_idx], vol_terc[i, b_idx])
            slot_val = max(nav / max(len(book_syms), 1), 1000.0)
            c_buy, c_sell = compute_causal_stock_costs(
                a["close"][i, b_idx], a["vol20"][i, b_idx], a["size_proxy"][i, b_idx], d_val, slot_value=slot_val
            )
            c_app = np.where(is_held_arr, c_sell, c_buy + c_sell)
            f_net = compute_cost_adjusted_fstar(lu["p"], lu["w_win"], lu["l_loss"], lu["b"], c_app, mode=spec.cost_mode)
            w_kelly, _ = project_kelly_weights(f_net, cap=spec.cap, floor=spec.floor)
            if spec.weight_mode == "half_kelly_ew":
                w_ew = np.full(len(book_syms), 1.0 / len(book_syms), dtype=np.float64)
                w_tgt = 0.5 * w_ew + 0.5 * w_kelly
                w_tgt = w_tgt / max(float(w_tgt.sum()), 1e-12)
            else:
                w_tgt = w_kelly

            # Compute causal O_t and update rolling 250d 80th percentile for dynamic exposure
            w_sum = float(w_kelly.sum())
            ot_val = float(np.dot(w_kelly, f_net) / w_sum) if w_sum > 1e-12 else float(np.mean(f_net))
            pending_ot = ot_val
            ot_hist.append(ot_val)

            if spec.exposure_mode == "dynamic":
                win_ot = np.array(ot_hist[-250:], dtype=np.float64)
                if len(win_ot) >= 20:
                    q80 = float(np.quantile(win_ot, 0.80))
                    if q80 > 1e-9:
                        pending_exposure = float(np.clip(ot_val / q80, spec.exposure_floor, 1.0))
                    else:
                        pending_exposure = spec.exposure_floor if ot_val <= 0.0 else 1.0
                else:
                    pending_exposure = 1.0
            elif spec.exposure_mode == "const":
                pending_exposure = float(spec.const_exposure)

        # Translate target weights `w_tgt * pending_exposure * nav` into open(i+1) instructions
        do_weekly_rebal = (spec.rebalance_mode == "target_rebal") and ((i - first) % max(1, int(spec.rebal_every)) == 0)
        for k, sym in enumerate(book_syms):
            tgt_w = float(w_tgt[k]) * pending_exposure
            tgt_val = tgt_w * nav
            if is_held_arr[k]:
                pos = sleeve["pos"][sym]
                cur_val = float(pos["qty"]) * float(last[sym])
                cur_w = cur_val / max(nav, 1e-9)
                if tgt_w <= 1e-12 and f_net[k] <= 0.0:
                    pending_rebal_trims[sym] = 1e12  # sentinel -> full exit on review
                elif do_weekly_rebal:
                    rel_dev = abs(cur_w - tgt_w) / max(tgt_w, 0.005)
                    if rel_dev > spec.rebal_band:
                        if cur_val > tgt_val:
                            pending_rebal_trims[sym] = cur_val - tgt_val
                        else:
                            pending_rebal_adds[sym] = tgt_val - cur_val
                            if float(last[sym]) < float(pos["entry_fill_adj"]):
                                pending_topup_loser_syms.add(sym)
                else:
                    # Drift mode: never add to held names; trim only if weight breaches 1.25*cap
                    # OR in dynamic exposure mode when total equity materially exceeds target exposure
                    if cur_w > spec.cap * 1.25:
                        pending_rebal_trims[sym] = cur_val - (spec.cap * pending_exposure * nav)
                    elif spec.exposure_mode in ("dynamic", "const") and cur_val > tgt_val * 1.25 and tgt_val > 0.0:
                        pending_rebal_trims[sym] = cur_val - tgt_val
            else:
                if tgt_val > 0.0:
                    pending_entry_weights[sym] = tgt_val

    df = pd.DataFrame(rows)
    ann_to = float(total_turnover_acc / max(float(df["nav"].mean()), 1.0) / max(len(df) / TRADING_DAYS_PER_YEAR_CN, 1e-9)) if len(df) else 0.0
    stats = {
        "variant": spec.name,
        "n_days": int(len(df)),
        "annual_turnover": round(ann_to, 3),
        "total_fee": round(total_fee_acc, 2),
        "n_trades": int(n_trades),
        "n_stale": int(n_stale),
        "n_topups": int(n_topups),
        "n_topup_losers": int(n_topup_losers),
        "max_identity": float(max_identity),
        "topup_events": topup_events,
    }
    return df, stats


def compute_ulcer_index(rets: np.ndarray) -> float:
    """Ulcer index = RMS of percentage drawdown depth across daily wealth path (in %)."""
    r = np.asarray(rets, dtype=np.float64)
    if len(r) == 0:
        return 0.0
    nav = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.maximum(nav, 1e-12))
    dd_pct = (nav / peak - 1.0) * 100.0  # <= 0
    return float(math.sqrt(float(np.mean(dd_pct * dd_pct))))


def summarize_sizing_curve(
    dates_list: list[dt.date],
    rets: np.ndarray,
    *,
    exposures: np.ndarray | None = None,
    annual_turnover: float | None = None,
) -> dict[str, Any]:
    """Summary metrics required by §5: log-growth, MDD, Calmar, Sharpe, Ulcer, turnover, mean/min exposure."""
    r = np.asarray(rets, dtype=np.float64)
    n = len(r)
    if n < 2:
        return {"n_days": n}
    lr = np.log1p(np.clip(r, -0.999999, None))
    logg = float(np.mean(lr) * TRADING_DAYS_PER_YEAR_CN)
    vol = float(np.std(r, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR_CN))
    sharpe = float(np.mean(r) * TRADING_DAYS_PER_YEAR_CN / vol) if vol > 1e-12 else 0.0
    nav = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.maximum(nav, 1e-12))
    mdd = float(np.min(nav / peak - 1.0))  # negative
    cagr = math.expm1(logg)
    calmar = float(cagr / abs(mdd)) if abs(mdd) > 1e-9 else 0.0
    ulcer = compute_ulcer_index(r)
    out = {
        "n_days": int(n),
        "log_growth_pct": round(logg * 100.0, 3),
        "cagr_pct": round(cagr * 100.0, 3),
        "mdd_pct": round(mdd * 100.0, 3),
        "calmar": round(calmar, 3),
        "sharpe": round(sharpe, 3),
        "ulcer_pct": round(ulcer, 3),
        "annual_turnover": round(float(annual_turnover), 3) if annual_turnover is not None else None,
        "mean_exposure": round(float(np.mean(exposures)), 4) if exposures is not None and len(exposures) else 1.0,
        "min_exposure": round(float(np.min(exposures)), 4) if exposures is not None and len(exposures) else 1.0,
    }
    return out


def _stationary_boot_indices(n: int, b_draws: int, mean_block: float, seed: int) -> np.ndarray:
    """Politis & Romano (1994) stationary bootstrap index matrix `(b_draws, n)`."""
    rng = np.random.default_rng(seed)
    p = 1.0 / max(mean_block, 1.0)
    idx = np.empty((b_draws, n), dtype=np.int32)
    idx[:, 0] = rng.integers(0, n, size=b_draws)
    u = rng.random((b_draws, n - 1))
    starts = rng.integers(0, n, size=(b_draws, n - 1))
    for t in range(1, n):
        jump = u[:, t - 1] < p
        idx[:, t] = np.where(jump, starts[:, t - 1], (idx[:, t - 1] + 1) % n)
    return idx


def _seam_reset_nw_se(d: np.ndarray, dates_list: list[dt.date], max_lag: int = 10) -> tuple[float, float]:
    """Newey–West HAC SE with automatic seam reset whenever gap between dates > 20 calendar days (e.g. ex-2015)."""
    n = len(d)
    if n < 3:
        return 0.0, 1e-12
    mu = float(np.mean(d))
    u = d - mu
    # Split into contiguous segments (no lag crosses a >20-day gap like 2014-12-31 -> 2016-01-04)
    segs: list[np.ndarray] = []
    st = 0
    for k in range(1, n):
        if (dates_list[k] - dates_list[k - 1]).days > 20:
            segs.append(u[st:k])
            st = k
    segs.append(u[st:n])

    gamma0 = float(np.dot(u, u) / n)
    var_lr = gamma0
    for l in range(1, min(max_lag, n - 2) + 1):
        w = 1.0 - l / (max_lag + 1.0)
        cov_sum = sum(float(np.dot(seg[l:], seg[:-l])) for seg in segs if len(seg) > l)
        var_lr += 2.0 * w * (cov_sum / n)
    se = math.sqrt(max(var_lr, 1e-18) / n)
    return mu, se


def paired_loggrowth_test(
    dates_list: list[dt.date],
    r_a: np.ndarray,
    r_b: np.ndarray,
    *,
    lag: int = 10,
    mean_block: float = 20.0,
    b_draws: int = 5000,
    seed: int = SEED_BOOT,
) -> dict[str, Any]:
    """One-sided paired test on annualized `Δlog-growth(A − B)`: `p_joint = max(p_HAC, p_boot)`."""
    la = np.log1p(np.clip(np.asarray(r_a, dtype=np.float64), -0.999999, None))
    lb = np.log1p(np.clip(np.asarray(r_b, dtype=np.float64), -0.999999, None))
    d = la - lb
    n = len(d)
    if n < 10:
        return {"n_days": n, "delta_logg_pp": None, "hac_t": None, "p_hac_1s": 1.0, "p_boot_1s": 1.0, "p_joint_1s": 1.0}

    mu, se = _seam_reset_nw_se(d, dates_list, max_lag=lag)
    t_hac = mu / se if se > 1e-18 else 0.0
    p_hac = float(1.0 - sp_stats.norm.cdf(t_hac))

    # Stationary bootstrap respecting seam breaks if >1 segment (resample within segments & combine)
    segs_idx: list[np.ndarray] = []
    st = 0
    for k in range(1, n):
        if (dates_list[k] - dates_list[k - 1]).days > 20:
            segs_idx.append(np.arange(st, k))
            st = k
    segs_idx.append(np.arange(st, n))

    centered = d - mu
    boot_sum = np.zeros(b_draws, dtype=np.float64)
    for si, s_arr in enumerate(segs_idx):
        if len(s_arr) == 0:
            continue
        b_idx = _stationary_boot_indices(len(s_arr), b_draws, mean_block, seed + si * 97)
        boot_sum += centered[s_arr][b_idx].sum(axis=1)
    boot_mu = boot_sum / n
    p_boot = float((1 + np.sum(boot_mu >= mu)) / (b_draws + 1))

    ann_delta_pp = mu * TRADING_DAYS_PER_YEAR_CN * 100.0
    ann_se_pp = se * TRADING_DAYS_PER_YEAR_CN * 100.0
    mde80_pp = float((sp_stats.norm.ppf(0.95) + sp_stats.norm.ppf(0.80)) * ann_se_pp)
    return {
        "n_days": int(n),
        "delta_logg_pp": round(ann_delta_pp, 3),
        "ann_se_pp": round(ann_se_pp, 3),
        "mde80_pp": round(mde80_pp, 3),
        "hac_t": round(t_hac, 3),
        "p_hac_1s": round(p_hac, 5),
        "p_boot_1s": round(p_boot, 5),
        "p_joint_1s": round(max(p_hac, p_boot), 5),
    }


def ulcer_block_bootstrap_test(
    r_variant: np.ndarray,
    r_ctrl: np.ndarray,
    *,
    mean_block: float = 20.0,
    b_draws: int = 5000,
    seed: int = SEED_BOOT + 200,
) -> dict[str, Any]:
    """One-sided stationary block bootstrap test for `ΔUlcer = Ulcer(ctrl) - Ulcer(variant) > 0` (lower Ulcer is better)."""
    rv = np.asarray(r_variant, dtype=np.float64)
    rc = np.asarray(r_ctrl, dtype=np.float64)
    n = len(rv)
    u_v = compute_ulcer_index(rv)
    u_c = compute_ulcer_index(rc)
    obs = u_c - u_v  # positive = variant improved (lowered) Ulcer

    idx = _stationary_boot_indices(n, b_draws, mean_block, seed)
    diffs = np.empty(b_draws, dtype=np.float64)
    for b in range(b_draws):
        diffs[b] = compute_ulcer_index(rc[idx[b]]) - compute_ulcer_index(rv[idx[b]])
    # One-sided p-value: P(boot_diff <= 0) under bootstrap distribution (equivalent to centered null >= obs)
    p_1s = float((1 + np.sum(diffs <= 0.0)) / (b_draws + 1))
    return {
        "ulcer_variant_pct": round(u_v, 3),
        "ulcer_ctrl_pct": round(u_c, 3),
        "delta_ulcer_improvement_pct": round(obs, 3),
        "p_boot_1s": round(p_1s, 5),
    }


def exposure_shuffle_control_test(
    r_base_a1: np.ndarray,
    e_series: np.ndarray,
    r_dyn: np.ndarray,
    *,
    mean_block: float = 20.0,
    b_draws: int = 500,
    seed: int = SEED_SHUF,
) -> dict[str, Any]:
    """Block-permute `e_t` (mean block 20, B=500) and apply to A1 simple returns; return 1-sided empirical p."""
    rb = np.asarray(r_base_a1, dtype=np.float64)
    et = np.asarray(e_series, dtype=np.float64)
    rd = np.asarray(r_dyn, dtype=np.float64)
    n = len(rb)
    obs_logg = float(np.mean(np.log1p(np.clip(rd, -0.999999, None))) * TRADING_DAYS_PER_YEAR_CN * 100.0)
    obs_ulc = compute_ulcer_index(rd)

    idx = _stationary_boot_indices(n, b_draws, mean_block, seed)
    shuf_logg = np.empty(b_draws, dtype=np.float64)
    shuf_ulc = np.empty(b_draws, dtype=np.float64)
    for b in range(b_draws):
        r_s = et[idx[b]] * rb
        shuf_logg[b] = float(np.mean(np.log1p(np.clip(r_s, -0.999999, None))) * TRADING_DAYS_PER_YEAR_CN * 100.0)
        shuf_ulc[b] = compute_ulcer_index(r_s)
    p_logg = float((1 + np.sum(shuf_logg >= obs_logg)) / (b_draws + 1))
    p_ulc = float((1 + np.sum(shuf_ulc <= obs_ulc)) / (b_draws + 1))
    return {
        "b_draws": int(b_draws),
        "obs_logg_pct": round(obs_logg, 3),
        "shuf_mean_logg_pct": round(float(np.mean(shuf_logg)), 3),
        "p_shuf_logg_1s": round(p_logg, 4),
        "obs_ulcer_pct": round(obs_ulc, 3),
        "shuf_mean_ulcer_pct": round(float(np.mean(shuf_ulc)), 3),
        "p_shuf_ulcer_1s": round(p_ulc, 4),
    }


def romano_wolf_daily_stepdown(
    diff_map: dict[str, np.ndarray],
    *,
    mean_block: float = 20.0,
    b_draws: int = 2000,
    seed: int = SEED_BOOT + 400,
) -> dict[str, float]:
    """One-sided Romano–Wolf step-down adjusted p-values across `M_sec` daily diff series."""
    names = [k for k, v in diff_map.items() if len(v) >= 20]
    if not names:
        return {}
    n = min(len(diff_map[k]) for k in names)
    mat = np.column_stack([np.asarray(diff_map[k][:n], dtype=np.float64) for k in names])  # (n, M)
    mu = mat.mean(axis=0)
    sd = np.maximum(mat.std(axis=0, ddof=1), 1e-12)
    t_obs = mu / (sd / math.sqrt(n))

    idx = _stationary_boot_indices(n, b_draws, mean_block, seed)
    centered = mat - mu[None, :]
    t_boot = np.empty((b_draws, len(names)), dtype=np.float64)
    for b in range(b_draws):
        samp = centered[idx[b]]
        bm = samp.mean(axis=0)
        bs = np.maximum(samp.std(axis=0, ddof=1), 1e-12)
        t_boot[b] = bm / (bs / math.sqrt(n))

    order = np.argsort(-t_obs)
    remaining = list(order)
    adj: dict[str, float] = {}
    running_max = 0.0
    for k in order:
        max_tb = np.max(t_boot[:, remaining], axis=1)
        p_raw = float((1 + np.sum(max_tb >= t_obs[k])) / (b_draws + 1))
        running_max = max(running_max, p_raw)
        adj[names[k]] = round(min(1.0, running_max), 5)
        remaining.remove(k)
    return adj


def _build_pb_date_lookup(
    trades_df: pd.DataFrame,
    dates_seq: list[dt.date],
    start_date: dt.date,
    end_date: dt.date,
    *,
    k_shrink: float = 50.0,
) -> dict[dt.date, PBCellModel]:
    refits = build_quarterly_refit_dates(dates_seq, start_date, end_date)
    models = [fit_pb_cells(trades_df, rd, k_shrink=k_shrink) for rd in refits]
    rd_arr = np.array(refits, dtype=object)
    out: dict[dt.date, PBCellModel] = {}
    for d in sorted(set(dates_seq)):
        if d < refits[0] or d > end_date:
            continue
        q_idx = int(np.searchsorted(rd_arr, d, side="right")) - 1
        out[d] = models[q_idx]
    return out


def _build_alt_score_and_signals(
    root: Path,
    span_data: dict[str, Any],
    l1_raw_score: np.ndarray,
    mode: str,
    max_date: dt.date,
) -> tuple[np.ndarray, dict[pd.Timestamp, list[int]]]:
    """Build `N2` or `0.5*z(L1) + 0.5*z(N2)` score array and ranked signals on discovery span."""
    n2_p = root / "research_reframe" / "data" / "hist_oos" / "preds" / "N2_expanding_M_hist.parquet"
    dates, sid, arrays = span_data["prepared"]
    n2_raw, _ = _build_score_and_vol_tercile_arrays(n2_p, dates, sid, arrays["vol20"], max_date)
    if mode == "n2":
        sc = n2_raw
    elif mode == "l1_n2_avg":
        T, N = l1_raw_score.shape
        sc = np.full((T, N), np.nan, dtype=np.float64)
        for ti in range(T):
            ok = np.isfinite(l1_raw_score[ti]) & np.isfinite(n2_raw[ti])
            if ok.sum() < 20:
                continue
            a1 = l1_raw_score[ti, ok]
            a2 = n2_raw[ti, ok]
            z1 = (a1 - np.mean(a1)) / max(float(np.std(a1)), 1e-9)
            z2 = (a2 - np.mean(a2)) / max(float(np.std(a2)), 1e-9)
            sc[ti, ok] = 0.5 * (z1 + z2)
    else:
        raise ValueError(mode)

    sigs: dict[pd.Timestamp, list[int]] = {}
    for ti, ts in enumerate(dates):
        ok = np.flatnonzero(np.isfinite(sc[ti]))
        if len(ok) == 0:
            continue
        order = ok[np.argsort(-sc[ti, ok], kind="mergesort")]
        sigs[ts] = order.tolist()
    return sc, sigs


def _group_specs(group: str) -> list[SizingVariantSpec]:
    if group == "core":
        return [
            SizingVariantSpec("V0_EW", weight_mode="ew_parity", fee_lens="user_fee"),
            SizingVariantSpec("V0_EW_canonical", weight_mode="ew_parity", fee_lens="canonical"),
            SizingVariantSpec("V0_EW_vwap5", weight_mode="ew_parity", fee_lens="vwap5"),
            SizingVariantSpec("V0_EW_nearlimit50", weight_mode="ew_parity", fee_lens="nearlimit50"),
            SizingVariantSpec("V0_EW_exbse", weight_mode="ew_parity", fee_lens="user_fee", ex_bse=True),
            SizingVariantSpec("A1", weight_mode="kelly", fee_lens="user_fee"),
            SizingVariantSpec("A1_canonical", weight_mode="kelly", fee_lens="canonical"),
            SizingVariantSpec("A1_vwap5", weight_mode="kelly", fee_lens="vwap5"),
            SizingVariantSpec("A1_nearlimit50", weight_mode="kelly", fee_lens="nearlimit50"),
            SizingVariantSpec("A1_exbse", weight_mode="kelly", fee_lens="user_fee", ex_bse=True),
            SizingVariantSpec("InvVar", weight_mode="invvar", fee_lens="user_fee"),
            SizingVariantSpec("InvVar_canonical", weight_mode="invvar", fee_lens="canonical"),
        ]
    if group == "leg_b":
        return [
            SizingVariantSpec("B_dyn", weight_mode="kelly", exposure_mode="dynamic", exposure_floor=0.30),
            SizingVariantSpec("S10_floor0", weight_mode="kelly", exposure_mode="dynamic", exposure_floor=0.00),
            SizingVariantSpec("S11_floor50", weight_mode="kelly", exposure_mode="dynamic", exposure_floor=0.50),
        ]
    if group == "sec_kelly":
        return [
            SizingVariantSpec("S01_k20", weight_mode="kelly", k_shrink=20.0),
            SizingVariantSpec("S02_k100", weight_mode="kelly", k_shrink=100.0),
            SizingVariantSpec("S03_cap2", weight_mode="kelly", cap=0.02),
            SizingVariantSpec("S04_cap5", weight_mode="kelly", cap=0.05),
            SizingVariantSpec("S05_sunk_exit", weight_mode="kelly", exit_rule="sunk_cost_model"),
            SizingVariantSpec("S12_literal_c", weight_mode="kelly", cost_mode="literal_minus_c"),
            SizingVariantSpec("S13_half_kelly_ew", weight_mode="half_kelly_ew"),
            SizingVariantSpec("S14_cap300k", weight_mode="kelly", capital=300_000.0),
        ]
    if group == "sec_rebal_models":
        return [
            SizingVariantSpec("S06_addon_dip", weight_mode="kelly", rebalance_mode="target_rebal", rebal_band=0.25, rebal_every=5),
            SizingVariantSpec("S07_addon_dip_noband", weight_mode="kelly", rebalance_mode="target_rebal", rebal_band=0.0, rebal_every=5),
            SizingVariantSpec("S08_n2_only", weight_mode="kelly", score_source="n2"),
            SizingVariantSpec("S09_l1_n2_avg", weight_mode="kelly", score_source="l1_n2_avg"),
        ]
    raise ValueError(f"Unknown group: {group!r}")


def run_group_shard(
    group: str,
    out_dir: Path,
    *,
    data_root: Path | None = None,
) -> dict[str, Any]:
    """Run one variant group across Discovery (`2014–2021`) and Replication (`2022–2024`) and save checkpoints."""
    t0 = time.perf_counter()
    root = Path(data_root) if data_root is not None else quant_root()
    hpaths = resolve_histx_paths(root)
    specs = _group_specs(group)

    # Step A: Build V0 trade ledgers (2013–2021 & 2022–2024) for walk-forward p/b calibration
    print(f"[SIZING {group}] Preparing V0 trade ledgers for walk-forward p/b calibration...", flush=True)
    v0_disc_art = build_v0_span_artifacts("discovery", data_root=root)
    v0_rep_art = build_v0_span_artifacts("replication", data_root=root)
    trades_disc = v0_disc_art["trades_df"]
    trades_all = pd.concat([trades_disc, v0_rep_art["trades_df"]], ignore_index=True)

    done_variants: list[str] = []
    for span, active_start, max_d, trades_for_cal, pred_key in (
        ("discovery", DISC_EVAL_START, DISC_MAX_DATE, trades_disc, "preds_13_21"),
        ("replication", REP_START, REP_MAX_DATE, trades_all, "preds_22_24"),
    ):
        span_specs = [
            sp for sp in specs
            if not (span == "replication" and sp.score_source != "l1")
            and not (span == "discovery" and sp.ex_bse)
        ]
        if not span_specs:
            continue

        span_dir = out_dir / "ckpts" / span
        span_dir.mkdir(parents=True, exist_ok=True)

        span_data = load_histx_span(span, hpaths, include_secondaries_aux=False)
        prepared = span_data["prepared"]
        dates, sid, arrays = prepared
        dates_list = [d.date() for d in dates]
        raw_l1, vol_terc = _build_score_and_vol_tercile_arrays(hpaths[pred_key], dates, sid, arrays["vol20"], max_d)

        # Save span benchmarks once inside `core`
        if group == "core":
            sc_dates = [d for d in dates_list if active_start <= d <= max_d]
            bms = build_span_benchmarks(prepared, span_data["aux"], span_data["elig_by_date"], hpaths, sc_dates, max_date=max_d)
            bm_df = pd.DataFrame({"date": sc_dates})
            for k_bm, ser in bms.items():
                bm_df[k_bm] = ser.reindex(sc_dates).to_numpy(dtype=np.float64)
            pl.from_pandas(bm_df).write_parquet(span_dir / "benchmarks.parquet", compression="zstd")

        # Cache pb_models by (score_source, k_shrink)
        pb_cache: dict[tuple[str, float], dict[dt.date, PBCellModel]] = {}
        alt_cache: dict[str, tuple[np.ndarray, dict[pd.Timestamp, list[int]], pd.DataFrame]] = {}

        for sp in span_specs:
            pq_p = span_dir / f"{sp.name}.parquet"
            mt_p = span_dir / f"{sp.name}_meta.json"
            if pq_p.exists() and mt_p.exists():
                done_variants.append(f"{span}:{sp.name}")
                continue

            ts_v = time.perf_counter()
            if sp.score_source == "l1":
                sc_use = raw_l1
                sigs_use = span_data["signals"]
                tr_use = trades_for_cal
            else:
                if sp.score_source not in alt_cache:
                    sc_alt, sigs_alt = _build_alt_score_and_signals(root, span_data, raw_l1, sp.score_source, max_d)
                    # Run common.exec_v2 to record exact closed positions for alt signal p/b calibration
                    from research_reframe.common.exec_v2 import run_exec_v2_ledger
                    _, st_alt = run_exec_v2_ledger(
                        prepared, sigs_alt, span_data["sg_map"], DEFAULT_POLICY,
                        cfg=replace(EXEC_V2_USER_FEE, record_positions=True), aux=span_data["aux"], max_allowed_date=max_d,
                    )
                    pos_alt = st_alt["positions_df"].copy()
                    si_a = np.maximum(pos_alt["entry_i"].to_numpy(dtype=np.int32) - 1, 0)
                    sy_a = pos_alt["sym_idx"].to_numpy(dtype=np.int32)
                    pos_alt["raw_l1_score"] = sc_alt[si_a, sy_a]
                    pos_alt["vol20_tercile"] = vol_terc[si_a, sy_a].astype(np.int32)
                    pos_alt["gross_ret"] = pos_alt["exit_value"].to_numpy(dtype=np.float64) / np.maximum(pos_alt["entry_value"].to_numpy(dtype=np.float64), 1e-9) - 1.0
                    alt_cache[sp.score_source] = (sc_alt, sigs_alt, pos_alt)
                sc_use, sigs_use, tr_use = alt_cache[sp.score_source]

            pb_key = (sp.score_source, sp.k_shrink)
            if sp.weight_mode in ("kelly", "half_kelly_ew"):
                if pb_key not in pb_cache:
                    pb_cache[pb_key] = _build_pb_date_lookup(tr_use, dates_list, active_start, max_d, k_shrink=sp.k_shrink)
                pb_use = pb_cache[pb_key]
            else:
                pb_use = {}

            df_v, st_v = run_weighted_exec_v2_ledger(
                prepared, sigs_use, span_data["sg_map"], sc_use, vol_terc, pb_use, sp,
                policy=replace(DEFAULT_POLICY, capital=sp.capital),
                aux=span_data["aux"],
                max_allowed_date=max_d,
                active_start_date=active_start,
            )
            assert pd.to_datetime(df_v["date"]).dt.date.max() <= max_d
            pl.from_pandas(df_v).write_parquet(pq_p, compression="zstd")

            topup_ev = st_v.pop("topup_events", [])
            if topup_ev:
                f5 = [e["fwd5"] for e in topup_ev if np.isfinite(e["fwd5"])]
                f20 = [e["fwd20"] for e in topup_ev if np.isfinite(e["fwd20"])]
                st_v["topup_loser_diag"] = {
                    "n_events": len(topup_ev),
                    "mean_fwd5_pct": round(float(np.mean(f5) * 100.0), 3) if f5 else None,
                    "mean_fwd20_pct": round(float(np.mean(f20) * 100.0), 3) if f20 else None,
                    "win_rate_5d": round(float(np.mean([x > 0 for x in f5])), 4) if f5 else None,
                    "win_rate_20d": round(float(np.mean([x > 0 for x in f20])), 4) if f20 else None,
                }
            st_v["span"] = span
            st_v["sec"] = round(time.perf_counter() - ts_v, 2)
            mt_p.write_text(json.dumps(st_v, indent=1), encoding="utf-8")
            done_variants.append(f"{span}:{sp.name}")
            print(f"[{group}][{span}] {sp.name} done in {st_v['sec']}s (TO={st_v['annual_turnover']}x, max_id={st_v['max_identity']:.2e})", flush=True)

        del span_data, raw_l1, vol_terc
        gc.collect()

    return {"group": group, "n_done": len(done_variants), "elapsed_sec": round(time.perf_counter() - t0, 1)}


def _discover_sizing_ckpts(out_dir: Path, shard_dirs: Sequence[Path] = ()) -> dict[str, dict[str, tuple[Path, Path | None]]]:
    roots = [out_dir, *[Path(d) for d in shard_dirs]]
    found: dict[str, dict[str, tuple[Path, Path | None]]] = {"discovery": {}, "replication": {}}
    for r in roots:
        if not r.exists():
            continue
        for span in ("discovery", "replication"):
            for sd in sorted(r.rglob(f"ckpts/{span}")):
                if not sd.is_dir():
                    continue
                for pq in sorted(sd.glob("*.parquet")):
                    nm = pq.stem
                    mp = sd / f"{nm}_meta.json"
                    found[span][nm] = (pq, mp if mp.exists() else None)
    return found


def aggregate_sizing_from_checkpoints(
    out_dir: Path,
    *,
    prereg_path: Path | None = None,
    b_boot: int = 5000,
    b_rw: int = 2000,
    b_shuf: int = 500,
    shard_dirs: Sequence[Path] = (),
) -> dict[str, Any]:
    """Merge all variant shard outputs, run Holm m=3 (B1/B2 spent) + RW M_sec=14, write sizing_summary.json & REPORT_SIZING.md."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    if prereg_path is None:
        prereg_path = Path(__file__).resolve().parent / "PREREG_SIZING.md"
    prereg_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest() if prereg_path.exists() else "N/A"

    ckpts = _discover_sizing_ckpts(out_dir, shard_dirs=shard_dirs)
    for req in ("V0_EW", "A1", "InvVar"):
        assert req in ckpts["discovery"], f"Missing required discovery checkpoint {req!r} under {out_dir}"

    def _load_span_curves(span: str, start_d: dt.date, max_d: dt.date) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, Any]], pd.DataFrame | None]:
        curves: dict[str, pd.DataFrame] = {}
        metas: dict[str, dict[str, Any]] = {}
        bm_df: pd.DataFrame | None = None
        for nm, (pq, mp) in ckpts[span].items():
            df = pl.read_parquet(pq).to_pandas()
            df["d"] = pd.to_datetime(df["date"]).dt.date
            assert df["d"].max() <= max_d, f"Date cap violated in {span}/{nm}"
            df = df[(df["d"] >= start_d) & (df["d"] <= max_d)].sort_values("d").reset_index(drop=True)
            if nm == "benchmarks":
                bm_df = df
            else:
                curves[nm] = df
                if mp is not None:
                    metas[nm] = json.loads(mp.read_text(encoding="utf-8"))
        return curves, metas, bm_df

    d_cur, d_met, d_bm = _load_span_curves("discovery", DISC_EVAL_START, DISC_MAX_DATE)
    r_cur, r_met, r_bm = _load_span_curves("replication", REP_START, REP_MAX_DATE) if ckpts["replication"] else ({}, {}, None)

    dts_d = d_cur["V0_EW"]["d"].tolist()
    r_v0 = d_cur["V0_EW"]["return_"].to_numpy(dtype=np.float64)
    r_a1 = d_cur["A1"]["return_"].to_numpy(dtype=np.float64)
    r_iv = d_cur["InvVar"]["return_"].to_numpy(dtype=np.float64)

    # 1. Primary A1 inference (Holm m = 3 with B1/B2 spent at Stage 0!)
    t_a1_v0 = paired_loggrowth_test(dts_d, r_a1, r_v0, lag=10, mean_block=20.0, b_draws=b_boot, seed=SEED_BOOT)
    t_a1_iv = paired_loggrowth_test(dts_d, r_a1, r_iv, lag=10, mean_block=20.0, b_draws=b_boot, seed=SEED_BOOT + 1)
    p_holm_a1 = round(min(1.0, 3.0 * float(t_a1_v0["p_joint_1s"])), 5)

    # ex-2015 check (seam-reset HAC & bootstrap)
    m_ex15 = np.array([d.year != 2015 for d in dts_d], dtype=bool)
    dts_ex15 = [d for d, k in zip(dts_d, m_ex15) if k]
    t_a1_v0_ex15 = paired_loggrowth_test(dts_ex15, r_a1[m_ex15], r_v0[m_ex15], lag=10, mean_block=20.0, b_draws=b_boot, seed=SEED_BOOT + 2)
    t_a1_iv_ex15 = paired_loggrowth_test(dts_ex15, r_a1[m_ex15], r_iv[m_ex15], lag=10, mean_block=20.0, b_draws=b_boot, seed=SEED_BOOT + 3)

    # Core summary table on Discovery
    core_table: dict[str, Any] = {}
    for nm in ("V0_EW", "InvVar", "A1", "A1_canonical", "A1_vwap5", "A1_nearlimit50", "B_dyn"):
        if nm in d_cur:
            cdf = d_cur[nm]
            core_table[nm] = summarize_sizing_curve(
                cdf["d"].tolist(),
                cdf["return_"].to_numpy(dtype=np.float64),
                exposures=cdf["exposure"].to_numpy(dtype=np.float64) if "exposure" in cdf.columns else None,
                annual_turnover=d_met.get(nm, {}).get("annual_turnover"),
            )
    if d_bm is not None:
        for bm_col in ("EW_Universe_Net", "EW_MicroCap_Q1_Net"):
            if bm_col in d_bm.columns:
                core_table[bm_col] = summarize_sizing_curve(dts_d, d_bm[bm_col].fillna(0.0).to_numpy(dtype=np.float64))

    # Size/vol exposure alpha regression on A1 - V0
    exp_alpha = None
    if d_bm is not None and "MicroCap_Minus_Univ" in d_bm.columns and "Vol_Low_Minus_High" in d_bm.columns:
        diff_lr = np.log1p(np.clip(r_a1, -0.999999, None)) - np.log1p(np.clip(r_v0, -0.999999, None))
        s_mc = pd.Series(d_bm["MicroCap_Minus_Univ"].to_numpy(dtype=np.float64), index=d_bm["d"].tolist())
        s_vol = pd.Series(d_bm["Vol_Low_Minus_High"].to_numpy(dtype=np.float64), index=d_bm["d"].tolist())
        exp_alpha = compute_size_vol_adjusted_alpha(dts_d, diff_lr, s_mc, s_vol, lag=10)

    # 2. Descriptive Leg B (FAILED_STAGE0; reported vs Const(e_bar) & ExpShuffle)
    leg_b_desc: dict[str, Any] = {"stage0_status": "FAILED_STAGE0 (descriptive only; B1/B2 slots spent in m=3)"}
    if "B_dyn" in d_cur:
        b_df = d_cur["B_dyn"]
        r_bd = b_df["return_"].to_numpy(dtype=np.float64)
        e_bd = b_df["exposure"].to_numpy(dtype=np.float64)
        e_bar = float(np.mean(e_bd))
        r_const = e_bar * r_a1
        core_table["Const(e_bar)"] = summarize_sizing_curve(dts_d, r_const, exposures=np.full(len(dts_d), e_bar))
        b1_tst = paired_loggrowth_test(dts_d, r_bd, r_const, lag=10, mean_block=20.0, b_draws=b_boot, seed=SEED_BOOT + 20)
        b2_tst = ulcer_block_bootstrap_test(r_bd, r_const, mean_block=20.0, b_draws=b_boot, seed=SEED_BOOT + 21)
        shuf_tst = exposure_shuffle_control_test(r_a1, e_bd, r_bd, mean_block=20.0, b_draws=b_shuf, seed=SEED_SHUF)
        leg_b_desc.update(
            {
                "mean_exposure_e_bar": round(e_bar, 4),
                "min_exposure": round(float(np.min(e_bd)), 4),
                "B1_delta_logg_vs_const_ebar": b1_tst,
                "B2_delta_ulcer_vs_const_ebar": b2_tst,
                "exposure_shuffle_control": shuf_tst,
            }
        )

    # 3. Replication 2022–2024 lenses (Full, ex-BSE, ex-2024-09..11)
    rep_lenses: dict[str, Any] = {}
    if "V0_EW" in r_cur and "A1" in r_cur:
        dts_r = r_cur["V0_EW"]["d"].tolist()
        rv0_r = r_cur["V0_EW"]["return_"].to_numpy(dtype=np.float64)
        ra1_r = r_cur["A1"]["return_"].to_numpy(dtype=np.float64)

        # Full
        t_full = paired_loggrowth_test(dts_r, ra1_r, rv0_r, lag=10, mean_block=20.0, b_draws=b_boot, seed=SEED_BOOT + 50)
        rep_lenses["Full"] = {
            **t_full,
            "v0_summary": summarize_sizing_curve(dts_r, rv0_r, annual_turnover=r_met.get("V0_EW", {}).get("annual_turnover")),
            "a1_summary": summarize_sizing_curve(dts_r, ra1_r, annual_turnover=r_met.get("A1", {}).get("annual_turnover")),
            "pass_no_reversal": bool(t_full["delta_logg_pp"] is not None and t_full["delta_logg_pp"] >= 0.0 and t_full["hac_t"] > -1.0),
        }
        # ex-BSE
        if "V0_EW_exbse" in r_cur and "A1_exbse" in r_cur:
            t_exb = paired_loggrowth_test(
                dts_r,
                r_cur["A1_exbse"]["return_"].to_numpy(dtype=np.float64),
                r_cur["V0_EW_exbse"]["return_"].to_numpy(dtype=np.float64),
                lag=10, mean_block=20.0, b_draws=b_boot, seed=SEED_BOOT + 51,
            )
            rep_lenses["ex-BSE"] = {
                **t_exb,
                "pass_no_reversal": bool(t_exb["delta_logg_pp"] is not None and t_exb["delta_logg_pp"] >= 0.0 and t_exb["hac_t"] > -1.0),
            }
        # ex-2024-09..11
        m_exep = np.array([not (EX_EP_START <= d <= EX_EP_END) for d in dts_r], dtype=bool)
        dts_exep = [d for d, k in zip(dts_r, m_exep) if k]
        t_exep = paired_loggrowth_test(dts_exep, ra1_r[m_exep], rv0_r[m_exep], lag=10, mean_block=20.0, b_draws=b_boot, seed=SEED_BOOT + 52)
        rep_lenses["ex-2024-09..11"] = {
            **t_exep,
            "pass_no_reversal": bool(t_exep["delta_logg_pp"] is not None and t_exep["delta_logg_pp"] >= 0.0 and t_exep["hac_t"] > -1.0),
        }

    # 4. Conjunctive Scorecard for surviving primary A1 (Holm m=3, B1/B2 spent)
    r1_v0 = bool(p_holm_a1 < 0.05 and (t_a1_v0["delta_logg_pp"] or 0.0) > 0.0)
    r1_iv = bool((t_a1_iv["delta_logg_pp"] or 0.0) > 0.0 and t_a1_iv["p_joint_1s"] < 0.05)
    r2_ex15 = bool((t_a1_v0_ex15["delta_logg_pp"] or 0.0) > 0.0)
    r3_calmar = bool(core_table["A1"]["calmar"] >= core_table["V0_EW"]["calmar"])
    r5_rep = bool(rep_lenses and all(v["pass_no_reversal"] for v in rep_lenses.values()))
    n_pass = sum([r1_v0 and r1_iv, r2_ex15, r3_calmar, r5_rep])
    scorecard = {
        "A1_rule1_holm_m3_lt_005": r1_v0,
        "A1_rule1_beats_invvar_p_lt_005": r1_iv,
        "A1_p_holm_m3": p_holm_a1,
        "A1_rule2_ex2015_pos": r2_ex15,
        "A1_rule3_calmar_non_degrade": r3_calmar,
        "A1_rule5_rep_no_reversal_all3": r5_rep,
        "A1_pass_count": f"{n_pass}/4",
        "A1_verdict": "PASS_CANDIDATE" if n_pass == 4 else "FAIL_CLOSED",
        "B1_verdict": "FAIL_CLOSED (FAILED_STAGE0)",
        "B2_verdict": "FAIL_CLOSED (FAILED_STAGE0)",
    }

    # 5. Per-year & Drawdown windows (§5)
    per_year: dict[str, dict[str, Any]] = {}
    for yr in sorted(set(d.year for d in dts_d)):
        my = np.array([d.year == yr for d in dts_d], dtype=bool)
        dy = [d for d, k in zip(dts_d, my) if k]
        s_v0_y = summarize_sizing_curve(dy, r_v0[my])
        s_a1_y = summarize_sizing_curve(dy, r_a1[my])
        s_iv_y = summarize_sizing_curve(dy, r_iv[my])
        per_year[str(yr)] = {
            "V0_logg": s_v0_y["log_growth_pct"],
            "InvVar_logg": s_iv_y["log_growth_pct"],
            "A1_logg": s_a1_y["log_growth_pct"],
            "A1_minus_V0_pp": round(s_a1_y["log_growth_pct"] - s_v0_y["log_growth_pct"], 3),
            "V0_mdd": s_v0_y["mdd_pct"],
            "A1_mdd": s_a1_y["mdd_pct"],
        }

    dd_windows: dict[str, dict[str, Any]] = {}
    for w_lbl, w_st, w_en in DRAWDOWN_WINDOWS:
        mw = np.array([w_st <= d <= w_en for d in dts_d], dtype=bool)
        if not np.any(mw):
            continue
        dw = [d for d, k in zip(dts_d, mw) if k]
        row_w: dict[str, Any] = {}
        for nm, arr in (("V0_EW", r_v0[mw]), ("InvVar", r_iv[mw]), ("A1", r_a1[mw])):
            sw = summarize_sizing_curve(dw, arr)
            row_w[nm] = {"cum_ret_pct": round((float(np.prod(1.0 + arr)) - 1.0) * 100.0, 2), "mdd_pct": sw["mdd_pct"], "ulcer_pct": sw["ulcer_pct"]}
        if "B_dyn" in d_cur:
            rbw = d_cur["B_dyn"]["return_"].to_numpy(dtype=np.float64)[mw]
            swb = summarize_sizing_curve(dw, rbw)
            row_w["B_dyn"] = {"cum_ret_pct": round((float(np.prod(1.0 + rbw)) - 1.0) * 100.0, 2), "mdd_pct": swb["mdd_pct"], "ulcer_pct": swb["ulcer_pct"]}
        dd_windows[w_lbl] = row_w

    # 6. Secondary Surface (M_sec = 14, Romano–Wolf) + Add-on-dip diagnostic
    sec_summary: dict[str, Any] = {}
    sec_diffs_for_rw: dict[str, np.ndarray] = {}
    for sid_nm in SEC_IDS:
        if sid_nm not in d_cur:
            continue
        sdf = d_cur[sid_nm]
        rs = sdf["return_"].to_numpy(dtype=np.float64)
        if sid_nm in ("S10_floor0", "S11_floor50"):
            eb = float(sdf["exposure"].mean())
            r_ref = eb * r_a1
            ref_lbl = f"Const({eb:.2f})"
        else:
            r_ref = r_v0
            ref_lbl = "V0_EW"
        tst = paired_loggrowth_test(dts_d, rs, r_ref, lag=10, mean_block=20.0, b_draws=b_rw, seed=SEED_BOOT + 300)
        sm = summarize_sizing_curve(
            dts_d, rs,
            exposures=sdf["exposure"].to_numpy(dtype=np.float64) if "exposure" in sdf.columns else None,
            annual_turnover=d_met.get(sid_nm, {}).get("annual_turnover"),
        )
        sec_diffs_for_rw[sid_nm] = np.log1p(np.clip(rs, -0.999999, None)) - np.log1p(np.clip(r_ref, -0.999999, None))
        sec_summary[sid_nm] = {"ref": ref_lbl, **sm, **tst}

    rw_p = romano_wolf_daily_stepdown(sec_diffs_for_rw, mean_block=20.0, b_draws=b_rw, seed=SEED_BOOT + 400)
    for sid_nm, rp in rw_p.items():
        sec_summary[sid_nm]["rw_p_adj"] = rp

    addon_diag: dict[str, Any] = {}
    if "S06_addon_dip" in d_cur:
        r_s6 = d_cur["S06_addon_dip"]["return_"].to_numpy(dtype=np.float64)
        addon_diag["S06_minus_A1"] = paired_loggrowth_test(dts_d, r_s6, r_a1, lag=10, mean_block=20.0, b_draws=b_boot, seed=SEED_BOOT + 500)
        addon_diag["S06_to"] = d_met.get("S06_addon_dip", {}).get("annual_turnover")
        addon_diag["A1_to"] = d_met.get("A1", {}).get("annual_turnover")
        addon_diag["S06_loser_topup_diag"] = d_met.get("S06_addon_dip", {}).get("topup_loser_diag")

    # Execution/Fee Lenses on A1 - V0
    lens_table: dict[str, Any] = {}
    for ln_nm, a1_k, v0_k in (
        ("user_fee (primary)", "A1", "V0_EW"),
        ("canonical_exec_v2", "A1_canonical", "V0_EW_canonical"),
        ("vwap5_user_fee", "A1_vwap5", "V0_EW_vwap5"),
        ("nearlimit50_crn_user_fee", "A1_nearlimit50", "V0_EW_nearlimit50"),
    ):
        if a1_k in d_cur and v0_k in d_cur:
            lens_table[ln_nm] = paired_loggrowth_test(
                dts_d,
                d_cur[a1_k]["return_"].to_numpy(dtype=np.float64),
                d_cur[v0_k]["return_"].to_numpy(dtype=np.float64),
                lag=10, mean_block=20.0, b_draws=b_rw, seed=SEED_BOOT + 600,
            )

    summary = {
        "meta": {
            "study": "L7 SIZING v0.2 (I070 / E060) — Discrete p/b Kelly Tilt + Exposure Leg",
            "prereg_sha256": prereg_sha,
            "hard_date_cap": str(REP_MAX_DATE),
            "discovery_span": "2014-01-02..2021-12-31 (2013 calibration-only)",
            "replication_span": "2022-01-04..2024-12-31",
            "b_boot": int(b_boot),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "protocol_sentence": PROTOCOL_SENTENCE,
        },
        "scorecard": scorecard,
        "core_returns_table": core_table,
        "primary_A1_tests": {
            "A1_vs_V0_EW": t_a1_v0,
            "A1_vs_InvVar": t_a1_iv,
            "A1_vs_V0_ex2015": t_a1_v0_ex15,
            "A1_vs_InvVar_ex2015": t_a1_iv_ex15,
            "A1_size_vol_alpha": exp_alpha,
        },
        "execution_lenses": lens_table,
        "leg_b_descriptive_failed_stage0": leg_b_desc,
        "replication_2022_2024": rep_lenses,
        "per_year_discovery": per_year,
        "drawdown_windows": dd_windows,
        "secondary_surface_M14": sec_summary,
        "addon_dip_diagnostic": addon_diag,
    }
    (out_dir / "sizing_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_report_sizing_md(summary, out_dir / "REPORT_SIZING.md")
    print(f"[SIZING aggregate-only] DONE in {summary['meta']['elapsed_sec']}s -> {out_dir / 'REPORT_SIZING.md'}", flush=True)
    return summary


def _write_report_sizing_md(s: dict[str, Any], path: Path) -> None:
    sc = s["scorecard"]
    p1 = s["primary_A1_tests"]
    lines = [
        "# L7 SIZING v0.2 (`I070` / `E060`): Discrete `p/b` Kelly Tilt & Exposure Leg — Report (`REPORT_SIZING.md`)",
        "",
        f"- **Pre-registration (`PREREG_SIZING.md`) `sha256`:** `{s['meta']['prereg_sha256']}`",
        f"- **Discovery:** `{s['meta']['discovery_span']}`; **Replication:** `{s['meta']['replication_span']}` (hard cap `<= {s['meta']['hard_date_cap']}`).",
        f"- **Verdicts (`m = 3`, `B1`/`B2` spent as `FAILED_STAGE0`):** **`A1`: `{sc['A1_verdict']}`** (`{sc['A1_pass_count']}`), **`B1`: `{sc['B1_verdict']}`**, **`B2`: `{sc['B2_verdict']}`**.",
        "- **Protocol Notice (verbatim):**",
        f"  > {s['meta']['protocol_sentence']}",
        "",
        "## 1. Opening Returns Table (`2014–2021`, `EXEC_V2_USER_FEE` Primary)",
        "| Book / Benchmark | LogG (%) | MDD (%) | Calmar | Sharpe | Ulcer (%) | TO | Mean Exp | Min Exp |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for nm, r in s["core_returns_table"].items():
        lines.append(
            f"| `{nm}` | {r.get('log_growth_pct')} | {r.get('mdd_pct')} | {r.get('calmar')} | {r.get('sharpe')} | "
            f"{r.get('ulcer_pct')} | {r.get('annual_turnover')} | {r.get('mean_exposure')} | {r.get('min_exposure')} |"
        )

    lines.extend([
        "",
        "## 2. Primary `A1` Scorecard (`Holm m = 3`, `B1`/`B2` Spent)",
        "| Check | Estimate | Statistic | Threshold | Pass |",
        "|---|---:|---|---|:---:|",
        f"| `A1 − V0_EW` (`ΔLogG`, Holm `m=3`) | `{p1['A1_vs_V0_EW']['delta_logg_pp']:+.3f} pp/yr` | `t={p1['A1_vs_V0_EW']['hac_t']}`, `p_joint={p1['A1_vs_V0_EW']['p_joint_1s']}`, **`p_Holm={sc['A1_p_holm_m3']}`** | `p_Holm < 0.05` | {sc['A1_rule1_holm_m3_lt_005']} |",
        f"| `A1 − InvVar` (control) | `{p1['A1_vs_InvVar']['delta_logg_pp']:+.3f} pp/yr` | `t={p1['A1_vs_InvVar']['hac_t']}`, `p_joint={p1['A1_vs_InvVar']['p_joint_1s']}` | `> 0 & p < 0.05` | {sc['A1_rule1_beats_invvar_p_lt_005']} |",
        f"| `ex-2015` (`A1 − V0_EW`) | `{p1['A1_vs_V0_ex2015']['delta_logg_pp']:+.3f} pp/yr` | `t={p1['A1_vs_V0_ex2015']['hac_t']}` | `> 0` | {sc['A1_rule2_ex2015_pos']} |",
        f"| Calmar non-degradation | `{s['core_returns_table']['A1']['calmar']}` vs `{s['core_returns_table']['V0_EW']['calmar']}` | — | `A1 >= V0` | {sc['A1_rule3_calmar_non_degrade']} |",
        f"| `2022–2024` no-reversal (all 3 lenses) | — | — | `ΔLogG >= 0 & t > -1` | {sc['A1_rule5_rep_no_reversal_all3']} |",
        "",
        f"- **Blinded `MDE80` (`A1 − V0_EW`):** `{p1['A1_vs_V0_EW'].get('mde80_pp')} pp/yr`.",
    ])

    if s["replication_2022_2024"]:
        lines.extend(["", "### 2.1 Replication `2022–2024` Lenses (`A1 − V0_EW`)", "| Lens | Days | `ΔLogG` (pp/yr) | HAC `t` | `p_joint` | Pass |", "|---|---:|---:|---:|---:|:---:|"])
        for ln, r in s["replication_2022_2024"].items():
            lines.append(f"| `{ln}` | {r['n_days']} | `{r['delta_logg_pp']:+.3f}` | `{r['hac_t']:+.3f}` | {r['p_joint_1s']} | {r['pass_no_reversal']} |")

    if s["execution_lenses"]:
        lines.extend(["", "### 2.2 Fee & Execution Lenses (`2014–2021`, `A1 − V0_EW`)", "| Lens | `ΔLogG` (pp/yr) | HAC `t` | `p_joint` |", "|---|---:|---:|---:|"])
        for ln, r in s["execution_lenses"].items():
            lines.append(f"| `{ln}` | `{r['delta_logg_pp']:+.3f}` | `{r['hac_t']:+.3f}` | {r['p_joint_1s']} |")

    lines.extend(["", "## 3. Per-Year Discovery (`2014–2021`) & Drawdown Windows", "| Year | V0 LogG (%) | InvVar LogG (%) | A1 LogG (%) | `A1 − V0` (pp) | V0 MDD (%) | A1 MDD (%) |", "|---:|---:|---:|---:|---:|---:|---:|"])
    for yr, r in s["per_year_discovery"].items():
        lines.append(f"| {yr} | {r['V0_logg']} | {r['InvVar_logg']} | {r['A1_logg']} | `{r['A1_minus_V0_pp']:+.3f}` | {r['V0_mdd']} | {r['A1_mdd']} |")

    if s["drawdown_windows"]:
        lines.extend(["", "### 3.1 Drawdown Windows (`2015-06..09`, `2016-01`, `2018`)"])
        for wl, wd in s["drawdown_windows"].items():
            parts = ", ".join(f"`{k}`: cum={v['cum_ret_pct']}% / MDD={v['mdd_pct']}% / Ulcer={v['ulcer_pct']}%" for k, v in wd.items())
            lines.append(f"- **{wl}:** {parts}")

    lb = s["leg_b_descriptive_failed_stage0"]
    lines.extend(["", "## 4. Descriptive Leg B (`FAILED_STAGE0` — Not Primary)"])
    if "B1_delta_logg_vs_const_ebar" in lb:
        lines.append(f"- Mean exposure `ē = {lb['mean_exposure_e_bar']}`, min exposure `= {lb['min_exposure']}`.")
        lines.append(f"- `B1 (B_dyn − Const(ē))`: `{lb['B1_delta_logg_vs_const_ebar']['delta_logg_pp']:+.3f} pp/yr` (`t={lb['B1_delta_logg_vs_const_ebar']['hac_t']}`, `p_joint={lb['B1_delta_logg_vs_const_ebar']['p_joint_1s']}`).")
        lines.append(f"- `B2 (ΔUlcer improvement vs Const(ē))`: `{lb['B2_delta_ulcer_vs_const_ebar']['delta_ulcer_improvement_pct']:+.3f}%` (`p_boot={lb['B2_delta_ulcer_vs_const_ebar']['p_boot_1s']}`).")
        lines.append(f"- `ExpShuffle (B={lb['exposure_shuffle_control']['b_draws']})`: `p_logg={lb['exposure_shuffle_control']['p_shuf_logg_1s']}`, `p_ulcer={lb['exposure_shuffle_control']['p_shuf_ulcer_1s']}`.")

    if s["secondary_surface_M14"]:
        lines.extend(["", "## 5. Secondary Surface (`M_sec = 14`, Descriptive Romano–Wolf)", "| Variant | Ref | LogG (%) | MDD (%) | Calmar | TO | `ΔLogG` (pp) | `t` | `p_joint` | RW `p_adj` |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for nm, r in s["secondary_surface_M14"].items():
            lines.append(
                f"| `{nm}` | `{r['ref']}` | {r['log_growth_pct']} | {r['mdd_pct']} | {r['calmar']} | {r['annual_turnover']} | "
                f"`{r['delta_logg_pp']:+.3f}` | `{r['hac_t']:+.3f}` | {r['p_joint_1s']} | {r.get('rw_p_adj')} |"
            )

    ad = s.get("addon_dip_diagnostic") or {}
    if ad:
        lines.extend([
            "",
            "## 6. Explicit Add-on-Dip Diagnostic (`S06_addon_dip − A1`)",
            f"- `ΔLogG(S06 − A1)`: `{ad['S06_minus_A1']['delta_logg_pp']:+.3f} pp/yr` (`t={ad['S06_minus_A1']['hac_t']}`, `p_joint={ad['S06_minus_A1']['p_joint_1s']}`); TO `{ad['S06_to']}x` vs `{ad['A1_to']}x`.",
            f"- Topped-up losers diagnostic: `{ad.get('S06_loser_topup_diag')}`.",
        ])

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Portable Cloud/Local CPU runner for L7 SIZING (I070 / E060).")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--group", type=str, default="core", help="Comma-separated groups from core,leg_b,sec_kelly,sec_rebal_models.")
    ap.add_argument("--boot-draws", type=int, default=5000)
    ap.add_argument("--rw-boot-draws", type=int, default=2000)
    ap.add_argument("--shuf-draws", type=int, default=500)
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--shard-dirs", type=Path, nargs="*", default=())
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.aggregate_only:
        aggregate_sizing_from_checkpoints(
            args.output_dir,
            b_boot=args.boot_draws,
            b_rw=args.rw_boot_draws,
            b_shuf=args.shuf_draws,
            shard_dirs=args.shard_dirs,
        )
        return

    groups = [g.strip() for g in args.group.split(",") if g.strip()]
    for g in groups:
        run_group_shard(g, args.output_dir, data_root=args.data_root)


if __name__ == "__main__":
    main()
