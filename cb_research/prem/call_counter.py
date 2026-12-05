"""Redeem-clause text parser and mechanical forced-call counter (PREREG v1.0 §1 & §7 Step 1).

Notes:
- Per PREREG v1.0 §1, `bond_events` lacks announcement timestamps, so legal call state
  (including "暂不强赎" waivers) CANNOT be built point-in-time.
- Only the purely price-based **mechanical call counter** is built here:
  number of stock trading days within the last `call_window` sessions (inside the
  conversion period) where `stock_close >= (call_threshold_pct / 100) * pit_conversion_price`.
- Thresholds `(call_window, call_trigger_days, call_threshold_pct)` are parsed from
  `bond_terms.redeem_clause` where possible, falling back to `(30, 15, 130.0)`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd

from cb_research.prem.config import BOND_TERMS_GLOB

DEFAULT_CALL_WINDOW = 30
DEFAULT_CALL_TRIGGER_DAYS = 15
DEFAULT_CALL_THRESHOLD_PCT = 130.0

_CN_DIGIT = {
    "零": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}

# Pattern 1: M-of-N conditional redemption (e.g. 连续30个交易日中至少有15个交易日的收盘价不低于当期转股价格的130%)
# Handles OCR noise such as 交15易日 and missing percent prefix like 转股价格的(含130%)
_PAT_M_OF_N = re.compile(
    r"连续([0-9一二两三四五六七八九十]+)个?交\d*易日(?:中|内)?"
    r"[^。；;]*?(?:至少(?:有)?|累计(?:达到)?|中有|有)([0-9一二两三四五六七八九十]+)个?交\d*易日"
    r"[^。；;]*?(?:不低于|高于|超过|达到或超过)"
    r"[^。；;]*?转股价格的(?:\(含|（含)?([0-9]+(?:\.[0-9]+)?)%"
)

# Pattern 2: All-N consecutive trading days (e.g. 连续20个交易日的收盘价不低于当期转股价格的130%)
_PAT_ALL_N = re.compile(
    r"连续([0-9一二两三四五六七八九十]+)个?交\d*易日(?:中|内)?的?(?:收盘价|收盘价格|股票收盘价)?"
    r"[^。；;]*?(?:不低于|高于|超过|达到或超过)"
    r"[^。；;]*?转股价格的(?:\(含|（含)?([0-9]+(?:\.[0-9]+)?)%"
)


@dataclass(frozen=True)
class RedeemClause:
    call_window: int
    call_trigger_days: int
    call_threshold_pct: float
    clause_source: str  # "parsed_m_of_n" | "parsed_all_n" | "default"


def parse_cn_or_int(token: str) -> int | None:
    """Parse Arabic integer or simple Chinese numeral (1..99)."""
    s = token.strip()
    if not s:
        return None
    if s.isdigit():
        return int(s)
    if s in _CN_DIGIT:
        return _CN_DIGIT[s]
    if "十" in s:
        parts = s.split("十", 1)
        tens = _CN_DIGIT.get(parts[0], None) if parts[0] else 1
        ones = _CN_DIGIT.get(parts[1], None) if parts[1] else 0
        if tens is not None and ones is not None:
            return tens * 10 + ones
    return None


def parse_redeem_clause(text: str | None) -> RedeemClause:
    """Parse conditional forced-call thresholds from prospectus `redeem_clause` text."""
    if not isinstance(text, str) or not text.strip():
        return RedeemClause(
            DEFAULT_CALL_WINDOW,
            DEFAULT_CALL_TRIGGER_DAYS,
            DEFAULT_CALL_THRESHOLD_PCT,
            "default",
        )
    clean = re.sub(r"\s+", "", text)
    # Narrow to conditional redemption section when present so maturity-redemption % is never matched
    idx = clean.find("有条件赎回")
    if idx < 0:
        idx = clean.find("提前赎回")
    sub = clean[idx:] if idx >= 0 else clean

    m = _PAT_M_OF_N.search(sub)
    if m:
        w = parse_cn_or_int(m.group(1))
        d = parse_cn_or_int(m.group(2))
        pct = float(m.group(3))
        if w and d and 1 <= d <= w <= 90 and 100.0 <= pct <= 200.0:
            return RedeemClause(w, d, pct, "parsed_m_of_n")

    m2 = _PAT_ALL_N.search(sub)
    if m2:
        w = parse_cn_or_int(m2.group(1))
        pct = float(m2.group(2))
        if w and 1 <= w <= 90 and 100.0 <= pct <= 200.0:
            return RedeemClause(w, w, pct, "parsed_all_n")

    return RedeemClause(
        DEFAULT_CALL_WINDOW,
        DEFAULT_CALL_TRIGGER_DAYS,
        DEFAULT_CALL_THRESHOLD_PCT,
        "default",
    )


def load_parsed_redeem_clauses(bond_terms_glob: str = BOND_TERMS_GLOB) -> pd.DataFrame:
    """Load `bond_terms` and parse conditional call thresholds for every bond."""
    c = duckdb.connect()
    try:
        bt = c.sql(
            f"""
            SELECT
                cast(bond_code AS VARCHAR) AS bond_code,
                cast(bond_name AS VARCHAR) AS bond_name,
                cast(conversion_start AS DATE) AS conversion_start,
                cast(conversion_end AS DATE) AS conversion_end,
                redeem_clause
            FROM read_parquet('{bond_terms_glob.replace(chr(92), "/")}', union_by_name=true)
            WHERE bond_code IS NOT NULL
            """
        ).df().drop_duplicates("bond_code")
    finally:
        c.close()

    bt["conversion_start"] = pd.to_datetime(bt["conversion_start"])
    bt["conversion_end"] = pd.to_datetime(bt["conversion_end"])
    parsed = [parse_redeem_clause(t) for t in bt["redeem_clause"]]
    bt["call_window"] = [p.call_window for p in parsed]
    bt["call_trigger_days"] = [p.call_trigger_days for p in parsed]
    bt["call_threshold_pct"] = [p.call_threshold_pct for p in parsed]
    bt["call_clause_source"] = [p.clause_source for p in parsed]
    return bt.drop(columns=["redeem_clause"]).reset_index(drop=True)


def compute_mechanical_call_counter(
    panel_df: pd.DataFrame,
    clauses_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute strictly causal mechanical forced-call counter per bond-day.

    Required columns in `panel_df`:
      - `bond_code`, `trading_date`, `stock_close`, `pit_conversion_price`
    Optional columns in `panel_df` (used if present, else merged from `clauses_df` or defaulted):
      - `conversion_start`, `conversion_end`, `stock_halted`
      - `call_window`, `call_trigger_days`, `call_threshold_pct`, `call_clause_source`

    Returns a copy of `panel_df` with added columns:
      - `call_window`, `call_trigger_days`, `call_threshold_pct`, `call_clause_source`
      - `in_conversion_period`
      - `call_trigger_price`
      - `call_distance_pct`: `(stock_close / call_trigger_price - 1) * 100`
      - `call_hit_today`: bool, 1 iff in conversion period & stock not halted & stock_close >= trigger_price
      - `call_count_window`: rolling sum of `call_hit_today` over last `call_window` sessions (bond-specific)
      - `call_count_30_130`: standardized 30-day rolling sum using 130% threshold
      - `call_progress`: `call_count_window / call_trigger_days`
      - `call_triggered_mech`: bool (`call_count_window >= call_trigger_days`)
    """
    df = panel_df.copy()
    df["trading_date"] = pd.to_datetime(df["trading_date"])

    if clauses_df is not None:
        merge_cols = [
            c
            for c in [
                "conversion_start",
                "conversion_end",
                "call_window",
                "call_trigger_days",
                "call_threshold_pct",
                "call_clause_source",
            ]
            if c in clauses_df.columns and c not in df.columns
        ]
        if merge_cols:
            df = df.merge(
                clauses_df[["bond_code"] + merge_cols].drop_duplicates("bond_code"),
                on="bond_code",
                how="left",
            )

    if "call_window" not in df.columns:
        df["call_window"] = DEFAULT_CALL_WINDOW
    else:
        df["call_window"] = df["call_window"].fillna(DEFAULT_CALL_WINDOW).astype(int)

    if "call_trigger_days" not in df.columns:
        df["call_trigger_days"] = DEFAULT_CALL_TRIGGER_DAYS
    else:
        df["call_trigger_days"] = df["call_trigger_days"].fillna(DEFAULT_CALL_TRIGGER_DAYS).astype(int)

    if "call_threshold_pct" not in df.columns:
        df["call_threshold_pct"] = DEFAULT_CALL_THRESHOLD_PCT
    else:
        df["call_threshold_pct"] = df["call_threshold_pct"].fillna(DEFAULT_CALL_THRESHOLD_PCT).astype(float)

    if "call_clause_source" not in df.columns:
        df["call_clause_source"] = "default"
    else:
        df["call_clause_source"] = df["call_clause_source"].fillna("default")

    # Conversion period gate
    if "in_conversion_period" not in df.columns:
        if "conversion_start" in df.columns:
            cs = pd.to_datetime(df["conversion_start"])
            ce = pd.to_datetime(df["conversion_end"]) if "conversion_end" in df.columns else pd.Series(pd.NaT, index=df.index)
            in_conv = cs.notna() & (df["trading_date"] >= cs) & (ce.isna() | (df["trading_date"] <= ce))
        else:
            in_conv = pd.Series(True, index=df.index)
        df["in_conversion_period"] = in_conv.astype(bool)
    else:
        df["in_conversion_period"] = df["in_conversion_period"].fillna(False).astype(bool)

    if "stock_halted" in df.columns:
        not_halted = ~df["stock_halted"].fillna(False).astype(bool)
    else:
        not_halted = pd.Series(True, index=df.index)

    valid_px = (
        df["stock_close"].notna()
        & (df["stock_close"] > 0)
        & df["pit_conversion_price"].notna()
        & (df["pit_conversion_price"] > 0)
    )

    df["call_trigger_price"] = np.where(
        df["pit_conversion_price"].notna() & (df["pit_conversion_price"] > 0),
        df["pit_conversion_price"] * (df["call_threshold_pct"] / 100.0),
        np.nan,
    )
    df["call_distance_pct"] = np.where(
        valid_px,
        (df["stock_close"] / df["call_trigger_price"] - 1.0) * 100.0,
        np.nan,
    )

    df["call_hit_today"] = (
        df["in_conversion_period"]
        & not_halted
        & valid_px
        & (df["stock_close"] >= df["call_trigger_price"] - 1e-9)
    )
    hit_std_130 = (
        df["in_conversion_period"]
        & not_halted
        & valid_px
        & (df["stock_close"] >= df["pit_conversion_price"] * 1.30 - 1e-9)
    )

    # Sort deterministically by (bond_code, trading_date) for causal rolling counts
    orig_index = df.index
    df = df.sort_values(["bond_code", "trading_date"]).copy()
    hit_std_130 = hit_std_130.reindex(df.index)

    call_count_win = np.zeros(len(df), dtype=np.int32)
    call_count_30 = np.zeros(len(df), dtype=np.int32)

    hit_arr = df["call_hit_today"].to_numpy(dtype=np.int32)
    hit130_arr = hit_std_130.to_numpy(dtype=np.int32)
    win_arr = df["call_window"].to_numpy(dtype=np.int32)

    # Fast causal rolling sum per bond using cumulative sums (respects bond-specific window)
    for _, pos in df.groupby("bond_code", sort=False).indices.items():
        w = int(win_arr[pos[0]])
        h = hit_arr[pos]
        cs = np.cumsum(h)
        if len(h) > w:
            roll = cs.copy()
            roll[w:] = cs[w:] - cs[:-w]
        else:
            roll = cs
        call_count_win[pos] = roll

        h130 = hit130_arr[pos]
        cs130 = np.cumsum(h130)
        if len(h130) > 30:
            roll130 = cs130.copy()
            roll130[30:] = cs130[30:] - cs130[:-30]
        else:
            roll130 = cs130
        call_count_30[pos] = roll130

    df["call_count_window"] = call_count_win
    df["call_count_30_130"] = call_count_30
    df["call_progress"] = df["call_count_window"] / df["call_trigger_days"].astype(float)
    df["call_triggered_mech"] = df["call_count_window"] >= df["call_trigger_days"]

    return df.reindex(orig_index)
