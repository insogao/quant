"""Date-guarded loaders for the I075 point-in-time fundamentals (built by research_reframe/data_fund).

Partitions:
    research_reframe/data/fund/research/<table>.parquet                  ann_date <= 2024-12-31
    research_reframe/data/fund/local_only_year=2025-2026/<table>.parquet 2025-01-01 .. 2026-09-30 (local only)
Tables: announcements, fin_first (BaoStock first-published), fin_latest (Eastmoney + may_be_restated),
forecasts (all revisions).

Guards
- By default nothing announced after 2024-12-31 is read; `allow_test=True` opens 2025-01..2026-09.
- Nothing announced >= 2026-10-01 may ever be returned (asserted on every load).
- `asof_join` is strictly no-lookahead: a row becomes visible only on dates STRICTLY AFTER its ann_date
  (reports are released after the close / in the evening), i.e. usable from the next trading day.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FUND_DIR = ROOT / "data" / "fund"
RESEARCH_END = dt.date(2024, 12, 31)
TEST_END = dt.date(2026, 9, 30)
SEALED_START = dt.date(2026, 10, 1)
TABLES = ("announcements", "fin_first", "fin_latest", "forecasts", "restatements", "capital")

DATE_KEY = {"capital": "available_date"}  # partition / guard key per table (default ann_date)

__all__ = ["FUND_DIR", "SealedDataError", "load_fund", "asof_join", "value_asof", "shares_asof"]


class SealedDataError(PermissionError):
    pass


def _paths(table: str, allow_test: bool) -> list[Path]:
    ps = [FUND_DIR / "research" / f"{table}.parquet"]
    if allow_test:
        ps.append(FUND_DIR / "local_only_year=2025-2026" / f"{table}.parquet")
    return ps


FIN_LATEST_VALUE_COLS = ("TOTAL_OPERATE_INCOME", "TOTAL_OPERATE_INCOME_YOY", "OPERATE_INCOME", "OPERATE_INCOME_YOY",
                         "NETPROFIT", "NETPROFIT_YOY", "PARENT_NETPROFIT", "PARENT_NETPROFIT_YOY", "DEDUCT_PARENT_NETPROFIT",
                         "DEDUCT_PARENT_NETPROFIT_YOY", "BASIC_EPS", "TOTAL_EQUITY", "TOTAL_PARENT_EQUITY", "SHARE_CAPITAL",
                         "TOTAL_ASSETS", "TOTAL_LIABILITIES", "NETCASH_OPERATE", "NETCASH_OPERATE_YOY")


RESTRUCTURE_WINDOW_YEARS = 3.0  # architect 2026-12-09, from the measured disagreement-by-distance table
_MASK_COLS = ["restructure_contaminated", "restructure_years_to_completion", "has_fin_first"]


def load_fund(table: str, end=None, symbols=None, columns=None, allow_test: bool = False,
              mask_contaminated: bool = True, restructure_window_years: float | None = RESTRUCTURE_WINDOW_YEARS) -> pd.DataFrame:
    """Rows with ann_date <= end (default: 2024-12-31, or 2026-09-30 with allow_test).

    fin_latest: report periods ending within `restructure_window_years` (default 3) BEFORE a major restructuring /
    backdoor-listing completion, and not covered by fin_first, carry post-deal (restated) values -> their value
    columns are returned as NaN. `restructure_window_years=None` applies the old full mask (every period before
    the last completion); `mask_contaminated=False` returns raw values (diagnostics only).
    Post-completion periods are never masked.
    """
    if table not in TABLES:
        raise ValueError(f"table must be one of {TABLES}")
    cap = TEST_END if allow_test else RESEARCH_END
    end_d = cap if end is None else pd.Timestamp(end).date()
    if end_d > cap:
        raise SealedDataError(f"end {end_d} > allowed {cap} (pass allow_test=True for <= {TEST_END}; sealed is never readable)")
    dk = DATE_KEY.get(table, "ann_date")
    filters = [(dk, "<=", pd.Timestamp(end_d))]
    if symbols is not None:
        filters.append(("symbol", "in", list(symbols)))
    if columns is not None and dk not in columns:
        columns = list(columns) + [dk]
    if table == "fin_latest" and mask_contaminated and columns is not None:
        columns = list(columns) + [c for c in _MASK_COLS if c not in columns]
    frames = [pd.read_parquet(p, columns=columns, filters=filters) for p in _paths(table, allow_test) if p.exists()]
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns or [dk])
    if len(df):
        mx = pd.Timestamp(df[dk].max()).date()
        if mx >= SEALED_START:
            raise SealedDataError(f"{table}: sealed ann_date {mx} found in a non-sealed partition")
        if mx > cap:
            raise SealedDataError(f"{table}: loaded {dk} {mx} > allowed {cap}")
    if table == "fin_latest" and mask_contaminated and len(df):
        bad = restructure_mask(df, restructure_window_years)
        vc = [c for c in FIN_LATEST_VALUE_COLS if c in df.columns]
        df.loc[bad, vc] = np.nan
    return df


def restructure_mask(df: pd.DataFrame, window_years: float | None = RESTRUCTURE_WINDOW_YEARS) -> pd.Series:
    """True where a fin_latest row is treated as restructuring-contaminated."""
    if "restructure_contaminated" not in df.columns:
        return pd.Series(False, index=df.index)
    full = df["restructure_contaminated"].fillna(False).astype(bool)
    if window_years is None:
        return full
    if "restructure_years_to_completion" not in df.columns:
        raise ValueError("table built before the windowed mask; rebuild or pass restructure_window_years=None")
    yrs = pd.to_numeric(df["restructure_years_to_completion"], errors="coerce")
    covered = df["has_fin_first"].fillna(False).astype(bool) if "has_fin_first" in df.columns else False
    return (yrs > 0) & (yrs <= window_years) & ~covered


def asof_join(panel: pd.DataFrame, fund: pd.DataFrame, value_cols, date_col: str = "date",
              symbol_col: str = "symbol", by_latest_period: bool = True) -> pd.DataFrame:
    """Attach, for each (symbol, date) in `panel`, the fundamentals known strictly before `date`.

    Among rows with ann_date < date, picks the one with the latest `period` (ties: latest ann_date),
    i.e. the most recent report a trader could have read. Returns panel + value_cols + period + ann_date.
    """
    if isinstance(value_cols, str):
        value_cols = [value_cols]
    f = fund[[symbol_col, "period", "ann_date"] + list(value_cols)].copy()
    f["ann_date"] = pd.to_datetime(f["ann_date"])
    f["visible_from"] = f["ann_date"] + pd.Timedelta(days=1)  # strictly after announcement day
    p = panel.copy()
    p["_d"] = pd.to_datetime(p[date_col])
    p["_i"] = np.arange(len(p))
    if by_latest_period:
        # running "latest period so far" per symbol in visibility order
        f = f.sort_values([symbol_col, "visible_from", "period"])
        f["_best_period"] = f.groupby(symbol_col)["period"].cummax()
        f = f[f["period"] == f["_best_period"]].drop(columns="_best_period")
    f = f.sort_values("visible_from")
    out = pd.merge_asof(p.sort_values("_d"), f, left_on="_d", right_on="visible_from", by=symbol_col,
                        direction="backward", allow_exact_matches=True)
    out = out.sort_values("_i").drop(columns=["_d", "_i", "visible_from"])
    assert (out["ann_date"].isna() | (out["ann_date"] < pd.to_datetime(out[date_col]))).all(), "lookahead in asof_join"
    return out.reset_index(drop=True)


def value_asof(fund: pd.DataFrame, symbol: str, period, as_of, col: str):
    """Value of `col` for (symbol, period) as known strictly before `as_of`; None if not yet announced."""
    r = fund[(fund["symbol"] == symbol) & (pd.to_datetime(fund["period"]) == pd.Timestamp(period)) &
             (pd.to_datetime(fund["ann_date"]) < pd.Timestamp(as_of))]
    if r.empty:
        return None
    return r.sort_values("ann_date").iloc[0][col]  # first publication wins


def shares_asof(panel: pd.DataFrame, capital: pd.DataFrame, date_col: str = "date", symbol_col: str = "symbol",
                cols=("total_shares", "float_shares", "free_float_shares")) -> pd.DataFrame:
    """Point-in-time share counts from the QMT `capital` table.

    Uses only rows with available_date (= max(change_date, ann_date)) <= t, i.e. a share change is used
    from the later of its effective date and its announcement date. Returns panel + cols + change_date.
    """
    c = capital[[symbol_col, "available_date", "change_date"] + list(cols)].copy()
    c["available_date"] = pd.to_datetime(c["available_date"])
    c = c.sort_values(["available_date", "change_date"]).drop_duplicates([symbol_col, "available_date"], keep="last")
    p = panel.copy()
    p["_d"] = pd.to_datetime(p[date_col])
    p["_i"] = np.arange(len(p))
    out = pd.merge_asof(p.sort_values("_d"), c.sort_values("available_date"), left_on="_d", right_on="available_date",
                        by=symbol_col, direction="backward", allow_exact_matches=True)
    out = out.sort_values("_i")
    assert (out["available_date"].isna() | (out["available_date"] <= out["_d"])).all(), "lookahead in shares_asof"
    return out.drop(columns=["_d", "_i"]).reset_index(drop=True)
