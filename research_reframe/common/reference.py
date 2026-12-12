"""Tier-1 reference tables built under `datahub/reference`, with the holdout guard on.

The tables are mechanical, so datahub builds and publishes them through 2026-12. Research may only
read dates before `HOLDOUT_CUTOFF_DATE` (2026-10-01): every loader filters on that bound and then
re-checks the loaded date column, so a forgotten guard cannot leak sealed rows.

    from research_reframe.common import reference as ref
    cal = ref.load_trade_calendar()
    lim = ref.load_price_limits(years=[2023, 2024], symbols=["000001.XSHE"])

All loaders return polars frames (the date column is `pl.Date`). `max_date` may tighten the bound
but never widen it: a value on or after the cutoff raises `PermissionError`.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl

from .config import HARD_CUTOFF_DATE, HOLDOUT_CUTOFF_DATE
from .paths import quant_root

REFERENCE_DIR: Path = quant_root() / "datahub" / "reference"
PRICE_LIMIT_DIR: Path = REFERENCE_DIR / "price_limits"
RESEARCH_CUTOFF: dt.date = HARD_CUTOFF_DATE  # F08: default research bound < 2025-01-01
HOLDOUT_CUTOFF: dt.date = HOLDOUT_CUTOFF_DATE

__all__ = [
    "HOLDOUT_CUTOFF",
    "PRICE_LIMIT_DIR",
    "REFERENCE_DIR",
    "assert_research_safe",
    "load_bse_code_map",
    "load_name_history",
    "load_price_limits",
    "load_securities_master",
    "load_share_capital",
    "load_st_history",
    "load_sw_members",
    "load_trade_calendar",
    "attach_sw_members_pit",
]


def _bound(max_date: dt.date | str | None) -> dt.date:
    """Resolve the load bound (F08: defaults to RESEARCH_CUTOFF=2025-01-01; refuses > HOLDOUT_CUTOFF)."""
    if max_date is None:
        return RESEARCH_CUTOFF
    day = dt.date.fromisoformat(str(max_date)[:10]) if not isinstance(max_date, dt.date) else max_date
    if day > HOLDOUT_CUTOFF:
        raise PermissionError(
            f"max_date {day} is past the holdout cutoff {HOLDOUT_CUTOFF}; sealed data needs the gatekeeper"
        )
    return day


def assert_research_safe(frame: pl.DataFrame, date_col: str = "date") -> pl.DataFrame:
    """Fail closed if any row still carries a sealed date. Call it on anything you load yourself."""
    if date_col not in frame.columns:
        raise KeyError(f"{date_col!r} not in frame: {frame.columns}")
    latest = frame[date_col].max()
    if latest is not None and latest >= HOLDOUT_CUTOFF:
        raise PermissionError(f"{date_col} reaches {latest}, on/after holdout cutoff {HOLDOUT_CUTOFF}")
    return frame


def _guard(frame: pl.DataFrame, date_col: str, max_date: dt.date) -> pl.DataFrame:
    if date_col in frame.columns:
        frame = frame.filter(pl.col(date_col) < max_date)
    return assert_research_safe(frame, date_col)


def load_trade_calendar(max_date: dt.date | str | None = None) -> pl.DataFrame:
    """Open trading days (`date`, `is_open`, `prev_open`, `next_open`, `source`)."""
    bound = _bound(max_date)
    frame = pl.read_parquet(REFERENCE_DIR / "trade_calendar.parquet")
    return _guard(frame, "date", bound)


def load_securities_master(max_date: dt.date | str | None = None) -> pl.DataFrame:
    """One row per symbol with PIT truncation of future-fact columns (F07/F08).

    Defaults to `max_date = RESEARCH_CUTOFF (2025-01-01)` so future delistings (`delist_date`,
    `delist_date_baostock`, `last_bar_date`, `delist_reason_class`, `delist_reason_title`) on or
    after `max_date` are nulled out and never leak exam/holdout outcomes into research reports.
    """
    bound = _bound(max_date)
    df = pl.read_parquet(REFERENCE_DIR / "securities_master.parquet")
    exprs: list[pl.Expr] = []
    if "delist_date" in df.columns:
        fut_delist = pl.col("delist_date").is_not_null() & (pl.col("delist_date") >= pl.lit(bound))
        exprs.append(pl.when(fut_delist).then(pl.lit(None, dtype=pl.Date)).otherwise(pl.col("delist_date")).alias("delist_date"))
        for col in ("delist_reason_class", "delist_reason_title", "delist_date_basis"):
            if col in df.columns:
                exprs.append(pl.when(fut_delist).then(pl.lit(None, dtype=pl.Utf8)).otherwise(pl.col(col)).alias(col))
    for col in ("delist_date_baostock", "last_bar_date"):
        if col in df.columns:
            exprs.append(
                pl.when(pl.col(col).is_not_null() & (pl.col(col) >= pl.lit(bound)))
                .then(pl.lit(None, dtype=pl.Date))
                .otherwise(pl.col(col))
                .alias(col)
            )
    if exprs:
        df = df.with_columns(exprs)
    return df


def load_bse_code_map() -> pl.DataFrame:
    """T7 old -> new BSE/NEEQ code pairs (`symbol`, `bse_code`, `old_code`, `old_symbol`, `name`,
    `source`), from the local Eastmoney universe. Metadata only, no dates."""
    return pl.read_parquet(REFERENCE_DIR / "bse_code_map.parquet")


def load_st_history(max_date: dt.date | str | None = None) -> pl.DataFrame:
    """T3 ST / *ST intervals. Intervals starting inside the sealed window are dropped and an open
    or later `end_date` is clipped to the day before the bound, so no interval claims sealed days."""
    bound = _bound(max_date)
    frame = pl.read_parquet(REFERENCE_DIR / "st_history.parquet")
    clip = bound - dt.timedelta(days=1)
    frame = frame.filter(pl.col("start_date") < bound).with_columns(
        pl.when(pl.col("end_date").is_null() | (pl.col("end_date") >= bound))
        .then(pl.lit(clip, dtype=pl.Date))
        .otherwise(pl.col("end_date"))
        .alias("end_date")
    )
    return frame


def load_share_capital(max_date: dt.date | str | None = None) -> pl.DataFrame:
    """T5 PIT share-capital events. An event is usable only once `available_date` has passed, so
    rows available on/after the sealed bound are dropped; `available_date` is then re-checked."""
    bound = _bound(max_date)
    frame = pl.read_parquet(REFERENCE_DIR / "share_capital.parquet")
    frame = frame.filter(pl.col("available_date") < bound)
    return assert_research_safe(frame, "available_date")


def load_name_history(max_date: dt.date | str | None = None) -> pl.DataFrame:
    """Sampled rename segments. Segments starting inside the sealed window are dropped and
    `last_seen` is clipped to the day before the bound, so no segment claims sealed knowledge."""
    bound = _bound(max_date)
    frame = pl.read_parquet(REFERENCE_DIR / "name_history.parquet")
    clip = bound - dt.timedelta(days=1)
    frame = frame.filter(pl.col("first_seen") < bound).with_columns(
        pl.min_horizontal(pl.col("last_seen"), pl.lit(clip)).alias("last_seen")
    )
    return frame


def load_price_limits(
    years: list[int] | None = None,
    symbols: list[str] | None = None,
    max_date: dt.date | str | None = None,
    columns: list[str] | None = None,
) -> pl.DataFrame:
    """Daily limit rows (one per symbol and 1d bar) for the requested years/symbols.

    Reads lazily, so `years=[2025]` touches one file and `symbols=[...]` prunes before collecting.
    """
    bound = _bound(max_date)
    files = sorted(PRICE_LIMIT_DIR.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no price_limits parts under {PRICE_LIMIT_DIR}")
    if years:
        wanted = set(int(y) for y in years)
        files = [f for f in files if int(f.stem) in wanted]
        if not files:
            raise FileNotFoundError(f"no price_limits part for years {sorted(wanted)}")
    scan = pl.scan_parquet([str(f) for f in files])
    if columns:
        scan = scan.select(columns)
    scan = scan.filter(pl.col("date") < bound)
    if symbols:
        scan = scan.filter(pl.col("symbol").is_in(list(symbols)))
    return assert_research_safe(scan.collect(), "date")


SW_MAX_RESEARCH_DATE: dt.date = dt.date(2024, 12, 31)
_SW_VERSION_ALIASES: dict[str, tuple[str, str]] = {
    "2014": ("SW2014", "sw_member_2014.parquet"),
    "SW2014": ("SW2014", "sw_member_2014.parquet"),
    "2021": ("SW2021", "sw_member_2021.parquet"),
    "SW2021": ("SW2021", "sw_member_2021.parquet"),
}


def load_sw_members(
    version: str,
    max_date: dt.date | str = SW_MAX_RESEARCH_DATE,
    *,
    path: Path | None = None,
) -> pl.DataFrame:
    """Load version-tagged Shenwan (SW) PIT industry membership (`in_date`, `out_date`).

    Strictly enforces:
    - `version` in `{"2014", "SW2014", "2021", "SW2021"}` — NEVER splices across versions.
    - `max_date <= 2024-12-31` (raises `PermissionError` if exceeded).
    - Drops any membership with `in_date > max_date`, and nullifies `out_date > max_date`
      so future removal dates never leak into historical snapshots.
    - Verifies `sw_version` column (if present) contains ONLY the requested version.
    """
    key = str(version).strip().upper()
    if key not in _SW_VERSION_ALIASES:
        raise ValueError(f"Unsupported SW version={version!r}; expected one of {sorted(_SW_VERSION_ALIASES)}")
    canon_ver, fname = _SW_VERSION_ALIASES[key]

    bound = dt.date.fromisoformat(str(max_date)[:10]) if not isinstance(max_date, dt.date) else max_date
    if bound > SW_MAX_RESEARCH_DATE:
        raise PermissionError(
            f"load_sw_members max_date={bound} exceeds research cap {SW_MAX_RESEARCH_DATE}; refusing."
        )

    fpath = Path(path) if path is not None else (REFERENCE_DIR / fname)
    if not fpath.exists():
        raise FileNotFoundError(
            f"R005 SW membership file missing: {fpath} (requested version={canon_ver})."
        )

    df = pl.read_parquet(fpath)
    # Normalize column names if Tushare raw schema is provided
    rename_map: dict[str, str] = {}
    if "ts_code" in df.columns and "symbol" not in df.columns:
        rename_map["ts_code"] = "symbol"
    if "start_date" in df.columns and "in_date" not in df.columns:
        rename_map["start_date"] = "in_date"
    if "end_date" in df.columns and "out_date" not in df.columns:
        rename_map["end_date"] = "out_date"
    if rename_map:
        df = df.rename(rename_map)

    required = {"symbol", "in_date"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"SW members file {fpath} missing required columns {sorted(missing)}")

    # Version purity check (zero cross-version splicing)
    if "sw_version" in df.columns:
        vers = {str(v).strip().upper() for v in df["sw_version"].drop_nulls().unique().to_list()}
        allowed = {canon_ver, canon_ver.replace("SW", "")}
        bad = vers - allowed
        if bad:
            raise ValueError(f"Cross-version contamination in {fpath}: found {sorted(bad)}, expected {canon_ver}")
        df = df.with_columns(pl.lit(canon_ver).alias("sw_version"))
    else:
        df = df.with_columns(pl.lit(canon_ver).alias("sw_version"))

    # Parse date columns cleanly
    df = df.with_columns(pl.col("in_date").cast(pl.Date))
    if "out_date" in df.columns:
        df = df.with_columns(pl.col("out_date").cast(pl.Date))
    else:
        df = df.with_columns(pl.lit(None, dtype=pl.Date).alias("out_date"))

    # Strict PIT cap at `bound`: drop future entries, mask future exits past `bound`
    df = df.filter(pl.col("in_date") <= pl.lit(bound)).with_columns(
        pl.when(pl.col("out_date").is_not_null() & (pl.col("out_date") > pl.lit(bound)))
        .then(pl.lit(None, dtype=pl.Date))
        .otherwise(pl.col("out_date"))
        .alias("out_date")
    )
    return df


def attach_sw_members_pit(
    panel_df: pl.DataFrame,
    members_df: pl.DataFrame,
    *,
    version: str,
    sector_col: str = "l2_code",
    max_date: dt.date | str = SW_MAX_RESEARCH_DATE,
) -> pl.DataFrame:
    """Attach strictly PIT, single-version SW sector membership to `(symbol, date)` panel.

    Enforces:
    - Single version only (`members_df["sw_version"] == canon_ver`).
    - `in_date <= date` AND `(out_date is null OR date <= out_date)`.
    - Never splices 2014 and 2021 versions.
    """
    key = str(version).strip().upper()
    if key not in _SW_VERSION_ALIASES:
        raise ValueError(f"Unsupported SW version={version!r}")
    canon_ver, _ = _SW_VERSION_ALIASES[key]
    bound = dt.date.fromisoformat(str(max_date)[:10]) if not isinstance(max_date, dt.date) else max_date
    if bound > SW_MAX_RESEARCH_DATE:
        raise PermissionError(f"attach_sw_members_pit max_date={bound} > {SW_MAX_RESEARCH_DATE}")

    if "sw_version" not in members_df.columns:
        raise ValueError("members_df must include 'sw_version' (load via load_sw_members)")
    vers = set(members_df["sw_version"].drop_nulls().unique().to_list())
    if vers - {canon_ver}:
        raise ValueError(f"Cross-version members passed to attach_sw_members_pit: {sorted(vers)} != {canon_ver}")
    if sector_col not in members_df.columns:
        raise KeyError(f"sector_col={sector_col!r} not in members_df: {members_df.columns}")

    # Filter panel & members strictly <= bound
    p = panel_df.with_columns(pl.col("date").cast(pl.Date))
    if p.height > 0 and p["date"].max() > bound:
        raise PermissionError(f"panel_df reaches {p['date'].max()} > max_date={bound}")

    extra_cols = [c for c in ("l2_name", "l1_code", "l1_name") if c in members_df.columns and c != sector_col]
    m = (
        members_df.filter(pl.col("in_date") <= pl.lit(bound))
        .select(["symbol", "in_date", "out_date", sector_col, "sw_version"] + extra_cols)
        .sort(["symbol", "in_date"])
        .unique(subset=["symbol", "in_date"], keep="last", maintain_order=True)
    )

    joined = p.sort(["symbol", "date"]).join_asof(
        m.sort(["symbol", "in_date"]),
        left_on="date",
        right_on="in_date",
        by="symbol",
        strategy="backward",
    )
    # Nullify rows where date > out_date (member already exited before `date`)
    active = joined["in_date"].is_not_null() & (
        joined["out_date"].is_null() | (joined["date"] <= joined["out_date"])
    )
    null_cols = [sector_col, "sw_version"] + extra_cols
    joined = joined.with_columns(
        [pl.when(active).then(pl.col(c)).otherwise(pl.lit(None)).alias(c) for c in null_cols]
    )
    # Assert zero lookahead
    bad_la = joined.filter(pl.col("in_date").is_not_null() & (pl.col("in_date") > pl.col("date")))
    if bad_la.height > 0:
        raise AssertionError("Lookahead violation in attach_sw_members_pit: in_date > date")
    return joined.drop(["in_date", "out_date"])


# ---------------------------------------------------------------------------------------------------------------
# N005 (2026-12-11): per-symbol pre-BSE cutoff from securities_master (replaces the hard-coded 2021-11-15 rule)
# ---------------------------------------------------------------------------------------------------------------
BSE_FALLBACK_CUTOFF = dt.date(2021, 11, 15)


def load_pre_bse_cutoffs() -> pl.DataFrame:
    """(symbol, pre_bse_cutoff) for every BSE (`.XBSE`) symbol in securities_master; null cutoffs -> 2021-11-15."""
    sm = pl.read_parquet(REFERENCE_DIR / "securities_master.parquet", columns=["symbol", "board", "pre_bse_cutoff_date"])
    return (
        sm.filter((pl.col("board") == "bse") | pl.col("symbol").str.ends_with(".XBSE"))
        .select(["symbol", pl.col("pre_bse_cutoff_date").fill_null(BSE_FALLBACK_CUTOFF).cast(pl.Date).alias("pre_bse_cutoff")])
        .unique("symbol")
    )


def pre_bse_flag(df: pl.DataFrame, *, symbol_col: str = "symbol", date_col: str = "date",
                 cutoffs: pl.DataFrame | None = None) -> pl.Series:
    """Boolean Series aligned to `df` rows: True for BSE-symbol rows with date < that symbol's master cutoff.
    BSE-pattern symbols missing from the master fall back to 2021-11-15 (old rule)."""
    c = cutoffs if cutoffs is not None else load_pre_bse_cutoffs()
    j = df.select([pl.col(symbol_col).alias("_s"), pl.col(date_col).cast(pl.Date).alias("_d")]).with_row_index("_r").join(
        c.rename({"symbol": "_s"}), on="_s", how="left"
    ).sort("_r")
    is_bse = pl.col("_s").str.ends_with(".XBSE") | pl.col("_s").str.ends_with(".BJ") | pl.col("_s").str.starts_with("920")
    cut = pl.when(pl.col("pre_bse_cutoff").is_not_null()).then(pl.col("pre_bse_cutoff")).when(is_bse).then(pl.lit(BSE_FALLBACK_CUTOFF))
    return j.select((pl.col("_d") < cut).fill_null(False).alias("pre_bse"))["pre_bse"]


def drop_pre_bse_rows(df: pl.DataFrame, *, symbol_col: str = "symbol", date_col: str = "date") -> pl.DataFrame:
    """Drop pre-BSE (NEEQ-era) rows using the per-symbol master cutoff (F15/N004/N005)."""
    if df.height == 0:
        return df
    return df.filter(~pre_bse_flag(df, symbol_col=symbol_col, date_col=date_col))
