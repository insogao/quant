"""Read-only audit of local & QMT datadir availability for 2018-01-01..2019-12-31 A-share daily bars.

Strict boundaries:
- Read-only file inspection ONLY. Never launches or communicates with QMT or the QMT bridge.
- Never touches `D:/quant/qmt`.
- Never reads any price/return rows dated >= 2025-01-01 or >= 2026-10-01.
- For QMT `.DAT` files, inspects ONLY binary record timestamps (`uint32` epoch seconds) to check
  whether any record falls in `2018-01-01..2019-12-31` (or `<= 2024-12-31`).
"""
from __future__ import annotations

import datetime as dt
import json
import os
import struct
from pathlib import Path
from typing import Any

import polars as pl

from ...dataset import OUT
from ...l5.img.data import resolve_factor_path

AUDIT_DIR = OUT / "l6" / "data_audit"
RESULTS_DIR = AUDIT_DIR / "results"

CST = dt.timezone(dt.timedelta(hours=8))
TS_2018_START = int(dt.datetime(2018, 1, 1, 0, 0, tzinfo=CST).timestamp())
TS_2019_END = int(dt.datetime(2019, 12, 31, 23, 59, 59, tzinfo=CST).timestamp())
TS_2024_END = int(dt.datetime(2024, 12, 31, 23, 59, 59, tzinfo=CST).timestamp())


def _is_a_share_code(exch: str, stem: str) -> bool:
    if "_" in stem or len(stem) != 6 or not stem.isdigit():
        return False
    if exch == "SH":
        return stem.startswith(("60", "68"))
    if exch == "SZ":
        return stem.startswith(("00", "30"))
    if exch == "BJ":
        return stem.startswith(("4", "8", "92"))
    return False


def audit_qmt_datadir() -> dict[str, Any]:
    """Read-only scan of `D:/国金证券QMT交易端/datadir/{SH,SZ,BJ}/86400/*.DAT` timestamps."""
    base = Path(r"D:\国金证券QMT交易端\datadir")
    out: dict[str, Any] = {"root": str(base), "exists": base.exists(), "exchanges": {}}
    if not base.exists():
        return out

    for exch in ("SH", "SZ", "BJ"):
        d = base / exch / "86400"
        if not d.exists():
            out["exchanges"][exch] = {"exists": False}
            continue
        files = sorted(d.glob("*.DAT"))
        n_total = len(files)
        n_a = 0
        n_empty = 0
        n_has_2018_2019 = 0
        n_a_has_2018_2019 = 0
        n_has_pre2025 = 0
        n_a_has_pre2025 = 0
        earliest_ts: int | None = None
        earliest_file: str | None = None
        earliest_a_ts: int | None = None
        earliest_a_file: str | None = None
        rec_counts: list[int] = []
        a_rec_counts: list[int] = []
        first_year_hist: dict[str, int] = {}

        for f in files:
            stem = f.stem
            is_a = _is_a_share_code(exch, stem)
            if is_a:
                n_a += 1
            data = f.read_bytes()
            if len(data) < 72:
                n_empty += 1
                continue
            # QMT daily DAT format: 8-byte header (0xfffffffe, 0x7fffffff) + 64-byte records,
            # where offset 0 of each 64-byte record is uint32 unix timestamp.
            n_rec = (len(data) - 8) // 64
            rec_counts.append(n_rec)
            if is_a:
                a_rec_counts.append(n_rec)
            ts0 = struct.unpack_from("<I", data, 8)[0]
            if 631152000 <= ts0 <= 2100000000:  # 1990..2036 sanity
                d0 = dt.datetime.fromtimestamp(ts0, tz=CST).date()
                yr_key = str(d0.year)
                first_year_hist[yr_key] = first_year_hist.get(yr_key, 0) + 1
                if earliest_ts is None or ts0 < earliest_ts:
                    earliest_ts = ts0
                    earliest_file = f.name
                if is_a and (earliest_a_ts is None or ts0 < earliest_a_ts):
                    earliest_a_ts = ts0
                    earliest_a_file = f.name
                if ts0 <= TS_2019_END:
                    n_has_2018_2019 += 1
                    if is_a:
                        n_a_has_2018_2019 += 1
                if ts0 <= TS_2024_END:
                    n_has_pre2025 += 1
                    if is_a:
                        n_a_has_pre2025 += 1

        out["exchanges"][exch] = {
            "total_dat_files": n_total,
            "a_share_dat_files": n_a,
            "empty_or_short_files": n_empty,
            "total_size_mb": round(sum(f.stat().st_size for f in files) / 1e6, 2),
            "files_starting_le_2019_12_31": n_has_2018_2019,
            "a_share_starting_le_2019_12_31": n_a_has_2018_2019,
            "files_starting_le_2024_12_31": n_has_pre2025,
            "a_share_starting_le_2024_12_31": n_a_has_pre2025,
            "earliest_date_any": str(dt.datetime.fromtimestamp(earliest_ts, tz=CST).date()) if earliest_ts else None,
            "earliest_file_any": earliest_file,
            "earliest_date_a_share": str(dt.datetime.fromtimestamp(earliest_a_ts, tz=CST).date()) if earliest_a_ts else None,
            "earliest_file_a_share": earliest_a_file,
            "records_min_med_max": [
                min(rec_counts) if rec_counts else 0,
                sorted(rec_counts)[len(rec_counts) // 2] if rec_counts else 0,
                max(rec_counts) if rec_counts else 0,
            ],
            "a_share_records_min_med_max": [
                min(a_rec_counts) if a_rec_counts else 0,
                sorted(a_rec_counts)[len(a_rec_counts) // 2] if a_rec_counts else 0,
                max(a_rec_counts) if a_rec_counts else 0,
            ],
            "first_record_year_histogram": dict(sorted(first_year_hist.items())),
        }

    # Also check userdata_mini/datadir for any 86400 folder
    mini = Path(r"D:\国金证券QMT交易端\userdata_mini\datadir")
    out["userdata_mini_datadir"] = {
        "exists": mini.exists(),
        "subdirs": sorted([p.name for p in mini.iterdir()]) if mini.exists() else [],
        "has_86400": any(mini.rglob("86400")) if mini.exists() else False,
    }
    return out


def audit_local_layers() -> dict[str, Any]:
    """Audit all local directories in D:/quant for 2018-2019 A-share daily bars."""
    res: dict[str, Any] = {}

    # 1. Root raw minute parquets (filenames only; never read >=2025 files)
    root = Path(r"D:\quant")
    root_parquets = sorted([p.name for p in root.glob("*.parquet")])
    res["root_minute_parquets"] = {
        "files": root_parquets,
        "has_2018_2019": any(fn.startswith(("2018", "2019")) for fn in root_parquets),
    }

    # 2. research_reframe/data/panel.parquet (only check <= 2024-12-31)
    panel_path = OUT / "data" / "panel.parquet"
    if panel_path.exists():
        p_meta = (
            pl.scan_parquet(panel_path)
            .filter(pl.col("date") <= pl.lit(dt.date(2024, 12, 31)))
            .select(
                pl.col("date").min().alias("min_date"),
                pl.col("date").max().alias("max_date_pre2025"),
                pl.col("symbol").n_unique().alias("n_symbols_pre2025"),
                pl.len().alias("n_rows_pre2025"),
            )
            .collect()
        )
        # Also count symbols active in 2020-01-02..2020-12-31 (needed for fold 2023 250d lookback!)
        n_syms_2020 = (
            pl.scan_parquet(panel_path)
            .filter(pl.col("date").is_between(dt.date(2020, 1, 1), dt.date(2020, 12, 31)))
            .select(pl.col("symbol").n_unique())
            .collect()
            .item()
        )
        n_syms_2020_jan = (
            pl.scan_parquet(panel_path)
            .filter(pl.col("date") == pl.lit(dt.date(2020, 1, 2)))
            .select(pl.col("symbol").n_unique())
            .collect()
            .item()
        )
        res["research_reframe_panel"] = {
            "path": str(panel_path),
            "min_date": str(p_meta["min_date"][0]),
            "max_date_pre2025": str(p_meta["max_date_pre2025"][0]),
            "n_symbols_2020_2024": int(p_meta["n_symbols_pre2025"][0]),
            "n_symbols_active_in_2020": int(n_syms_2020),
            "n_symbols_on_2020_01_02": int(n_syms_2020_jan),
            "has_2018_2019": p_meta["min_date"][0] < dt.date(2020, 1, 1),
        }

    # 3. qmt_data/raw/parquet/daily & minute & spool_v41 (filenames ONLY, never read >= 2025!)
    qmt_daily = root / "qmt_data" / "raw" / "parquet" / "daily"
    if qmt_daily.exists():
        syms = [d.name for d in sorted(qmt_daily.iterdir()) if d.is_dir()]
        min_fn, max_fn, n_18_19 = None, None, 0
        for d in qmt_daily.iterdir():
            if not d.is_dir():
                continue
            for f in d.iterdir():
                nm = f.stem
                if min_fn is None or nm < min_fn:
                    min_fn = nm
                if max_fn is None or nm > max_fn:
                    max_fn = nm
                if "20180101" <= nm <= "20191231":
                    n_18_19 += 1
        res["qmt_data_raw_daily"] = {
            "path": str(qmt_daily),
            "n_symbol_dirs": len(syms),
            "symbol_prefixes": sorted({s[:2] + s[-3:] for s in syms}),
            "min_filename_date": min_fn,
            "max_filename_date": max_fn,
            "files_in_2018_2019": n_18_19,
        }
    else:
        res["qmt_data_raw_daily"] = {"exists": False}

    qmt_spool = root / "qmt_data" / "raw" / "spool_v41"
    if qmt_spool.exists():
        spool_items = sorted([x.name for x in qmt_spool.iterdir()])
        res["qmt_data_spool_v41"] = {"n_entries": len(spool_items), "sample": spool_items[:10]}

    # 4. cb_quant_db/data/parquet/stock_daily/source=pytdxdata (filter strictly to 2018-01-01..2019-12-31)
    cb_sd = root / "cb_quant_db" / "data" / "parquet" / "stock_daily" / "source=pytdxdata"
    if cb_sd.exists():
        avail_years = sorted([p.name for p in cb_sd.iterdir() if p.is_dir()])
        pre2025_files = [
            f
            for f in sorted(cb_sd.rglob("*.parquet"))
            if not any(f"year={y}" in str(f) for y in range(2025, 2030))
        ]
        if pre2025_files:
            df = pl.concat([pl.read_parquet(f) for f in pre2025_files], how="diagonal_relaxed")
            dcol = "trading_date" if "trading_date" in df.columns else ("trade_date" if "trade_date" in df.columns else "date")
            scol = "symbol" if "symbol" in df.columns else "ts_code"
            df_d = df.with_columns(pl.col(dcol).cast(pl.Date).alias("_d"))
            df_18_19 = df_d.filter(pl.col("_d").is_between(dt.date(2018, 1, 1), dt.date(2019, 12, 31)))
            by_yr = (
                df_18_19.with_columns(pl.col("_d").dt.year().alias("yr"))
                .group_by("yr")
                .agg(
                    pl.len().alias("rows"),
                    pl.col(scol).n_unique().alias("unique_symbols"),
                    pl.col("_d").n_unique().alias("unique_dates"),
                    pl.col("_d").min().alias("min_date"),
                    pl.col("_d").max().alias("max_date"),
                )
                .sort("yr")
                .to_dicts()
            )
            res["cb_quant_db_stock_daily"] = {
                "path": str(cb_sd),
                "available_year_partitions": avail_years,
                "pre2025_parquet_files": len(pre2025_files),
                "columns": df.columns,
                "total_rows_2018_2019": len(df_18_19),
                "unique_symbols_2018_2019": int(df_18_19[scol].n_unique()),
                "unique_dates_2018_2019": int(df_18_19["_d"].n_unique()),
                "by_year": by_yr,
            }
        else:
            res["cb_quant_db_stock_daily"] = {"available_year_partitions": avail_years, "pre2025_parquet_files": 0}

    # 5. cb_quant_db/data/parquet/index_daily/source=pytdxdata (2018-2019 only)
    cb_idx = root / "cb_quant_db" / "data" / "parquet" / "index_daily" / "source=pytdxdata"
    if cb_idx.exists():
        avail_years = sorted([p.name for p in cb_idx.iterdir() if p.is_dir()])
        f18_19 = [f for f in sorted(cb_idx.rglob("*.parquet")) if ("year=2018" in str(f) or "year=2019" in str(f))]
        res["cb_quant_db_index_daily"] = {
            "available_year_partitions": avail_years,
            "files_2018_2019": len(f18_19),
        }

    # 6. Check adjustment factor coverage in 2018-2019 (<= 2019-12-31)
    fp = resolve_factor_path()
    fdf = pl.read_parquet(fp).filter(pl.col("d") <= pl.lit(dt.date(2019, 12, 31)))
    f18_19_ev = fdf.filter(pl.col("d") >= pl.lit(dt.date(2018, 1, 1)))
    # Check how many of the 2020-01-02 active A-share symbols have factor coverage <= 2019-12-31
    syms_2020 = (
        pl.scan_parquet(panel_path)
        .filter(pl.col("date").is_between(dt.date(2020, 1, 1), dt.date(2020, 12, 31)))
        .select("symbol")
        .unique()
        .collect()
    )
    f_syms_pre2020 = fdf.select("symbol").unique()
    covered_2020_syms = len(syms_2020.join(f_syms_pre2020, on="symbol", how="inner"))
    res["adjustment_factors_2018_2019"] = {
        "path": str(fp),
        "rows_le_2019_12_31": len(fdf),
        "unique_symbols_le_2019_12_31": int(fdf["symbol"].n_unique()),
        "events_in_2018_2019": len(f18_19_ev),
        "unique_symbols_with_events_in_2018_2019": int(f18_19_ev["symbol"].n_unique()),
        "2020_active_symbols_covered_by_factor_table": covered_2020_syms,
        "2020_active_symbols_total": len(syms_2020),
    }

    # 7. Check any other stock parquet files under D:/quant/cb_research, cb_intraday, quant_sync_20261130
    other_hits: list[str] = []
    for sub in ("cb_research", "cb_intraday", "quant_sync_20261130", "qmt_api"):
        p = root / sub
        if not p.exists():
            continue
        for f in p.rglob("*.parquet"):
            if any(k in f.name.lower() for k in ("2018", "2019", "daily", "stock")):
                other_hits.append(str(f.relative_to(root)))
    res["other_local_parquet_candidates"] = sorted(other_hits)[:50]
    return res


def main() -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "local_layers": audit_local_layers(),
        "qmt_datadir_readonly": audit_qmt_datadir(),
    }
    out_path = RESULTS_DIR / "audit_2018_2019.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    return summary


if __name__ == "__main__":
    main()
