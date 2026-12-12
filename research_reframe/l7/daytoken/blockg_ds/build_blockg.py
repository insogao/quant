"""Driver: build Block G for 2011-01..2024-12.

Stage `daily` (pass 1): per month -> `work/day_{YYYY-MM}.parquet` with all day-t features + aux columns.
Stage `stats` (pass 2): per year, with the previous year's Nov/Dec as lookback -> 20-day means,
20-day statistics, cross-sectional ranks -> `out/blockg_{YYYY}.parquet` / `out/blockg_raw_{YYYY}.parquet`.

Hard rules: <= 2024-12-31 only, single process, <= 12 threads, no return/IC computation.
Usage (from D:/quant, PowerShell):
  $env:PYTHONPATH="D:/quant"; $env:POLARS_MAX_THREADS="12"
  .venv/Scripts/python.exe research_reframe/l7/daytoken/blockg_ds/build_blockg.py --stage all
"""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import os
import sys
import time
from pathlib import Path

# thread caps must be set before numpy / polars are imported
os.environ.setdefault("POLARS_MAX_THREADS", "12")
os.environ.setdefault("OMP_NUM_THREADS", "12")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

HERE = Path(__file__).resolve().parent
WORK_DIR = HERE / "work"
OUT_DIR = HERE / "out"
LOG_DIR = HERE / "logs"


# ------------------------------------------------------------------ run guards / measurement
def peak_rss_gib() -> float:
    """Process peak working set (Windows `peak_wset`), in GiB."""
    try:
        import psutil

        mi = psutil.Process().memory_info()
        peak = getattr(mi, "peak_wset", None)
        return float(peak if peak else mi.rss) / 2**30
    except Exception:  # pragma: no cover
        return float("nan")


def qmt_window_guard(allow: bool) -> None:
    now = dt.datetime.now()
    if now.weekday() < 5 and dt.time(15, 0) <= now.time() <= dt.time(16, 30) and not allow:
        raise SystemExit(
            f"refusing to run in the 15:00-16:30 window ({now:%Y-%m-%d %H:%M}); pass --allow-qmt-window only for tiny runs"
        )


def month_keys(start: str, end: str) -> list[tuple[int, int]]:
    s = dt.date.fromisoformat(start + "-01")
    e = dt.date.fromisoformat(end + "-01")
    if e > dt.date(2024, 12, 1):
        raise ValueError("refusing to build Block G beyond 2024-12 (hard data wall)")
    out = []
    y, m = s.year, s.month
    while (y, m) <= (e.year, e.month):
        out.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def log(msg: str) -> None:
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


def blockg_end() -> dt.date:
    return dt.date(2024, 12, 31)


# ------------------------------------------------------------------ pass 1
def run_daily(months, work_dir: Path = WORK_DIR, *, overwrite: bool = False) -> dict:
    from research_reframe.l7.daytoken.cache_api import load_month
    from research_reframe.l7.daytoken.blockg_ds import blockg

    work_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    per_month = {}
    for y, m in months:
        key = f"{y}-{m:02d}"
        dst = work_dir / f"day_{key}.parquet"
        if dst.exists() and not overwrite:
            log(f"skip {key} (exists)")
            continue
        t = time.time()
        ms = load_month(y, m)
        df = blockg.process_month(ms)
        del ms
        gc.collect()
        df.write_parquet(dst)
        el = time.time() - t
        per_month[key] = {"rows": df.height, "elapsed_s": round(el, 1)}
        log(f"daily {key}: {df.height} rows, {el:.1f}s, peak {peak_rss_gib():.2f} GiB")
        del df
        gc.collect()
    return {"stage": "daily", "months": per_month, "elapsed_s": round(time.time() - t0, 1),
            "peak_rss_gib": round(peak_rss_gib(), 2)}


# ------------------------------------------------------------------ pass 2
def _load_work(keys: list[str], work_dir: Path) -> pl.DataFrame:
    frs = []
    for k in keys:
        p = work_dir / f"day_{k}.parquet"
        if p.exists():
            frs.append(pl.read_parquet(p))
    if not frs:
        raise FileNotFoundError(f"no work parquet in {work_dir} for {keys}")
    return pl.concat(frs, how="vertical_relaxed")


def run_stats(years, work_dir: Path = WORK_DIR, out_dir: Path = OUT_DIR,
              emit: tuple[dt.date, dt.date] | None = None) -> dict:
    from research_reframe.l7.daytoken.blockg_ds import blockg

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    per_year = {}
    for y in years:
        t = time.time()
        keys = [f"{y - 1}-11", f"{y - 1}-12"] + [f"{y}-{m:02d}" for m in range(1, 13)]
        df = _load_work(keys, work_dir)
        df = df.filter(pl.col("in_meta")).sort(["symbol", "date"])
        df = blockg.add_cross_day_features(df)
        ranked = blockg.rank_all(df)
        keep = pl.col("date").dt.year() == y
        if emit is not None:
            keep = keep & (pl.col("date") >= emit[0]) & (pl.col("date") <= emit[1])
        raw = blockg.output_frame(df).filter(keep)
        rk = ranked.filter(keep)
        assert raw.height == rk.height
        raw.write_parquet(out_dir / f"blockg_raw_{y}.parquet")
        rk.write_parquet(out_dir / f"blockg_{y}.parquet")
        per_year[y] = {"rows": raw.height, "elapsed_s": round(time.time() - t, 1)}
        log(f"stats {y}: {raw.height} rows, {time.time() - t:.1f}s, peak {peak_rss_gib():.2f} GiB")
        del df, ranked, raw, rk
        gc.collect()
    return {"stage": "stats", "years": per_year, "elapsed_s": round(time.time() - t0, 1),
            "peak_rss_gib": round(peak_rss_gib(), 2)}


def summarize(out_dir: Path = OUT_DIR) -> dict:
    """Per-year NaN rate / mean / std of every raw column (raw values, not ranks)."""
    out = {}
    for p in sorted(out_dir.glob("blockg_raw_*.parquet")):
        df = pl.read_parquet(p)
        y = p.stem.split("_")[-1]
        cols = [c for c in df.columns if c not in ("symbol", "date")]
        stats = {}
        for c in cols:
            s = df[c]
            sc = s.drop_nulls().drop_nans()
            stats[c] = {
                "nan_rate": round(float((s.is_null() | s.is_nan()).sum()) / max(df.height, 1), 6),
                "mean": None if sc.len() == 0 else round(float(sc.mean()), 6),
                "std": None if sc.len() == 0 else round(float(sc.std()), 6),
            }
        out[y] = {"rows": df.height, "columns": stats}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build DAYTOKEN Block G (2011-2024)")
    ap.add_argument("--stage", choices=["daily", "stats", "all", "summary"], default="all")
    ap.add_argument("--start", default="2011-01")
    ap.add_argument("--end", default="2024-12")
    ap.add_argument("--years", default="", help="comma separated years for --stage stats (default: all)")
    ap.add_argument("--emit-start", default="", help="optional YYYY-MM-DD lower bound for the emitted rows")
    ap.add_argument("--emit-end", default="", help="optional YYYY-MM-DD upper bound for the emitted rows")
    ap.add_argument("--work-dir", default=str(WORK_DIR))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--allow-qmt-window", action="store_true")
    args = ap.parse_args(argv)

    qmt_window_guard(args.allow_qmt_window)
    work, out = Path(args.work_dir), Path(args.out_dir)
    emit = None
    if args.emit_start or args.emit_end:
        emit = (
            dt.date.fromisoformat(args.emit_start) if args.emit_start else dt.date(2011, 1, 1),
            dt.date.fromisoformat(args.emit_end) if args.emit_end else blockg_end(),
        )
        if emit[1] > dt.date(2024, 12, 31):
            raise ValueError("refusing to emit Block G beyond 2024-12-31")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    manifest = {"started_at": dt.datetime.now().isoformat(timespec="seconds"), "argv": sys.argv[1:]}

    if args.stage in ("daily", "all"):
        manifest["daily"] = run_daily(month_keys(args.start, args.end), work, overwrite=args.overwrite)
    if args.stage in ("stats", "all"):
        if args.years:
            years = [int(x) for x in args.years.split(",") if x]
        else:
            years = list(range(int(args.start[:4]), int(args.end[:4]) + 1))
        manifest["stats"] = run_stats(years, work, out, emit=emit)
    if args.stage in ("summary", "all"):
        manifest["summary"] = summarize(out)
        (out / "blockg_column_stats.json").write_text(json.dumps(manifest["summary"], indent=2), encoding="utf-8")

    manifest["total_elapsed_s"] = round(time.time() - t0, 1)
    manifest["peak_rss_gib"] = round(peak_rss_gib(), 2)
    mpath = out / "blockg_build_manifest.json"
    if args.stage == "summary" and mpath.exists():
        # merge into the manifest produced by the build instead of clobbering it
        prev = json.loads(mpath.read_text(encoding="utf-8"))
        prev["summary"] = manifest["summary"]
        manifest = prev
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(f"done in {manifest['total_elapsed_s']}s, peak {manifest['peak_rss_gib']} GiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
