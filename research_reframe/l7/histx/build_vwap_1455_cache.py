"""Build `research_reframe/l7/histx/cache/vwap_1455_2013_2024.parquet` from local 1-minute files.

For each `(date, symbol)` in `2013-01-01..2024-12-31`:
- `px_1455`: last observed bar close at or before `14:55:00` (`mod <= 895`, checked over `14:30..14:55`).
- `vwap_1455_1500`: strictly post-decision execution VWAP over `14:55:00..15:00:00`
  (`sum(amount) / sum(volume)` across bar-end minutes `mod in [896, 900]`).
- Hard date cap `<= 2024-12-31` asserted on every year and final output.
"""
from __future__ import annotations

import datetime as dt
import gc
import os
import time
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "8")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import polars as pl

from research_reframe.common.config import MAX_ALLOWED_DATE, assert_max_date_le_2024
from research_reframe.common.paths import quant_root


def resolve_minute_file(root: Path, year: int) -> Path:
    assert 2013 <= year <= 2024, f"Forbidden year outside 2013..2024: {year}"
    c1 = root / "data_quark" / "minute" / f"{year}.parquet"
    c2 = root / f"{year}.parquet"
    if c1.exists():
        return c1
    if c2.exists():
        return c2
    raise FileNotFoundError(f"Missing 1-minute parquet for {year}: tried {c1} and {c2}")


def build_year_1455(path: Path, year: int) -> pl.DataFrame:
    t0 = time.perf_counter()
    yr_start = dt.date(year, 1, 1)
    yr_end = min(dt.date(year, 12, 31), MAX_ALLOWED_DATE)

    lf = (
        pl.scan_parquet(path)
        .select("ts", "symbol", "close", "volume", "amount")
        .with_columns(pl.from_epoch(pl.col("ts"), time_unit="ms").dt.offset_by("8h").alias("_dt_cn"))
        .with_columns(
            pl.col("_dt_cn").dt.date().alias("date"),
            (
                pl.col("_dt_cn").dt.hour().cast(pl.Int32) * 60
                + pl.col("_dt_cn").dt.minute().cast(pl.Int32)
            ).alias("_mod"),
        )
        .filter(
            (pl.col("date") >= pl.lit(yr_start))
            & (pl.col("date") <= pl.lit(yr_end))
            & (pl.col("_mod") >= 870)
            & (pl.col("_mod") <= 900)
        )
    )

    # Strictly causal 14:55 check price: latest bar close with mod <= 895 (14:30..14:55)
    # Strictly post-check 14:55-15:00 execution VWAP: bars with 896 <= mod <= 900
    df = (
        lf.sort(["date", "symbol", "_mod"])
        .group_by(["date", "symbol"], maintain_order=False)
        .agg(
            pl.col("close").filter(pl.col("_mod") <= 895).last().cast(pl.Float64).alias("px_1455"),
            pl.col("amount").filter((pl.col("_mod") >= 896) & (pl.col("_mod") <= 900)).sum().cast(pl.Float64).alias("_amt5"),
            pl.col("volume").filter((pl.col("_mod") >= 896) & (pl.col("_mod") <= 900)).sum().cast(pl.Float64).alias("_vol5"),
        )
        .with_columns(
            pl.when(pl.col("_vol5") > 0.0)
            .then(pl.col("_amt5") / pl.col("_vol5"))
            .otherwise(None)
            .cast(pl.Float32)
            .alias("vwap_1455_1500"),
            pl.col("px_1455").cast(pl.Float32),
        )
        .select("date", "symbol", "px_1455", "vwap_1455_1500")
        .collect(engine="streaming")
    )
    assert_max_date_le_2024(df, f"vwap_1455_{year}", "date", max_date=yr_end)
    n_tot = len(df)
    n_px = int(df["px_1455"].is_finite().sum())
    n_vw = int(df["vwap_1455_1500"].is_finite().sum())
    print(
        f"  [{year}] {path.name}: rows={n_tot:,} | px_1455={n_px:,} ({n_px/max(n_tot,1):.1%}) | "
        f"vwap_1455_1500={n_vw:,} ({n_vw/max(n_tot,1):.1%}) | {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return df


def main() -> None:
    t0 = time.perf_counter()
    root = quant_root()
    out_path = root / "research_reframe" / "l7" / "histx" / "cache" / "vwap_1455_2013_2024.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    parts: list[pl.DataFrame] = []
    for yr in range(2013, 2025):
        p = resolve_minute_file(root, yr)
        parts.append(build_year_1455(p, yr))
        gc.collect()

    full = pl.concat(parts, how="vertical").sort(["date", "symbol"])
    assert_max_date_le_2024(full, "vwap_1455_2013_2024", "date", max_date=MAX_ALLOWED_DATE)
    full.write_parquet(out_path, compression="zstd")
    mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"Done in {time.perf_counter()-t0:.1f}s -> {out_path} ({mb:.2f} MB, "
        f"{len(full):,} rows, {full['date'].min()}..{full['date'].max()})",
        flush=True,
    )


if __name__ == "__main__":
    main()
