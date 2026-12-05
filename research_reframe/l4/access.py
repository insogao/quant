"""Research boundary: predicate pushdown before projecting any market values."""
from datetime import date
import polars as pl

HOLDOUT_START=date(2026,10,1)

def public_scan(path):
    return pl.scan_parquet(path).filter(pl.col('date')<pl.lit(HOLDOUT_START))

def assert_public_dates(frame):
    if frame.filter(pl.col('date')>=pl.lit(HOLDOUT_START)).height:
        raise ValueError('Sealed holdout dates are prohibited')
