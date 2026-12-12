"""N005 (2026-12-11): BSE rows need date >= securities_master pre_bse_cutoff_date (not only 2021-11-15)."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl
import pytest

from research_reframe.common.paths import quant_root
from research_reframe.common.reference import BSE_FALLBACK_CUTOFF, drop_pre_bse_rows, load_pre_bse_cutoffs, pre_bse_flag
from research_reframe.l7.noise.step0_audit import resolve_noise_paths

DROP_CSV = quant_root() / "datahub" / "reference" / "validation" / "n005_meta_drop_rows.csv"


def test_flag_synthetic_master_and_fallback() -> None:
    cut = pl.DataFrame({"symbol": ["920123.XBSE"], "pre_bse_cutoff": [dt.date(2024, 3, 29)]})
    df = pl.DataFrame({
        "symbol": ["920123.XBSE", "920123.XBSE", "430999.XBSE", "430999.XBSE", "600000.XSHG"],
        "date": [dt.date(2023, 1, 3), dt.date(2024, 3, 29), dt.date(2021, 11, 12), dt.date(2021, 11, 15), dt.date(2015, 1, 5)],
    })
    assert pre_bse_flag(df, cutoffs=cut).to_list() == [True, False, True, False, False]
    assert BSE_FALLBACK_CUTOFF == dt.date(2021, 11, 15)


def test_master_cutoffs_loaded() -> None:
    c = load_pre_bse_cutoffs()
    assert c.height > 300 and c["pre_bse_cutoff"].null_count() == 0
    assert c.filter(pl.col("pre_bse_cutoff") > dt.date(2021, 11, 15)).height > 0  # later cutoffs exist (the N005 cause)


@pytest.mark.skipif(not DROP_CSV.exists(), reason="N005 drop list not present")
def test_meta_reconciles_with_drop_list_and_zero_after_fix() -> None:
    p = resolve_noise_paths()
    cols = ["symbol", "date", "eligible"]
    m = pl.concat([
        pl.read_parquet(p["meta_11_21"], columns=cols),
        pl.read_parquet(p["meta_20_24"], columns=cols).filter(pl.col("date") >= dt.date(2022, 1, 1)),
    ])
    flag = pre_bse_flag(m)
    hit = m.filter(flag & pl.col("eligible")).select(["symbol", "date"]).sort(["symbol", "date"])
    ref = pl.read_csv(DROP_CSV, try_parse_dates=True).select([pl.col("symbol"), pl.col("date").cast(pl.Date)]).sort(["symbol", "date"])
    assert hit.height == 1298 and hit.equals(ref)
    fixed = m.with_columns((pl.col("eligible") & ~flag).alias("eligible"))
    assert fixed.filter(pl.col("eligible") & pre_bse_flag(fixed)).height == 0
    assert drop_pre_bse_rows(m).height == m.height - int(flag.sum())
