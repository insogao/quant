"""Unit tests for V1.1 §3.2 (`features_v11.py`).

Cheap synthetic tests run by default. The two real-data tests (year-2024 Block G coverage and the
`blocks=()` bit-identity check) are skipped unless `QUANT_RUN_HEAVY_TESTS=1`, because this box only has
~5 GB of commit left; L8 runs them after the VM reboot.
"""
from __future__ import annotations

import datetime as dt
import os

import numpy as np
import polars as pl
import pytest

from research_reframe.l7.v1_converge.features_v11 import (
    B6_REL,
    BLOCKS,
    G_DIR_REL,
    block_columns,
    load_block,
    load_v11_matrix,
)

GCOLS = [f"G{i:02d}_v" for i in range(1, 83)]


def heavy_enabled() -> bool:
    return os.environ.get("QUANT_RUN_HEAVY_TESTS", "").strip() in ("1", "true", "yes")


def _write_g(root, year: int, rows: list[tuple[str, dt.date]]) -> None:
    """Write a synthetic `blockg_{year}.parquet` with the real 82-column shape."""
    d = root / G_DIR_REL
    d.mkdir(parents=True, exist_ok=True)
    data = {
        "symbol": [s for s, _ in rows],
        "date": [d0 for _, d0 in rows],
    }
    for j, c in enumerate(GCOLS):
        data[c] = [float(j + 1) + 0.25 * (d0.toordinal() % 1000) for _, d0 in rows]
    pl.DataFrame(data).write_parquet(d / f"blockg_{year}.parquet")


def _write_b6(root, rows: list[tuple[str, dt.date, float, int, bool]]) -> None:
    p = root / B6_REL
    p.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({
        "symbol": [r[0] for r in rows],
        "date": [r[1] for r in rows],
        "V0": [r[2] for r in rows],
        "TOPRED": [r[3] for r in rows],
        "pre_bse": [r[4] for r in rows],
    }).write_parquet(p)


def _meta(rows: list[tuple[str, dt.date]]) -> pl.DataFrame:
    return pl.DataFrame({"symbol": [s for s, _ in rows], "date": [d for _, d in rows]})


def test_g_alignment_follows_meta_row_order_across_years(tmp_path):
    """§3.2 单测 1: shuffled meta rows still line up cell by cell, across the per-year streaming join."""
    g23 = [("000001.XSHE", dt.date(2023, 12, 27)), ("000002.XSHE", dt.date(2023, 12, 28))]
    g24 = [("000001.XSHE", dt.date(2024, 1, 3)), ("600000.XSHG", dt.date(2024, 1, 4))]
    _write_g(tmp_path, 2023, g23)
    _write_g(tmp_path, 2024, g24)
    # `blockg_raw_*.parquet` lives in the same directory; it must never be picked up as a rank block
    junk = pl.DataFrame({"symbol": ["000001.XSHE"], "date": [dt.date(2023, 12, 27)],
                         "raw_a": [1.0], "raw_b": [2.0]})
    junk.write_parquet(tmp_path / G_DIR_REL / "blockg_raw_2023.parquet")
    expected = {(s, d): np.arange(82, dtype=np.float64) + 1.0 + 0.25 * (d.toordinal() % 1000)
                for s, d in g23 + g24}

    meta_rows = [g24[1], g23[0], g24[0], g23[1]]      # deliberately shuffled
    mat, cols = load_block("G", _meta(meta_rows), tmp_path)

    assert cols == GCOLS
    assert mat.shape == (4, 82)
    assert mat.dtype == np.float16
    for i, key in enumerate(meta_rows):
        assert np.array_equal(mat[i], expected[key].astype(np.float16)), key


def test_missing_symbol_date_rows_are_nan(tmp_path):
    """§3.2 单测 2: a meta row absent from the block becomes an all-NaN feature row."""
    have = [("000001.XSHE", dt.date(2023, 6, 1)), ("600000.XSHG", dt.date(2023, 6, 2))]
    _write_g(tmp_path, 2023, have)
    missing = ("300001.XSHE", dt.date(2023, 6, 5))
    rows = [have[0], missing, have[1]]
    mat, cols = load_block("G", _meta(rows), tmp_path)
    assert np.isfinite(mat[0]).all()
    assert np.isnan(mat[1]).all()
    assert np.isfinite(mat[2]).all()


def test_meta_after_2024_12_31_raises(tmp_path):
    """§3.2 单测 3: the hard date cap is enforced before any block values are read."""
    _write_g(tmp_path, 2023, [("000001.XSHE", dt.date(2023, 6, 1))])
    rows = [("000001.XSHE", dt.date(2024, 12, 31)), ("000001.XSHE", dt.date(2025, 1, 2))]
    with pytest.raises(AssertionError):
        load_block("G", _meta(rows), tmp_path)


def test_b6_block_alignment_and_metadata_column(tmp_path):
    """§3.2: B6 exposes exactly (V0, TOPRED); `pre_bse` is metadata and missing rows are NaN."""
    _write_b6(tmp_path, [
        ("000001.XSHE", dt.date(2023, 6, 1), 12.5, 1, False),
        ("600000.XSHG", dt.date(2023, 6, 2), 3.0, 0, True),
    ])
    assert block_columns("B6", tmp_path) == ["V0", "TOPRED"]
    rows = [("600000.XSHG", dt.date(2023, 6, 2)), ("000001.XSHE", dt.date(2023, 6, 9)),
            ("000001.XSHE", dt.date(2023, 6, 1))]
    mat, cols = load_block("B6", _meta(rows), tmp_path)
    assert cols == ["V0", "TOPRED"]
    assert mat.dtype == np.float16
    assert mat[0].tolist() == [3.0, 0.0]
    assert np.isnan(mat[1]).all()
    assert mat[2].tolist() == [12.5, 1.0]


def test_unknown_block_is_rejected_before_any_heavy_load():
    assert BLOCKS == ("G", "B6")
    with pytest.raises(ValueError):
        block_columns("X")
    with pytest.raises(ValueError):
        load_v11_matrix(("X",))      # rejected before base-matrix loading


@pytest.mark.skipif(not heavy_enabled(), reason="heavy real-data check; set QUANT_RUN_HEAVY_TESTS=1 after reboot")
def test_real_2024_g_coverage_on_eligible_meta_rows():
    """§3.2 单测 4: 2024 Block G coverage on eligible meta rows >= 95% (actual value printed)."""
    from research_reframe.common.paths import quant_root
    from research_reframe.l7.noise.study_noise import resolve_study_paths

    root = quant_root()
    if not (root / G_DIR_REL / "blockg_2024.parquet").exists():
        pytest.skip("blockg_2024.parquet not present locally")
    paths = resolve_study_paths(None)
    m1 = pl.read_parquet(paths["meta_11_21"], columns=["symbol", "date", "eligible"])
    m2 = pl.read_parquet(paths["meta_20_24"], columns=["symbol", "date", "eligible"]).filter(
        pl.col("date") >= dt.date(2022, 1, 1)
    )
    meta = pl.concat([m1, m2], how="vertical").filter(
        (pl.col("date").dt.year() == 2024) & pl.col("eligible")
    )
    mat, cols = load_block("G", meta.select(["symbol", "date"]), None)
    assert len(cols) == 82 and mat.shape[0] == meta.height
    row_any = np.isfinite(mat).any(axis=1)
    col_cov = np.isfinite(mat).mean(axis=0)
    print(f"[G 2024] rows={mat.shape[0]:,} row_any={row_any.mean():.4f} "
          f"col_cov min/median/max={col_cov.min():.4f}/{np.median(col_cov):.4f}/{col_cov.max():.4f}")
    assert row_any.mean() >= 0.95


def _patch_base(monkeypatch, n_rows: int = 4) -> dict:
    """Replace the N_V1 loader with a small synthetic 107-dim base matrix (no 2.5 GB load)."""
    import research_reframe.l7.v1_converge.n_v1 as nv1
    from research_reframe.l7.v1_converge import features_v11 as fv11

    meta = _meta([("000001.XSHE", dt.date(2023, 6, 1)), ("600000.XSHG", dt.date(2023, 6, 2)),
                  ("000002.XSHE", dt.date(2023, 6, 5)), ("300001.XSHE", dt.date(2023, 6, 6))][:n_rows])
    x = np.arange(n_rows * 107, dtype=np.int16).reshape(n_rows, 107).astype(np.float16)
    y = np.linspace(-0.5, 0.5, n_rows, dtype=np.float32)
    rd = meta["date"].to_numpy().astype("datetime64[D]")
    le = rd + np.timedelta64(5, "D")
    elig = np.ones(n_rows, dtype=bool)
    seen = {}

    def fake(data_root=None, *, exclude_pre_bse=False):
        seen["data_root"] = data_root
        seen["exclude_pre_bse"] = exclude_pre_bse
        return meta, x, y, rd, le, elig

    monkeypatch.setattr(nv1, "load_2011_2024_107_matrix", fake)
    monkeypatch.setattr(fv11, "base_feature_names", lambda: [f"base{i:03d}" for i in range(107)])
    return {"meta": meta, "x": x, "y": y, "rd": rd, "le": le, "elig": elig, "seen": seen}


@pytest.mark.skipif(not heavy_enabled(), reason="heavy real-data check; set QUANT_RUN_HEAVY_TESTS=1 after reboot")
def test_blocks_empty_is_bit_identical_to_the_base_matrix():
    """§3.2 单测 5: `blocks=()` returns the untouched `load_2011_2024_107_matrix` arrays."""
    from research_reframe.l7.v1_converge.n_v1 import load_2011_2024_107_matrix

    base = load_2011_2024_107_matrix(None)
    v11 = load_v11_matrix((), None)
    assert len(v11) == 7
    meta_b, x_b, y_b, rd_b, le_b, el_b = base
    meta_v, x_v, y_v, rd_v, le_v, el_v, names = v11
    assert len(names) == 107 and x_v.shape[1] == 107
    assert x_v is x_b or np.array_equal(x_v, x_b)
    assert meta_v.equals(meta_b)
    assert np.array_equal(y_v, y_b, equal_nan=True)
    assert np.array_equal(rd_v, rd_b) and np.array_equal(le_v, le_b) and np.array_equal(el_v, el_b)


def test_load_v11_matrix_concatenates_blocks_in_order_and_keeps_base(monkeypatch, tmp_path):
    """§3.2: (n, 107 + k) float16, base columns untouched, block columns appended in `blocks` order."""
    base = _patch_base(monkeypatch)
    _write_b6(tmp_path, [("000001.XSHE", dt.date(2023, 6, 1), 12.5, 1, False)])
    _write_g(tmp_path, 2023, [("600000.XSHG", dt.date(2023, 6, 2))])

    meta, x, y, rd, le, elig, names = load_v11_matrix(("B6", "G"), tmp_path, exclude_pre_bse=True)
    assert base["seen"] == {"data_root": tmp_path, "exclude_pre_bse": True}
    assert x.shape == (4, 107 + 2 + 82)
    assert x.dtype == np.float16
    assert np.array_equal(x[:, :107], base["x"])
    assert names == [f"base{i:03d}" for i in range(107)] + ["V0", "TOPRED"] + GCOLS
    # B6 row 0 (000001.XSHE 2023-06-01): V0=12.5, TOPRED=1; its G columns are missing -> NaN
    assert x[0, 107] == np.float16(12.5) and x[0, 108] == np.float16(1.0)
    assert np.isnan(x[0, 109:]).all()
    # G row 1 (600000.XSHG 2023-06-02) lands where the meta says; B6 is missing there -> NaN
    d0 = dt.date(2023, 6, 2)
    assert np.isnan(x[1, 107:109]).all()
    assert x[1, 109:].tolist() == (np.arange(82) + 1.0 + 0.25 * (d0.toordinal() % 1000)).astype(np.float16).tolist()
    assert np.array_equal(y, base["y"]) and np.array_equal(elig, base["elig"])
    assert meta.equals(base["meta"])


def test_load_v11_matrix_with_no_blocks_passes_the_base_through(monkeypatch):
    """§3.2: `blocks=()` must not copy or touch the base matrix, and still returns the 107 names."""
    base = _patch_base(monkeypatch)
    meta, x, y, rd, le, elig, names = load_v11_matrix((), None)
    assert x is base["x"]
    assert names == [f"base{i:03d}" for i in range(107)]
    assert len(names) == x.shape[1]
