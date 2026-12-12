"""L7 V1.1 §3.2 (`l7_design/L7_V1_1_NN_SPEC_v0.1.md`): extra feature blocks on top of the 107-dim N_V1 input.

    BLOCKS = ("G", "B6")
    load_block(name, meta, data_root=None) -> (float16 (n_rows, k), [column names])
    load_v11_matrix(blocks, data_root=None, *, exclude_pre_bse=False)
        -> (meta, x, y_rank5, row_dates, label_end_dates, elig, feature_names)   # same 6 as N_V1 + names

- `G`  reads `blockg_{YYYY}.parquet` (J004 output, `l7/daytoken/blockg_opus/out/`), all 82 columns except
  `symbol` / `date` (day values + `_m20` + G38..G42). The column list is read from the parquet schema,
  in schema order, and asserted identical for every year; freeze it with `--write-manifest`.
- `B6` reads `l7/patterns/results/b6_features_2012_2024.parquet` (§3.1): `V0`, `TOPRED`. `pre_bse` is
  metadata (N005 lens), not a feature, and is excluded from the matrix.

Alignment is strict: every output row follows the `meta` row order exactly; `(symbol, date)` pairs missing
from a block become NaN (handled downstream by the NN NaN-mask channel). Duplicate keys inside a block are
an error (they would silently multiply rows). Every `meta` date must be <= 2024-12-31.

Memory: G is joined year-by-year in float32 and written into a preallocated float16 matrix
(82 cols ~ 1.9 GB for 11.8M rows); `load_v11_matrix` preallocates the (n, 107 + k) output once, so the
peak stays around base (2.5 GB) + output (4.5 GB for 191 cols).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import polars as pl

from research_reframe.common.config import MAX_ALLOWED_DATE
from research_reframe.common.paths import quant_root

BLOCKS: tuple[str, ...] = ("G", "B6")
BASE_N_FEATURES: int = 107

G_DIR_REL = Path("research_reframe") / "l7" / "daytoken" / "blockg_opus" / "out"
B6_REL = Path("research_reframe") / "l7" / "patterns" / "results" / "b6_features_2012_2024.parquet"
MANIFEST_DEFAULT = quant_root() / "research_reframe" / "l7" / "v1_converge" / "results" / "features_v11_manifest.json"

_G_COL_CACHE: dict[str, list[str]] = {}


def _root(data_root: Path | None) -> Path:
    return Path(data_root) if data_root is not None else quant_root()


# ---------------------------------------------------------------------------
# 1. Block schemas
# ---------------------------------------------------------------------------

def _g_columns(data_root: Path | None = None) -> list[str]:
    """82 rank columns of the Block G parquet, in schema order (all except `symbol` / `date`).

    Read from the schema of the year files and cached per output directory. Every year file must expose the
    same columns in the same order, otherwise a silent misalignment between years would be possible.
    """
    g_dir = _root(data_root) / G_DIR_REL
    key = str(g_dir)
    if key in _G_COL_CACHE:
        return list(_G_COL_CACHE[key])
    files = sorted(g_dir.glob("blockg_[0-9][0-9][0-9][0-9].parquet")) if g_dir.exists() else []
    if not files:
        raise FileNotFoundError(f"no blockg_*.parquet under {g_dir}")
    cols: list[str] | None = None
    for p in files:
        sch = list(pl.read_parquet_schema(p).keys())
        if "symbol" not in sch or "date" not in sch:
            raise ValueError(f"{p.name}: missing symbol/date columns")
        cur = [c for c in sch if c not in ("symbol", "date")]
        if cols is None:
            cols = cur
        elif cur != cols:
            raise ValueError(f"{p.name}: Block G schema differs from {files[0].name}")
    assert cols is not None and len(cols) == 82, f"Block G must have 82 rank columns, got {len(cols) if cols else 0}"
    _G_COL_CACHE[key] = list(cols)
    return list(cols)


def block_columns(name: str, data_root: Path | None = None) -> list[str]:
    """Feature column names of a block, without reading any values."""
    if name == "G":
        return _g_columns(data_root)
    if name == "B6":
        p = _root(data_root) / B6_REL
        if not p.exists():
            raise FileNotFoundError(f"missing B6 feature export: {p}")
        sch = list(pl.read_parquet_schema(p).keys())
        for req in ("symbol", "date"):
            if req not in sch:
                raise ValueError(f"{p.name}: missing {req} column")
        cols = [c for c in sch if c not in ("symbol", "date", "pre_bse")]
        assert cols == ["V0", "TOPRED"], f"B6 block columns changed: {cols}"
        return cols
    raise ValueError(f"unknown feature block {name!r}; expected one of {BLOCKS}")


def base_feature_names() -> list[str]:
    """The 107 N_V1 input names in matrix order: 89 `C1_POS_89` base + 18 `BLOCK_D_NAMES`."""
    from research_reframe.l7.nnopt.step0_audit import C1_POS_89
    from research_reframe.l7.noise.build_block_d import BLOCK_D_NAMES

    names = list(C1_POS_89) + list(BLOCK_D_NAMES)
    assert len(names) == BASE_N_FEATURES, f"base feature list has {len(names)} names, expected {BASE_N_FEATURES}"
    return names


# ---------------------------------------------------------------------------
# 2. Alignment
# ---------------------------------------------------------------------------

def _checked_meta(meta: pl.DataFrame) -> pl.DataFrame:
    if not isinstance(meta, pl.DataFrame):
        raise TypeError(f"meta must be a polars DataFrame, got {type(meta)!r}")
    for req in ("symbol", "date"):
        if req not in meta.columns:
            raise ValueError(f"meta is missing the {req!r} column")
    out = meta.select(["symbol", pl.col("date")]).with_row_index("__row")
    if out.schema["date"] != pl.Date:
        out = out.with_columns(pl.col("date").cast(pl.Date))
    if out.height:
        dmax = out["date"].max()
        if dmax is not None and dmax > MAX_ALLOWED_DATE:
            raise AssertionError(f"meta date cap violated: max date {dmax} > {MAX_ALLOWED_DATE}")
    return out


def _join_aligned(
    keys: pl.DataFrame,
    df: pl.DataFrame,
    cols: Sequence[str],
    label: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Left-join `keys` (`__row`, symbol, date) with `df`; return (`__row` positions, float32 values)."""
    j = keys.join(df, on=["symbol", "date"], how="left")
    if j.height != keys.height:
        raise ValueError(
            f"{label}: duplicate (symbol, date) keys in the block ({j.height} joined rows vs {keys.height} meta rows)"
        )
    j = j.sort("__row")
    rows = j["__row"].to_numpy()
    vals = j.select([pl.col(c).cast(pl.Float32) for c in cols]).to_numpy()
    return rows, vals


def _load_g(meta: pl.DataFrame, data_root: Path | None) -> tuple[np.ndarray, list[str]]:
    root = _root(data_root)
    g_dir = root / G_DIR_REL
    if not g_dir.exists():
        raise FileNotFoundError(f"missing Block G directory: {g_dir}")
    cols = _g_columns(data_root)
    keys = _checked_meta(meta)
    n = keys.height
    out = np.full((n, len(cols)), np.nan, dtype=np.float16)
    if n == 0:
        return out, cols
    yr_min = int(keys["date"].dt.year().min())
    yr_max = int(keys["date"].dt.year().max())
    for yr in range(yr_min, yr_max + 1):
        p = g_dir / f"blockg_{yr}.parquet"
        if not p.exists():
            print(f"[V1.1 features] Block G {yr}: file missing, rows stay NaN", flush=True)
            continue
        k_y = keys.filter(pl.col("date").dt.year() == yr)
        if k_y.height == 0:
            continue
        df = (
            pl.scan_parquet(p)
            .select(["symbol", "date", *[pl.col(c).cast(pl.Float32) for c in cols]])
            .collect(engine="streaming")
        )
        if df.columns[2:] != list(cols):
            raise ValueError(f"{p.name}: column order differs from the frozen Block G schema")
        rows, vals = _join_aligned(k_y, df, cols, f"Block G {yr}")
        out[rows] = vals.astype(np.float16)
        del df, rows, vals
    return out, cols


def _load_b6(meta: pl.DataFrame, data_root: Path | None) -> tuple[np.ndarray, list[str]]:
    p = _root(data_root) / B6_REL
    if not p.exists():
        raise FileNotFoundError(f"missing B6 feature export: {p} (run l7/patterns/export_b6_features.py first)")
    cols = block_columns("B6", data_root)
    keys = _checked_meta(meta)
    if keys.height == 0:
        return np.full((0, len(cols)), np.nan, dtype=np.float16), cols
    df = pl.read_parquet(p, columns=["symbol", "date", *cols])
    rows, vals = _join_aligned(keys, df, cols, "B6")
    out = np.full((keys.height, len(cols)), np.nan, dtype=np.float16)
    out[rows] = vals.astype(np.float16)
    return out, cols


def load_block(
    name: str,
    meta: pl.DataFrame,
    data_root: Path | None = None,
) -> tuple[np.ndarray, list[str]]:
    """`(float16 matrix aligned to meta row order, column names)` for one block; missing rows become NaN."""
    if name not in BLOCKS:
        raise ValueError(f"unknown feature block {name!r}; expected one of {BLOCKS}")
    if name == "G":
        return _load_g(meta, data_root)
    return _load_b6(meta, data_root)


# ---------------------------------------------------------------------------
# 3. Combined matrix
# ---------------------------------------------------------------------------

def load_v11_matrix(
    blocks: Sequence[str] = (),
    data_root: Path | None = None,
    *,
    exclude_pre_bse: bool = False,
):
    """N_V1 107-dim matrix horizontally concatenated with the requested blocks (same return as N_V1 + names).

    `blocks=()` returns the untouched `load_2011_2024_107_matrix` arrays (bit-identical, no copy).
    """
    from research_reframe.l7.v1_converge.n_v1 import load_2011_2024_107_matrix

    blocks = tuple(blocks)
    unknown = [b for b in blocks if b not in BLOCKS]
    if unknown:
        raise ValueError(f"unknown feature blocks {unknown}; expected a subset of {BLOCKS}")
    if len(set(blocks)) != len(blocks):
        raise ValueError(f"duplicate blocks requested: {blocks}")

    meta, x, y_rank5, row_dates, label_end_dates, elig = load_2011_2024_107_matrix(
        data_root, exclude_pre_bse=exclude_pre_bse,
    )
    names = base_feature_names()
    base_k = int(x.shape[1])
    if base_k != len(names):
        raise ValueError(f"base matrix has {base_k} columns but {len(names)} names were resolved")

    extra = [(b, block_columns(b, data_root)) for b in blocks]
    k_new = sum(len(cols) for _, cols in extra)
    if k_new == 0:
        return meta, x, y_rank5, row_dates, label_end_dates, elig, names

    out = np.empty((x.shape[0], base_k + k_new), dtype=np.float16)
    out[:, :base_k] = x
    del x
    pos = base_k
    for b, cols in extra:
        mat, got = load_block(b, meta, data_root)
        if got != cols:
            raise ValueError(f"block {b}: column list changed between schema read and load")
        if mat.shape != (out.shape[0], len(cols)):
            raise ValueError(f"block {b}: matrix shape {mat.shape} != {(out.shape[0], len(cols))}")
        out[:, pos:pos + len(cols)] = mat
        names.extend(cols)
        pos += len(cols)
        del mat
    return meta, out, y_rank5, row_dates, label_end_dates, elig, names


# ---------------------------------------------------------------------------
# 4. Manifest + CLI
# ---------------------------------------------------------------------------

def build_manifest(data_root: Path | None = None) -> dict:
    """Frozen description of the V1.1 input layout (base names, block names, sources, dimensions)."""
    g_cols = block_columns("G", data_root)
    b6_cols = block_columns("B6", data_root)
    base = base_feature_names()
    return {
        "spec": "L7_V1_1_NN_SPEC_v0.1",
        "base_n_features": len(base),
        "base_features": base,
        "blocks": {
            "G": {
                "n_features": len(g_cols),
                "columns": g_cols,
                "source": (G_DIR_REL / "blockg_{YYYY}.parquet").as_posix(),
                "rows": "2011..2024 daily, all columns except symbol/date",
            },
            "B6": {
                "n_features": len(b6_cols),
                "columns": b6_cols,
                "source": B6_REL.as_posix(),
                "rows": "elig_base rows, date <= 2024-12-31; pre_bse is metadata, not a feature",
            },
        },
        "arms": {"base": 107, "G": 107 + len(g_cols), "B6": 107 + len(b6_cols),
                 "GB6": 107 + len(g_cols) + len(b6_cols)},
    }


def write_manifest(path: Path | None = None, data_root: Path | None = None) -> Path:
    p = Path(path) if path is not None else MANIFEST_DEFAULT
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(build_manifest(data_root), indent=1), encoding="utf-8")
    return p


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="V1.1 feature blocks (§3.2).")
    ap.add_argument("--write-manifest", type=Path, nargs="?", const=MANIFEST_DEFAULT, default=None)
    ap.add_argument("--data-root", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.write_manifest is not None:
        p = write_manifest(a.write_manifest, a.data_root)
        print(f"[V1.1 features] manifest -> {p}", flush=True)


if __name__ == "__main__":
    main()
