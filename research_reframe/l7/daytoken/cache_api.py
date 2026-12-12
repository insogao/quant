"""E072 DAYTOKEN block-tensor cache: read API + shared pure computations (spec: `CACHE_API.md` v0.2, approved).

Layout: `cache/blocks_v1/{YYYY}-{MM}.blocks.npy` float16 (G, 48, 5) + `{YYYY}-{MM}.index.parquet` (G rows, sorted
(date, symbol), column `row`) + `manifest.json`. Months > 2024-12 never exist and are refused.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import polars as pl

from research_reframe.common.config import MAX_ALLOWED_DATE, RESEARCH_POLICY, assert_policy_date

from research_reframe.common.paths import quant_root

# follows QUANT_DATA_ROOT (Colab: /content/quant via the minute mirror tier); unset = D:/quant (local default)
CACHE_DIR = quant_root() / "research_reframe" / "l7" / "daytoken" / "cache" / "blocks_v1"
CHANNELS: tuple[str, ...] = ("r_open", "rv", "vol_share", "amt_share", "resid")
N_BLOCKS = 48
LAST_BLOCK = 47
MINUTE_HHMM: np.ndarray = np.array(
    [930] + [h * 100 + m for h in (9, 10, 11) for m in range(60) if 931 <= h * 100 + m <= 1130]
    + [h * 100 + m for h in (13, 14, 15) for m in range(60) if 1301 <= h * 100 + m <= 1500],
    dtype=np.int16,
)
assert len(MINUTE_HHMM) == 241
BLOCK_BARS: np.ndarray = MINUTE_HHMM[1:].reshape(48, 5)  # 930 dropped
BLOCK_START_HHMM: np.ndarray = BLOCK_BARS[:, 0].copy()
_HHMM2COL = np.full(1501, -1, dtype=np.int16)
_HHMM2COL[MINUTE_HHMM] = np.arange(241, dtype=np.int16)
SH_CLOSE_AUCTION_START = dt.date(2018, 8, 20)


@dataclass(frozen=True)
class MonthSlice:
    year: int
    month: int
    index: pl.DataFrame
    blocks: np.ndarray


def _to_date(d: dt.date | str) -> dt.date:
    return d if isinstance(d, dt.date) else dt.date.fromisoformat(str(d))


def _month_keys(start: dt.date, end: dt.date) -> list[tuple[int, int]]:
    out, y, m = [], start.year, start.month
    while (y, m) <= (end.year, end.month):
        out.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def load_month(year: int, month: int, *, cache_dir: Path | None = None, mmap: bool = True, verify: bool = False) -> MonthSlice:
    assert_policy_date(dt.date(year, month, 1), f"daytoken_cache_{year}-{month:02d}", RESEARCH_POLICY)
    cd = cache_dir or CACHE_DIR
    key = f"{year}-{month:02d}"
    bp, ip = cd / f"{key}.blocks.npy", cd / f"{key}.index.parquet"
    if verify:
        man = json.loads((cd / "manifest.json").read_text(encoding="utf-8"))["months"][key]
        if _sha256(bp) != man["blocks_sha256"] or _sha256(ip) != man["index_sha256"]:
            raise ValueError(f"sha256 mismatch for {key}")
    idx = pl.read_parquet(ip)
    blk = np.load(bp, mmap_mode="r" if mmap else None)
    assert blk.shape == (idx.height, N_BLOCKS, len(CHANNELS))
    return MonthSlice(year, month, idx, blk)


def iter_months(start: dt.date | str, end: dt.date | str, *, cache_dir: Path | None = None, mmap: bool = True,
                verify: bool = False) -> Iterator[MonthSlice]:
    s, e = _to_date(start), _to_date(end)
    assert_policy_date(e, "daytoken_cache_end", RESEARCH_POLICY)
    for y, m in _month_keys(s, e):
        ms = load_month(y, m, cache_dir=cache_dir, mmap=mmap, verify=verify)
        if (y, m) in ((s.year, s.month), (e.year, e.month)):
            keep = (ms.index["date"] >= s) & (ms.index["date"] <= e)
            if not bool(keep.all()):
                rows = np.flatnonzero(keep.to_numpy())
                ms = MonthSlice(y, m, ms.index.filter(keep).with_columns(pl.Series("row", np.arange(len(rows), dtype=np.uint32))),
                                np.asarray(ms.blocks[rows]))
        yield ms


def load_index(start, end, *, columns: Sequence[str] | None = None, cache_dir: Path | None = None) -> pl.DataFrame:
    s, e = _to_date(start), _to_date(end)
    assert_policy_date(e, "daytoken_cache_end", RESEARCH_POLICY)
    cd = cache_dir or CACHE_DIR
    frs = []
    for y, m in _month_keys(s, e):
        f = pl.read_parquet(cd / f"{y}-{m:02d}.index.parquet", columns=list(columns) if columns else None)
        if "date" in f.columns:
            f = f.filter((pl.col("date") >= s) & (pl.col("date") <= e))
        frs.append(f.with_columns(pl.lit(f"{y}-{m:02d}").alias("month_key")))
    return pl.concat(frs, how="vertical_relaxed")


def load_daily(start, end, *, columns: Sequence[str] | None = None, cache_dir: Path | None = None) -> pl.DataFrame:
    cols = None if columns is None else list(dict.fromkeys(["symbol", "date"] + list(columns)))
    df = load_index(start, end, columns=cols, cache_dir=cache_dir)
    return df.drop([c for c in ("row", "month_key") if c in df.columns]).sort(["symbol", "date"])


def shape16(blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    b = np.asarray(blocks, dtype=np.float32)
    price16 = b[:, 2::3, 0]  # r_open at blocks 2,5,...,47
    vol16 = b[:, :, 2].reshape(len(b), 16, 3).sum(axis=2)
    return price16, vol16


def verify_manifest(*, cache_dir: Path | None = None, months: Sequence[str] | None = None) -> dict:
    cd = cache_dir or CACHE_DIR
    man = json.loads((cd / "manifest.json").read_text(encoding="utf-8"))
    bad = {}
    for key, ent in man["months"].items():
        if months is not None and key not in months:
            continue
        b, i = _sha256(cd / f"{key}.blocks.npy"), _sha256(cd / f"{key}.index.parquet")
        if b != ent["blocks_sha256"] or i != ent["index_sha256"]:
            bad[key] = (b, i)
    if bad:
        raise ValueError(f"manifest mismatch: {sorted(bad)}")
    return {"n_months": len(man["months"]) if months is None else len(months), "ok": True}


# ------------------------------------------------------------------------------------------ shared computations
def densify_minutes(df_1m: pl.DataFrame, keys: pl.DataFrame, fields: Sequence[str]) -> dict[str, np.ndarray]:
    """Scatter 1m bars (with `date`, `hhmm_bj`) onto (G, 241) arrays aligned to `keys` rows (symbol, date, row).
    Missing bars: NaN for price fields, 0 for volume/amount."""
    G = keys.height
    j = df_1m.join(keys.select(["symbol", "date", "row"]), on=["symbol", "date"], how="inner")
    g = j["row"].to_numpy().astype(np.int64)
    c = _HHMM2COL[np.clip(j["hhmm_bj"].to_numpy().astype(np.int64), 0, 1500)].astype(np.int64)
    ok = c >= 0
    out = {}
    for f in fields:
        fill = 0.0 if f in ("volume", "amount") else np.nan
        arr = np.full((G, 241), fill, dtype=np.float64 if f in ("volume", "amount") else np.float32)
        arr[g[ok], c[ok]] = j[f].to_numpy()[ok]
        out[f] = arr
    return out


def load_minute_dense(ms: MonthSlice, fields: Sequence[str] = ("open", "high", "low", "close", "volume", "amount")) -> dict[str, np.ndarray]:
    from research_reframe.common.load_1m import load_1m

    d0, d1 = ms.index["date"].min(), ms.index["date"].max()
    assert_policy_date(d1, "load_minute_dense", RESEARCH_POLICY)
    # `symbol` must be projected explicitly: load_1m returns only the requested columns (+ date, hhmm_bj)
    df = load_1m(d0, d1, columns=list(dict.fromkeys(["symbol"] + list(fields))), window_policy=RESEARCH_POLICY, add_beijing_cols=True)
    return densify_minutes(df, ms.index.select(["symbol", "date", "row"]), fields)


def compute_block_channels(close: np.ndarray, volume: np.ndarray, amount: np.ndarray, p0: np.ndarray) -> np.ndarray:
    """(G, 241) minute close/volume/amount + official open P0 -> (G, 48, 4) [r_open, rv, vol_share, amt_share].
    930 (col 0) is dropped from paths but included in day-total denominators. Zero-volume / missing bars carry the
    last traded price forward (P0 before the first trade)."""
    G = close.shape[0]
    c = close[:, 1:].astype(np.float64).copy()
    v = volume[:, 1:]
    traded = (v > 0) & np.isfinite(c) & (c > 0)
    c[~traded] = np.nan
    # forward fill along minutes, seeded with P0
    c = np.concatenate([p0[:, None].astype(np.float64), c], axis=1)
    idx = np.where(np.isfinite(c), np.arange(c.shape[1])[None, :], 0)
    np.maximum.accumulate(idx, axis=1, out=idx)
    c = np.take_along_axis(c, idx, axis=1)  # (G, 241): col 0 = P0, cols 1..240 = ffilled minute closes
    with np.errstate(divide="ignore", invalid="ignore"):
        lc = np.log(c)
        r1 = np.diff(lc, axis=1)  # (G, 240) minute log returns, first relative to P0
        r_open = lc[:, 1:].reshape(G, 48, 5)[:, :, -1] - lc[:, :1]
        rv = np.sqrt((r1.reshape(G, 48, 5) ** 2).sum(axis=2))
        vt = volume.sum(axis=1, keepdims=True)
        at = amount.sum(axis=1, keepdims=True)
        vs = v.reshape(G, 48, 5).sum(axis=2) / vt
        as_ = amount[:, 1:].reshape(G, 48, 5).sum(axis=2) / at
    return np.stack([r_open, rv, vs, as_], axis=2)


def residual_channel(r_open: np.ndarray, date_codes: np.ndarray, ind_codes: np.ndarray, sample: np.ndarray, min_ind: int = 5) -> np.ndarray:
    """rb = block return (r_open diff); resid = rb - median(rb of same-day same-SW-L1 sample rows), falling back to
    the same-day market median when the industry has < `min_ind` sample members or is unknown (code < 0)."""
    rb = np.diff(np.concatenate([np.zeros((len(r_open), 1)), r_open], axis=1), axis=1)
    out = np.full_like(rb, np.nan)
    for d in np.unique(date_codes):
        rows = np.flatnonzero(date_codes == d)
        smp = rows[sample[rows]]
        if len(smp) == 0:
            continue
        mkt = np.nanmedian(rb[smp], axis=0)
        med = np.tile(mkt, (len(rows), 1))
        inds = ind_codes[rows]
        for k in np.unique(inds[inds >= 0]):
            mem = smp[ind_codes[smp] == k]
            if len(mem) >= min_ind:
                med[inds == k] = np.nanmedian(rb[mem], axis=0)
        out[rows] = rb[rows] - med
    return out
