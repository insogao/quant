"""E072 DAYTOKEN stage 1 step 5: build the 48-block x 5-channel float16 tensor cache, monthly, idempotent, sha256
manifest (`CACHE_API.md` v0.2 + `DATA_NOTES_DAYTOKEN.md` §6, both approved 2026-12-11).

Rows = official 1d ∩ 1m stock-days (no B shares, no zero-volume padding days). N005 (architect 2026-12-11):
securities_master pre-BSE rows are never `meta_eligible`. Single process, <= 12 threads, <= 12 GB, <= 2024-12-31.
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "12")
os.environ.setdefault("OMP_NUM_THREADS", "12")

import argparse
import datetime as dt
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from research_reframe.common.config import MAX_ALLOWED_DATE, RESEARCH_POLICY, assert_max_date_le_2024
from research_reframe.common.load_1m import load_1m, resolve_1m_files
from research_reframe.common.resources import check_memory_headroom, tree_rss_gib
from research_reframe.l7.daytoken.cache_api import (
    CACHE_DIR,
    CHANNELS,
    SH_CLOSE_AUCTION_START,
    _month_keys,
    _sha256,
    compute_block_channels,
    densify_minutes,
    residual_channel,
)
from research_reframe.l7.daytoken.daily_ctx import build_daily_ctx, input_paths

CTX_COLS = [
    "symbol", "date", "exch", "board", "open", "high", "low", "close", "volume", "amount", "ref_prev_close",
    "limit_up_px", "limit_down_px", "hfq_factor", "range_atr", "one_price", "lowrange", "cb_day", "is_st", "pre_bse",
    "in_meta", "meta_eligible", "sw_l1", "ipo_age_tdays",
]
VERSION = "blocks_v1"


def builder_sha() -> str:
    h = hashlib.sha256()
    for p in sorted(Path(__file__).resolve().parent.glob("*.py")):
        if p.name in ("build_cache.py", "cache_api.py", "daily_ctx.py"):
            h.update(p.read_bytes())
    return h.hexdigest()


def ensure_ctx(cd: Path, force: bool = False) -> Path:
    p = cd / "daily_ctx.parquet"
    fp = cd / "daily_ctx.fingerprint"
    want = _inputs_fp(None)
    if p.exists() and fp.exists() and fp.read_text() == want and not force:
        return p
    ctx = build_daily_ctx().with_columns((pl.col("meta_eligible") & ~pl.col("pre_bse")).alias("meta_eligible")).select(CTX_COLS)
    assert_max_date_le_2024(ctx, "daily_ctx")
    ctx.write_parquet(p)
    fp.write_text(want)
    del ctx
    gc.collect()
    return p


def _inputs_fp(files: list[Path] | None) -> str:
    h = hashlib.sha256(builder_sha().encode())
    for p in list(input_paths().values()) + (files or []):
        st = p.stat()
        h.update(f"{p.name}|{st.st_size}|{int(st.st_mtime)}".encode())
    return h.hexdigest()


def build_month(y: int, m: int, ctx_path: Path, cd: Path) -> dict:
    t0 = time.time()
    d0 = dt.date(y, m, 1)
    d1 = min((dt.date(y + 1, 1, 1) if m == 12 else dt.date(y, m + 1, 1)) - dt.timedelta(days=1), MAX_ALLOWED_DATE)
    ctx = (
        pl.scan_parquet(ctx_path).filter(pl.col("date").is_between(d0, d1)).collect()
        .sort(["date", "symbol"])
    )
    df = load_1m(d0, d1, window_policy=RESEARCH_POLICY, add_beijing_cols=True)
    assert df["date"].max() <= MAX_ALLOWED_DATE
    present = df.group_by(["symbol", "date"]).agg(pl.col("volume").sum().alias("_v1m")).filter(pl.col("_v1m") > 0)
    idx = ctx.join(present, on=["symbol", "date"], how="inner").sort(["date", "symbol"]).with_row_index("row")
    G = idx.height
    dense = densify_minutes(df, idx.select(["symbol", "date", "row"]), ("open", "high", "low", "close", "volume", "amount"))
    del df
    gc.collect()
    p0 = idx["open"].to_numpy().astype(np.float64)
    ch4 = compute_block_channels(dense["close"], dense["volume"], dense["amount"], p0)
    date_codes = idx["date"].rank("dense").to_numpy().astype(np.int64)
    sw = idx["sw_l1"].to_numpy()
    sw_codes = {c: k for k, c in enumerate(sorted({s for s in sw if s is not None}))}
    ind = np.array([sw_codes.get(s, -1) if s is not None else -1 for s in sw], dtype=np.int64)
    vol, cl, op, hi, lo = dense["volume"], dense["close"], dense["open"], dense["high"], dense["low"]
    vpos = vol > 0
    cont = np.zeros(241, dtype=bool)
    cont[1:237] = True  # 931..1456 (cols 1..236); 1457..1459 cols 237..239; 1500 col 240
    hh = np.array([930] + [0] * 240)
    from research_reframe.l7.daytoken.cache_api import MINUTE_HHMM

    hh = MINUTE_HHMM.astype(np.int64)
    any_cont = (vpos & cont[None, :]).any(axis=1)
    last_cont = np.where(any_cont, hh[np.where(vpos & cont[None, :], np.arange(241)[None, :], -1).max(axis=1)], -1)
    first_trd = np.where((vpos[:, 1:]).any(axis=1), hh[1:][np.argmax(vpos[:, 1:], axis=1)], -1)
    truncated = (~any_cont) | (last_cont < 1430) | (first_trd > 1000)
    anomaly = idx["one_price"].to_numpy() | idx["lowrange"].to_numpy() | truncated | idx["cb_day"].to_numpy()
    sample = idx["in_meta"].to_numpy() & idx["meta_eligible"].to_numpy() & ~anomaly
    resid = residual_channel(ch4[:, :, 0], date_codes, ind, sample)
    blocks = np.concatenate([ch4, resid[:, :, None]], axis=2).astype(np.float16)
    vt = vol.sum(axis=1)
    at = dense["amount"].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        scal = {
            "v930_share": vol[:, 0] / vt, "a930_share": dense["amount"][:, 0] / at,
            "r_930_vs_open": np.log(op[:, 0] / p0),
            "v1500_share": vol[:, 240] / vt, "a1500_share": dense["amount"][:, 240] / at,
            "r_close_auction": np.log(cl[:, 240] / cl[:, 236]),
        }
    single930 = (op[:, 0] == hi[:, 0]) & (hi[:, 0] == lo[:, 0]) & (lo[:, 0] == cl[:, 0])
    dates_np = idx["date"].to_numpy()
    post_auc = (idx["exch"].is_in(["SZ", "BJ"]) | (idx["board"] == "star") | ((idx["exch"] == "SH") & (idx["date"] >= SH_CLOSE_AUCTION_START))).to_numpy()
    valid = (p0 > 0) & (vt > 0)
    blocks[~valid] = np.nan
    out_idx = idx.drop(["open", "high", "low", "close"]).with_columns(
        pl.col("row").cast(pl.UInt32),
        idx["open"].cast(pl.Float32).alias("official_open"), idx["close"].cast(pl.Float32).alias("official_close"),
        idx["high"].cast(pl.Float32).alias("official_high"), idx["low"].cast(pl.Float32).alias("official_low"),
        *[pl.Series(k, v.astype(np.float32)) for k, v in scal.items()],
        pl.Series("post_close_auction", post_auc), pl.Series("bar930_single_print", single930),
        pl.Series("n_vpos", vpos.sum(axis=1).astype(np.int16)), pl.Series("n_vpos_cont", (vpos & cont[None, :]).sum(axis=1).astype(np.int16)),
        pl.Series("first_trade_hhmm", first_trd.astype(np.int16)), pl.Series("last_cont_trade_hhmm", last_cont.astype(np.int16)),
        pl.Series("truncated_session", truncated), pl.Series("anomaly_any", anomaly), pl.Series("valid_tensor", valid),
        pl.col("ref_prev_close").cast(pl.Float32), pl.col("limit_up_px").cast(pl.Float32), pl.col("limit_down_px").cast(pl.Float32),
        pl.col("range_atr").cast(pl.Float32),
    ).drop("_v1m")
    assert len(dates_np) == G and out_idx["date"].max() <= MAX_ALLOWED_DATE
    key = f"{y}-{m:02d}"
    tmp_b, tmp_i = cd / f"{key}.blocks.npy.tmp", cd / f"{key}.index.parquet.tmp"
    with tmp_b.open("wb") as f:
        np.save(f, blocks)
    out_idx.write_parquet(tmp_i)
    os.replace(tmp_b, cd / f"{key}.blocks.npy")
    os.replace(tmp_i, cd / f"{key}.index.parquet")
    peak = tree_rss_gib()
    check_memory_headroom(f"daytoken_cache_{key}")
    return {
        "n_rows": int(G), "n_nan_rows": int((~valid).sum()), "n_anomaly": int(anomaly.sum()),
        "blocks_sha256": _sha256(cd / f"{key}.blocks.npy"), "index_sha256": _sha256(cd / f"{key}.index.parquet"),
        "built_at": dt.datetime.now().isoformat(timespec="seconds"), "elapsed_s": round(time.time() - t0, 1), "peak_rss_gib": round(peak, 2),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2011-01")
    ap.add_argument("--end", default="2024-12")
    ap.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    cd = a.cache_dir
    cd.mkdir(parents=True, exist_ok=True)
    ctx_path = ensure_ctx(cd)
    mp = cd / "manifest.json"
    man = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {"months": {}}
    man.update({"version": VERSION, "builder_sha256": builder_sha(), "channels": list(CHANNELS), "dtype": "float16", "shape": "(G, 48, 5)",
                "n005_rule": "meta_eligible := meta_eligible & ~pre_bse (securities_master), architect 2026-12-11",
                "rows": "official 1d ∩ 1m with 1m volume > 0; B shares excluded", "max_date": str(MAX_ALLOWED_DATE)})
    sy, sm_ = (int(x) for x in a.start.split("-"))
    ey, em = (int(x) for x in a.end.split("-"))
    t0 = time.time()
    for y, m in _month_keys(dt.date(sy, sm_, 1), dt.date(ey, em, 1)):
        key = f"{y}-{m:02d}"
        d1 = min((dt.date(y + 1, 1, 1) if m == 12 else dt.date(y, m + 1, 1)) - dt.timedelta(days=1), MAX_ALLOWED_DATE)
        fp = _inputs_fp(resolve_1m_files(dt.date(y, m, 1), d1, window_policy=RESEARCH_POLICY))
        ent = man["months"].get(key)
        if ent and ent.get("inputs_fingerprint") == fp and not a.force and (cd / f"{key}.blocks.npy").exists():
            if _sha256(cd / f"{key}.blocks.npy") == ent["blocks_sha256"] and _sha256(cd / f"{key}.index.parquet") == ent["index_sha256"]:
                print(f"[cache] {key} up to date, skip", flush=True)
                continue
        info = build_month(y, m, ctx_path, cd)
        info["inputs_fingerprint"] = fp
        man["months"][key] = info
        tmp = cd / "manifest.json.tmp"
        tmp.write_text(json.dumps(man, indent=1), encoding="utf-8")
        os.replace(tmp, mp)
        print(f"[cache] {key} rows={info['n_rows']:,} {info['elapsed_s']}s rss={info['peak_rss_gib']} total={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    # machine-wide heavy-job lock + commit gate (tools/ops/heavy_lock.py, rule 2026-12-11)
    from tools.ops.heavy_lock import heavy_job

    with heavy_job("E072_daytoken_cache", session=os.environ.get("QUANT_SESSION"), job=os.environ.get("QUANT_JOB")):
        main()
