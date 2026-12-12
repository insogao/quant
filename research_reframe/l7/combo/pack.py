"""COMBO data pack: dump one span (load_histx_span, the S0b path) to read-only .npy files for mmap-shared workers.

Contents per span directory `cache/pack_<span>/`:
  dates.npy (datetime64[ns]), symbols.json, a_<key>.npy (prepared arrays), aux_<key>.npy, sg.npy (int8 size group,
  -1 = none), sw.npy (int16 SW-L1 code index, -1 = unknown; from V1 meta sw_l1), pre_bse.npy (bool, N005 rule:
  securities_master pre-BSE rows are NEVER eligible), elig.npy (bool), sig_<source>.npy (int32 (T, K) ranked
  symbol indices for signal date t, padded -1), state.parquet (market-state variables known at close t),
  manifest.json (shapes, sha256 of inputs).
No label column is read. Hard cap: discovery <= 2021-12-31, replication <= 2024-12-31.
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
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from research_reframe.common.config import MAX_ALLOWED_DATE
from research_reframe.common.paths import quant_root
from research_reframe.common.reference import load_securities_master
from research_reframe.common.resources import tree_rss_gib
from research_reframe.l7.daytoken.daily_ctx import load_meta
from research_reframe.l7.histx.data_histx import load_histx_span, resolve_histx_paths
from research_reframe.l7.v1_converge.study_s0b import _signals_from_pred_parquet

COMBO_DIR = Path(__file__).resolve().parent
CACHE = COMBO_DIR / "cache"
PRED_DIR = quant_root() / "research_reframe" / "l7" / "v1_converge" / "results" / "preds"
SPAN_MAX = {"discovery": dt.date(2021, 12, 31), "replication": dt.date(2024, 12, 31)}
EXTERNAL_SOURCES = {"L_V1": PRED_DIR / "L_V1.parquet", "N_V1": PRED_DIR / "N_V1.parquet", "B_V1": PRED_DIR / "B_V1.parquet"}
# architect 2026-12-12: rank blend of L1_orig and B_V1, w = weight on B_V1 (w=0 -> L1_orig, w=1 -> B_V1 on the common set)
BLEND_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
BLEND_BASE = ("L1_orig", "B_V1")


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def signals_to_array(signals: dict[pd.Timestamp, list[int]], dates: pd.DatetimeIndex, pre_bse: np.ndarray) -> np.ndarray:
    d2i = {d: i for i, d in enumerate(dates)}
    rows: dict[int, list[int]] = {}
    for ts, lst in signals.items():
        ti = d2i.get(pd.Timestamp(ts))
        if ti is None:
            continue
        rows[ti] = [s for s in lst if not pre_bse[ti, s]]
    k = max((len(v) for v in rows.values()), default=1)
    out = np.full((len(dates), k), -1, dtype=np.int32)
    for ti, v in rows.items():
        out[ti, : len(v)] = v
    return out


def market_state(a: dict[str, np.ndarray], elig: np.ndarray, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Market-state variables known at close t (no look-ahead): breadth over eligible names, and an equal-weight
    all-eligible index (local index history starts 2018-08, so EW is used over the full span)."""
    cl = a["close"] * a["factor"]
    ma20 = pd.DataFrame(cl).rolling(20, min_periods=15).mean().to_numpy()
    above = (cl > ma20) & elig & np.isfinite(ma20)
    n_el = (elig & np.isfinite(ma20)).sum(axis=1)
    breadth = np.where(n_el > 50, above.sum(axis=1) / np.maximum(n_el, 1), np.nan)
    ret = cl / np.vstack([np.full((1, cl.shape[1]), np.nan), cl[:-1]]) - 1.0
    ret = np.where(elig & np.isfinite(ret) & (np.abs(ret) < 0.5), ret, np.nan)
    ew_ret = np.nanmean(ret, axis=1)
    ew_ret = np.where(np.isfinite(ew_ret), ew_ret, 0.0)
    idx = np.cumprod(1.0 + ew_ret)
    s = pd.Series(idx)
    dd20 = idx / s.rolling(20, min_periods=1).max().to_numpy() - 1.0
    vol20 = pd.Series(ew_ret).rolling(20, min_periods=15).std().to_numpy() * np.sqrt(242.0)
    ma60r = idx / s.rolling(60, min_periods=40).mean().to_numpy()
    return pd.DataFrame({"date": dates, "breadth_ma20": breadth, "ew_ret": ew_ret, "ew_idx": idx, "ew_dd20": dd20, "ew_vol20": vol20, "ew_ma60_ratio": ma60r})


INDEX_STATES = {"csi1000": "000852.SH", "gz2000": "399303.SZ"}  # R010 (datahub/index/1d), close only


def add_index_states(state: pd.DataFrame, max_date: dt.date) -> pd.DataFrame:
    """Append <name>_dd20 / _vol20 / _ma60_ratio from R010 index closes (<= max_date), known at close t.
    Gaps (e.g. 2021-05-11 for 399303) are forward-filled onto the span calendar."""
    out = state.copy()
    for name, code in INDEX_STATES.items():
        ix = pl.read_parquet(quant_root() / "datahub" / "index" / "1d" / f"{code}.parquet", columns=["date", "close"]).filter(pl.col("date") <= max_date).to_pandas()
        assert ix["date"].max() <= pd.Timestamp(max_date)
        c = ix.set_index(pd.to_datetime(ix["date"]))["close"].astype(float)
        dd20 = c / c.rolling(20, min_periods=1).max() - 1.0
        vol20 = np.log(c).diff().rolling(20, min_periods=15).std() * np.sqrt(242.0)
        ma60r = c / c.rolling(60, min_periods=40).mean()
        f = pd.DataFrame({f"{name}_dd20": dd20, f"{name}_vol20": vol20, f"{name}_ma60_ratio": ma60r})
        f = f.reindex(pd.DatetimeIndex(out["date"]), method="ffill")
        for col in f.columns:
            out[col] = f[col].to_numpy()
    return out


def build_pack(span: str, out_root: Path = CACHE) -> Path:
    t0 = time.time()
    out = out_root / f"pack_{span}"
    out.mkdir(parents=True, exist_ok=True)
    hp = resolve_histx_paths(quant_root())
    sp = load_histx_span(span, hp, include_secondaries_aux=True)
    dates, sid, a = sp["prepared"]
    assert dates.max().date() <= SPAN_MAX[span] <= MAX_ALLOWED_DATE
    T, S = len(dates), len(sid)
    syms = [None] * S
    for s, j in sid.items():
        syms[j] = s
    np.save(out / "dates.npy", dates.values.astype("datetime64[ns]"))
    (out / "symbols.json").write_text(json.dumps(syms), encoding="utf-8")
    keys_a = sorted(k for k, v in a.items() if isinstance(v, np.ndarray) and v.shape[:2] == (T, S))
    for k in keys_a:
        np.save(out / f"a_{k}.npy", np.ascontiguousarray(a[k]))
    keys_aux = sorted(k for k, v in sp["aux"].items() if isinstance(v, np.ndarray) and (v.shape[:2] == (T, S) or v.shape == (S,)))
    for k in keys_aux:
        np.save(out / f"aux_{k}.npy", np.ascontiguousarray(sp["aux"][k]))
    sg = np.full((T, S), -1, dtype=np.int8)
    d2i = {d.normalize(): i for i, d in enumerate(dates)}
    for ts, m in sp["sg_map"].items():
        ti = d2i.get(pd.Timestamp(ts).normalize())
        if ti is not None:
            for s_i, g in m.items():
                sg[ti, s_i] = g
    np.save(out / "sg.npy", sg)
    elig = np.zeros((T, S), dtype=bool)
    for d, es in sp["elig_by_date"].items():
        ti = d2i.get(pd.Timestamp(d).normalize())
        if ti is not None and es:
            elig[ti, list(es)] = True
    np.save(out / "elig.npy", elig)
    # N005: securities_master pre-BSE rows are never eligible
    sm = load_securities_master(MAX_ALLOWED_DATE).select(["symbol", "board", "pre_bse_cutoff_date"]).filter(pl.col("board") == "bse")
    pre = np.zeros((T, S), dtype=bool)
    dvals = dates.values.astype("datetime64[D]")
    for s, cut in zip(sm["symbol"].to_list(), sm["pre_bse_cutoff_date"].to_list()):
        j = sid.get(s)
        if j is not None and cut is not None:
            pre[:, j] = dvals < np.datetime64(cut)
    np.save(out / "pre_bse.npy", pre)
    # SW-L1 from V1 meta (same source as baseline Block D)
    meta = load_meta().filter(pl.col("date").is_between(dates.min().date(), dates.max().date())).select(["symbol", "date", "sw_l1"]).drop_nulls()
    codes = sorted(meta["sw_l1"].unique().to_list())
    c2i = {c: k for k, c in enumerate(codes)}
    sw = np.full((T, S), -1, dtype=np.int16)
    for s, d, c in meta.iter_rows():
        ti = d2i.get(pd.Timestamp(d))
        j = sid.get(s)
        if ti is not None and j is not None:
            sw[ti, j] = c2i[c]
    np.save(out / "sw.npy", sw)
    # signals
    srcs = {"L1_orig": sp["signals"]}
    for name, pq in EXTERNAL_SOURCES.items():
        if pq.exists():
            srcs[name] = _signals_from_pred_parquet(pq, sp, SPAN_MAX[span])
    sig_info = {}
    for name, sig in srcs.items():
        arr = signals_to_array(sig, dates, pre)
        np.save(out / f"sig_{name}.npy", arr)
        sig_info[name] = {"n_dates": int((arr[:, 0] >= 0).sum()), "k_max": int(arr.shape[1]),
                          "first": str(dates[int(np.argmax(arr[:, 0] >= 0))].date())}
    add_index_states(market_state(a, elig & ~pre, dates), SPAN_MAX[span]).to_parquet(out / "state.parquet")
    man = {
        "span": span, "built_at": dt.datetime.now().isoformat(timespec="seconds"), "T": T, "S": S,
        "date_min": str(dates.min().date()), "date_max": str(dates.max().date()),
        "a_keys": keys_a, "aux_keys": keys_aux, "sw_codes": codes, "signals": sig_info,
        "n005_rule": "securities_master pre_bse rows excluded from every signal (never eligible)",
        "n_pre_bse_cells": int(pre.sum()),
        "external_pred_sha256": {n: _sha(p) for n, p in EXTERNAL_SOURCES.items() if p.exists()},
        "elapsed_s": round(time.time() - t0, 1), "rss_gib": round(tree_rss_gib(), 2),
    }
    (out / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    del sp, a
    gc.collect()
    extend_pack(span, out_root)  # blends + pit_mcap, so a full rebuild and an extension give the same files
    return out


def blend_name(w: float) -> str:
    return f"BL_L1B_w{int(round(w * 100)):03d}"


def rank_blend_rows(a: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
    """One date: blend two ranked symbol lists (best first, -1 padded) on their common set.
    Percentile rank inside the common set, r = (rank - 1) / (m - 1) with best = 1 (blend.blend_b_v1 convention; ties
    keep each source's own order). score = (1 - w) * r_a + w * r_b; sorted by (-score, -r_a, -r_b)."""
    a = a[a >= 0]
    b = b[b >= 0]
    common = np.intersect1d(a, b, assume_unique=True)
    m = len(common)
    if m == 0:
        return np.empty(0, dtype=np.int32)
    in_c_a = a[np.isin(a, common, assume_unique=True)]
    in_c_b = b[np.isin(b, common, assume_unique=True)]
    den = float(max(m - 1, 1))
    ra = np.empty(int(max(a.max(), b.max())) + 1)
    rb = np.empty_like(ra)
    ra[in_c_a] = 1.0 - np.arange(m) / den
    rb[in_c_b] = 1.0 - np.arange(m) / den
    sa, sb = ra[in_c_a], rb[in_c_a]
    score = np.round((1.0 - w) * sa + w * sb, 12)  # exact ties -> deterministic tie rule
    order = np.lexsort((-sb, -sa, -score))
    return in_c_a[order].astype(np.int32)


REF_LE2024 = quant_root() / "research_reframe" / "data" / "ref_le2024"  # tools/mirror/ref_le2024.py (truncated reference copies)


def extend_pack(span: str, out_root: Path = CACHE, reference_dir: Path | None = None) -> dict[str, Any]:
    """Add N_V1 / B_V1 signals, the L1_orig x B_V1 rank blends and the PIT float-mcap array (stage D) to an existing
    pack, using only the pack's own arrays (no load_histx_span): light (< 2 GB). `reference_dir` (e.g. REF_LE2024 on a
    Colab VM, research_reframe/data/ref_le2024) replaces datahub/reference for the share-capital read; the loader's own < bound filter still applies."""
    from research_reframe.common import reference as _ref
    from research_reframe.common.matched_null import build_pit_float_mcap_array

    if reference_dir is not None:
        _ref.REFERENCE_DIR = Path(reference_dir)

    t0 = time.time()
    d = out_root / f"pack_{span}"
    man = json.loads((d / "manifest.json").read_text())
    dates = pd.DatetimeIndex(np.load(d / "dates.npy"))
    syms = json.loads((d / "symbols.json").read_text())
    sid = {s: j for j, s in enumerate(syms)}
    elig = np.load(d / "elig.npy", mmap_mode="r")
    pre = np.load(d / "pre_bse.npy")
    elig_by_date = {dates[i].date(): set(np.flatnonzero(elig[i]).tolist()) for i in range(len(dates))}
    sp = {"prepared": (dates, sid, None), "elig_by_date": elig_by_date}
    for name in ("N_V1", "B_V1"):
        pq = EXTERNAL_SOURCES[name]
        arr = signals_to_array(_signals_from_pred_parquet(pq, sp, SPAN_MAX[span]), dates, pre)
        np.save(d / f"sig_{name}.npy", arr)
        man["signals"][name] = {"n_dates": int((arr[:, 0] >= 0).sum()), "k_max": int(arr.shape[1]),
                                "first": str(dates[int(np.argmax(arr[:, 0] >= 0))].date())}
        man.setdefault("external_pred_sha256", {})[name] = _sha(pq)
    A = np.load(d / f"sig_{BLEND_BASE[0]}.npy")
    B = np.load(d / f"sig_{BLEND_BASE[1]}.npy")
    cov = []
    for t in range(len(dates)):
        na, nb = int((A[t] >= 0).sum()), int((B[t] >= 0).sum())
        if na and nb:
            nc = len(np.intersect1d(A[t][A[t] >= 0], B[t][B[t] >= 0]))
            cov.append((nc / na, nc / nb))
    man["blend_common_cov"] = {"min_vs_L1": round(min(c[0] for c in cov), 5), "min_vs_B": round(min(c[1] for c in cov), 5),
                               "mean_vs_L1": round(float(np.mean([c[0] for c in cov])), 5), "n_dates": len(cov)}
    for w in BLEND_WEIGHTS:
        out = np.full(A.shape if A.shape[1] >= B.shape[1] else B.shape, -1, dtype=np.int32)
        for t in range(len(dates)):
            if A[t, 0] >= 0 and B[t, 0] >= 0:
                r = rank_blend_rows(A[t], B[t], w)
                out[t, : len(r)] = r
        np.save(d / f"sig_{blend_name(w)}.npy", out)
        man["signals"][blend_name(w)] = {"n_dates": int((out[:, 0] >= 0).sum()), "k_max": int(out.shape[1]), "w_B_V1": w,
                                         "base": list(BLEND_BASE)}
    a = {"close": np.load(d / "a_close.npy", mmap_mode="r")}
    mcap, mcov = build_pit_float_mcap_array((dates, sid, a), elig_by_date, SPAN_MAX[span])
    np.save(d / "pit_mcap.npy", mcap.astype(np.float64))
    man["pit_mcap"] = mcov
    man["extended_at"] = dt.datetime.now().isoformat(timespec="seconds")
    man["extend_elapsed_s"] = round(time.time() - t0, 1)
    man["extend_rss_gib"] = round(tree_rss_gib(), 2)
    (d / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    return man


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extend", action="store_true", help="add N_V1/B_V1/blends/pit_mcap to existing packs (light)")
    ap.add_argument("--reference-dir", type=Path, default=None, help="share_capital dir override (Colab: research_reframe/data/ref_le2024)")
    ap.add_argument("--spans", default="discovery,replication")
    ap.add_argument("--out-dir", type=Path, default=CACHE)
    a = ap.parse_args(argv)
    for s in a.spans.split(","):
        if a.extend:
            m = extend_pack(s, a.out_dir, a.reference_dir)
            print(f"[pack] extended {s}: {list(m['signals'])} cov={m['blend_common_cov']} {m['extend_elapsed_s']}s rss={m['extend_rss_gib']}", flush=True)
            continue
        p = build_pack(s, a.out_dir)
        print(f"[pack] {s} -> {p} {json.loads((p / 'manifest.json').read_text())['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    # machine-wide heavy-job lock + commit gate (tools/ops/heavy_lock.py, rule 2026-12-11)
    from tools.ops.heavy_lock import heavy_job

    with heavy_job("COMBO_pack", session=os.environ.get("QUANT_SESSION"), job=os.environ.get("QUANT_JOB")):
        main()
