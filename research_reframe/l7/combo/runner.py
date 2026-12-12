"""COMBO grid runner (RESEARCH_PLAN_v2 §3; design `COMBO_DESIGN_v0.1.md`, approved 2026-12-11).

One parent process + ONE persistent pool of N worker processes (spawned once, reused for every task; the
architect-approved exception to "single process" because the ledger loop is GIL-bound). Workers read the
per-span packs (`pack.py`) through read-only np.load(mmap_mode="r"), so the big arrays are shared page cache.

Every combo = (span, source, M, H, q, n5, exit, lens, ex_bse, overlay). The ledger is exactly S0b's:
`run_exec_v2_ledger(prepared, signals, sg_map, LoserExitPolicy(m, h, "percentile", q, CAPITAL_CNY, lots=True),
cfg=CFG_LOT_USER [+ lens/exit])`, metrics via `study_s0b.summarize_returns`. Anchor check before any grid:
L1_orig M30 H5 q.3 discovery ALL must equal s0b_summary.json (LogG 38.35, MDD -43.982) exactly.
N005: pre-BSE rows (securities_master) were removed from every signal in the pack.
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import datetime as dt
import hashlib
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

COMBO_DIR = Path(__file__).resolve().parent
CACHE = COMBO_DIR / "cache"
RESULTS = COMBO_DIR / "results"
SCORE_START = {"discovery": dt.date(2013, 4, 1), "replication": dt.date(2022, 1, 4)}
MAX_DATE = {"discovery": dt.date(2021, 12, 31), "replication": dt.date(2024, 12, 31)}
SEGMENTS = {
    "discovery": [("ALL", dt.date(2013, 4, 1), dt.date(2021, 12, 31)), ("S1", dt.date(2013, 4, 1), dt.date(2015, 12, 31)),
                  ("S2", dt.date(2016, 1, 1), dt.date(2018, 12, 31)), ("S3", dt.date(2019, 1, 1), dt.date(2021, 12, 31))]
                 + [(f"Y{y}", max(dt.date(y, 1, 1), dt.date(2013, 4, 1)), dt.date(y, 12, 31)) for y in range(2013, 2022)],
    "replication": [("ALL", dt.date(2022, 1, 4), dt.date(2024, 12, 31)), ("Y2022", dt.date(2022, 1, 1), dt.date(2022, 12, 31)),
                    ("Y2023", dt.date(2023, 1, 1), dt.date(2023, 12, 31)), ("Y2024", dt.date(2024, 1, 1), dt.date(2024, 12, 31))],
}
EX_EP = (dt.date(2024, 9, 1), dt.date(2024, 11, 30))
METRICS = ("log_growth_pct", "mdd_pct", "calmar", "sharpe", "annual_turnover")
ANCHOR = {"log_growth_pct": 38.35, "mdd_pct": -43.982, "calmar": 1.063, "sharpe": 1.61, "annual_turnover": 7.34}

# ----------------------------------------------------------------------------------------------- worker side
_W: dict[str, Any] = {}


class _Row:
    """dict-like view of one (S,) int row: get(sym, default) -> int or default when the code is < 0."""

    __slots__ = ("r",)

    def __init__(self, r: np.ndarray) -> None:
        self.r = r

    def get(self, k: int, default: Any = None) -> Any:
        v = int(self.r[k])
        return default if v < 0 else v


class _LazySignals:
    """Mapping {signal date -> ranked symbol list} built per day from the mmap (T, K) array (memory-light)."""

    def __init__(self, arr: np.ndarray, dates: pd.DatetimeIndex, drop: np.ndarray | None = None) -> None:
        self.arr, self.dates, self.drop = arr, dates, drop
        valid = np.flatnonzero(arr[:, 0] >= 0)
        self._keys = [dates[i] for i in valid]
        self.d2i = {d: i for i, d in enumerate(dates)}

    def __iter__(self):
        return iter(self._keys)

    def keys(self) -> list:
        return list(self._keys)

    def __len__(self) -> int:
        return len(self._keys)

    def __getitem__(self, k: Any) -> Any:
        v = self.get(k)
        if v is None:
            raise KeyError(k)
        return v


    def get(self, k: Any, default: Any = None) -> Any:
        if k is None:
            return default
        ti = self.d2i.get(k)
        if ti is None:
            return default
        row = self.arr[ti]
        row = row[row >= 0]
        if self.drop is not None:
            row = row[~self.drop[row]]
        return row.tolist() if len(row) else default


def _span(span: str) -> dict[str, Any]:
    if span in _W:
        return _W[span]
    d = _W["cache"] / f"pack_{span}"
    man = json.loads((d / "manifest.json").read_text())
    dates = pd.DatetimeIndex(np.load(d / "dates.npy"))
    syms = json.loads((d / "symbols.json").read_text())
    sid = {s: j for j, s in enumerate(syms)}
    a = {k: np.load(d / f"a_{k}.npy", mmap_mode="r") for k in man["a_keys"]}
    aux = {k: np.load(d / f"aux_{k}.npy", mmap_mode="r") for k in man["aux_keys"]}
    sg = np.load(d / "sg.npy", mmap_mode="r")
    sw = np.load(d / "sw.npy", mmap_mode="r")
    sg_map = {dates[i].normalize(): _Row(sg[i]) for i in range(len(dates))}
    from research_reframe.common.exec_v2 import is_bse_sym

    bse = np.array([is_bse_sym(s) for s in syms])
    st = pd.read_parquet(d / "state.parquet")
    _W[span] = dict(dates=dates, sid=sid, a=a, aux=aux, sg_map=sg_map, sw=sw, bse=bse, state=st, dir=d, sig={})
    return _W[span]


def _signals(span: str, source: str, ex_bse: bool) -> _LazySignals:
    S = _span(span)
    key = (source, ex_bse)
    if key not in S["sig"]:
        arr = np.load(S["dir"] / f"sig_{source}.npy", mmap_mode="r")
        S["sig"][key] = _LazySignals(arr, S["dates"], S["bse"] if ex_bse else None)
    return S["sig"][key]


def _init(cache_dir: str) -> None:
    _W["cache"] = Path(cache_dir)


def exposure_series(state: pd.DataFrame, ov: dict[str, Any]) -> pd.Series:
    """Exposure e_t known at close t (applied to signal date t => executed at t+1 open)."""
    var, thr, e_off = ov.get("state"), ov.get("thr"), float(ov.get("e_off", 1.0))
    if var is None:
        return pd.Series(1.0, index=state["date"])
    x = state[var].to_numpy()
    if var == "breadth_ma20" or var.endswith(("_ma60_ratio", "_dd20")):
        trig = x < thr
    elif var.endswith("_vol20"):
        trig = x > thr
    else:
        raise ValueError(var)
    trig = np.where(np.isfinite(x), trig, False)
    return pd.Series(np.where(trig, e_off, 1.0), index=state["date"])


def run_task(task: dict[str, Any]) -> dict[str, Any]:
    from research_reframe.common.exec_v2 import run_exec_v2_ledger
    from research_reframe.common.ledger import LoserExitPolicy
    from research_reframe.l7.concn.study_concn import CAPITAL_CNY, CFG_LOT_USER
    from research_reframe.l7.v1_converge.study_s0b import summarize_returns

    t0 = time.time()
    span = task["span"]
    S = _span(span)
    sig = _signals(span, task["source"], task.get("ex_bse", False))
    cfg = CFG_LOT_USER
    if task.get("lens") == "vwap5":
        cfg = replace(cfg, use_vwap5_fill=True)
    elif task.get("lens") == "nearlimit50":
        cfg = replace(cfg, near_limit_fill_prob=0.50)
    if task["exit"] == "lim3":
        cfg = replace(cfg, sell_limit_below_prev_close=0.03)
    M, H, q = int(task["M"]), int(task["H"]), float(task["q"])
    n_sub = min(5, H) if task["n5"] else 1
    ov = task.get("overlay") or {}
    e_t = exposure_series(S["state"], ov)
    cap_frac = ov.get("sector_cap")
    navs, tos, costs, df_dates = [], [], [], None
    stats_sum: dict[str, float] = {}
    for j in range(n_sub):
        m_sub = int(round(M / n_sub))
        pol = LoserExitPolicy(m=m_sub, h=H, exit_mode="percentile", exit_q=q, capital=CAPITAL_CNY / n_sub, lots=True)
        cfg_j = replace(cfg, phase_offset=(j * H) // n_sub) if n_sub > 1 else cfg
        kw: dict[str, Any] = {}
        if ov.get("state") is not None:
            kw["m_by_date"] = {pd.Timestamp(d): int(round(m_sub * e)) for d, e in e_t.items()}
        if cap_frac is not None:
            kw["group_by_date"] = {S["dates"][i].normalize(): _Row(S["sw"][i]) for i in range(len(S["dates"]))}
            kw["group_cap"] = max(1, int(np.floor(cap_frac * m_sub + 1e-9)))
        df, st = run_exec_v2_ledger((S["dates"], S["sid"], S["a"]), sig, S["sg_map"], pol, cfg=cfg_j, aux=S["aux"],
                                    max_allowed_date=MAX_DATE[span], **kw)
        assert st["max_identity"] < 1e-5
        for k in ("exposure_trims", "group_cap_skips", "blocked_buy", "blocked_sell", "trades"):
            stats_sum[k] = stats_sum.get(k, 0) + float(st.get(k, 0))
        df["d"] = pd.to_datetime(df["date"]).dt.date
        if df_dates is None:
            df_dates = df["d"].to_numpy()
        else:
            assert np.array_equal(df_dates, df["d"].to_numpy())
        navs.append(df["nav"].to_numpy(dtype=np.float64))
        tos.append(df["turnover_notional"].to_numpy(dtype=np.float64))
        costs.append(df["cost"].to_numpy(dtype=np.float64))
    if n_sub == 1:
        r_full = df["return_"].to_numpy(dtype=np.float64)
        nav = navs[0]
    else:
        nav = np.sum(navs, axis=0)
        prev = np.r_[CAPITAL_CNY, nav[:-1]]
        r_full = nav / prev - 1.0
    to = np.sum(tos, axis=0)
    fee_mult = float(task.get("fee_mult", 1.0))
    if fee_mult != 1.0:
        # first-order fee stress: extra (k-1) x the day's total cost (commission+stamp+spread+impact) / previous NAV
        prev_nav = np.r_[CAPITAL_CNY, nav[:-1]] if n_sub > 1 else np.r_[CAPITAL_CNY, navs[0][:-1]]
        r_full = r_full - (fee_mult - 1.0) * np.sum(costs, axis=0) / prev_nav
        nav = CAPITAL_CNY * np.cumprod(1.0 + r_full)
    keep = df_dates >= SCORE_START[span]
    d_k, r_k, nav_k, to_k = df_dates[keep], r_full[keep], nav[keep], to[keep]
    out: dict[str, Any] = {k: v for k, v in task.items() if k != "overlay"}
    out["overlay_id"] = ov.get("id", "none")
    pre = span[:4]
    for seg, a0, a1 in SEGMENTS[span]:
        m = (d_k >= a0) & (d_k <= a1)
        sm = summarize_returns(r_k[m], turnover_notional=to_k[m], nav_series=nav_k[m])
        for k in METRICS:
            out[f"{pre}_{seg}_{k}"] = sm.get(k)
    if span == "replication":
        m = ~((d_k >= EX_EP[0]) & (d_k <= EX_EP[1]))
        sm = summarize_returns(r_k[m])
        out["repl_exEP_log_growth_pct"], out["repl_exEP_mdd_pct"] = sm.get("log_growth_pct"), sm.get("mdd_pct")
    for k, v in stats_sum.items():
        out[f"st_{k}"] = v
    out["sec"] = round(time.time() - t0, 2)
    out["_returns"] = r_k.astype(np.float32)
    out["_dates"] = d_k
    try:
        import psutil

        out["worker_uss_gib"] = round(psutil.Process().memory_full_info().uss / 2**30, 3)
    except Exception:
        out["worker_uss_gib"] = None
    return out


D_SEED_BASE = 20261212
D_DRAWS = 250
D_CHUNK = 25


def _cell_seed(task: dict[str, Any], draw: int) -> int:
    ov = task.get("overlay") or {}
    tag = "|".join(str(task.get(k)) for k in ("source", "M", "H", "q", "n5", "exit")) + "|" + str(ov.get("id", "none"))
    h = int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16)
    return int(np.random.SeedSequence([D_SEED_BASE, h, 0 if task["span"] == "discovery" else 1, draw]).generate_state(1)[0])


def _book_runs(task: dict[str, Any], sig: Any, S: dict[str, Any], held: dict[int, set[int]] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Run the cell's book (all N5 sub-books) on `sig`; optionally record held symbols per day index. Returns (dates, r)."""
    from research_reframe.common.exec_v2 import run_exec_v2_ledger
    from research_reframe.common.ledger import LoserExitPolicy
    from research_reframe.l7.concn.study_concn import CAPITAL_CNY, CFG_LOT_USER

    span = task["span"]
    cfg = CFG_LOT_USER
    if task["exit"] == "lim3":
        cfg = replace(cfg, sell_limit_below_prev_close=0.03)
    M, H, q = int(task["M"]), int(task["H"]), float(task["q"])
    n_sub = min(5, H) if task["n5"] else 1
    ov = task.get("overlay") or {}
    e_t = exposure_series(S["state"], ov)
    navs, df_dates = [], None
    d2i = {d.normalize(): i for i, d in enumerate(S["dates"])}
    for j in range(n_sub):
        m_sub = int(round(M / n_sub))
        pol = LoserExitPolicy(m=m_sub, h=H, exit_mode="percentile", exit_q=q, capital=CAPITAL_CNY / n_sub, lots=True)
        cfg_j = replace(cfg, phase_offset=(j * H) // n_sub) if n_sub > 1 else cfg
        kw: dict[str, Any] = {}
        if ov.get("state") is not None:
            kw["m_by_date"] = {pd.Timestamp(d): int(round(m_sub * e)) for d, e in e_t.items()}
        if ov.get("sector_cap") is not None:
            kw["group_by_date"] = {S["dates"][i].normalize(): _Row(S["sw"][i]) for i in range(len(S["dates"]))}
            kw["group_cap"] = max(1, int(np.floor(ov["sector_cap"] * m_sub + 1e-9)))
        if held is not None:
            def _rec(ti: Any, pos: dict[int, Any], _a: Any, _aux: Any, _h: dict = held) -> list:
                i = ti if isinstance(ti, (int, np.integer)) else d2i.get(pd.Timestamp(ti).normalize())
                if i is not None:
                    _h.setdefault(int(i), set()).update(int(k) for k in pos.keys())
                return []
            kw["overlay_day_end_fn"] = _rec
        df, st = run_exec_v2_ledger((S["dates"], S["sid"], S["a"]), sig, S["sg_map"], pol, cfg=cfg_j, aux=S["aux"],
                                    max_allowed_date=MAX_DATE[span], **kw)
        assert st["max_identity"] < 1e-5
        d = pd.to_datetime(df["date"]).dt.date.to_numpy()
        if df_dates is None:
            df_dates = d
        navs.append(df["nav"].to_numpy(dtype=np.float64))
    nav = np.sum(navs, axis=0)
    r = nav / np.r_[CAPITAL_CNY, nav[:-1]] - 1.0
    return df_dates, r


def _d_metrics(d: np.ndarray, r: np.ndarray, span: str) -> dict[str, float]:
    from research_reframe.l7.v1_converge.study_s0b import summarize_returns

    keep = d >= SCORE_START[span]
    d, r = d[keep], r[keep]
    sm = summarize_returns(r)
    out = {"logg": sm.get("log_growth_pct"), "mdd": sm.get("mdd_pct"), "calmar": sm.get("calmar")}
    if span == "replication":
        m = ~((d >= EX_EP[0]) & (d <= EX_EP[1]))
        se = summarize_returns(r[m])
        out["exEP_logg"], out["exEP_mdd"] = se.get("log_growth_pct"), se.get("mdd_pct")
        g = np.expm1((out["exEP_logg"] or np.nan) / 100.0)
        out["exEP_calmar"] = g / max(abs(out["exEP_mdd"] or np.nan), 1e-6) * 100.0
    return out


def run_task_d(task: dict[str, Any]) -> dict[str, Any]:
    """Stage D: matched-random-M null for one cell (same M/H/q/N5/exit/overlay, canonical lens), draws [draw0, draw1).
    Twins: K=50 nearest eligible names in (PIT float-mcap pct, amt20 pct) to each name the REAL cell holds that day,
    3 layers, AR(1) rho=0.9 persistence (common.matched_null, as S0b). Returns one row per draw + the real cell metrics."""
    from research_reframe.common.matched_null import make_matched_random_signals, precompute_strata_plan

    t0 = time.time()
    span = task["span"]
    S = _span(span)
    ck = task_key(dict(task, draw0=None, draw1=None))
    cache = S.setdefault("dplan", {})
    if ck not in cache:
        held: dict[int, set[int]] = {}
        sig = _signals(span, task["source"], False)
        d_real, r_real = _book_runs(task, sig, S, held)
        if "pit_mcap" not in S:
            S["pit_mcap"] = np.load(S["dir"] / "pit_mcap.npy", mmap_mode="r")
        plan = precompute_strata_plan(S["dates"], sig, S["pit_mcap"], S["aux"]["amt20_causal"],
                                      {k: sorted(v) for k, v in held.items()}, k_nn=50, top_m=int(task["M"]))
        cache.clear()  # one cell per worker at a time (memory)
        cache[ck] = (plan, _d_metrics(d_real, r_real, span))
    plan, real = cache[ck]
    rows = []
    for b in range(int(task["draw0"]), int(task["draw1"])):
        seed = _cell_seed(task, b)
        try:
            sig_d = make_matched_random_signals(plan, len(S["sid"]), seed, ar1_rho=0.90, n_layers=3)
            arr = np.full((len(S["dates"]), max((len(v) for v in sig_d.values()), default=1)), -1, dtype=np.int32)
            d2i = {d: i for i, d in enumerate(S["dates"])}
            for ts, lst in sig_d.items():
                arr[d2i[ts], : len(lst)] = lst
            del sig_d
            d_b, r_b = _book_runs(task, _LazySignals(arr, S["dates"]), S)
            mb = _d_metrics(d_b, r_b, span)
            ok = True
        except AssertionError:
            mb, ok = {}, False
        rows.append({"draw": b, "seed": seed, "ok": ok, **{f"null_{k}": v for k, v in mb.items()}})
    ov = task.get("overlay") or {}
    base = {k: v for k, v in task.items() if k not in ("overlay",)}
    base["overlay_id"] = ov.get("id", "none")
    base.update({f"real_{k}": v for k, v in real.items()})
    return {**base, "draws": rows, "sec": round(time.time() - t0, 1)}


def grid_stage_d(cells: pd.DataFrame, n_top: int = 20) -> list[dict[str, Any]]:
    """Top-n cells of the V1 cell table (canonical, rank_worst) + each cell's no-overlay twin; both spans; B=250."""
    ovs = {o["id"]: o for o in v1_overlays() if o is not None}
    picked: dict[str, dict[str, Any]] = {}
    cells = cells[~cells["source"].isin(["BL_L1B_w000", "BL_L1B_w100"])]  # identity-check sources, not candidates
    for _, r in cells.head(n_top).iterrows():
        base = dict(source=r.source, M=int(r.M), H=int(r.H), q=float(r.q), n5=bool(r.n5), exit=r.exit, lens="canonical", ex_bse=False)
        for ov_id, role in ((r.overlay_id, "top"), ("none", "twin")):
            k = "|".join(str(base[x]) for x in ("source", "M", "H", "q", "n5", "exit")) + "|" + ov_id
            if k not in picked or role == "top":
                picked[k] = dict(base, overlay=ovs.get(ov_id), role=role if k not in picked else picked[k]["role"])
    tasks = []
    for t in picked.values():
        for span in ("discovery", "replication"):
            for d0 in range(0, D_DRAWS, D_CHUNK):
                tasks.append(dict(t, stage="D", span=span, draw0=d0, draw1=d0 + D_CHUNK))
    return tasks


def d_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per (cell, span): real metric, null median/p95, one-sided p = (1 + #null >= real) / (B_ok + 1)."""
    out = []
    keycols = ["source", "M", "H", "q", "n5", "exit", "overlay_id", "span"]
    for k, g in df.groupby(keycols, dropna=False):
        draws = pd.DataFrame([d for ds in g["draws"] for d in ds])
        ok = draws[draws["ok"]]
        rec = dict(zip(keycols, k))
        rec["role"] = g["role"].iloc[0]
        rec["B_ok"], rec["B_fail"] = int(len(ok)), int((~draws["ok"]).sum())
        for m in ("logg", "calmar", "mdd", "exEP_logg", "exEP_calmar"):
            if f"real_{m}" not in g or f"null_{m}" not in ok:
                continue
            real = float(g[f"real_{m}"].iloc[0])
            nv = ok[f"null_{m}"].astype(float).to_numpy()
            nv = nv[np.isfinite(nv)]
            rec[f"real_{m}"] = real
            rec[f"null_{m}_med"] = float(np.median(nv)) if len(nv) else np.nan
            rec[f"null_{m}_p95"] = float(np.quantile(nv, 0.95)) if len(nv) else np.nan
            better = nv >= real if m != "mdd" else nv >= real  # mdd is negative: higher (closer to 0) = better
            rec[f"p_{m}"] = (1 + int(better.sum())) / (len(nv) + 1) if len(nv) else np.nan
        out.append(rec)
    return pd.DataFrame(out)


def to_cell_table(w: pd.DataFrame) -> pd.DataFrame:
    """One row per (source, ledger cell, overlay): canonical metrics + suffixed variant columns (vwap5, nearlimit50,
    exbse). Ranks (rank_disc / rank_repl / rank_repl_exEP / rank_worst) are recomputed on canonical rows only."""
    cellcols = ["source", "M", "H", "q", "n5", "exit", "overlay_id"]
    can = w[(w["lens"] == "canonical") & (~w["ex_bse"].astype(bool))].copy()
    keep = [c for c in w.columns if c.startswith(("disc_", "repl_"))]
    for c in ("rank_disc", "rank_repl", "rank_repl_exEP", "rank_worst"):
        can.pop(c) if c in can else None
    can["rank_disc"] = can["disc_ALL_calmar"].rank(ascending=False, method="min")
    can["rank_repl"] = can["repl_ALL_calmar"].rank(ascending=False, method="min")
    can["rank_repl_exEP"] = can["repl_exEP_calmar"].rank(ascending=False, method="min")
    can["rank_worst"] = can[["rank_disc", "rank_repl", "rank_repl_exEP"]].max(axis=1)
    vcols = [c for c in keep if any(c.endswith(x) for x in ("ALL_log_growth_pct", "ALL_mdd_pct", "ALL_calmar"))] + \
        [c for c in keep if c.startswith("repl_exEP")] + [c for c in keep if c.endswith("_mdd_pct") and "_Y" in c]
    out = can[cellcols + keep + ["rank_disc", "rank_repl", "rank_repl_exEP", "rank_worst"]]
    for tag, sel in (("vwap5", (w["lens"] == "vwap5")), ("nl50", (w["lens"] == "nearlimit50")),
                     ("exbse", (w["lens"] == "canonical") & w["ex_bse"].astype(bool))):
        v = w[sel][cellcols + vcols].rename(columns={c: f"{c}__{tag}" for c in vcols})
        out = out.merge(v, on=cellcols, how="left")
    return out.sort_values(["rank_worst", "rank_disc"]).reset_index(drop=True)


# ----------------------------------------------------------------------------------------------- parent side
def grid_stage_a(sources: list[str]) -> list[dict[str, Any]]:
    tasks = []
    for span, src, M, H, q, n5, ex in itertools.product(
        ("discovery", "replication"), sources, (10, 20, 30, 50), (1, 3, 5, 10), (0.2, 0.3, 0.5), (False, True), ("expiry", "lim3")
    ):
        if n5 and H == 1:
            continue  # N5 degenerates to the plain book at H=1
        tasks.append(dict(stage="A", span=span, source=src, M=M, H=H, q=q, n5=n5, exit=ex, lens="canonical", ex_bse=False, overlay=None))
    return tasks


def overlay_grid() -> list[dict[str, Any]]:
    states = [("breadth_ma20", t) for t in (0.30, 0.40, 0.50)] + [("ew_dd20", t) for t in (-0.05, -0.08, -0.12)] \
        + [("ew_vol20", t) for t in (0.25, 0.35, 0.45)] + [("ew_ma60_ratio", t) for t in (1.0, 0.98)]
    out = []
    for cap in (None, 0.30, 0.20):
        out.append(dict(id=f"none|cap{cap}", state=None, sector_cap=cap))
        for (v, t), e in itertools.product(states, (0.5, 0.0)):
            out.append(dict(id=f"{v}<>{t}|e{e}|cap{cap}", state=v, thr=t, e_off=e, sector_cap=cap))
    return out


def index_overlay_grid() -> list[dict[str, Any]]:
    out = []
    for name in ("csi1000", "gz2000"):
        states = [(f"{name}_dd20", t) for t in (-0.05, -0.08, -0.12)] + [(f"{name}_vol20", t) for t in (0.25, 0.35, 0.45)]             + [(f"{name}_ma60_ratio", t) for t in (1.0, 0.98)]
        for (v, t), e in itertools.product(states, (0.5, 0.0)):
            out.append(dict(id=f"{v}<>{t}|e{e}|capNone", state=v, thr=t, e_off=e, sector_cap=None))
    return out


V1_SOURCES = ("L1_orig", "L_V1", "N_V1", "B_V1", "BL_L1B_w025", "BL_L1B_w050", "BL_L1B_w075")
V1_VARIANTS = (("canonical", False), ("vwap5", False), ("nearlimit50", False), ("canonical", True))  # every cell: 4 variants


def v1_overlays() -> list[dict[str, Any] | None]:
    """Architect 2026-12-12: breadth half-position + sector cap (thresholds 0.40/0.50 = the BCURVE plateau)."""
    out: list[dict[str, Any] | None] = []
    for cap in (None, 0.30):
        out.append(None if cap is None else dict(id=f"none|cap{cap}", state=None, sector_cap=cap))
        for thr in (0.40, 0.50):
            out.append(dict(id=f"breadth_ma20<>{thr}|e0.5|cap{cap}", state="breadth_ma20", thr=thr, e_off=0.5, sector_cap=cap))
    return out


def ledger_cells() -> list[dict[str, Any]]:
    cells = []
    for M, H, q, n5, ex in itertools.product((10, 20, 30, 50), (1, 3, 5, 10), (0.2, 0.3, 0.5), (False, True), ("expiry", "lim3")):
        if n5 and H == 1:
            continue
        cells.append(dict(M=M, H=H, q=q, n5=n5, exit=ex))
    return cells


def grid_stage_v1(sources: list[str]) -> list[dict[str, Any]]:
    tasks = []
    for src, cell, ov, (lens, exb), span in itertools.product(sources, ledger_cells(), v1_overlays(), V1_VARIANTS, ("discovery", "replication")):
        tasks.append(dict(stage="V1", span=span, source=src, lens=lens, ex_bse=exb, overlay=ov, **cell))
    # identity check: w=0 / w=1 blends vs their pure sources on the anchor cell (common-set restriction must be ~empty)
    for src in ("BL_L1B_w000", "BL_L1B_w100"):
        for span in ("discovery", "replication"):
            tasks.append(dict(stage="V1", span=span, source=src, lens="canonical", ex_bse=False, overlay=None, M=30, H=5, q=0.3, n5=False, exit="expiry"))
    return tasks


def task_key(t: dict[str, Any]) -> str:
    ov = t.get("overlay") or {}
    base = f"{t['span']}|" + "|".join(str(t.get(k)) for k in ("source", "M", "H", "q", "n5", "exit", "lens", "ex_bse")) + f"|{ov.get('id', 'none')}"
    if t.get("fee_mult", 1.0) not in (1.0, None):
        base += f"|fee{t['fee_mult']}"
    if "draw0" in t:
        base += f"|d{t['draw0']}-{t['draw1']}"
    return base


def combo_key(t: dict[str, Any]) -> str:
    return "|".join(str(t.get(k)) for k in ("source", "M", "H", "q", "n5", "exit", "lens", "ex_bse", "overlay_id")) + (
        f"|fee{t.get('fee_mult')}" if t.get("fee_mult", 1.0) not in (1.0, None) and not pd.isna(t.get("fee_mult", 1.0)) else "")


def run_pool(tasks: list[dict[str, Any]], pool: ProcessPoolExecutor, tag: str, *, fn: Any = None, batch: int = 0,
             stop_at: float | None = None) -> pd.DataFrame:
    """Run tasks on the persistent pool. With `batch > 0` the run is RESUMABLE: results are written every `batch` tasks to
    `RESULTS/parts_<tag>/part_NNNNN.parquet` (+ returns npz), tasks whose `task_key` is already in a part are skipped, and
    `stop_at` (epoch seconds) ends the run cleanly after the current batch (GPU-window piggy-back). Returns all rows so far."""
    fn = fn or run_task
    t0 = time.time()
    tasks = sorted(tasks, key=lambda t: (-int(t["n5"]), t["H"]))  # long tasks first
    if batch <= 0:
        rows, rets = [], {}
        for i, r in enumerate(pool.map(fn, tasks, chunksize=1)):
            key = f"{r['span']}|{combo_key(r)}"
            if "_returns" in r:
                rets[key] = (r.pop("_dates"), r.pop("_returns"))
            rows.append(r)
            if (i + 1) % 50 == 0:
                print(f"[{tag}] {i + 1}/{len(tasks)} done, {time.time() - t0:.0f}s", flush=True)
        df = pd.DataFrame(rows)
        if rets:
            np.savez_compressed(RESULTS / f"returns_{tag}.npz", **{k: v[1] for k, v in rets.items()})
        print(f"[{tag}] {len(tasks)} tasks in {time.time() - t0:.0f}s", flush=True)
        return df
    pdir = RESULTS / f"parts_{tag}"
    pdir.mkdir(parents=True, exist_ok=True)
    parts = sorted(pdir.glob("part_*.parquet"))
    done = set()
    for pp in parts:
        done.update(pd.read_parquet(pp, columns=["task_key"])["task_key"].tolist())
    todo = [t for t in tasks if task_key(t) not in done]
    print(f"[{tag}] resumable: {len(tasks)} tasks, {len(done)} keys done in {len(parts)} parts, {len(todo)} to run", flush=True)
    n_part = len(parts)
    for b0 in range(0, len(todo), batch):
        if stop_at is not None and time.time() >= stop_at:
            print(f"[{tag}] stop_at reached; {len(todo) - b0} tasks left for the next window", flush=True)
            break
        chunk = todo[b0 : b0 + batch]
        rows, rets = [], {}
        for t, r in zip(chunk, pool.map(fn, chunk, chunksize=1)):
            r["task_key"] = task_key(t)
            if "_returns" in r:
                rets[r["task_key"]] = r.pop("_returns")
                r.pop("_dates", None)
            rows.append(r)
        pd.DataFrame(rows).to_parquet(pdir / f"part_{n_part:05d}.parquet")
        if rets:
            np.savez_compressed(pdir / f"part_{n_part:05d}_returns.npz", **rets)
        n_part += 1
        print(f"[{tag}] {b0 + len(chunk)}/{len(todo)} done this run, {time.time() - t0:.0f}s", flush=True)
    parts = sorted(pdir.glob("part_*.parquet"))
    return pd.concat([pd.read_parquet(pp) for pp in parts], ignore_index=True) if parts else pd.DataFrame()


def to_wide(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["key"] = df.apply(combo_key, axis=1)
    keep_cols = [c for c in df.columns if c.startswith(("disc_", "repl_"))]
    if "fee_mult" not in df.columns:
        df["fee_mult"] = 1.0
    df["fee_mult"] = df["fee_mult"].fillna(1.0)
    base = ["key", "source", "M", "H", "q", "n5", "exit", "lens", "ex_bse", "overlay_id", "fee_mult"]
    d = df[df["span"] == "discovery"][base + [c for c in keep_cols if c.startswith("disc_")] + ["st_trades"]]
    r = df[df["span"] == "replication"][["key"] + [c for c in keep_cols if c.startswith("repl_")]]
    w = d.merge(r, on="key", how="outer")
    for c in ("disc_ALL_calmar", "repl_ALL_calmar", "disc_S1_log_growth_pct", "disc_S2_log_growth_pct", "disc_S3_log_growth_pct",
              "repl_Y2022_log_growth_pct", "repl_Y2023_log_growth_pct", "repl_Y2024_log_growth_pct"):
        if c not in w.columns:
            w[c] = np.nan
    w["rank_disc"] = w["disc_ALL_calmar"].rank(ascending=False, method="min")
    w["rank_repl"] = w["repl_ALL_calmar"].rank(ascending=False, method="min")
    if "repl_exEP_log_growth_pct" in w.columns:
        g = np.expm1(w["repl_exEP_log_growth_pct"] / 100.0)
        w["repl_exEP_calmar"] = g / w["repl_exEP_mdd_pct"].abs().clip(lower=1e-6) * 100.0
    else:
        w["repl_exEP_calmar"] = np.nan
    w["rank_repl_exEP"] = w["repl_exEP_calmar"].rank(ascending=False, method="min")
    # architect 2026-12-11: ranking also uses 2022-24 ex-2024-09..11, so the Sep-Nov 2024 rally cannot carry a combo
    w["rank_worst"] = w[["rank_disc", "rank_repl", "rank_repl_exEP"]].max(axis=1)
    w["disc_min_seg_logg"] = w[["disc_S1_log_growth_pct", "disc_S2_log_growth_pct", "disc_S3_log_growth_pct"]].min(axis=1)
    w["repl_min_year_logg"] = w[["repl_Y2022_log_growth_pct", "repl_Y2023_log_growth_pct", "repl_Y2024_log_growth_pct"]].min(axis=1)
    return w.sort_values(["rank_worst", "rank_disc"]).reset_index(drop=True)


def write_md(w: pd.DataFrame, path: Path, title: str, n: int = 40) -> None:
    cols = ["source", "M", "H", "q", "n5", "exit", "overlay_id", "disc_ALL_log_growth_pct", "disc_ALL_mdd_pct", "disc_ALL_calmar",
            "disc_S1_log_growth_pct", "disc_S2_log_growth_pct", "disc_S3_log_growth_pct", "repl_ALL_log_growth_pct", "repl_ALL_mdd_pct",
            "repl_ALL_calmar", "repl_Y2022_log_growth_pct", "repl_Y2023_log_growth_pct", "repl_Y2024_log_growth_pct",
            "repl_exEP_log_growth_pct", "repl_exEP_mdd_pct", "repl_exEP_calmar", "disc_ALL_annual_turnover", "rank_disc", "rank_repl",
            "rank_repl_exEP", "rank_worst"]
    cols = [c for c in cols if c in w.columns]
    lines = [f"# {title}", "", f"Generated {dt.datetime.now():%Y-%m-%d %H:%M}. Rows: {len(w)}. Sorted by worst of (discovery Calmar rank, 2022-24 Calmar rank, 2022-24 ex-2024-09..11 Calmar rank).",
             "Columns: LogG %/yr (S0b `summarize_returns`), MDD %, Calmar; S1/S2/S3 = 2013-04..15 / 16..18 / 19..21; exEP = 2022-24 excluding 2024-09..11.",
             "N005: securities_master pre-BSE rows excluded from all signals.", ""]
    lines.append(w.head(n)[cols].to_markdown(index=False, floatfmt=".2f"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def in_qmt_window() -> bool:
    now = dt.datetime.now()
    return now.weekday() < 5 and dt.time(15, 0) <= now.time() <= dt.time(16, 30)


def main(argv: list[str] | None = None) -> None:
    global RESULTS  # noqa: PLW0603
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="A")
    ap.add_argument("--sources", default="L1_orig,L_V1")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--cache-dir", type=Path, default=CACHE)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--top-ledger", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0, help="smoke: only first N tasks")
    ap.add_argument("--top-n", type=int, default=100, help="stage C: scoreboard rows to re-run under lenses / ex-BSE")
    ap.add_argument("--batch", type=int, default=0, help="resumable parts every N tasks (V1 / D default 200 / 20)")
    ap.add_argument("--stop-at", default=None, help="ISO local time: finish the current batch and exit (GPU-window piggy-back)")
    ap.add_argument("--d-top", type=int, default=20)
    a = ap.parse_args(argv)
    stop_at = dt.datetime.fromisoformat(a.stop_at).timestamp() if a.stop_at else None
    if in_qmt_window():
        raise SystemExit("trading-day 15:00-16:30 window: not starting a heavy job")
    RESULTS = a.out_dir or COMBO_DIR / "results"
    RESULTS.mkdir(parents=True, exist_ok=True)
    sources = a.sources.split(",")
    code_sha = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in (Path(__file__), COMBO_DIR / "pack.py", COMBO_DIR.parents[1] / "common" / "exec_v2.py")}
    import multiprocessing as mp
    import threading

    # system commit monitor (architect 2026-12-12): record the peak commit the pool adds, for the J008 worker-count gate
    from tools.ops.heavy_lock import free_commit_gib

    cm = {"base": free_commit_gib(), "min": free_commit_gib(), "stop": False}

    def _mon() -> None:
        while not cm["stop"]:
            try:
                cm["min"] = min(cm["min"], free_commit_gib())
            except Exception:
                pass
            time.sleep(1.0)

    threading.Thread(target=_mon, daemon=True).start()
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("spawn"), initializer=_init, initargs=(str(a.cache_dir),)) as pool:
        # anchor check (exact S0b reproduction) before any grid
        anc = pool.submit(run_task, dict(stage="anchor", span="discovery", source="L1_orig", M=30, H=5, q=0.3, n5=False, exit="expiry",
                                         lens="canonical", ex_bse=False, overlay=None)).result()
        got = {k: anc[f"disc_ALL_{k}"] for k in ANCHOR}
        print(f"[anchor] {got}", flush=True)
        assert got == ANCHOR, f"S0b anchor mismatch: {got} vs {ANCHOR}"
        fn, batch = run_task, a.batch
        if a.stage == "V1":
            tasks = grid_stage_v1([x for x in sources if x])
            batch = batch or 200
        elif a.stage == "D":
            cells = pd.read_parquet(RESULTS / "combo_stageV1_cells.parquet")
            tasks = grid_stage_d(cells, a.d_top)
            fn, batch = run_task_d, batch or 20
        elif a.stage == "A":
            tasks = grid_stage_a(sources)
        elif a.stage == "B":
            wa = pd.read_parquet(RESULTS / "combo_stageA.parquet")
            tasks = []
            for src in sources:
                top = wa[(wa["source"] == src)].head(a.top_ledger)
                for _, r in top.iterrows():
                    for ov in overlay_grid():
                        if ov["id"] == "none|capNone":
                            continue
                        for span in ("discovery", "replication"):
                            tasks.append(dict(stage="B", span=span, source=src, M=int(r.M), H=int(r.H), q=float(r.q), n5=bool(r.n5),
                                              exit=r.exit, lens="canonical", ex_bse=False, overlay=ov))
        elif a.stage == "C":
            # lenses (VWAP5 / NearLimit50) on both spans + ex-BSE (2022-24) for the overall top-N of the scoreboard
            wab = pd.read_parquet(RESULTS / "combo_stageABI.parquet").head(a.top_n)
            ovs = {o["id"]: o for o in overlay_grid() + index_overlay_grid()}
            ovs["none"] = None
            tasks = []
            for _, r in wab.iterrows():
                ov = ovs.get(r.overlay_id)
                base = dict(stage="C", source=r.source, M=int(r.M), H=int(r.H), q=float(r.q), n5=bool(r.n5), exit=r.exit, overlay=ov)
                for lens in ("vwap5", "nearlimit50"):
                    for span in ("discovery", "replication"):
                        tasks.append(dict(base, span=span, lens=lens, ex_bse=False))
                tasks.append(dict(base, span="replication", lens="canonical", ex_bse=True))
                tasks.append(dict(base, span="discovery", lens="canonical", ex_bse=True))
            for _, r in wab.head(20).iterrows():
                ov = ovs.get(r.overlay_id)
                for fm in (1.5, 2.0):
                    for span in ("discovery", "replication"):
                        tasks.append(dict(stage="C", source=r.source, M=int(r.M), H=int(r.H), q=float(r.q), n5=bool(r.n5), exit=r.exit,
                                          overlay=ov, span=span, lens="canonical", ex_bse=False, fee_mult=fm))
        elif a.stage == "BCURVE":
            wab = pd.read_parquet(RESULTS / "combo_stageABI.parquet")
            led = wab[wab.overlay_id.str.startswith("breadth")].drop_duplicates(["source", "M", "H", "q", "n5", "exit"]).head(a.top_ledger)
            tasks = []
            for _, r in led.iterrows():
                for thr in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60):
                    for e in (0.5, 0.0):
                        ov = dict(id=f"breadth_ma20<>{thr}|e{e}|capNone", state="breadth_ma20", thr=thr, e_off=e, sector_cap=None)
                        for span in ("discovery", "replication"):
                            tasks.append(dict(stage="BCURVE", span=span, source=r.source, M=int(r.M), H=int(r.H), q=float(r.q), n5=bool(r.n5),
                                              exit=r.exit, lens="canonical", ex_bse=False, overlay=ov))
        elif a.stage == "IDX":
            # R010 control: top ledger configs of A+B, all index-state arms (CSI1000 / GZ2000), same thresholds as EW
            wab = pd.read_parquet(RESULTS / "combo_stageAB.parquet")
            led = wab.drop_duplicates(["source", "M", "H", "q", "n5", "exit"]).head(a.top_ledger)
            tasks = []
            for _, r in led.iterrows():
                for ov in index_overlay_grid():
                    for span in ("discovery", "replication"):
                        tasks.append(dict(stage="IDX", span=span, source=r.source, M=int(r.M), H=int(r.H), q=float(r.q), n5=bool(r.n5),
                                          exit=r.exit, lens="canonical", ex_bse=False, overlay=ov))
        else:
            raise SystemExit(f"stage {a.stage} not implemented yet")
        if a.limit:
            tasks = tasks[: a.limit]
        print(f"[combo] stage {a.stage}: {len(tasks)} tasks on {a.workers} workers", flush=True)
        df = run_pool(tasks, pool, f"stage{a.stage}", fn=fn, batch=batch, stop_at=stop_at)
        pids = [p.pid for p in pool._processes.values()]  # noqa: SLF001
    import psutil

    alive = [p for p in pids if psutil.pid_exists(p)]
    cm["stop"] = True
    commit = {"free_commit_at_start_gib": round(cm["base"], 2), "free_commit_min_gib": round(cm["min"], 2),
              "commit_peak_added_gib": round(cm["base"] - cm["min"], 2), "workers": a.workers}
    print(f"[combo] commit: {commit}", flush=True)
    (RESULTS / f"combo_stage{a.stage}_commit.json").write_text(json.dumps(commit, indent=1), encoding="utf-8")
    complete = batch <= 0 or len(df) >= len(tasks)
    if not complete:
        print(f"[combo] stage {a.stage}: {len(df)}/{len(tasks)} tasks done; re-run the same command to resume", flush=True)
        return
    if a.stage == "D":
        df.drop(columns=["draws"]).to_parquet(RESULTS / "combo_stageD_cells_long.parquet")
        pd.DataFrame([dict(task_key=k, **d) for k, ds in zip(df["task_key"], df["draws"]) for d in ds]).to_parquet(RESULTS / "combo_stageD_draws.parquet")
        w = d_summary(df)
        w.to_parquet(RESULTS / "combo_stageD.parquet")
        (RESULTS / "COMBO_STAGED.md").write_text("# COMBO stage D: matched-random null\n\n" + w.to_markdown(index=False, floatfmt=".3f") + "\n", encoding="utf-8")
    else:
        df.to_parquet(RESULTS / f"combo_stage{a.stage}_long.parquet")
        w = to_wide(df)
        w.to_parquet(RESULTS / f"combo_stage{a.stage}.parquet")
        if a.stage == "V1":
            cells = to_cell_table(w)
            cells.to_parquet(RESULTS / "combo_stageV1_cells.parquet")
            write_md(cells, RESULTS / "COMBO_STAGEV1.md", "COMBO V1 scoreboard (canonical ranks; lens / ex-BSE columns in parquet)")
        else:
            write_md(w, RESULTS / f"COMBO_STAGE{a.stage}.md", f"COMBO stage {a.stage} scoreboard")
    meta = {"stage": a.stage, "n_tasks": len(df), "sources": sources, "code_sha16": code_sha, "anchor": got,
            "worker_uss_gib_max": float(df["worker_uss_gib"].max()) if "worker_uss_gib" in df else None,
            "sec_sum": float(df["sec"].sum()), "leftover_worker_pids": alive, "n_grid_tasks": len(tasks)}
    (RESULTS / f"combo_stage{a.stage}_meta.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    from research_reframe.common.logging import log_attempt

    log_attempt("COMBO", {"experiment_id": "COMBO_" + a.stage, "window": "disc 2013-04..2021-12 + repl 2022..2024",
                          "n_tasks": len(df), "code_sha16": code_sha, "n005_rule": "pre_bse excluded",
                          "out": str(RESULTS / f"combo_stage{a.stage}.parquet")}, experiment="COMBO", kind="look")
    print(f"[combo] done; leftover worker pids alive: {alive}", flush=True)


if __name__ == "__main__":
    # machine-wide heavy-job lock + commit gate (tools/ops/heavy_lock.py, rule 2026-12-11)
    from tools.ops.heavy_lock import heavy_job

    with heavy_job("COMBO_runner", session=os.environ.get("QUANT_SESSION"), job=os.environ.get("QUANT_JOB")):
        main()
