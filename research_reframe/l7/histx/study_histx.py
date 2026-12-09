"""Portable Cloud-CPU runner for L7 HISTX (I061 Z哥 Exit Overlay + I057 Universe Filters).

Authoritative spec: `research_reframe/l7_design/L7_HISTX_SYNTHESIS_v0.2.md`
Pre-registration: `research_reframe/l7/histx/PREREG_HISTX.md`
Execution baseline: Canonical `EXEC_v2` (`research_reframe/common/exec_v2.py`) + `VWAP5` + CRN `NearLimit50`.

Portability & safety guarantees:
- ZERO hardcoded Windows drive paths; every input resolves through `common/paths.py` (`QUANT_DATA_ROOT`).
- Thread caps read from env vars (`HISTX_THREADS`, `POLARS_MAX_THREADS`, default `6`).
- NEVER loads `x_raw_2011_2021.npy`.
- Hard date caps asserted on every loaded frame (`<= 2021-12-31` discovery, `<= 2024-12-31` replication).
- `--profile-base-only` runs 1 full 2013-2021 base book and prints ONLY runtime & peak RSS (zero returns viewed).
- Full study checkpoints every stage and every 50-draw placebo chunk to `--output-dir`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import json
import math
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

# Configure CPU thread caps strictly from env vars BEFORE numeric imports
_DEFAULT_THREADS = os.environ.get("HISTX_THREADS", "6")
os.environ.setdefault("POLARS_MAX_THREADS", _DEFAULT_THREADS)
os.environ.setdefault("OMP_NUM_THREADS", _DEFAULT_THREADS)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_MAX_THREADS", "1")

import numpy as np
import pandas as pd
import psutil

from research_reframe.common.config import EX_EPISODE_END, EX_EPISODE_START
from research_reframe.common.exec_v2 import (
    EXEC_V2_DEFAULT,
    EXEC_V2_NEARLIMIT50,
    EXEC_V2_VWAP5,
    ExecV2Config,
    is_bse_sym,
    run_exec_v2_ledger,
)
from research_reframe.common.ledger import LoserExitPolicy
from research_reframe.common.report import TRADING_DAYS_PER_YEAR_CN
from research_reframe.common.stats import holm_adjust
from research_reframe.l7.histx.data_histx import (
    HIST_MAX_DATE,
    HIST_SCORE_START,
    REP_MAX_DATE,
    build_span_benchmarks,
    load_histx_span,
    resolve_histx_paths,
)
from research_reframe.l7.histx.overlays import (
    build_liquidity_floor_mask,
    build_price_floor_mask,
    compute_p1_trade_level_coprimary,
    compute_size_vol_adjusted_alpha,
    estimate_blinded_mde80,
    fit_markov_mask_params,
    make_p1_placebo_day_end_fn,
    make_p1a_1455_hooks,
    make_p1a_hooks,
    make_p1a_intraday_hooks,
    make_p1ab_combined_hooks,
    make_p1b_hooks,
    paired_daily_logret_test,
    simulate_persistent_markov_mask,
    summarize_nav_curve,
)
from research_reframe.l7.rearview.stats_utils import romano_wolf_stepdown_stationary

PROTOCOL_SENTENCE: str = (
    "2022–2024 is used as a development set, but 44 prior results on this period were visible "
    "to the architect, so it is not a blind validation of those earlier conclusions."
)
SEED_HISTX: int = 2026120861
POLICY_STDB: LoserExitPolicy = LoserExitPolicy(m=100, h=5, exit_mode="percentile", exit_q=0.30, capital=1e6)
POLICY_COSTFREE: LoserExitPolicy = replace(POLICY_STDB, costfree=True)
LIQBAL_CAPS: tuple[int, int, int] = (33, 33, 34)


def _rss_gib() -> float:
    p = psutil.Process(os.getpid())
    tot = p.memory_info().rss
    for ch in p.children(recursive=True):
        try:
            tot += ch.memory_info().rss
        except Exception:
            pass
    return tot / float(1 << 30)


def _resolve_score_start(span_data: dict[str, Any], cli_score_start: str | None) -> dt.date:
    if span_data["span"] == "replication":
        return dt.date(2022, 1, 4)
    if cli_score_start:
        return dt.date.fromisoformat(cli_score_start)
    # If predictions include 2012-10 warm-up, score from 2013-01-04; otherwise burn-in ~60 trading days (2013-Q1 -> 2013-04-01)
    if span_data["pred_min_date"] <= dt.date(2012, 10, 15):
        return HIST_SCORE_START
    return dt.date(2013, 4, 1)


def _filter_signals_ex_bse(signals: dict[pd.Timestamp, list[int]], sid: dict[str, int]) -> dict[pd.Timestamp, list[int]]:
    bse_ids = {idx for s, idx in sid.items() if is_bse_sym(s)}
    if not bse_ids:
        return signals
    return {ts: [s for s in lst if s not in bse_ids] for ts, lst in signals.items()}


def _run_spec_on_span(
    span_data: dict[str, Any],
    spec_name: str,
    *,
    lens_cfg: ExecV2Config = EXEC_V2_DEFAULT,
    tercile_caps: tuple[int, int, int] | None = None,
    costfree: bool = False,
    ex_bse: bool = False,
    record_positions: bool = False,
    overlay_start_date: dt.date | None = None,
    record_trigger_cells: dict[int, dict[tuple[int, int], int]] | None = None,
    shuffled_rel_dist_map: dict[tuple[int, int], float] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute one named HISTX spec on `span_data` under canonical EXEC_v2."""
    prepared = span_data["prepared"]
    _, sid, arrays = prepared
    aux = span_data["aux"]
    sigs = _filter_signals_ex_bse(span_data["signals"], sid) if ex_bse else span_data["signals"]
    sg_map = span_data["sg_map"]
    pol = POLICY_COSTFREE if costfree else POLICY_STDB
    max_d = span_data["max_date"]

    cfg = replace(lens_cfg, tercile_caps=tercile_caps, record_positions=record_positions)
    ov_init = ov_exit = ov_intra = buy_mask = None

    if spec_name == "BASE":
        pass
    elif spec_name == "P1a":
        cfg = replace(cfg, overlay_cooldown_days=5)
        ov_init, ov_exit = make_p1a_hooks(record_trigger_cells=record_trigger_cells)
    elif spec_name == "P1a_TimeShuffle":
        cfg = replace(cfg, overlay_cooldown_days=5)
        ov_init, ov_exit = make_p1a_hooks(shuffled_rel_dist_map=shuffled_rel_dist_map, occ_counter={})
    elif spec_name == "P1b":
        cfg = replace(cfg, overlay_cooldown_days=5)
        ov_init, ov_exit = make_p1b_hooks(m_days=3, record_trigger_cells=record_trigger_cells)
    elif spec_name == "P2":
        cfg = replace(cfg, entry_only_exclusions=True)
        buy_mask = build_price_floor_mask(arrays, 2.0)
    elif spec_name == "P3":
        cfg = replace(cfg, entry_only_exclusions=True)
        buy_mask = build_liquidity_floor_mask(aux, quintile=False)
    # §3 Secondary specs
    elif spec_name == "S01_P1ab":
        cfg = replace(cfg, overlay_cooldown_days=5)
        ov_init, ov_exit = make_p1ab_combined_hooks(m_days=3)
    elif spec_name == "S02_P1a_Intraday":
        cfg = replace(cfg, overlay_cooldown_days=5)
        ov_init, ov_intra = make_p1a_intraday_hooks()
    elif spec_name == "S03_FixedStop3pct_Ctrl":
        cfg = replace(cfg, overlay_cooldown_days=5)
        ov_init, ov_exit = make_p1a_hooks(fixed_stop_pct=0.03)
    elif spec_name == "S04_WikiEntryLow98":
        cfg = replace(cfg, overlay_cooldown_days=5)
        ov_init, ov_exit = make_p1a_hooks(wiki_entry_candle_mult=0.98)
    elif spec_name == "S05_P1b_m2":
        cfg = replace(cfg, overlay_cooldown_days=5)
        ov_init, ov_exit = make_p1b_hooks(m_days=2)
    elif spec_name == "S06_P1b_m4":
        cfg = replace(cfg, overlay_cooldown_days=5)
        ov_init, ov_exit = make_p1b_hooks(m_days=4)
    elif spec_name == "S07_P1a_BE0":
        cfg = replace(cfg, overlay_cooldown_days=5)
        ov_init, ov_exit = make_p1a_hooks(breakeven_a=0.0)
    elif spec_name == "S08_P1a_BE05R":
        cfg = replace(cfg, overlay_cooldown_days=5)
        ov_init, ov_exit = make_p1a_hooks(breakeven_a=0.5)
    elif spec_name == "S09_P1a_BE10R":
        cfg = replace(cfg, overlay_cooldown_days=5)
        ov_init, ov_exit = make_p1a_hooks(breakeven_a=1.0)
    elif spec_name == "S10_P1a_1455VWAP":
        cfg = replace(cfg, overlay_cooldown_days=5)
        ov_init, ov_intra = make_p1a_1455_hooks()
    elif spec_name == "S11a_P1a_B1Only":
        cfg = replace(cfg, overlay_cooldown_days=5)
        ov_init, ov_exit = make_p1a_hooks(b1_filter=1)
    elif spec_name == "S11b_P1a_NonB1":
        cfg = replace(cfg, overlay_cooldown_days=5)
        ov_init, ov_exit = make_p1a_hooks(b1_filter=0)
    elif spec_name == "S11c_P1b_B1Only":
        cfg = replace(cfg, overlay_cooldown_days=5)
        ov_init, ov_exit = make_p1b_hooks(m_days=3, b1_filter=1)
    elif spec_name == "S11d_P1b_NonB1":
        cfg = replace(cfg, overlay_cooldown_days=5)
        ov_init, ov_exit = make_p1b_hooks(m_days=3, b1_filter=0)
    elif spec_name == "S12_F1_1p5RMB":
        cfg = replace(cfg, entry_only_exclusions=True)
        buy_mask = build_price_floor_mask(arrays, 1.5)
    elif spec_name == "S13_F1_3p0RMB":
        cfg = replace(cfg, entry_only_exclusions=True)
        buy_mask = build_price_floor_mask(arrays, 3.0)
    elif spec_name == "S14_F2_Quintile":
        cfg = replace(cfg, entry_only_exclusions=True)
        buy_mask = build_liquidity_floor_mask(aux, quintile=True)
    elif spec_name == "S15_F1_Plus_F2":
        cfg = replace(cfg, entry_only_exclusions=True)
        buy_mask = np.maximum(build_price_floor_mask(arrays, 2.0), build_liquidity_floor_mask(aux, quintile=False))
    elif spec_name == "S16_F1_Plus_P1a":
        cfg = replace(cfg, entry_only_exclusions=True, overlay_cooldown_days=5)
        buy_mask = build_price_floor_mask(arrays, 2.0)
        ov_init, ov_exit = make_p1a_hooks()
    else:
        raise ValueError(f"Unknown HISTX spec: {spec_name!r}")

    return run_exec_v2_ledger(
        prepared,
        sigs,
        sg_map,
        pol,
        cfg=cfg,
        aux=aux,
        max_allowed_date=max_d,
        overlay_init_fn=ov_init,
        overlay_exit_fn=ov_exit,
        overlay_intraday_fn=ov_intra,
        overlay_start_date=overlay_start_date,
        buy_exclude_mask=buy_mask,
    )


def _extract_scored_slice(df: pd.DataFrame, score_start: dt.date) -> tuple[list[dt.date], np.ndarray]:
    dts = pd.to_datetime(df["date"]).dt.date.tolist()
    rets = df["return_"].to_numpy(dtype=np.float64)
    m = np.array([d >= score_start for d in dts], dtype=bool)
    return [d for d, k in zip(dts, m) if k], rets[m]


def run_profile_base_only(paths: dict[str, Path], out_dir: Path, cli_score_start: str | None) -> dict[str, Any]:
    """§6 Step 2: Profile ONE full 2013-2021 base book run. Reports ONLY runtime & memory; ZERO returns viewed."""
    t0 = time.perf_counter()
    rss0 = _rss_gib()
    span_disc = load_histx_span("discovery", paths, include_secondaries_aux=False)
    t_load = time.perf_counter() - t0
    rss_after_load = _rss_gib()

    t1 = time.perf_counter()
    df_base, st_base = _run_spec_on_span(span_disc, "BASE", lens_cfg=EXEC_V2_DEFAULT, record_positions=False)
    t_ledger = time.perf_counter() - t1
    rss_peak = max(rss_after_load, _rss_gib())

    # Structural coverage counts only (NO returns, NO nav, NO mdd, NO log-growth!)
    dates, sid, arrays = span_disc["prepared"]
    sub2_mask = build_price_floor_mask(arrays, 2.0).astype(bool)
    sub2_by_yr: dict[str, int] = {}
    for yr in range(2013, 2022):
        ym = np.array([d.year == yr for d in dates], dtype=bool)
        sub2_by_yr[str(yr)] = int(sub2_mask[ym].sum())

    prof = {
        "mode": "profile_base_only_NO_RETURNS_VIEWED",
        "span": "2013-2021",
        "pred_min_date": str(span_disc["pred_min_date"]),
        "pred_max_date": str(span_disc["pred_max_date"]),
        "resolved_score_start": str(_resolve_score_start(span_disc, cli_score_start)),
        "panel_dates_loaded": int(len(dates)),
        "panel_symbols": int(len(sid)),
        "ledger_days": int(len(df_base)),
        "load_sec": round(t_load, 2),
        "ledger_sec": round(t_ledger, 2),
        "total_sec": round(t_load + t_ledger, 2),
        "rss_start_gib": round(rss0, 3),
        "rss_after_load_gib": round(rss_after_load, 3),
        "rss_peak_gib": round(rss_peak, 3),
        "max_nav_identity_err": float(st_base["max_identity"]),
        "stale_positions_count": int(st_base["stale_positions"]),
        "trades_count": int(st_base["trades"]),
        "sub2_stock_days_by_year": sub2_by_yr,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "profile_base_only.json").write_text(json.dumps(prof, indent=2), encoding="utf-8")
    print(json.dumps(prof, indent=2), flush=True)
    return prof


# ---------------------------------------------------------------------------
# Cloud CPU Placebo Worker Helpers (fork-shared globals on Linux, clean on Windows)
# ---------------------------------------------------------------------------

_G_CTX: dict[str, Any] = {}


def _worker_p1_placebo(args: tuple[str, int, bool, list[int]]) -> list[tuple[int, float, float, np.ndarray]]:
    name, cooldown, losers_only, seeds = args
    ctx = _G_CTX
    trig_cells = ctx["trigger_cells"][name]
    score_start = ctx["score_start"]
    base_rets = ctx["base_rets"]
    cfg = replace(EXEC_V2_DEFAULT, overlay_cooldown_days=cooldown)
    out = []
    for sd in seeds:
        fn_end = make_p1_placebo_day_end_fn(trig_cells, seed=sd, losers_only=losers_only)
        df_p, _ = run_exec_v2_ledger(
            ctx["prepared"], ctx["signals"], ctx["sg_map"], POLICY_STDB,
            cfg=cfg, aux=ctx["aux"], max_allowed_date=HIST_MAX_DATE,
            overlay_day_end_fn=fn_end, overlay_start_date=ctx["overlay_start"],
        )
        dts, r_p = _extract_scored_slice(df_p, score_start)
        diff = np.log1p(r_p) - np.log1p(base_rets)
        d_pp = float(np.mean(diff) * TRADING_DAYS_PER_YEAR_CN * 100.0)
        s_p = summarize_nav_curve(dts, r_p)
        out.append((sd, d_pp, float(s_p.get("mdd_pct", float("nan"))), diff.astype(np.float32)))
    return out


def _worker_markov_placebo(args: tuple[str, list[int]]) -> list[tuple[int, float, float, np.ndarray]]:
    name, seeds = args
    ctx = _G_CTX
    m_params = ctx["markov_params"][name]
    score_start = ctx["score_start"]
    base_rets = ctx["base_rets"]
    cfg = replace(EXEC_V2_DEFAULT, entry_only_exclusions=True)
    out = []
    for sd in seeds:
        mask_p = simulate_persistent_markov_mask(m_params, ctx["aux"], seed=sd)
        df_p, _ = run_exec_v2_ledger(
            ctx["prepared"], ctx["signals"], ctx["sg_map"], POLICY_STDB,
            cfg=cfg, aux=ctx["aux"], max_allowed_date=HIST_MAX_DATE,
            buy_exclude_mask=mask_p,
        )
        dts, r_p = _extract_scored_slice(df_p, score_start)
        diff = np.log1p(r_p) - np.log1p(base_rets)
        d_pp = float(np.mean(diff) * TRADING_DAYS_PER_YEAR_CN * 100.0)
        s_p = summarize_nav_curve(dts, r_p)
        out.append((sd, d_pp, float(s_p.get("mdd_pct", float("nan"))), diff.astype(np.float32)))
    return out


def parse_placebo_block(spec: str) -> tuple[int, int]:
    """Parse 0-based `i/N` shard specification (`0 <= i < N`, `N >= 1`)."""
    parts = spec.strip().split("/")
    if len(parts) != 2:
        raise ValueError(f"Invalid --placebo-block {spec!r}; expected 'i/N' (0-based, e.g. '0/4')")
    idx, total = int(parts[0]), int(parts[1])
    if total < 1 or idx < 0 or idx >= total:
        raise ValueError(f"Invalid --placebo-block {spec!r}; require 0 <= i < N and N >= 1")
    return idx, total


def placebo_block_draw_indices(n_draws: int, block_idx: int, n_blocks: int) -> list[int]:
    """Contiguous disjoint partition of `0..n_draws-1` into `n_blocks` blocks."""
    lo = (block_idx * n_draws) // n_blocks
    hi = ((block_idx + 1) * n_draws) // n_blocks
    return list(range(lo, hi))


def _run_placebo_family_checkpointed(
    ckpt_path: Path,
    n_draws: int,
    seed_base: int,
    worker_fn: Any,
    task_prefix: tuple[Any, ...],
    workers: int,
    *,
    draw_indices: list[int] | None = None,
    block_meta: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Run placebo draws for `draw_indices` (default `0..n_draws-1`) seeded strictly per draw index
    (`seed = seed_base + draw_idx`), with 50-draw disk checkpointing and deterministic `k < 100`
    `sample_diffs` ordering so sharded blocks merge bit-identically to an unsharded run."""
    target_indices = list(range(n_draws)) if draw_indices is None else [int(k) for k in draw_indices]
    done: dict[int, tuple[float, float]] = {}
    sample_diffs_by_k: dict[int, np.ndarray] = {}
    if ckpt_path.exists():
        saved = json.loads(ckpt_path.read_text(encoding="utf-8"))
        for r in saved.get("draws", []):
            done[int(r["seed"])] = (float(r["delta_logg_pp"]), float(r["mdd_pct"]))
        if ckpt_path.with_suffix(".npz").exists():
            npz = np.load(ckpt_path.with_suffix(".npz"))
            for key in npz.files:
                if key.startswith("k"):
                    sample_diffs_by_k[int(key[1:])] = npz[key]
                elif key.startswith("d"):
                    sample_diffs_by_k[int(key[1:])] = npz[key]

    target_seeds = [seed_base + k for k in target_indices]
    todo = [sd for sd in target_seeds if sd not in done]
    chunk_sz = 50
    for c0 in range(0, len(todo), chunk_sz):
        batch = todo[c0 : c0 + chunk_sz]
        if workers <= 1 or len(batch) <= 4 or os.name != "posix":
            res = worker_fn((*task_prefix, batch))
        else:
            sub = [batch[k::workers] for k in range(workers) if batch[k::workers]]
            res = []
            mp_ctx = multiprocessing.get_context("fork")
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as ex:
                for part in ex.map(worker_fn, [(*task_prefix, ch) for ch in sub]):
                    res.extend(part)
        for sd, d_pp, mdd_p, diff_v in res:
            sd_i = int(sd)
            k_i = sd_i - seed_base
            done[sd_i] = (float(d_pp), float(mdd_p))
            if 0 <= k_i < 100:
                sample_diffs_by_k[k_i] = diff_v
        # Checkpoint after every 50 draws (full float64 precision for exact bit-identity on merge)
        rows = [
            {"draw_idx": sd - seed_base, "seed": sd, "delta_logg_pp": float(done[sd][0]), "mdd_pct": float(done[sd][1])}
            for sd in sorted(done)
        ]
        payload: dict[str, Any] = {
            "n_draws_total": int(n_draws),
            "seed_base": int(seed_base),
            "n_done": len(rows),
            "draws": rows,
        }
        if block_meta is not None:
            payload["block"] = [int(block_meta[0]), int(block_meta[1])]
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        ckpt_path.write_text(json.dumps(payload), encoding="utf-8")
        if sample_diffs_by_k:
            np.savez_compressed(
                ckpt_path.with_suffix(".npz"),
                **{f"k{k:03d}": sample_diffs_by_k[k] for k in sorted(sample_diffs_by_k)},
            )
        print(
            f"    [Placebo {ckpt_path.stem}] {len(done)}/{len(target_seeds)} draws checkpointed (RSS={_rss_gib():.2f} GiB)",
            flush=True,
        )

    vals = np.array([done[sd][0] for sd in target_seeds], dtype=np.float64)
    ordered_diffs = [sample_diffs_by_k[k] for k in sorted(sample_diffs_by_k)]
    return {"n_draws": len(target_seeds), "delta_logg_draws": vals, "sample_diffs": ordered_diffs}


def merge_placebo_family_ckpts(
    output_dir: Path,
    family_name: str,
    n_draws: int,
    seed_base: int,
    shard_dirs: Sequence[Path] = (),
) -> dict[str, Any]:
    """Merge all block or unsharded placebo checkpoints for `family_name` across `output_dir`
    (including `_kaggle/**/placebo_ckpts/`) and `shard_dirs`, asserting complete `0..n_draws-1` coverage."""
    roots = [output_dir, *[Path(d) for d in shard_dirs]]
    cand_files: list[Path] = []
    seen: set[Path] = set()
    patterns = (f"placebo_{family_name}_b*of*.json", f"placebo_{family_name}.json")
    for r in roots:
        if not r.exists():
            continue
        for pat in patterns:
            for p in sorted(r.rglob(pat)):
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    cand_files.append(p)

    done: dict[int, tuple[float, float]] = {}
    diffs_by_k: dict[int, np.ndarray] = {}
    for fp in cand_files:
        saved = json.loads(fp.read_text(encoding="utf-8"))
        for r in saved.get("draws", []):
            sd = int(r["seed"])
            done[sd] = (float(r["delta_logg_pp"]), float(r["mdd_pct"]))
        npz_p = fp.with_suffix(".npz")
        if npz_p.exists():
            npz = np.load(npz_p)
            for key in npz.files:
                if key.startswith(("k", "d")):
                    diffs_by_k[int(key[1:])] = npz[key]

    all_seeds = [seed_base + k for k in range(n_draws)]
    missing = [k for k, sd in enumerate(all_seeds) if sd not in done]
    if missing:
        raise FileNotFoundError(
            f"[HISTX merge {family_name}] Missing {len(missing)}/{n_draws} placebo draws "
            f"(first 10 indices: {missing[:10]}) under {output_dir}"
        )
    vals = np.array([done[sd][0] for sd in all_seeds], dtype=np.float64)
    sample_diffs = [diffs_by_k[k] for k in range(min(100, n_draws)) if k in diffs_by_k]
    return {"n_draws": n_draws, "delta_logg_draws": vals, "sample_diffs": sample_diffs}


PLACEBO_FAMILIES: tuple[tuple[str, str, int], ...] = (
    ("P1a", "p1_matched", 10000),
    ("P1a_loser", "p1_loser", 20000),
    ("P1b", "p1_matched", 30000),
    ("P1b_loser", "p1_loser", 40000),
    ("P2", "markov", 50000),
    ("P3", "markov", 60000),
)


def _find_json_under(output_dir: Path, filename: str, shard_dirs: Sequence[Path] = ()) -> Path | None:
    roots = [output_dir, *[Path(d) for d in shard_dirs]]
    for r in roots:
        p = r / filename
        if p.exists():
            return p
        for cand in sorted(r.rglob(filename)):
            if cand.is_file():
                return cand
    return None


def _summarize_base_book_slice(
    df: pd.DataFrame,
    mask: np.ndarray,
    *,
    initial_cash: float = 1_000_000.0,
) -> dict[str, Any]:
    """Summarize Base book LogG, MDD, Calmar, Sharpe, and annualized turnover over boolean `mask`."""
    dts = pd.to_datetime(df["date"]).dt.date.tolist()
    rets = df["return_"].to_numpy(dtype=np.float64)
    prev_navs = df["nav"].shift(1, fill_value=float(initial_cash)).to_numpy(dtype=np.float64)
    daily_to = 0.5 * df["turnover_notional"].to_numpy(dtype=np.float64) / np.maximum(prev_navs, 1e-9)
    sub_dts = [d for d, k in zip(dts, mask) if k]
    sub_rets = rets[mask]
    summ = summarize_nav_curve(sub_dts, sub_rets)
    if len(sub_rets) >= 5:
        summ["annual_turnover"] = round(float(daily_to[mask].mean() * TRADING_DAYS_PER_YEAR_CN), 3)
    else:
        summ["annual_turnover"] = None
    return summ


def _summarize_bm_slice(
    dates: list[dt.date],
    series: pd.Series,
    mask: np.ndarray,
    *,
    require_full: bool = False,
) -> dict[str, Any]:
    """Summarize benchmark series over `mask` WITHOUT zero-filling missing days."""
    vals = series.to_numpy(dtype=np.float64)[mask]
    sub_dts = [d for d, k in zip(dates, mask) if k]
    valid = np.isfinite(vals)
    n_tot = int(len(vals))
    n_val = int(valid.sum())
    if n_val < 5:
        return {"available": False, "n_days": n_tot, "valid_days": n_val}
    if require_full and n_val < max(n_tot - 2, int(0.99 * n_tot)):
        first_valid = str(sub_dts[int(np.argmax(valid))])
        return {"available": False, "n_days": n_tot, "valid_days": n_val, "valid_start": first_valid}
    v_dts = [d for d, ok in zip(sub_dts, valid) if ok]
    summ = summarize_nav_curve(v_dts, vals[valid])
    summ["available"] = True
    summ["valid_days"] = n_val
    summ["total_days"] = n_tot
    if n_val < max(n_tot - 2, int(0.99 * n_tot)):
        summ["partial"] = True
        summ["valid_start"] = str(v_dts[0])
    return summ


def _compute_base_and_benchmarks_tables(
    paths: dict[str, Path],
    score_start_d: dt.date,
    out_dir: Path,
) -> dict[str, Any]:
    """Run ONLY Base book + benchmarks on discovery (<=2021-12-31) and replication (<=2024-12-31).
    Zero placebo draws, zero overlay reruns; verifies bit-identity vs archived stage1 BASE returns.
    """
    bm_names = ("EW_Universe_Net", "EW_MicroCap_Q1_Net", "CSI300", "CSI500", "CSI1000")

    # --- Discovery (2013-04-01..2021-12-31) ---
    span_disc = load_histx_span("discovery", paths, include_secondaries_aux=False)
    df_bd, st_bd = _run_spec_on_span(span_disc, "BASE", lens_cfg=EXEC_V2_DEFAULT)
    dts_all_d = pd.to_datetime(df_bd["date"]).dt.date.tolist()
    m_sc_d = np.array([d >= score_start_d for d in dts_all_d], dtype=bool)
    dts_d = [d for d, k in zip(dts_all_d, m_sc_d) if k]
    r_bd = df_bd["return_"].to_numpy(dtype=np.float64)[m_sc_d]

    ret_pq = out_dir / "stage1_discovery_returns.parquet"
    base_parity_max_diff: float | None = None
    if ret_pq.exists():
        arch = pd.read_parquet(ret_pq)
        arch_base = arch["BASE"].to_numpy(dtype=np.float64)
        assert len(arch_base) == len(r_bd), f"Base length mismatch: local {len(r_bd)} vs archived {len(arch_base)}"
        base_parity_max_diff = float(np.max(np.abs(arch_base - r_bd)))
        assert base_parity_max_diff < 1e-10, f"Base return parity mismatch: max|diff|={base_parity_max_diff}"

    bm_disc = build_span_benchmarks(
        span_disc["prepared"], span_disc["aux"], span_disc["elig_by_date"], paths, dts_d, max_date=HIST_MAX_DATE
    )

    csi_valid_start: str | None = None
    if "CSI300" in bm_disc:
        fin = np.isfinite(bm_disc["CSI300"].to_numpy(dtype=np.float64))
        if fin.any():
            csi_valid_start = str(dts_d[int(np.argmax(fin))])

    disc_slices_bm: list[tuple[str, np.ndarray, bool]] = [
        ("Full", np.ones(len(dts_d), dtype=bool), True),
        ("ex-2015", np.array([d.year != 2015 for d in dts_d], dtype=bool), True),
    ]
    if csi_valid_start is not None:
        c0 = dt.date.fromisoformat(csi_valid_start)
        disc_slices_bm.append((f"Avail ({csi_valid_start[:7]}..2021-12)", np.array([d >= c0 for d in dts_d], dtype=bool), True))
    for yr in range(score_start_d.year, HIST_MAX_DATE.year + 1):
        disc_slices_bm.append((str(yr), np.array([d.year == yr for d in dts_d], dtype=bool), False))

    disc_table: dict[str, dict[str, Any]] = {}
    for label, m_sub, req_full in disc_slices_bm:
        # Map scored-slice mask back onto full df_bd mask
        m_full_df = np.zeros(len(dts_all_d), dtype=bool)
        m_full_df[m_sc_d] = m_sub
        row: dict[str, Any] = {"BASE": _summarize_base_book_slice(df_bd, m_full_df)}
        for bn in bm_names:
            if bn in bm_disc:
                row[bn] = _summarize_bm_slice(dts_d, bm_disc[bn], m_sub, require_full=req_full)
            else:
                row[bn] = {"available": False}
        disc_table[label] = row

    del span_disc, df_bd
    gc.collect()

    # --- Replication (2022-01-04..2024-12-31) ---
    span_rep = load_histx_span("replication", paths, include_secondaries_aux=False)
    score_start_r = dt.date(2022, 1, 4)
    df_rb, _ = _run_spec_on_span(span_rep, "BASE", lens_cfg=EXEC_V2_DEFAULT)
    df_rb_exbse, _ = _run_spec_on_span(span_rep, "BASE", lens_cfg=EXEC_V2_DEFAULT, ex_bse=True)
    dts_all_r = pd.to_datetime(df_rb["date"]).dt.date.tolist()
    m_sc_r = np.array([d >= score_start_r for d in dts_all_r], dtype=bool)
    dts_r = [d for d, k in zip(dts_all_r, m_sc_r) if k]
    m_exep_r = np.array([not (EX_EPISODE_START <= d <= EX_EPISODE_END) for d in dts_r], dtype=bool)

    bm_rep_full = build_span_benchmarks(
        span_rep["prepared"], span_rep["aux"], span_rep["elig_by_date"], paths, dts_r, max_date=REP_MAX_DATE
    )
    _, sid_r, _ = span_rep["prepared"]
    bse_ids_r = {idx for s, idx in sid_r.items() if is_bse_sym(s)}
    elig_exbse = {d: {s for s in es if s not in bse_ids_r} for d, es in span_rep["elig_by_date"].items()}
    bm_rep_exbse = build_span_benchmarks(
        span_rep["prepared"], span_rep["aux"], elig_exbse, paths, dts_r, max_date=REP_MAX_DATE
    )

    m_full_r_df = m_sc_r.copy()
    m_exep_r_df = np.zeros(len(dts_all_r), dtype=bool)
    m_exep_r_df[m_sc_r] = m_exep_r

    rep_table: dict[str, dict[str, Any]] = {}
    for label, df_b_cur, m_df_cur, bm_cur, m_bm_cur in (
        ("Full", df_rb, m_full_r_df, bm_rep_full, np.ones(len(dts_r), dtype=bool)),
        ("ex-BSE", df_rb_exbse, m_full_r_df, bm_rep_exbse, np.ones(len(dts_r), dtype=bool)),
        ("ex-2024-09..11", df_rb, m_exep_r_df, bm_rep_full, m_exep_r),
    ):
        row = {"BASE": _summarize_base_book_slice(df_b_cur, m_df_cur)}
        for bn in bm_names:
            if bn in bm_cur:
                row[bn] = _summarize_bm_slice(dts_r, bm_cur[bn], m_bm_cur, require_full=True)
            else:
                row[bn] = {"available": False}
        rep_table[label] = row

    del span_rep, df_rb, df_rb_exbse
    gc.collect()

    return {
        "base_parity_max_diff": base_parity_max_diff,
        "csi_index_valid_start": csi_valid_start,
        "discovery": disc_table,
        "replication": rep_table,
    }


def _build_scorecard_and_summary(
    *,
    paths: dict[str, Path],
    out_dir: Path,
    score_start_d: dt.date,
    base_d_summ: dict[str, Any],
    bm_disc_summ: dict[str, Any],
    disc_primaries: dict[str, Any],
    placebo_results: dict[str, Any],
    mde_results: dict[str, Any],
    sec_rows: list[dict[str, Any]],
    rep_primaries: dict[str, Any],
    n_placebo: int,
    b_boot: int,
    elapsed_sec: float,
    base_and_benchmarks: dict[str, Any] | None = None,
    architect_review: str | None = None,
) -> dict[str, Any]:
    """Assemble final `m = 4` Holm scorecard, `stage3_histx_summary.json`, and `REPORT_HISTX.md`."""
    prereg_sha = hashlib.sha256(paths["prereg_histx"].read_bytes()).hexdigest() if paths["prereg_histx"].exists() else "N/A"
    prim_names = ("P1a", "P1b", "P2", "P3")
    raw_ps_daily = [float(disc_primaries[p]["daily_full"]["p_joint"]) for p in prim_names]
    holm_daily = holm_adjust(raw_ps_daily)
    raw_ps_trade_family = []
    raw_ps_best = []
    for p in prim_names:
        p_d = float(disc_primaries[p]["daily_full"]["p_joint"])
        if p in ("P1a", "P1b"):
            p_tr = float(disc_primaries[p]["trade_level_coprimary"]["p_1sided"])
            raw_ps_trade_family.append(p_tr)
            raw_ps_best.append(min(p_d, p_tr))
        else:
            raw_ps_trade_family.append(p_d)
            raw_ps_best.append(p_d)
    holm_trade_family = holm_adjust(raw_ps_trade_family)
    holm_best = holm_adjust(raw_ps_best)

    scorecard: dict[str, Any] = {}
    for idx_p, p in enumerate(prim_names):
        dp = disc_primaries[p]
        rp = rep_primaries[p]
        pl = placebo_results[p]
        r1 = bool(holm_best[idx_p] < 0.05)
        r2 = bool(pl["pass_rule2_p_lt_010"])
        r3 = bool(dp["daily_ex2015"]["delta_logg_pp"] is not None and dp["daily_ex2015"]["delta_logg_pp"] > 0.0 and dp["daily_ex2015"]["hac_t"] is not None and dp["daily_ex2015"]["hac_t"] > 1.5)
        r4 = bool(dp["daily_full"]["delta_logg_pp"] is not None and dp["daily_full"]["delta_logg_pp"] > 0.0 and dp["delta_mdd_pp"] <= 1.0)
        r5 = bool(rp["pass_rule5_no_reversal"])
        r6 = bool(dp["lens_vwap5_delta_pp"] > 0.0 and dp["lens_nl50_delta_pp"] > 0.0 and rp["vwap5_delta_pp"] >= 0.0 and rp["nl50_delta_pp"] >= 0.0)
        n_pass = sum([r1, r2, r3, r4, r5, r6])
        sc_item: dict[str, Any] = {
            "p_joint_daily": round(raw_ps_daily[idx_p], 6),
            "p_holm_m4_daily": round(float(holm_daily[idx_p]), 6),
            "p_holm_m4_effective": round(float(holm_best[idx_p]), 6),
            "rule1_stats_holm": r1,
            "rule2_placebo_lt010": r2,
            "rule3_ex2015_t_gt1p5": r3,
            "rule4_geom_logg_mdd": r4,
            "rule5_rep_no_reversal": r5,
            "rule6_robust_vwap5_nl50": r6,
            "pass_count": f"{n_pass}/6",
            "verdict": "PASS_CANDIDATE" if n_pass == 6 else "FAIL_CLOSED",
        }
        if p in ("P1a", "P1b"):
            sc_item["p_trade_1sided"] = round(raw_ps_trade_family[idx_p], 6)
            sc_item["p_holm_m4_trade"] = round(float(holm_trade_family[idx_p]), 6)
        scorecard[p] = sc_item

    summary: dict[str, Any] = {
        "meta": {
            "study": "L7 HISTX v0.2 (I061 Z哥 Exit Overlay + I057 Universe Filters)",
            "prereg_sha256": prereg_sha,
            "discovery_score_start": str(score_start_d),
            "discovery_max_date": str(HIST_MAX_DATE),
            "replication_max_date": str(REP_MAX_DATE),
            "n_placebo": int(n_placebo),
            "b_boot": int(b_boot),
            "m_secondary_rw": len(sec_rows),
            "elapsed_sec": round(elapsed_sec, 1),
            "protocol_sentence": PROTOCOL_SENTENCE,
        },
        "discovery_base": base_d_summ,
        "discovery_benchmarks": bm_disc_summ,
        "discovery_primaries": disc_primaries,
        "placebos": placebo_results,
        "mde80": mde_results,
        "secondary_surface_rw": sec_rows,
        "replication_2022_2024": rep_primaries,
        "scorecard_m4_holm": scorecard,
    }
    if base_and_benchmarks is not None:
        summary["base_and_benchmarks"] = base_and_benchmarks
    if architect_review:
        summary["architect_review"] = architect_review
    (out_dir / "stage2_placebos_mde.json").write_text(
        json.dumps({"placebos": placebo_results, "mde80": mde_results}, indent=2), encoding="utf-8"
    )
    (out_dir / "stage3_histx_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_report_histx_md(summary, out_dir / "REPORT_HISTX.md")
    return summary


def run_histx_placebo_block(
    paths: dict[str, Path],
    out_dir: Path,
    block_spec: str,
    *,
    n_placebo: int = 500,
    workers: int = 2,
    cli_score_start: str | None = None,
) -> dict[str, Any]:
    """Run ONLY placebo block `i/N` (0-based) for all 6 HISTX placebo families and checkpoint."""
    t0 = time.perf_counter()
    b_idx, n_blocks = parse_placebo_block(block_spec)
    draw_indices = placebo_block_draw_indices(n_placebo, b_idx, n_blocks)
    out_dir.mkdir(parents=True, exist_ok=True)
    placebo_dir = out_dir / "placebo_ckpts"
    placebo_dir.mkdir(parents=True, exist_ok=True)

    span_disc = load_histx_span("discovery", paths, include_secondaries_aux=False)
    score_start_d = _resolve_score_start(span_disc, cli_score_start)
    ov_start_d = score_start_d if span_disc["pred_min_date"] < score_start_d else None
    dates_d, _, arrays_d = span_disc["prepared"]

    # Lightweight base + trigger-cell capture + Markov parameter fit (~10s)
    df_base_d, _ = _run_spec_on_span(span_disc, "BASE", lens_cfg=EXEC_V2_DEFAULT)
    _, r_base_d = _extract_scored_slice(df_base_d, score_start_d)
    trigger_cells_map: dict[str, dict[int, dict[tuple[int, int], int]]] = {"P1a": {}, "P1b": {}}
    for pname in ("P1a", "P1b"):
        _run_spec_on_span(
            span_disc, pname, lens_cfg=EXEC_V2_DEFAULT, overlay_start_date=ov_start_d,
            record_trigger_cells=trigger_cells_map[pname],
        )
    markov_p2 = fit_markov_mask_params(build_price_floor_mask(arrays_d, 2.0), span_disc["signals"], dates_d, span_disc["aux"])
    markov_p3 = fit_markov_mask_params(build_liquidity_floor_mask(span_disc["aux"], quintile=False), span_disc["signals"], dates_d, span_disc["aux"])

    _G_CTX.clear()
    _G_CTX.update({
        "prepared": span_disc["prepared"],
        "signals": span_disc["signals"],
        "sg_map": span_disc["sg_map"],
        "aux": span_disc["aux"],
        "score_start": score_start_d,
        "overlay_start": ov_start_d,
        "base_rets": r_base_d,
        "trigger_cells": trigger_cells_map,
        "markov_params": {"P2": markov_p2, "P3": markov_p3},
    })

    print(
        f"[HISTX placebo-block {b_idx}/{n_blocks}] Running draws {draw_indices[0]}..{draw_indices[-1]} "
        f"({len(draw_indices)}/{n_placebo}) x 6 families (workers={workers})...",
        flush=True,
    )
    meta_out: dict[str, Any] = {"block": [b_idx, n_blocks], "n_draws_total": n_placebo, "draw_count": len(draw_indices), "families": {}}
    for nm, kind, seed_off in PLACEBO_FAMILIES:
        ckpt = placebo_dir / f"placebo_{nm}_b{b_idx}of{n_blocks}.json"
        if kind.startswith("p1_"):
            base_nm = nm.split("_")[0]
            res_pl = _run_placebo_family_checkpointed(
                ckpt, n_placebo, SEED_HISTX + seed_off, _worker_p1_placebo,
                (base_nm, 5, kind == "p1_loser"), workers,
                draw_indices=draw_indices, block_meta=(b_idx, n_blocks),
            )
        else:
            res_pl = _run_placebo_family_checkpointed(
                ckpt, n_placebo, SEED_HISTX + seed_off, _worker_markov_placebo,
                (nm,), workers,
                draw_indices=draw_indices, block_meta=(b_idx, n_blocks),
            )
        meta_out["families"][nm] = {"n_done": res_pl["n_draws"], "ckpt": str(ckpt.name)}

    _G_CTX.clear()
    meta_out["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    print(f"[HISTX placebo-block {b_idx}/{n_blocks}] DONE in {meta_out['elapsed_sec']}s", flush=True)
    return meta_out


def aggregate_histx_from_checkpoints(
    paths: dict[str, Path],
    out_dir: Path,
    *,
    n_placebo: int = 500,
    b_boot: int = 5000,
    cli_score_start: str | None = None,
    shard_dirs: Sequence[Path] = (),
) -> dict[str, Any]:
    """Merge primaries, secondary surface, replication, and all placebo blocks -> write summary & report."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    s1_p = _find_json_under(out_dir, "stage1_discovery_primaries.json", shard_dirs)
    s3a_p = _find_json_under(out_dir, "stage3a_secondary.json", shard_dirs)
    s3b_p = _find_json_under(out_dir, "stage3b_replication.json", shard_dirs)
    s3_arch_p = _find_json_under(out_dir, "stage3_histx_summary.json", shard_dirs)
    s3_arch = json.loads(s3_arch_p.read_text(encoding="utf-8")) if s3_arch_p is not None else None

    have_sec = s3a_p is not None or (s3_arch is not None and "secondary_surface_rw" in s3_arch)
    have_rep = s3b_p is not None or (s3_arch is not None and "replication_2022_2024" in s3_arch)

    if s1_p is None or not have_sec or not have_rep:
        # Run primaries + secondaries + replication once if only placebo blocks were sharded
        print("[HISTX aggregate-only] Missing stage1/3a/3b checkpoints -> running non-placebo stages first...", flush=True)
        run_full_histx_study(
            paths, out_dir, n_placebo=n_placebo, b_boot=b_boot, workers=1,
            cli_score_start=cli_score_start, skip_placebos=True,
        )
        s1_p = out_dir / "stage1_discovery_primaries.json"
        s3a_p = out_dir / "stage3a_secondary.json"
        s3b_p = out_dir / "stage3b_replication.json"

    s1 = json.loads(s1_p.read_text(encoding="utf-8"))
    base_d_summ = s1["base"]
    bm_disc_summ = s1["benchmarks"]
    disc_primaries = s1["primaries"]
    score_start_d = dt.date.fromisoformat(s1.get("score_start", cli_score_start or "2013-04-01"))
    sec_rows = json.loads(s3a_p.read_text(encoding="utf-8"))["secondary_surface_rw"] if s3a_p is not None else s3_arch["secondary_surface_rw"]
    rep_primaries = json.loads(s3b_p.read_text(encoding="utf-8"))["replication_2022_2024"] if s3b_p is not None else s3_arch["replication_2022_2024"]
    arch_review = s3_arch.get("architect_review") if s3_arch is not None else None

    base_and_bm: dict[str, Any] | None = s3_arch.get("base_and_benchmarks") if s3_arch is not None else None
    if (
        base_and_bm is None
        and paths.get("panel_11_21") is not None
        and paths["panel_11_21"].exists()
        and paths.get("panel_20_24") is not None
        and paths["panel_20_24"].exists()
    ):
        print("[HISTX aggregate-only] Computing Base book & Benchmarks breakdown (no placebo draws)...", flush=True)
        base_and_bm = _compute_base_and_benchmarks_tables(paths, score_start_d, out_dir)

    placebo_results: dict[str, Any] = {}
    mde_results: dict[str, Any] = {}
    for nm, kind, seed_off in PLACEBO_FAMILIES:
        res_pl = merge_placebo_family_ckpts(out_dir, nm, n_placebo, SEED_HISTX + seed_off, shard_dirs=shard_dirs)
        base_nm = nm.split("_")[0] if kind.startswith("p1_") else nm
        obs_pp = float(disc_primaries[base_nm]["daily_full"]["delta_logg_pp"])
        draws = res_pl["delta_logg_draws"]
        p_beat = float((1 + np.sum(draws >= obs_pp)) / (len(draws) + 1))
        placebo_results[nm] = {
            "n_draws": int(len(draws)),
            "obs_delta_logg_pp": round(obs_pp, 3),
            "placebo_mean_pp": round(float(np.mean(draws)), 3),
            "placebo_sd_pp": round(float(np.std(draws, ddof=1)), 3),
            "placebo_p90_pp": round(float(np.percentile(draws, 90)), 3),
            "placebo_p95_pp": round(float(np.percentile(draws, 95)), 3),
            "p_beat_1sided": round(p_beat, 4),
            "pass_rule2_p_lt_010": bool(p_beat < 0.10),
        }
        if nm in ("P1a", "P1b", "P2", "P3"):
            mde_results[nm] = estimate_blinded_mde80(res_pl["sample_diffs"], alpha_holm_first=0.05 / 4.0, lag=10)

    summary = _build_scorecard_and_summary(
        paths=paths,
        out_dir=out_dir,
        score_start_d=score_start_d,
        base_d_summ=base_d_summ,
        bm_disc_summ=bm_disc_summ,
        disc_primaries=disc_primaries,
        placebo_results=placebo_results,
        mde_results=mde_results,
        sec_rows=sec_rows,
        rep_primaries=rep_primaries,
        n_placebo=n_placebo,
        b_boot=b_boot,
        elapsed_sec=time.perf_counter() - t0,
        base_and_benchmarks=base_and_bm,
        architect_review=arch_review,
    )
    print(f"[HISTX aggregate-only] DONE in {summary['meta']['elapsed_sec']}s -> {out_dir / 'REPORT_HISTX.md'}", flush=True)
    return summary


def run_full_histx_study(
    paths: dict[str, Path],
    out_dir: Path,
    *,
    n_placebo: int = 500,
    b_boot: int = 5000,
    workers: int = 2,
    cli_score_start: str | None = None,
    skip_placebos: bool = False,
) -> dict[str, Any]:
    """Execute full cloud-CPU HISTX study (Stages 1 -> 2 -> 3 -> REPORT_HISTX.md)."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    prereg_sha = hashlib.sha256(paths["prereg_histx"].read_bytes()).hexdigest() if paths["prereg_histx"].exists() else "N/A"
    print(f"=== L7 HISTX (I061 + I057) | root={paths['root']} | B_placebo={n_placebo} | workers={workers} | prereg={prereg_sha[:12]} ===", flush=True)

    # -----------------------------------------------------------------------
    # Stage 1: Discovery 2013-2021 Base + 4 Primaries + Lenses + Trade Co-Primary
    # -----------------------------------------------------------------------
    span_disc = load_histx_span("discovery", paths, include_secondaries_aux=True)
    score_start_d = _resolve_score_start(span_disc, cli_score_start)
    ov_start_d = score_start_d if span_disc["pred_min_date"] < score_start_d else None
    dates_d, sid_d, arrays_d = span_disc["prepared"]
    symbols_d = np.array(list(sid_d))

    print(f"[Stage 1] Discovery 2013-2021 (score_start={score_start_d}, ov_start={ov_start_d})...", flush=True)
    df_base_d, st_base_d = _run_spec_on_span(span_disc, "BASE", lens_cfg=EXEC_V2_DEFAULT, record_positions=True)
    dts_d, r_base_d = _extract_scored_slice(df_base_d, score_start_d)
    base_d_summ = summarize_nav_curve(dts_d, r_base_d)
    base_d_summ["annual_turnover"] = round(float(st_base_d["annual_turnover"]), 3)
    base_d_summ["total_fee"] = round(float(st_base_d["total_fee"]), 2)
    base_d_summ["stale_positions"] = int(st_base_d["stale_positions"])
    base_pos_df = st_base_d["positions_df"]

    # Lenses for Base
    df_base_v5, _ = _run_spec_on_span(span_disc, "BASE", lens_cfg=EXEC_V2_VWAP5)
    _, r_base_v5 = _extract_scored_slice(df_base_v5, score_start_d)
    df_base_nl, _ = _run_spec_on_span(span_disc, "BASE", lens_cfg=EXEC_V2_NEARLIMIT50)
    _, r_base_nl = _extract_scored_slice(df_base_nl, score_start_d)
    df_base_hold, _ = _run_spec_on_span(span_disc, "BASE", lens_cfg=replace(EXEC_V2_DEFAULT, stale_days=None))
    _, r_base_hold = _extract_scored_slice(df_base_hold, score_start_d)

    bm_disc = build_span_benchmarks(span_disc["prepared"], span_disc["aux"], span_disc["elig_by_date"], paths, dts_d, max_date=HIST_MAX_DATE)
    bm_disc_summ = {k: summarize_nav_curve(dts_d, s.fillna(0.0).to_numpy()) for k, s in bm_disc.items() if k in ("EW_Universe_Net", "EW_MicroCap_Q1_Net", "CSI300", "CSI500", "CSI1000")}

    prim_names = ("P1a", "P1b", "P2", "P3")
    trigger_cells_map: dict[str, dict[int, dict[tuple[int, int], int]]] = {"P1a": {}, "P1b": {}}
    disc_primaries: dict[str, Any] = {}
    disc_ret_curves: dict[str, np.ndarray] = {"BASE": r_base_d}

    for k_i, pname in enumerate(prim_names):
        rec_tc = trigger_cells_map.get(pname)
        df_t, st_t = _run_spec_on_span(
            span_disc, pname, lens_cfg=EXEC_V2_DEFAULT, record_positions=(pname in ("P1a", "P1b")),
            overlay_start_date=ov_start_d, record_trigger_cells=rec_tc,
        )
        _, r_t = _extract_scored_slice(df_t, score_start_d)
        disc_ret_curves[pname] = r_t
        summ_t = summarize_nav_curve(dts_d, r_t)
        summ_t["annual_turnover"] = round(float(st_t["annual_turnover"]), 3)
        summ_t["total_fee"] = round(float(st_t["total_fee"]), 2)
        summ_t["stale_positions"] = int(st_t["stale_positions"])
        summ_t["overlay_exits"] = int(st_t.get("overlay_exits", 0))
        summ_t["cooldown_skips"] = int(st_t.get("cooldown_skips", 0))

        full_test = paired_daily_logret_test(dts_d, r_t, r_base_d, lag=10, mean_block=20.0, B=b_boot, seed=SEED_HISTX + 100 + k_i)
        ex15_test = paired_daily_logret_test(dts_d, r_t, r_base_d, lag=10, mean_block=20.0, B=b_boot, seed=SEED_HISTX + 200 + k_i, drop_year_2015=True)
        diff_lr = np.log1p(r_t) - np.log1p(r_base_d)
        sv_alpha = compute_size_vol_adjusted_alpha(dts_d, diff_lr, bm_disc["MicroCap_Minus_Univ"], bm_disc["Vol_Low_Minus_High"], lag=10)

        # Lenses: VWAP5, NearLimit50 CRN, Stale-Resumption-Hold (stale_days=None)
        df_v5, _ = _run_spec_on_span(span_disc, pname, lens_cfg=EXEC_V2_VWAP5, overlay_start_date=ov_start_d)
        _, r_v5 = _extract_scored_slice(df_v5, score_start_d)
        df_nl, _ = _run_spec_on_span(span_disc, pname, lens_cfg=EXEC_V2_NEARLIMIT50, overlay_start_date=ov_start_d)
        _, r_nl = _extract_scored_slice(df_nl, score_start_d)
        df_hd, _ = _run_spec_on_span(span_disc, pname, lens_cfg=replace(EXEC_V2_DEFAULT, stale_days=None), overlay_start_date=ov_start_d)
        _, r_hd = _extract_scored_slice(df_hd, score_start_d)

        # Per-year delta log-growth
        per_yr = {}
        for yr in sorted({d.year for d in dts_d}):
            ym = np.array([d.year == yr for d in dts_d], dtype=bool)
            if ym.sum() >= 10:
                per_yr[str(yr)] = round(float(np.mean(diff_lr[ym]) * TRADING_DAYS_PER_YEAR_CN * 100.0), 3)

        p_obj: dict[str, Any] = {
            "summary": summ_t,
            "delta_mdd_pp": round(abs(float(summ_t["mdd_pct"])) - abs(float(base_d_summ["mdd_pct"])), 3),
            "daily_full": full_test,
            "daily_ex2015": ex15_test,
            "size_vol_alpha": sv_alpha,
            "lens_vwap5_delta_pp": round(float(np.mean(np.log1p(r_v5) - np.log1p(r_base_v5)) * TRADING_DAYS_PER_YEAR_CN * 100.0), 3),
            "lens_nl50_delta_pp": round(float(np.mean(np.log1p(r_nl) - np.log1p(r_base_nl)) * TRADING_DAYS_PER_YEAR_CN * 100.0), 3),
            "lens_no_stale_haircut_delta_pp": round(float(np.mean(np.log1p(r_hd) - np.log1p(r_base_hold)) * TRADING_DAYS_PER_YEAR_CN * 100.0), 3),
            "per_year_delta_pp": per_yr,
        }

        if pname in ("P1a", "P1b"):
            p_obj["trade_level_coprimary"] = compute_p1_trade_level_coprimary(
                st_t["positions_df"], base_pos_df, score_start_d, dates_d, symbols_d,
                arrays_d, span_disc["aux"], span_disc["signals"], POLICY_STDB,
                replace(EXEC_V2_DEFAULT, overlay_cooldown_days=5),
            )
            if pname == "P1a":
                # §4 Time-shuffle control: permute relative stop distance (entry - S)/entry within each stock
                pos_a = st_t["positions_df"]
                rng_ts = np.random.default_rng(SEED_HISTX + 777)
                shuf_map: dict[tuple[int, int], float] = {}
                if len(pos_a) > 0:
                    for s_id, grp in pos_a.groupby("sym_idx", sort=False):
                        rd = ((grp["entry_fill_adj"].to_numpy(dtype=np.float64) - grp["S_adj"].to_numpy(dtype=np.float64)) / np.maximum(grp["entry_fill_adj"].to_numpy(dtype=np.float64), 1e-9))
                        perm = rng_ts.permutation(rd) if len(rd) >= 2 else rd
                        for k_occ, val_d in enumerate(perm):
                            shuf_map[(int(s_id), k_occ)] = float(val_d)
                df_ts, _ = _run_spec_on_span(span_disc, "P1a_TimeShuffle", lens_cfg=EXEC_V2_DEFAULT, overlay_start_date=ov_start_d, shuffled_rel_dist_map=shuf_map)
                _, r_ts = _extract_scored_slice(df_ts, score_start_d)
                p_obj["time_shuffle_ctrl"] = paired_daily_logret_test(dts_d, r_ts, r_base_d, lag=10, mean_block=20.0, B=1000, seed=SEED_HISTX + 778)

        disc_primaries[pname] = p_obj
        print(f"  [Disc {pname}] dLogG={full_test['delta_logg_pp']}pp (t={full_test['hac_t']}, p_joint={full_test['p_joint']}) | ex15 t={ex15_test['hac_t']} | VWAP5={p_obj['lens_vwap5_delta_pp']}pp | NL50={p_obj['lens_nl50_delta_pp']}pp", flush=True)

    # Save Stage 1 checkpoint
    pd.DataFrame({"date": dts_d, **disc_ret_curves}).to_parquet(out_dir / "stage1_discovery_returns.parquet", index=False)
    (out_dir / "stage1_discovery_primaries.json").write_text(
        json.dumps({"score_start": str(score_start_d), "base": base_d_summ, "benchmarks": bm_disc_summ, "primaries": disc_primaries}, indent=2),
        encoding="utf-8",
    )

    # -----------------------------------------------------------------------
    # Stage 2: Placebos (500 draws each, checkpointed) & Blinded MDE80
    # -----------------------------------------------------------------------
    placebo_results: dict[str, Any] = {}
    mde_results: dict[str, Any] = {}
    if not skip_placebos:
        print(f"[Stage 2] Running {n_placebo}-draw placebos & blinded MDE80...", flush=True)
        markov_p2 = fit_markov_mask_params(build_price_floor_mask(arrays_d, 2.0), span_disc["signals"], dates_d, span_disc["aux"])
        markov_p3 = fit_markov_mask_params(build_liquidity_floor_mask(span_disc["aux"], quintile=False), span_disc["signals"], dates_d, span_disc["aux"])

        _G_CTX.clear()
        _G_CTX.update({
            "prepared": span_disc["prepared"],
            "signals": span_disc["signals"],
            "sg_map": span_disc["sg_map"],
            "aux": span_disc["aux"],
            "score_start": score_start_d,
            "overlay_start": ov_start_d,
            "base_rets": r_base_d,
            "trigger_cells": trigger_cells_map,
            "markov_params": {"P2": markov_p2, "P3": markov_p3},
        })

        placebo_dir = out_dir / "placebo_ckpts"
        placebo_dir.mkdir(parents=True, exist_ok=True)

        for nm, kind, seed_off in PLACEBO_FAMILIES:
            ckpt = placebo_dir / f"placebo_{nm}.json"
            if kind.startswith("p1_"):
                base_nm = nm.split("_")[0]
                res_pl = _run_placebo_family_checkpointed(
                    ckpt, n_placebo, SEED_HISTX + seed_off, _worker_p1_placebo,
                    (base_nm, 5, kind == "p1_loser"), workers,
                )
                obs_pp = float(disc_primaries[base_nm]["daily_full"]["delta_logg_pp"])
            else:
                res_pl = _run_placebo_family_checkpointed(
                    ckpt, n_placebo, SEED_HISTX + seed_off, _worker_markov_placebo,
                    (nm,), workers,
                )
                obs_pp = float(disc_primaries[nm]["daily_full"]["delta_logg_pp"])

            draws = res_pl["delta_logg_draws"]
            p_beat = float((1 + np.sum(draws >= obs_pp)) / (len(draws) + 1))
            placebo_results[nm] = {
                "n_draws": int(len(draws)),
                "obs_delta_logg_pp": round(obs_pp, 3),
                "placebo_mean_pp": round(float(np.mean(draws)), 3),
                "placebo_sd_pp": round(float(np.std(draws, ddof=1)), 3),
                "placebo_p90_pp": round(float(np.percentile(draws, 90)), 3),
                "placebo_p95_pp": round(float(np.percentile(draws, 95)), 3),
                "p_beat_1sided": round(p_beat, 4),
                "pass_rule2_p_lt_010": bool(p_beat < 0.10),
            }
            if nm in ("P1a", "P1b", "P2", "P3"):
                mde_results[nm] = estimate_blinded_mde80(res_pl["sample_diffs"], alpha_holm_first=0.05 / 4.0, lag=10)
                print(f"  [MDE & Placebo {nm}] MDE80={mde_results[nm]['mde80_pp_yr']}pp/yr (IR={mde_results[nm]['mde80_ir']}) | obs={obs_pp:.2f}pp vs pl_mean={placebo_results[nm]['placebo_mean_pp']}pp (p_beat={p_beat:.4f})", flush=True)

        (out_dir / "stage2_placebos_mde.json").write_text(json.dumps({"placebos": placebo_results, "mde80": mde_results}, indent=2), encoding="utf-8")
    else:
        print("[Stage 2] Skipped (--primaries-only); placebo blocks will be merged by --aggregate-only.", flush=True)

    # -----------------------------------------------------------------------
    # Stage 3A: §3 Secondary Surface on Discovery 2013-2021 (Romano-Wolf)
    # -----------------------------------------------------------------------
    print("[Stage 3A] Running §3 Secondary Surface (StdB + Pre-Cost + DR11-LiqBal)...", flush=True)
    sec_specs_stdb = [
        "S01_P1ab", "S02_P1a_Intraday", "S03_FixedStop3pct_Ctrl", "S04_WikiEntryLow98",
        "S05_P1b_m2", "S06_P1b_m4", "S07_P1a_BE0", "S08_P1a_BE05R", "S09_P1a_BE10R",
        "S10_P1a_1455VWAP",
        "S11a_P1a_B1Only", "S11b_P1a_NonB1", "S11c_P1b_B1Only", "S11d_P1b_NonB1",
        "S12_F1_1p5RMB", "S13_F1_3p0RMB", "S14_F2_Quintile", "S15_F1_Plus_F2", "S16_F1_Plus_P1a",
    ]
    if "px_1455" not in span_disc["aux"] or "vwap_1455_1500" not in span_disc["aux"]:
        raise FileNotFoundError(
            f"Missing required 14:55 VWAP cache for declared secondary S10_P1a_1455VWAP: {paths['vwap_1455_opt']}"
        )

    sec_rows: list[dict[str, Any]] = []
    rw_cols: list[np.ndarray] = []
    rw_names: list[str] = []

    for sn in sec_specs_stdb:
        df_s, st_s = _run_spec_on_span(span_disc, sn, lens_cfg=EXEC_V2_DEFAULT, overlay_start_date=ov_start_d)
        _, r_s = _extract_scored_slice(df_s, score_start_d)
        tst = paired_daily_logret_test(dts_d, r_s, r_base_d, lag=10, mean_block=20.0, B=1000, seed=SEED_HISTX + 800 + len(sec_rows))
        sm = summarize_nav_curve(dts_d, r_s)
        sec_rows.append({"spec": sn, "book": "StdB_Net", "delta_logg_pp": tst["delta_logg_pp"], "hac_t": tst["hac_t"], "mdd_pct": sm["mdd_pct"], "annual_turnover": round(float(st_s["annual_turnover"]), 3), "total_fee": round(float(st_s["total_fee"]), 2)})
        rw_cols.append(np.log1p(r_s) - np.log1p(r_base_d))
        rw_names.append(f"StdB_Net:{sn}")

    # Pre-cost & DR11-LiqBal variants
    df_base_cf, _ = _run_spec_on_span(span_disc, "BASE", costfree=True)
    _, r_base_cf = _extract_scored_slice(df_base_cf, score_start_d)
    for sn in ("P1a", "P1b", "P2", "P3", "S15_F1_Plus_F2"):
        df_s, st_s = _run_spec_on_span(span_disc, sn, costfree=True, overlay_start_date=ov_start_d)
        _, r_s = _extract_scored_slice(df_s, score_start_d)
        tst = paired_daily_logret_test(dts_d, r_s, r_base_cf, lag=10, mean_block=20.0, B=1000, seed=SEED_HISTX + 850 + len(sec_rows))
        sec_rows.append({"spec": sn, "book": "StdB_PreCost", "delta_logg_pp": tst["delta_logg_pp"], "hac_t": tst["hac_t"], "mdd_pct": summarize_nav_curve(dts_d, r_s)["mdd_pct"], "annual_turnover": round(float(st_s["annual_turnover"]), 3), "total_fee": 0.0})
        rw_cols.append(np.log1p(r_s) - np.log1p(r_base_cf))
        rw_names.append(f"StdB_PreCost:{sn}")

    df_base_lb, _ = _run_spec_on_span(span_disc, "BASE", tercile_caps=LIQBAL_CAPS)
    _, r_base_lb = _extract_scored_slice(df_base_lb, score_start_d)
    for sn in ("P1a", "P1b", "P2", "P3", "S15_F1_Plus_F2"):
        df_s, st_s = _run_spec_on_span(span_disc, sn, tercile_caps=LIQBAL_CAPS, overlay_start_date=ov_start_d)
        _, r_s = _extract_scored_slice(df_s, score_start_d)
        tst = paired_daily_logret_test(dts_d, r_s, r_base_lb, lag=10, mean_block=20.0, B=1000, seed=SEED_HISTX + 880 + len(sec_rows))
        sec_rows.append({"spec": sn, "book": "DR11_LiqBal", "delta_logg_pp": tst["delta_logg_pp"], "hac_t": tst["hac_t"], "mdd_pct": summarize_nav_curve(dts_d, r_s)["mdd_pct"], "annual_turnover": round(float(st_s["annual_turnover"]), 3), "total_fee": round(float(st_s["total_fee"]), 2)})
        rw_cols.append(np.log1p(r_s) - np.log1p(r_base_lb))
        rw_names.append(f"DR11_LiqBal:{sn}")

    X_rw = np.column_stack(rw_cols)
    p_rw = romano_wolf_stepdown_stationary(X_rw, B=min(b_boot, 3000), mean_block=20.0, seed=SEED_HISTX + 900, one_sided_positive=True)
    for idx_r, pr in enumerate(p_rw):
        sec_rows[idx_r]["rw_p_adj"] = round(float(pr), 4)
    (out_dir / "stage3a_secondary.json").write_text(json.dumps({"secondary_surface_rw": sec_rows}, indent=2), encoding="utf-8")

    # Free discovery arrays before loading replication 2022-2024
    _G_CTX.clear()
    del span_disc, dates_d, sid_d, arrays_d
    gc.collect()

    # -----------------------------------------------------------------------
    # Stage 3B: Replication 2022-2024 (No-Reversal Gate: Full, ex-BSE, ex-2024-09..11 + Lenses)
    # -----------------------------------------------------------------------
    print("[Stage 3B] Running Replication 2022-2024 (Full, ex-BSE, ex-2024-09..11, VWAP5, NL50)...", flush=True)
    span_rep = load_histx_span("replication", paths, include_secondaries_aux=False)
    score_start_r = dt.date(2022, 1, 4)

    df_rb, st_rb = _run_spec_on_span(span_rep, "BASE", lens_cfg=EXEC_V2_DEFAULT)
    dts_r, r_rb = _extract_scored_slice(df_rb, score_start_r)
    m_exep_r = np.array([not (EX_EPISODE_START <= d <= EX_EPISODE_END) for d in dts_r], dtype=bool)
    dts_r_exep = [d for d, k in zip(dts_r, m_exep_r) if k]

    df_rb_exbse, _ = _run_spec_on_span(span_rep, "BASE", lens_cfg=EXEC_V2_DEFAULT, ex_bse=True)
    _, r_rb_exbse = _extract_scored_slice(df_rb_exbse, score_start_r)
    df_rb_v5, _ = _run_spec_on_span(span_rep, "BASE", lens_cfg=EXEC_V2_VWAP5)
    _, r_rb_v5 = _extract_scored_slice(df_rb_v5, score_start_r)
    df_rb_nl, _ = _run_spec_on_span(span_rep, "BASE", lens_cfg=EXEC_V2_NEARLIMIT50)
    _, r_rb_nl = _extract_scored_slice(df_rb_nl, score_start_r)

    rep_primaries: dict[str, Any] = {}
    for k_i, pname in enumerate(prim_names):
        df_rt, st_rt = _run_spec_on_span(span_rep, pname, lens_cfg=EXEC_V2_DEFAULT)
        _, r_rt = _extract_scored_slice(df_rt, score_start_r)
        df_rt_exbse, _ = _run_spec_on_span(span_rep, pname, lens_cfg=EXEC_V2_DEFAULT, ex_bse=True)
        _, r_rt_exbse = _extract_scored_slice(df_rt_exbse, score_start_r)
        df_rt_v5, _ = _run_spec_on_span(span_rep, pname, lens_cfg=EXEC_V2_VWAP5)
        _, r_rt_v5 = _extract_scored_slice(df_rt_v5, score_start_r)
        df_rt_nl, _ = _run_spec_on_span(span_rep, pname, lens_cfg=EXEC_V2_NEARLIMIT50)
        _, r_rt_nl = _extract_scored_slice(df_rt_nl, score_start_r)

        t_full = paired_daily_logret_test(dts_r, r_rt, r_rb, lag=10, mean_block=20.0, B=2000, seed=SEED_HISTX + 910 + k_i)
        t_exbse = paired_daily_logret_test(dts_r, r_rt_exbse, r_rb_exbse, lag=10, mean_block=20.0, B=2000, seed=SEED_HISTX + 920 + k_i)
        t_exep = paired_daily_logret_test(dts_r_exep, r_rt[m_exep_r], r_rb[m_exep_r], lag=10, mean_block=20.0, B=2000, seed=SEED_HISTX + 930 + k_i)
        v5_pp = round(float(np.mean(np.log1p(r_rt_v5) - np.log1p(r_rb_v5)) * TRADING_DAYS_PER_YEAR_CN * 100.0), 3)
        nl_pp = round(float(np.mean(np.log1p(r_rt_nl) - np.log1p(r_rb_nl)) * TRADING_DAYS_PER_YEAR_CN * 100.0), 3)

        no_rev = all(
            (obj["delta_logg_pp"] is not None and obj["delta_logg_pp"] >= 0.0 and obj["hac_t"] is not None and obj["hac_t"] > -1.0)
            for obj in (t_full, t_exbse, t_exep)
        )
        rep_primaries[pname] = {
            "full": t_full,
            "ex_bse": t_exbse,
            "ex_2024_09_11": t_exep,
            "vwap5_delta_pp": v5_pp,
            "nl50_delta_pp": nl_pp,
            "pass_rule5_no_reversal": bool(no_rev),
        }

    (out_dir / "stage3b_replication.json").write_text(
        json.dumps({"replication_2022_2024": rep_primaries}, indent=2), encoding="utf-8"
    )
    if skip_placebos:
        print(f"[Done] HISTX non-placebo stages (1/3A/3B) checkpointed in {time.perf_counter()-t0:.1f}s -> {out_dir}", flush=True)
        return {
            "discovery_primaries": disc_primaries,
            "secondary_surface_rw": sec_rows,
            "replication_2022_2024": rep_primaries,
        }

    # -----------------------------------------------------------------------
    # Stage 4: Final m = 4 Holm–Bonferroni & 6-Part Pass Scorecard (§2)
    # -----------------------------------------------------------------------
    summary = _build_scorecard_and_summary(
        paths=paths,
        out_dir=out_dir,
        score_start_d=score_start_d,
        base_d_summ=base_d_summ,
        bm_disc_summ=bm_disc_summ,
        disc_primaries=disc_primaries,
        placebo_results=placebo_results,
        mde_results=mde_results,
        sec_rows=sec_rows,
        rep_primaries=rep_primaries,
        n_placebo=n_placebo,
        b_boot=b_boot,
        elapsed_sec=time.perf_counter() - t0,
    )
    print(f"[Done] L7 HISTX complete in {time.perf_counter()-t0:.1f}s -> {out_dir / 'REPORT_HISTX.md'}", flush=True)
    return summary


def _fmt_bm_cell(obj: dict[str, Any] | None) -> str:
    if not obj or not obj.get("available"):
        return "N/A"
    lg = obj.get("log_growth_pct")
    mdd = obj.get("mdd_pct")
    if lg is None or mdd is None:
        return "N/A"
    suffix = "*" if obj.get("partial") else ""
    return f"{lg:+.2f}% / {mdd:.1f}%{suffix}"


def _write_report_histx_md(s: dict[str, Any], path: Path) -> None:
    lines = [
        "# L7 HISTX (I061 Z哥 Exit Overlay + I057 Universe Filters) — Report (`REPORT_HISTX.md`)",
        "",
        f"- **Pre-registration (`PREREG_HISTX.md`) `sha256`:** `{s['meta']['prereg_sha256']}`",
        f"- **Discovery Span:** `{s['meta']['discovery_score_start']}..{s['meta']['discovery_max_date']}` (hard cap `<= 2021-12-31`); **Replication:** `2022-01-04..2024-12-31` (`<= 2024-12-31`).",
        f"- **Placebo Draws:** `B = {s['meta']['n_placebo']}`; **Secondary RW Surface Count:** `M_sec = {s['meta']['m_secondary_rw']}`.",
        "- **Protocol Notice (verbatim):**",
        f"  > {s['meta']['protocol_sentence']}",
        "",
    ]

    bb = s.get("base_and_benchmarks")
    if bb:
        csi_start = bb.get("csi_index_valid_start") or "2018-08-24"
        lines.extend([
            "## 1. Opening Returns Table: Base Book (`StdB_Net`) & Benchmarks (`§5`)",
            "",
            "### 1.1 Discovery Span (`2013-04-01..2021-12-31`, Hard Cap `<= 2021-12-31`)",
            f"> Benchmarks show `LogG (%/yr) / MDD (%)`. Local `cb_quant_db/index_daily` starts **`{csi_start}`** (no pre-`{csi_start}` rows; missing dates are NOT zero-filled). `*` marks partial-year `2018` (`{csi_start}..2018-12-31`, `86` days). Base-book parity vs archived Kaggle `stage1_discovery_returns.parquet`: `max|diff| = {bb.get('base_parity_max_diff')}`.",
            "",
            "| Lens / Year | Days | Base LogG (%) | Base MDD (%) | Base Calmar | Base Sharpe | Base TO | `EW_Universe_Net` | `EW_MicroCap_Q1_Net` | `CSI300` | `CSI500` | `CSI1000` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for lbl, row in bb["discovery"].items():
            b = row["BASE"]
            cal = f"{b['calmar']:.3f}" if b.get("calmar") is not None else "N/A"
            shp = f"{b['sharpe']:.3f}" if b.get("sharpe") is not None else "N/A"
            to = f"{b['annual_turnover']:.3f}" if b.get("annual_turnover") is not None else "N/A"
            lines.append(
                f"| `{lbl}` | {b['n_days']} | {b['log_growth_pct']:+.3f} | {b['mdd_pct']:.3f} | {cal} | {shp} | {to} | "
                f"{_fmt_bm_cell(row.get('EW_Universe_Net'))} | {_fmt_bm_cell(row.get('EW_MicroCap_Q1_Net'))} | "
                f"{_fmt_bm_cell(row.get('CSI300'))} | {_fmt_bm_cell(row.get('CSI500'))} | {_fmt_bm_cell(row.get('CSI1000'))} |"
            )

        lines.extend([
            "",
            "### 1.2 Replication Span (`2022-01-04..2024-12-31`, Hard Cap `<= 2024-12-31`)",
            "> `ex-BSE` excludes BSE tickers (`8*/4*/92*`) from both Base and `EW_*` benchmarks; `CSI300/500/1000` are exchange indices unaffected by BSE.",
            "",
            "| Lens | Days | Base LogG (%) | Base MDD (%) | Base Calmar | Base Sharpe | Base TO | `EW_Universe_Net` | `EW_MicroCap_Q1_Net` | `CSI300` | `CSI500` | `CSI1000` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for lbl, row in bb["replication"].items():
            b = row["BASE"]
            cal = f"{b['calmar']:.3f}" if b.get("calmar") is not None else "N/A"
            shp = f"{b['sharpe']:.3f}" if b.get("sharpe") is not None else "N/A"
            to = f"{b['annual_turnover']:.3f}" if b.get("annual_turnover") is not None else "N/A"
            lines.append(
                f"| `{lbl}` | {b['n_days']} | {b['log_growth_pct']:+.3f} | {b['mdd_pct']:.3f} | {cal} | {shp} | {to} | "
                f"{_fmt_bm_cell(row.get('EW_Universe_Net'))} | {_fmt_bm_cell(row.get('EW_MicroCap_Q1_Net'))} | "
                f"{_fmt_bm_cell(row.get('CSI300'))} | {_fmt_bm_cell(row.get('CSI500'))} | {_fmt_bm_cell(row.get('CSI1000'))} |"
            )
        lines.append("")

    lines.extend([
        "## 2. Final `m = 4` Holm Scorecard (`§2`, All 6 Rules Required)",
        "| Primary | Disc `ΔLogG` (pp/yr) | HAC `t` | Holm `p_adj` | Placebo `p` | `ex-2015 t` | `ΔMDD` (pp) | Rep No-Rev | VWAP5 / NL50 | Pass | Verdict |",
        "|---|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|:---:|",
    ])
    for p in ("P1a", "P1b", "P2", "P3"):
        sc = s["scorecard_m4_holm"][p]
        dp = s["discovery_primaries"][p]
        pl = s["placebos"][p]
        lines.append(
            f"| `{p}` | {dp['daily_full']['delta_logg_pp']} | {dp['daily_full']['hac_t']} | {sc['p_holm_m4_effective']} | {pl['p_beat_1sided']} | {dp['daily_ex2015']['hac_t']} | {dp['delta_mdd_pp']} | {sc['rule5_rep_no_reversal']} | {dp['lens_vwap5_delta_pp']} / {dp['lens_nl50_delta_pp']} | {sc['pass_count']} | **`{sc['verdict']}`** |"
        )

    lines.extend([
        "",
        "## 3. P1 Trade-Level Co-Primary (`§2`, Touched Trades Entered `>= 2013-04-01`)",
        "| Primary | Touched Trades | Matched in Base | Entry-Week Clusters | Mean `Δ` Net Log Ret (bp/trade) | Cluster SE (bp) | Clustered `t` | 1-Sided `p` | Holm `p_adj` (`m=4`, Trade) | Effective Holm `p_adj` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for p in ("P1a", "P1b"):
        tc = s["discovery_primaries"][p].get("trade_level_coprimary") or {}
        sc = s["scorecard_m4_holm"][p]
        lines.append(
            f"| `{p}` | {tc.get('n_touched')} | {tc.get('matched_in_base')} | {tc.get('n_clusters')} | {tc.get('mean_diff_bp')} | {tc.get('se_bp')} | {tc.get('t_cluster')} | {tc.get('p_1sided')} | {sc.get('p_holm_m4_trade')} | {sc.get('p_holm_m4_effective')} |"
        )
    tc_a = s["discovery_primaries"]["P1a"].get("trade_level_coprimary") or {}
    tc_b = s["discovery_primaries"]["P1b"].get("trade_level_coprimary") or {}
    sc_a = s["scorecard_m4_holm"]["P1a"]
    sc_b = s["scorecard_m4_holm"]["P1b"]
    ex15_a = s["discovery_primaries"]["P1a"]["daily_ex2015"].get("hac_t")
    ex15_b = s["discovery_primaries"]["P1b"]["daily_ex2015"].get("hac_t")
    lines.append(
        f"> `P1a` (`{tc_a.get('mean_diff_bp')} bp/trade`, `t = {tc_a.get('t_cluster')}`, `p_Holm = {sc_a.get('p_holm_m4_trade')}`) "
        f"and `P1b` (`{tc_b.get('mean_diff_bp')} bp/trade`, `t = {tc_b.get('t_cluster')}`, `p_Holm = {sc_b.get('p_holm_m4_trade')}`) "
        f"both fail the trade-level co-primary. Regardless of the trade-level co-primary, `P1a` and `P1b` fail the geometric (`ΔLogG < 0`) "
        f"and `ex-2015` (`HAC t = {ex15_a}` / `{ex15_b} < 1.5`) pass rules."
    )

    lines.extend(["", "## 4. Blinded MDE80 (`pp/yr` & IR, `> 2.5 pp/yr` => daily test descriptive-only)", "| Primary | Median TE (%/yr) | MDE80 (`pp/yr`) | MDE80 (IR) | Daily Descriptive-Only |", "|---|---:|---:|---:|:---:|"])
    for p in ("P1a", "P1b", "P2", "P3"):
        m = s["mde80"][p]
        lines.append(f"| `{p}` | {m.get('median_te_pct_yr')} | {m.get('mde80_pp_yr')} | {m.get('mde80_ir')} | {m.get('descriptive_only_daily_gt_2p5pp')} |")

    lines.extend(["", "## 5. Size- & Vol-Adjusted Alpha, Turnover, & Cost (`§5`)", "| Primary | `α` (`pp/yr`) | `α` HAC `t` | `β_MC-Univ` | `β_Vol` | Annual TO | Total Fee (RMB) |", "|---|---:|---:|---:|---:|---:|---:|"])
    for p in ("P1a", "P1b", "P2", "P3"):
        dp = s["discovery_primaries"][p]
        sv = dp["size_vol_alpha"]
        lines.append(f"| `{p}` | {sv.get('alpha_pp_yr')} | {sv.get('alpha_hac_t')} | {sv.get('beta_microcap_minus_univ')} | {sv.get('beta_vol_low_minus_high')} | {dp['summary']['annual_turnover']} | {dp['summary']['total_fee']} |")

    lines.extend(["", f"## 6. Secondary Surface (`M_sec = {len(s['secondary_surface_rw'])}`, Descriptive Romano–Wolf)", "| Book | Spec | `ΔLogG` (pp/yr) | HAC `t` | MDD (%) | TO | RW `p_adj` |", "|---|---|---:|---:|---:|---:|---:|"])
    for r in s["secondary_surface_rw"]:
        lines.append(f"| `{r['book']}` | `{r['spec']}` | {r['delta_logg_pp']} | {r['hac_t']} | {r['mdd_pct']} | {r['annual_turnover']} | {r['rw_p_adj']} |")

    if s.get("architect_review"):
        lines.extend(["", "## 7. Architect Review", "", s["architect_review"].strip()])

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Portable Cloud-CPU runner for L7 HISTX (I061 + I057).")
    ap.add_argument("--output-dir", type=Path, required=True, help="Output directory for checkpoints & reports.")
    ap.add_argument("--data-root", type=Path, default=None, help="Override QUANT_DATA_ROOT.")
    ap.add_argument("--profile-base-only", action="store_true", help="§6 Step 2: run 1 full 2013-2021 base book and print ONLY runtime/RSS (no returns).")
    ap.add_argument("--n-placebo", type=int, default=500, help="Placebo draw count per family (default 500).")
    ap.add_argument("--b-boot", type=int, default=5000, help="Stationary bootstrap draws (default 5000).")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("HISTX_WORKERS", "2")), help="Worker processes (default 2 for 12.7GB Colab, 4 for Kaggle).")
    ap.add_argument("--score-start", type=str, default=None, help="Override discovery scoring start YYYY-MM-DD.")
    ap.add_argument("--placebo-block", type=str, default=None, help="0-based 'i/N': run only placebo block i of N and checkpoint.")
    ap.add_argument("--primaries-only", action="store_true", help="Run Stages 1, 3A, 3B (skip Stage 2 placebos) for sharded runs.")
    ap.add_argument("--aggregate-only", action="store_true", help="Merge primaries, all placebo blocks, and bootstrap -> write summary & report.")
    ap.add_argument("--shard-dirs", type=Path, nargs="*", default=(), help="Optional extra shard directories for --aggregate-only.")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    paths = resolve_histx_paths(args.data_root)
    if args.profile_base_only:
        run_profile_base_only(paths, args.output_dir, args.score_start)
        return
    if args.placebo_block:
        run_histx_placebo_block(
            paths,
            args.output_dir,
            args.placebo_block,
            n_placebo=args.n_placebo,
            workers=args.workers,
            cli_score_start=args.score_start,
        )
        return
    if args.aggregate_only:
        aggregate_histx_from_checkpoints(
            paths,
            args.output_dir,
            n_placebo=args.n_placebo,
            b_boot=args.b_boot,
            cli_score_start=args.score_start,
            shard_dirs=args.shard_dirs,
        )
        return
    run_full_histx_study(
        paths,
        args.output_dir,
        n_placebo=args.n_placebo,
        b_boot=args.b_boot,
        workers=args.workers,
        cli_score_start=args.score_start,
        skip_placebos=args.primaries_only,
    )


if __name__ == "__main__":
    main()
