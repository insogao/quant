"""Profile gate on one real fold (2019Q1, rung M) for L7 ADAPT (§6, §9 step 3).

Measures on real memmap caches (strictly <= 2024-12-31, fold t_k = 2019-01-02):
- GPU utilization (%) during train and validation (sampled via `nvidia-smi` in a daemon thread);
- Peak VRAM (GiB);
- Measured ms/day (train & val) and projected wall-hours per full cold fold (3 G2 pre + 3 G3 pre + 6 fusion epochs).

Local RTX 4060 drives the user's display -> keep smoke strictly short (`--n-train-days 25 --n-val-days 15`, ~15-30s total!).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
import torch.nn as nn

from research_reframe.common.paths import quant_root
from research_reframe.l7.adapt.model import (
    AdaptModel,
    decoupled_variance_nll,
    listnet_loss,
    make_adapt_config,
)


class GpuUtilSampler:
    def __init__(self, interval_s: float = 0.25) -> None:
        self.interval_s = interval_s
        self.samples: list[float] = []
        self._stop = threading.Event()
        self._thr = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                    stderr=subprocess.DEVNULL, text=True, timeout=2,
                ).strip().splitlines()
                if out:
                    self.samples.append(float(out[0].strip()))
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "GpuUtilSampler":
        self._thr.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._stop.set()
        self._thr.join(timeout=2)

    @property
    def mean_pct(self) -> float:
        return round(float(np.mean(self.samples)), 1) if self.samples else 0.0

    @property
    def p50_pct(self) -> float:
        return round(float(np.median(self.samples)), 1) if self.samples else 0.0


def load_real_memmap_cache(cache_dir: Path) -> dict[str, Any]:
    dates_str = np.load(cache_dir / "dates.npy")
    dates = [dt.date.fromisoformat(str(x)) for x in dates_str]
    syms = [str(x) for x in np.load(cache_dir / "symbols.npy")]
    return {
        "dates": dates,
        "symbols": syms,
        "d_to_i": {d: i for i, d in enumerate(dates)},
        "s_to_i": {s: i for i, s in enumerate(syms)},
        "g2_daily": np.load(cache_dir / "g2_daily.npy", mmap_mode="r"),
        "g2_context_mask": np.load(cache_dir / "g2_context_mask.npy", mmap_mode="r"),
        "g2_sw_id": np.load(cache_dir / "g2_sw_id.npy", mmap_mode="r"),
        "g2_is_bse": np.load(cache_dir / "g2_is_bse.npy", mmap_mode="r"),
        "g3_session": np.load(cache_dir / "g3_session.npy", mmap_mode="r"),
        "g3_valid": np.load(cache_dir / "g3_valid.npy", mmap_mode="r"),
        "g1_macro": np.load(cache_dir / "g1_macro.npy", mmap_mode="r"),
        "g1_ind": np.load(cache_dir / "g1_ind.npy", mmap_mode="r"),
        "g1_ind_mask": np.load(cache_dir / "g1_ind_mask.npy", mmap_mode="r"),
        "g1_etf": np.load(cache_dir / "g1_etf.npy", mmap_mode="r"),
        "g1_etf_mask": np.load(cache_dir / "g1_etf_mask.npy", mmap_mode="r"),
    }


def _slice_real_day(cache: dict[str, Any], t: int, dev: torch.device, y_day: np.ndarray, lm_day: np.ndarray) -> dict[str, Any]:
    idx = np.flatnonzero(cache["g2_context_mask"][t])
    lo250 = max(0, t - 249)
    x2 = np.asarray(cache["g2_daily"][lo250 : t + 1, idx, :], dtype=np.float32)
    v2 = np.asarray(cache["g2_context_mask"][lo250 : t + 1, idx], dtype=bool)
    if x2.shape[0] < 250:
        pad = 250 - x2.shape[0]
        x2 = np.concatenate([np.zeros((pad, len(idx), x2.shape[-1]), dtype=np.float32), x2], axis=0)
        v2 = np.concatenate([np.zeros((pad, len(idx)), dtype=bool), v2], axis=0)
    x2 = np.transpose(x2, (1, 0, 2))
    v2 = np.transpose(v2, (1, 0))

    lo5 = max(0, t - 4)
    x3 = np.asarray(cache["g3_session"][lo5 : t + 1, idx, :, :], dtype=np.float32)
    v3 = np.asarray(cache["g3_valid"][lo5 : t + 1, idx], dtype=bool)
    if x3.shape[0] < 5:
        pad5 = 5 - x3.shape[0]
        x3 = np.concatenate([np.zeros((pad5, len(idx), 4, x3.shape[-1]), dtype=np.float32), x3], axis=0)
        v3 = np.concatenate([np.zeros((pad5, len(idx)), dtype=bool), v3], axis=0)
    x3 = np.transpose(x3, (1, 0, 2, 3))
    v3 = np.transpose(v3, (1, 0))

    sw = np.asarray(cache["g2_sw_id"][t, idx], dtype=np.int64)
    y_v = y_day[idx]
    lm_v = lm_day[idx] & np.isfinite(y_v)
    y_v = np.where(lm_v, y_v, 0.0).astype(np.float32)

    return {
        "n_ctx": len(idx),
        "x_g2": torch.from_numpy(x2).to(dev, non_blocking=True),
        "v_g2": torch.from_numpy(v2).to(dev, non_blocking=True),
        "x_g3": torch.from_numpy(x3).to(dev, non_blocking=True),
        "v_g3": torch.from_numpy(v3).to(dev, non_blocking=True),
        "sw_id": torch.from_numpy(sw).to(dev, non_blocking=True),
        "g1_macro": torch.from_numpy(np.asarray(cache["g1_macro"][t], dtype=np.float32)).to(dev, non_blocking=True),
        "g1_ind": torch.from_numpy(np.asarray(cache["g1_ind"][t], dtype=np.float32)).to(dev, non_blocking=True),
        "g1_ind_mask": torch.from_numpy(np.asarray(cache["g1_ind_mask"][t], dtype=bool)).to(dev, non_blocking=True),
        "g1_etf": torch.from_numpy(np.asarray(cache["g1_etf"][t], dtype=np.float32)).to(dev, non_blocking=True),
        "g1_etf_mask": torch.from_numpy(np.asarray(cache["g1_etf_mask"][t], dtype=bool)).to(dev, non_blocking=True),
        "y": torch.from_numpy(y_v).to(dev, non_blocking=True),
        "loss_mask": torch.from_numpy(lm_v).to(dev, non_blocking=True),
    }


def run_profile_gate(
    *,
    rung: str = "M",
    n_train_days: int = 25,
    n_val_days: int = 15,
    use_bf16: bool = True,
) -> dict[str, Any]:
    root = quant_root()
    cache_dir = root / "research_reframe" / "l7" / "adapt" / "cache"
    cache = load_real_memmap_cache(cache_dir)
    dates = cache["dates"]
    d_to_i = cache["d_to_i"]
    s_to_i = cache["s_to_i"]
    T, N = len(dates), len(cache["symbols"])

    # Fold 2019Q1: t_k = first trading day >= 2019-01-01; purged train <= 2018-12-20; val = 2019Q1 (2019-01..2019-03)
    t_k = next(i for i, d in enumerate(dates) if d >= dt.date(2019, 1, 1))
    t_q1_end = next(i for i, d in enumerate(dates) if d >= dt.date(2019, 4, 1))
    full_train_days = [i for i in range(250, t_k - 6)]
    full_val_days = list(range(t_k, t_q1_end))

    # Load real hold_resid5 labels ONLY for the small profiled slice of 2019Q1 fold (strictly <= 2019-04-01!)
    meta_p = root / "research_reframe" / "data" / "hist_oos" / "cache" / "meta_2011_2021.parquet"
    tr_sample_days = full_train_days[-n_train_days:]
    val_sample_days = full_val_days[:n_val_days]
    need_dates = {dates[i] for i in tr_sample_days + val_sample_days}
    mdf = (
        pl.scan_parquet(meta_p)
        .select(["symbol", "date", "eligible", "hold_resid5"])
        .filter(pl.col("date").is_in(list(need_dates)))
        .collect()
    )
    y_by_day: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for d_i in tr_sample_days + val_sample_days:
        y_by_day[d_i] = (np.full(N, np.nan, dtype=np.float32), np.zeros(N, dtype=bool))
    for r in mdf.iter_rows():
        sym, d_v, el, hr = r
        di = d_to_i.get(d_v)
        si = s_to_i.get(sym)
        if di is not None and si is not None and di in y_by_day:
            y_by_day[di][0][si] = float(hr) if hr is not None else np.nan
            y_by_day[di][1][si] = bool(el) and (hr is not None) and np.isfinite(hr)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and use_bf16 and torch.cuda.is_bf16_supported()) else torch.float16
    cfg = make_adapt_config(rung, max_sw_vocab=64, max_etf_vocab=64)
    model = AdaptModel(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    d_m = cfg.k_slots * cfg.d_slot
    m_past = torch.randn((59, d_m), device=dev)

    # Pre-slice batches on CPU/pinned so we measure real GPU compute + H2D transfer accurately
    tr_batches = [_slice_real_day(cache, t, dev, *y_by_day[t]) for t in tr_sample_days]
    val_batches = [_slice_real_day(cache, t, dev, *y_by_day[t]) for t in val_sample_days]

    # Warmup 2 steps
    model.train()
    for b in tr_batches[:2]:
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
            out = model.forward_day(
                b["x_g2"], b["v_g2"], b["x_g3"], b["v_g3"], b["sw_id"],
                b["g1_macro"], b["g1_ind"], b["g1_ind_mask"], b["g1_etf"], b["g1_etf_mask"], m_past,
            )
            loss = listnet_loss(out["mu"], b["y"], b["loss_mask"]) + cfg.slot_div_weight * out["slot_div"] + 0.1 * decoupled_variance_nll(out["mu"], out["log_var"], b["y"], b["loss_mask"], model.g4.cal_a, model.g4.cal_b)
        loss.backward()
        opt.step()
    if dev.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(dev)

    # Measure Train (short smoke on 4060!)
    with GpuUtilSampler(0.15) as samp_tr:
        t0 = time.perf_counter()
        for b in tr_batches:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
                out = model.forward_day(
                    b["x_g2"], b["v_g2"], b["x_g3"], b["v_g3"], b["sw_id"],
                    b["g1_macro"], b["g1_ind"], b["g1_ind_mask"], b["g1_etf"], b["g1_etf_mask"], m_past,
                )
                loss = listnet_loss(out["mu"], b["y"], b["loss_mask"]) + cfg.slot_div_weight * out["slot_div"] + 0.1 * decoupled_variance_nll(out["mu"], out["log_var"], b["y"], b["loss_mask"], model.g4.cal_a, model.g4.cal_b)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        tr_sec = time.perf_counter() - t0
    peak_vram_tr = float(torch.cuda.max_memory_allocated(dev) / 2**30) if dev.type == "cuda" else 0.0

    # Measure Val
    model.eval()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    with GpuUtilSampler(0.15) as samp_val:
        t1 = time.perf_counter()
        with torch.no_grad():
            for b in val_batches:
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
                    _ = model.forward_day(
                        b["x_g2"], b["v_g2"], b["x_g3"], b["v_g3"], b["sw_id"],
                        b["g1_macro"], b["g1_ind"], b["g1_ind_mask"], b["g1_etf"], b["g1_etf_mask"], m_past,
                    )
        if dev.type == "cuda":
            torch.cuda.synchronize()
        val_sec = time.perf_counter() - t1
    peak_vram_val = float(torch.cuda.max_memory_allocated(dev) / 2**30) if dev.type == "cuda" else 0.0

    ms_per_train_day = (tr_sec / len(tr_batches)) * 1000.0
    ms_per_val_day = (val_sec / len(val_batches)) * 1000.0
    n_full_tr = len(full_train_days)
    n_full_val = len(full_val_days)
    # Full fold = 3 G2-pre + 3 G3-pre (approx 0.65x full step) + 6 fusion epochs + 6 m-bank refreshes + 1 val pass
    sec_per_fusion_epoch = (ms_per_train_day / 1000.0) * n_full_tr
    sec_per_m_refresh = (ms_per_val_day / 1000.0) * n_full_tr * 0.65
    est_fold_sec = (
        3.0 * sec_per_fusion_epoch * 0.55
        + 3.0 * sec_per_fusion_epoch * 0.20
        + 6.0 * (sec_per_fusion_epoch + sec_per_m_refresh)
        + (ms_per_val_day / 1000.0) * n_full_val
    )

    out = {
        "fold": "2019Q1",
        "rung": rung,
        "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        "amp_dtype": str(amp_dtype),
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "mean_ctx_stocks_train": round(float(np.mean([b["n_ctx"] for b in tr_batches])), 1),
        "mean_ctx_stocks_val": round(float(np.mean([b["n_ctx"] for b in val_batches])), 1),
        "profiled_train_days": len(tr_batches),
        "profiled_val_days": len(val_batches),
        "full_fold_train_days": n_full_tr,
        "full_fold_val_days": n_full_val,
        "train_elapsed_sec": round(tr_sec, 3),
        "val_elapsed_sec": round(val_sec, 3),
        "ms_per_train_day": round(ms_per_train_day, 2),
        "ms_per_val_day": round(ms_per_val_day, 2),
        "train_gpu_util_mean_pct": samp_tr.mean_pct,
        "train_gpu_util_p50_pct": samp_tr.p50_pct,
        "val_gpu_util_mean_pct": samp_val.mean_pct,
        "val_gpu_util_p50_pct": samp_val.p50_pct,
        "peak_vram_train_gib": round(peak_vram_tr, 3),
        "peak_vram_val_gib": round(peak_vram_val, 3),
        "est_sec_per_fusion_epoch": round(sec_per_fusion_epoch, 1),
        "est_wall_hours_per_fold": round(est_fold_sec / 3600.0, 4),
    }
    out_p = root / "research_reframe" / "l7" / "adapt" / "results" / "profile_gate_2019Q1_M.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", default="M")
    ap.add_argument("--n-train-days", type=int, default=25)
    ap.add_argument("--n-val-days", type=int, default=15)
    args = ap.parse_args()
    run_profile_gate(rung=args.rung, n_train_days=args.n_train_days, n_val_days=args.n_val_days)


if __name__ == "__main__":
    main()
