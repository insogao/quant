"""Stage 0 diagnostic round runner (D1-D4 + W7 v2 honesty check). TUNING PANEL BLOCK ONLY (base 20261208).

Job groups (pre-declared, 2026-12-09):
  W3 (D1/D2): rungs S, M x schedules {monthly (v0.2 baseline), off (D2), quarterly cold refit (D1a),
              daily10 = purged fine-tune every day on a 10-day window (D1b)} x panels p0-p4 x seeds 101/202/303,
              capture c_t/m_t.
  D3        : ADAPT_S, monthly schedule, fusion epochs {4,12,24} x LR mult {0.5,1,2}, W1/W2/W4, p0-p4, seed 101.
  D4        : ADAPT_S on W8 {monthly + grad probe + slot-attention entropy, g1_only}, p0-p4, seeds 101/202/303.
  LGBM (CPU): LGBM_89D / LGBM_plus on W3 (3 seeds), W1/W2/W4/W8 (seed 101), W7-v2 (seed 101).
  PARITY    : v0.2 engine (train.py) vs diag engine on W1 p0 s101 (S, monthly).

Usage:
  python -m research_reframe.l7.adapt.diag.run_diag --gpu --worker 0 --n-workers 3 [--rungs S] [--groups W3 D3 D4 PARITY]
  python -m research_reframe.l7.adapt.diag.run_diag --cpu
  python -m research_reframe.l7.adapt.diag.run_diag --list
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "4")

import torch  # noqa: E402

from research_reframe.common.paths import quant_root  # noqa: E402
from research_reframe.l7.adapt.comparators import run_lgbm_synthetic_walkforward  # noqa: E402
from research_reframe.l7.adapt.diag.diag_train import DiagOptions, fit_diag  # noqa: E402
from research_reframe.l7.adapt.gate_v2 import GATE_V2_BASE_SEED, SPENT_GATE_BASE_SEED_V02, TUNING_BASE_SEED  # noqa: E402
from research_reframe.l7.adapt.train import TrainHyperParams, fit_and_predict_adapt_synthetic  # noqa: E402
from research_reframe.nullmarket import adapt_worlds as gen_v1  # noqa: E402
from research_reframe.nullmarket import adapt_worlds_v2 as gen_v2  # noqa: E402

PANELS = (0, 1, 2, 3, 4)
SEEDS3 = (101, 202, 303)
HP0 = TrainHyperParams()

W3_SCHED = {
    "monthly": (DiagOptions(schedule="monthly", capture=True), {}),
    "off": (DiagOptions(schedule="off", capture=True), {}),
    "quarterly": (DiagOptions(schedule="quarterly", quarter_days=60, capture=True), {}),
    "daily10": (DiagOptions(schedule="custom", capture=True), {"monthly_step_days": 1, "finetune_window_days": 10}),
}


def out_root() -> Path:
    return Path(os.environ.get("DIAG_OUT", str(quant_root() / "research_reframe" / "l7" / "adapt" / "results" / "diag")))


def build_jobs() -> list[dict]:
    jobs: list[dict] = []
    for rung in ("S", "M"):
        for sch in W3_SCHED:
            for p in PANELS:
                for s in SEEDS3:
                    jobs.append({"group": "W3", "cfg": f"{rung}_{sch}", "rung": rung, "sched": sch, "world": "W3", "panel": p, "seed": s, "kind": "gpu"})
    for wid in ("W1", "W2", "W4"):
        for ep in (4, 12, 24):
            for lrm in (0.5, 1.0, 2.0):
                for p in PANELS:
                    jobs.append({"group": "D3", "cfg": f"S_ep{ep}_lr{lrm}", "rung": "S", "epochs": ep, "lr_mult": lrm,
                                 "world": wid, "panel": p, "seed": 101, "kind": "gpu"})
    for var in ("monthly", "g1only"):
        for p in PANELS:
            for s in SEEDS3:
                jobs.append({"group": "D4", "cfg": f"S_{var}", "rung": "S", "var": var, "world": "W8", "panel": p, "seed": s, "kind": "gpu"})
    jobs.append({"group": "PARITY", "cfg": "S_v02engine", "rung": "S", "world": "W1", "panel": 0, "seed": 101, "kind": "gpu"})
    for arm in ("LGBM_89D", "LGBM_plus"):
        for p in PANELS:
            for s in SEEDS3:
                jobs.append({"group": "LGBM", "cfg": arm, "world": "W3", "panel": p, "seed": s, "kind": "cpu", "gen": "v1"})
            for wid in ("W1", "W2", "W4", "W8"):
                jobs.append({"group": "LGBM", "cfg": arm, "world": wid, "panel": p, "seed": 101, "kind": "cpu", "gen": "v1"})
            jobs.append({"group": "LGBM", "cfg": arm, "world": "W7v2", "panel": p, "seed": 101, "kind": "cpu", "gen": "v2"})
    return jobs


def ckpt_paths(job: dict) -> tuple[Path, Path]:
    d = out_root() / "ckpts" / job["group"] / job["cfg"]
    d.mkdir(parents=True, exist_ok=True)
    stem = f"{job['world']}_p{job['panel']}_s{job['seed']}"
    return d / f"{stem}.npz", d / f"{stem}.json"


def make_panel(job: dict) -> dict:
    gen = gen_v2 if job.get("gen") == "v2" else gen_v1
    wid = "W7" if job["world"] == "W7v2" else job["world"]
    cfg = gen.WorldConfig(world_id=wid, panel_idx=job["panel"], base_seed=TUNING_BASE_SEED)
    assert cfg.base_seed == TUNING_BASE_SEED and cfg.base_seed not in (SPENT_GATE_BASE_SEED_V02, GATE_V2_BASE_SEED)
    return gen.generate_world_panel(cfg)


def run_job(job: dict, dev: torch.device) -> dict:
    pan = make_panel(job)
    arrays: dict[str, np.ndarray] = {}
    meta: dict = {}
    g = job["group"]
    if g == "W3":
        opts, hp_over = W3_SCHED[job["sched"]]
        out = fit_diag(pan, rung=job["rung"], seed=job["seed"], hp=dataclasses.replace(HP0, **hp_over), opts=opts, device=dev)
    elif g == "D3":
        hp = dataclasses.replace(HP0, epochs_fusion=job["epochs"], lr=HP0.lr * job["lr_mult"])
        out = fit_diag(pan, rung="S", seed=job["seed"], hp=hp, opts=DiagOptions(schedule="monthly"), device=dev)
    elif g == "D4":
        opts = DiagOptions(schedule="monthly", g1_only=(job["var"] == "g1only"), capture=True, grad_probe=True, attn_stats=True)
        out = fit_diag(pan, rung="S", seed=job["seed"], opts=opts, device=dev)
    elif g == "PARITY":
        o1 = fit_and_predict_adapt_synthetic(pan, rung="S", seed=job["seed"], device=dev)
        o2 = fit_diag(pan, rung="S", seed=job["seed"], opts=DiagOptions(schedule="monthly"), device=dev)
        out = {"preds": o2["preds"], "preds_v02": o1["preds"]}
    elif g == "LGBM":
        pr = run_lgbm_synthetic_walkforward(pan, include_g1_plus=(job["cfg"] == "LGBM_plus"), monthly_refit=True, seed=job["seed"], n_jobs=8)
        out = {"preds": pr.astype(np.float32)}
    else:
        raise ValueError(g)
    for k, v in out.items():
        if isinstance(v, np.ndarray):
            arrays[k] = v
        else:
            meta[k] = v
    sl = slice(pan["t_split"], pan["T"] - 6)
    meta["ic"] = round(float(np.nanmean(gen_v1.compute_daily_rank_ic_matrix(arrays["preds"][sl], pan["y_hold_resid5"][sl], pan["loss_mask"][sl]))), 5)
    meta["oracle_ic"] = pan["audit"]["oracle_ic_test_mean"]
    return {"arrays": arrays, "meta": meta}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1)
    ap.add_argument("--rungs", nargs="+", default=["S", "M"])
    ap.add_argument("--groups", nargs="+", default=["W3", "D3", "D4", "PARITY", "LGBM"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-vram-gib", type=float, default=1.6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cfgs", nargs="+", default=None)
    ap.add_argument("--worlds", nargs="+", default=None)
    args = ap.parse_args()
    jobs = build_jobs()
    if args.list:
        from collections import Counter
        print(Counter((j["group"], j["cfg"]) for j in jobs), len(jobs))
        return
    kind = "gpu" if args.gpu else "cpu"
    sel = [j for j in jobs if j["kind"] == kind and j["group"] in args.groups and (j.get("rung", "S") in args.rungs or kind == "cpu")]
    # Heaviest first for better load balance across workers
    cost = {"daily10": 3.0, "quarterly": 3.0}
    sel.sort(key=lambda j: -(cost.get(j.get("sched", ""), 1.0) * (2.0 if j.get("rung") == "M" else 1.0) * (j.get("epochs", 4) / 4.0)))
    if args.cfgs:
        sel = [j for j in sel if j["cfg"] in args.cfgs]
    if args.worlds:
        sel = [j for j in sel if j["world"] in args.worlds]
    sel = [j for i, j in enumerate(sel) if i % args.n_workers == args.worker]
    dev = torch.device(args.device if kind == "gpu" else "cpu")
    if dev.type == "cuda" and args.max_vram_gib > 0:
        tot = torch.cuda.get_device_properties(dev.index or 0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(min(0.95, args.max_vram_gib / tot), device=dev.index or 0)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    n = 0
    for j in sel:
        npz, js = ckpt_paths(j)
        if npz.exists() and js.exists():
            continue
        t0 = time.perf_counter()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        r = run_job(j, dev)
        meta = {**j, **r["meta"], "elapsed_sec": round(time.perf_counter() - t0, 1), "tuning_base_seed": TUNING_BASE_SEED,
                "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"}
        if dev.type == "cuda":
            meta["peak_vram_gib"] = round(torch.cuda.max_memory_allocated(dev) / 2**30, 3)
        np.savez_compressed(npz, **r["arrays"])
        js.write_text(json.dumps(meta, indent=1, default=float), encoding="utf-8")
        n += 1
        print(f"[diag w{args.worker}] {j['group']}/{j['cfg']} {j['world']} p{j['panel']} s{j['seed']}: ic={meta['ic']:+.4f} "
              f"(oracle {meta['oracle_ic']:.3f}) {meta['elapsed_sec']}s", flush=True)
        if args.limit and n >= args.limit:
            break


if __name__ == "__main__":
    main()
