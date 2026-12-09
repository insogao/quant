"""E063 ADAPT v0.3 unit checks on the TUNING block (base 20261208) — one Python process per worker, many fits each.

Phases (results/v03_unit/<phase>/...):
  cycle1 / cycle2 : core checks per config (U1 stock path W1/W2/W4; U2 W3 full; U3 W8 rows A/B/C; U4 W0 + W7v2;
                    U2-oracle (true regime, Bayes 2p-1) for the first config of the cycle; U5 W9 only when --final).
  ablation        : on the frozen config: each change off in turn + the v0.2 baseline in this engine.
  lgbm            : LGBM_89D references not already in E062D (W0, W9), seed 101, same tuning panels.

Every config is logged to results/v03_unit/<phase>/configs.json with a sha256 config hash.

Usage:
  python -m research_reframe.l7.adapt.v03.run_unit --phase cycle1 --worker 0 --n-workers 3
  python -m research_reframe.l7.adapt.v03.run_unit --phase lgbm --cpu
  python -m research_reframe.l7.adapt.v03.run_unit --phase cycle1 --list
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from research_reframe.common.paths import quant_root  # noqa: E402
from research_reframe.l7.adapt.comparators import run_lgbm_synthetic_walkforward  # noqa: E402
from research_reframe.l7.adapt.diag_stage0 import _bayes_w3  # noqa: E402
from research_reframe.l7.adapt.gate_v2 import GATE_V2_BASE_SEED, SPENT_GATE_BASE_SEED_V02, TUNING_BASE_SEED  # noqa: E402
from research_reframe.l7.adapt.v03.engine_v03 import HP_V03, EngineOptions, fit_v03  # noqa: E402
from research_reframe.l7.adapt.v03.model_v03 import V03Config  # noqa: E402
from research_reframe.nullmarket import adapt_worlds as gen_v1  # noqa: E402
from research_reframe.nullmarket import adapt_worlds_v2 as gen_v2  # noqa: E402

PANELS = (0, 1, 2, 3, 4)
SEEDS = (101, 202, 303)
ROOT = quant_root() / "research_reframe" / "l7" / "adapt" / "results" / "v03_unit"

# ------------------------------------------------------------------------------------------------ config registry
# Each entry: name -> {"arch": V03Config overrides, "hp": TrainHyperParams overrides}. Cycle lists are append-only.
CYCLES: dict[str, list[dict]] = {
    "cycle1": [
        {"name": "c1_wd1e-4", "arch": {}, "hp": {"weight_decay": 1e-4}},
        {"name": "c1_wd1e-3", "arch": {}, "hp": {"weight_decay": 1e-3}},
    ],
    # declared in cycle1/NOTE_CYCLE1.md before any cycle-2 fit; base = cycle-1 winner c1_wd1e-4
    "cycle2": [
        {"name": "c2_hskip", "arch": {"h_skip": "on"}, "hp": {"weight_decay": 1e-4}},
        {"name": "c2_hskip_nopatch", "arch": {"h_skip": "on", "g2_patch": "off"}, "hp": {"weight_decay": 1e-4}},
        {"name": "c2_hskip_nopatch_ep3", "arch": {"h_skip": "on", "g2_patch": "off"}, "hp": {"weight_decay": 1e-4, "epochs_fusion": 3}},
    ],
}
# E064 / v0.3.1: declared by the architect before any v0.3.1 fit (one cycle, exactly 2 configs, then freeze)
CYCLES["v031"] = [
    {"name": "v031_A", "arch": {"loss": "mse"}, "hp": {"weight_decay": 1e-4}},
    {"name": "v031_B", "arch": {"h_skip": "on", "loss": "mse"}, "hp": {"weight_decay": 1e-4, "epochs_fusion": 30, "ema_decay": 0.0}},
]
FROZEN_FILE = ROOT / "FROZEN_CONFIG.json"
ROOT_V031 = ROOT.parent / "v031_unit"
FROZEN_FILE_V031 = ROOT_V031 / "FROZEN_CONFIG.json"


def root_for(phase: str) -> Path:
    return ROOT_V031 if phase.startswith("v031") else ROOT


_LATE_DEFAULTS = {"h_skip": "off", "g2_patch": "on", "loss": "listnet"}  # dropped at default so earlier hashes are stable


def cfg_hash(entry: dict) -> str:
    arch = dataclasses.asdict(dataclasses.replace(V03Config(), **entry["arch"]))
    for k, v in _LATE_DEFAULTS.items():
        if arch.get(k) == v:
            arch.pop(k)
    hp = dataclasses.asdict(dataclasses.replace(HP_V03, **entry["hp"]))
    return hashlib.sha256(json.dumps({"arch": arch, "hp": hp}, sort_keys=True).encode()).hexdigest()[:16]


def _jobs_for_config(phase: str, entry: dict, *, oracle: bool, final: bool) -> list[dict]:
    J = []
    n = entry["name"]

    fb_all = phase.startswith("v031")  # v0.3.1: capture filter-bank features on every fit (L0 ridge ceiling per check)

    def add(check, world, arch_over, seeds=SEEDS, **kw):
        for p in PANELS:
            for s in seeds:
                J.append({"phase": phase, "cfg": n, "check": check, "world": world, "panel": p, "seed": s,
                          "arch": {**entry["arch"], **arch_over}, "hp": entry["hp"], **({"capture_fb_all": True} if fb_all else {}), **kw})

    for w in ("W1", "W2", "W4"):
        add("U1", w, {"stock_only": True}, capture_fb=True)
    add("U2", "W3", {})
    if oracle:
        add("U2oracle_truth", "W3", {"ctx_override_dim": 1}, ctx="truth")
        add("U2oracle_bayes", "W3", {"ctx_override_dim": 1}, ctx="bayes")
    add("U3A", "W8", {"compressor": "off", "ctx_skip": "on", "gather": "on"})
    add("U3B", "W8", {"compressor": "slotcomp", "ctx_skip": "off", "gather": "off"})
    add("U3C", "W8", {})
    add("U4", "W0", {})
    add("U4", "W7v2", {}, gen="v2")
    if final:
        add("U5", "W9", {})
    return J


ABLATIONS = [
    ("abl_film", {"head": "film"}, ("W3", "W8"), False),
    ("abl_gather_off", {"gather": "off"}, ("W3", "W8"), False),
    ("abl_fb_off", {"filterbank": "off"}, ("W1", "W2", "W4"), True),
    ("abl_fb_hardrank", {"filterbank": "hardrank"}, ("W1", "W2", "W4"), True),
    ("abl_comp_v02", {"compressor": "v02"}, ("W3", "W8"), False),
    ("abl_skip_off", {"ctx_skip": "off"}, ("W3", "W8"), False),
    ("v02_baseline", {"head": "film", "gather": "off", "filterbank": "off", "compressor": "v02", "ctx_skip": "off"},
     ("W1", "W2", "W4", "W3", "W8"), False),
    ("frozen_w9", {}, ("W9",), False),   # U5 sentinel for the frozen config (cycle-1 configs did not run U5)
]
ABLATIONS_V031 = [a for a in ABLATIONS if a[0] != "frozen_w9"] + [
    ("abl_listnet_stock", {"loss": "listnet"}, ("W1", "W2", "W4"), True),
    ("abl_listnet", {"loss": "listnet"}, ("W3", "W8"), False),
]


def build_jobs(phase: str, final: bool = False) -> list[dict]:
    if phase in CYCLES:
        J = []
        v031 = phase == "v031"
        for i, e in enumerate(CYCLES[phase]):
            J += _jobs_for_config(phase, e, oracle=(i == 0 or v031), final=(final or v031))
        return J
    if phase in ("ablation", "v031_ablation"):
        v031 = phase == "v031_ablation"
        fz = json.loads((FROZEN_FILE_V031 if v031 else FROZEN_FILE).read_text(encoding="utf-8"))
        J = []
        for name, over, worlds, stock in (ABLATIONS_V031 if v031 else ABLATIONS):
            for w in worlds:
                for p in PANELS:
                    for s in SEEDS:
                        J.append({"phase": phase, "cfg": name, "check": name, "world": w, "panel": p, "seed": s,
                                  "arch": {**fz["arch"], **over, **({"stock_only": True} if stock else {})}, "hp": fz["hp"]})
        return J
    if phase == "lgbm":
        return [{"phase": "lgbm", "cfg": "LGBM_89D", "check": "ref", "world": w, "panel": p, "seed": 101, "kind": "cpu"}
                for w in ("W0", "W9") for p in PANELS]
    raise ValueError(phase)


def ckpt(job: dict) -> tuple[Path, Path]:
    d = root_for(job["phase"]) / job["phase"] / job["cfg"] / job["check"]
    d.mkdir(parents=True, exist_ok=True)
    stem = f"{job['world']}_p{job['panel']}_s{job['seed']}"
    return d / f"{stem}.npz", d / f"{stem}.json"


def make_panel(job: dict) -> dict:
    gen = gen_v2 if job.get("gen") == "v2" or job["world"] == "W7v2" else gen_v1
    wid = "W7" if job["world"] == "W7v2" else job["world"]
    cfg = gen.WorldConfig(world_id=wid, panel_idx=job["panel"], base_seed=TUNING_BASE_SEED)
    assert cfg.base_seed == TUNING_BASE_SEED and cfg.base_seed not in (SPENT_GATE_BASE_SEED_V02, GATE_V2_BASE_SEED)
    return gen.generate_world_panel(cfg)


def run_job(job: dict, dev: torch.device) -> tuple[dict, dict]:
    pan = make_panel(job)
    sl = slice(pan["t_split"], pan["T"] - 6)
    if job.get("kind") == "cpu":
        pr = run_lgbm_synthetic_walkforward(pan, include_g1_plus=False, monthly_refit=True, seed=job["seed"], n_jobs=8)
        arrays, meta = {"preds": pr.astype(np.float32)}, {}
    else:
        arch = dataclasses.replace(V03Config(), **job["arch"])
        hp = dataclasses.replace(HP_V03, **job["hp"])
        ctx = None
        if job.get("ctx") == "truth":
            ctx = pan["audit"]["regime"].astype(np.float32).reshape(-1, 1)
        elif job.get("ctx") == "bayes":
            _, pp, _, _ = _bayes_w3(pan)
            ctx = (2.0 * pp - 1.0).astype(np.float32).reshape(-1, 1)
        out = fit_v03(pan, cfg=arch, seed=job["seed"], hp=hp, device=dev, ctx_override=ctx,
                      opts=EngineOptions(schedule="off", capture=True, capture_fb=bool(job.get("capture_fb_all")) or (bool(job.get("capture_fb")) and job["seed"] == 101)))
        arrays = {k: v for k, v in out.items() if isinstance(v, np.ndarray)}
        meta = {k: v for k, v in out.items() if not isinstance(v, np.ndarray)}
        meta["config_hash"] = cfg_hash({"arch": job["arch"], "hp": job["hp"]})
    meta["ic"] = round(float(np.nanmean(gen_v1.compute_daily_rank_ic_matrix(arrays["preds"][sl], pan["y_hold_resid5"][sl], pan["loss_mask"][sl]))), 5)
    meta["oracle_ic"] = pan["audit"]["oracle_ic_test_mean"]
    return arrays, meta


def write_config_log(phase: str) -> None:
    if phase not in CYCLES and phase not in ("ablation", "v031_ablation"):
        return
    p = root_for(phase) / phase / "configs.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    if phase in CYCLES:
        rows = [{**e, "config_hash": cfg_hash(e), "arch_full": dataclasses.asdict(dataclasses.replace(V03Config(), **e["arch"])),
                 "hp_full": dataclasses.asdict(dataclasses.replace(HP_V03, **e["hp"]))} for e in CYCLES[phase]]
    else:
        v031 = phase == "v031_ablation"
        fz = json.loads((FROZEN_FILE_V031 if v031 else FROZEN_FILE).read_text(encoding="utf-8"))
        rows = [{"name": n, "arch": {**fz["arch"], **o}, "hp": fz["hp"], "worlds": list(w), "stock_only": s,
                 "config_hash": cfg_hash({"arch": {**fz["arch"], **o, **({"stock_only": True} if s else {})}, "hp": fz["hp"]})}
                for n, o, w, s in (ABLATIONS_V031 if v031 else ABLATIONS)]
    p.write_text(json.dumps(rows, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", nargs="+", default=None, help="restrict to these checks")
    ap.add_argument("--max-vram-gib", type=float, default=1.6)
    a = ap.parse_args()
    jobs = build_jobs(a.phase, final=a.final)
    if a.only:
        jobs = [j for j in jobs if j["check"] in a.only]
    if a.list:
        from collections import Counter
        print(Counter((j["cfg"], j["check"], j["world"]) for j in jobs), len(jobs))
        return
    if a.worker == 0:
        write_config_log(a.phase)
    jobs = [j for i, j in enumerate(jobs) if i % a.n_workers == a.worker]
    dev = torch.device("cpu" if a.cpu else "cuda:0")
    if dev.type == "cuda":
        tot = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(min(0.95, a.max_vram_gib / tot), device=0)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    n = 0
    for j in jobs:
        npz, js = ckpt(j)
        if npz.exists() and js.exists():
            continue
        t0 = time.perf_counter()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        arrays, meta = run_job(j, dev)
        meta = {**{k: v for k, v in j.items() if k not in ("arch", "hp")}, **meta, "arch": j.get("arch"), "hp": j.get("hp"),
                "elapsed_sec": round(time.perf_counter() - t0, 1), "tuning_base_seed": TUNING_BASE_SEED}
        if dev.type == "cuda":
            meta["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        np.savez_compressed(npz, **arrays)
        js.write_text(json.dumps(meta, indent=1, default=float), encoding="utf-8")
        n += 1
        print(f"[v03 {a.phase} w{a.worker}] {j['cfg']}/{j['check']} {j['world']} p{j['panel']} s{j['seed']}: ic={meta['ic']:+.4f} "
              f"(oracle {meta['oracle_ic']:.3f}) {meta['elapsed_sec']}s", flush=True)
        if a.limit and n >= a.limit:
            break


if __name__ == "__main__":
    main()
