"""E063b: engine sanity check (TUNING block 20261208 only, descriptive).

Phase `capture` (GPU, <=3 single-process workers): re-run the FROZEN v0.3 config's stock path (`stock_only=True`,
schedule `off`) on W1/W2/W3/W8 x p0-p4 x seeds 101/202/303 and capture its learned filter-bank features (T, N, 36)
for every day. These per-seed features define the linear problems below.

Phase `linear` (one CPU process): on each (world, panel, seed) feature set
  L0  closed-form ridge (lam = 1 on standardised features; per-day z-scored label; same rule as the E063 ROCKET ref).
      W3 also: [x, x*regime_true] and [x, x*bayes(2p-1)].
  L1  linear score trained in the EXACT v0.3 fusion loop: ListNet (model.listnet_loss), AdamW lr = 1.5e-3 (the 'rest'
      group), wd 1e-4, 6 epochs, accum 4 days, cosine to 0.1*lr, grad clip 1.0, EMA 0.90, same label/loss_mask
      tensors (_build_day_tensors).
  L2  L1 with per-day MSE on the z-scored label.
  L3  L1 with EMA off, 30 epochs, cosine.
  L4  L1 objective (mean ListNet over train days) minimised by full-batch L-BFGS to convergence.
Inputs: W1/W2 = fb features; W8 = fb + gather tokens (x40); W3 = fb + fb*true regime (L0 also with Bayes).
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from research_reframe.l7.adapt.diag_stage0 import _bayes_w3  # noqa: E402
from research_reframe.l7.adapt.model import listnet_loss  # noqa: E402
from research_reframe.l7.adapt.run_stage0 import _rank_average_ensemble  # noqa: E402
from research_reframe.l7.adapt.train import _build_day_tensors, _update_ema  # noqa: E402
from research_reframe.l7.adapt.v03.engine_v03 import HP_V03, EngineOptions, fit_v03, gather_feats_for_day, group_returns  # noqa: E402
from research_reframe.l7.adapt.v03.model_v03 import V03Config  # noqa: E402
from research_reframe.l7.adapt.v03.run_unit import FROZEN_FILE, PANELS, ROOT, SEEDS, make_panel  # noqa: E402
from research_reframe.nullmarket import adapt_worlds as v1  # noqa: E402

OUT = ROOT / "e063b"
WORLDS = ("W1", "W2", "W3", "W8")
ic_fn = v1.compute_daily_rank_ic_matrix


# ------------------------------------------------------------------------------------------------------ capture
def capture(worker: int, n_workers: int) -> None:
    fz = json.loads(FROZEN_FILE.read_text(encoding="utf-8"))
    arch = dataclasses.replace(V03Config(), **{**fz["arch"], "stock_only": True})
    hp = dataclasses.replace(HP_V03, **fz["hp"])
    jobs = [(w, p, s) for w in WORLDS for p in PANELS for s in SEEDS]
    dev = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(min(0.95, 1.6 / (torch.cuda.get_device_properties(0).total_memory / 2**30)), 0)
    for i, (w, p, s) in enumerate(jobs):
        if i % n_workers != worker:
            continue
        d = OUT / "capture"
        d.mkdir(parents=True, exist_ok=True)
        npz = d / f"{w}_p{p}_s{s}.npz"
        if npz.exists():
            continue
        t0 = time.perf_counter()
        pan = make_panel({"world": w, "panel": p})
        out = fit_v03(pan, cfg=arch, seed=s, hp=hp, device=dev, opts=EngineOptions(schedule="off", capture=False, capture_fb=True))
        np.savez_compressed(npz, preds=out["preds"], fb_feats=out["fb_feats"])
        print(f"[e063b capture w{worker}] {w} p{p} s{s} {time.perf_counter() - t0:.1f}s", flush=True)


# ------------------------------------------------------------------------------------------------------ data
def build_xy(pan: dict, fb: np.ndarray, world: str, ctx_extra: np.ndarray | None):
    """Per-day design rows over the day's t-known context set (same idx as the engine) + the engine's label tensors."""
    T, w0, t_sp = pan["T"], pan["warmup_days"], pan["t_split"]
    ind, brd, board = group_returns(pan) if world == "W8" else (None, None, None)
    days = {}
    for t in range(w0, T):
        b = _build_day_tensors(pan, t, torch.device("cpu"))
        idx = b["idx"]
        if len(idx) == 0:
            continue
        x = fb[t, idx].astype(np.float32)
        if world == "W8":
            x = np.concatenate([x, gather_feats_for_day(t, idx, pan, ind, brd, board) * 40.0], 1)
        if ctx_extra is not None:
            x = np.concatenate([x, x * float(ctx_extra[t])], 1)
        if not np.isfinite(x).all():
            x = np.nan_to_num(x)
        days[t] = (idx, torch.from_numpy(x), b["y"], b["loss_mask"])
    hp = HP_V03
    tr = [t for t in range(w0, t_sp - hp.purge_days) if t in days and pan["loss_mask"][t].sum() >= 10]
    te = [t for t in range(t_sp, T) if t in days]
    return days, tr, te


def _zlab(y: torch.Tensor, m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    yv = y[m]
    return (yv - yv.mean()) / yv.std().clamp_min(1e-6), m


def predict(days, te, score_fn, T, N) -> np.ndarray:
    pr = np.full((T, N), np.nan, np.float32)
    for t in te:
        idx, x, _, _ = days[t]
        pr[t, idx] = score_fn(x)
    return pr


# ------------------------------------------------------------------------------------------------------ models
def ridge_L0(days, tr, lam=1.0):
    X = torch.cat([days[t][1][days[t][3]] for t in tr]).double().numpy()
    Y = torch.cat([_zlab(days[t][2], days[t][3])[0] for t in tr]).double().numpy()
    mu, sd = X.mean(0), X.std(0) + 1e-6
    A = np.c_[(X - mu) / sd, np.ones(len(X))]
    reg = lam * np.eye(A.shape[1])
    reg[-1, -1] = 0
    w = np.linalg.solve(A.T @ A + reg, A.T @ Y)
    return lambda x: (np.c_[(x.double().numpy() - mu) / sd, np.ones(len(x))] @ w).astype(np.float32)


class Lin(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.lin = nn.Linear(d, 1)

    def forward(self, x):
        return self.lin(x).squeeze(-1)


def _loss(kind: str, mu, y, m):
    from research_reframe.l7.adapt.v03.engine_v03 import rank_loss
    return rank_loss(kind, mu, y, m)


def loop_fit(days, tr, d, *, seed: int, loss: str = "listnet", epochs: int = 6, ema: bool = True):
    """The v0.3 fusion loop (engine_v03.train_cold), restricted to a linear score."""
    hp = HP_V03
    torch.manual_seed(seed)
    model = Lin(d)
    lr = hp.lr * 1.5
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=hp.weight_decay)
    acc_k = max(1, hp.accum_days)
    steps = max(1, math.ceil(len(tr) / acc_k)) * epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=hp.lr * 0.1)
    ema_m = copy.deepcopy(model)
    rng = np.random.default_rng(seed + 999)
    for _ in range(epochs):
        order = rng.permutation(tr)
        opt.zero_grad(set_to_none=True)
        n_acc = 0
        for i, t in enumerate(order):
            _, x, y, m = days[int(t)]
            l = _loss(loss, model(x), y, m) / acc_k
            l.backward()
            n_acc += 1
            if n_acc == acc_k or i == len(order) - 1:
                nn.utils.clip_grad_norm_(model.parameters(), hp.grad_clip)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                if ema:
                    _update_ema(ema_m, model, hp.ema_decay)
                n_acc = 0
    final = ema_m if ema else model
    final.eval()
    with torch.no_grad():
        return lambda x: final(x).detach().numpy(), final


def lbfgs_fit(days, tr, d, *, seed: int):
    torch.manual_seed(seed)
    model = Lin(d)
    opt = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=500, tolerance_grad=1e-9, tolerance_change=1e-12,
                            history_size=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        l = sum(listnet_loss(model(days[t][1]), days[t][2], days[t][3]) for t in tr) / len(tr)
        l.backward()
        return l

    for _ in range(4):
        opt.step(closure)
    model.eval()
    with torch.no_grad():
        return lambda x: model(x).detach().numpy(), model


def train_objective(days, tr, model) -> float:
    with torch.no_grad():
        return float(sum(listnet_loss(model(days[t][1]), days[t][2], days[t][3]) for t in tr) / len(tr))


# ------------------------------------------------------------------------------------------------------ linear phase
def run_linear() -> dict:
    torch.set_num_threads(8)
    res = {}
    for w in WORLDS:
        per_arm: dict[str, list] = {}
        for p in PANELS:
            pan = make_panel({"world": w, "panel": p})
            T, N = pan["T"], pan["N"]
            sl = slice(pan["t_split"], T - 6)
            oic = pan["audit"]["oracle_ic_test_mean"]
            truth = pan["audit"]["regime"].astype(np.float32) if w == "W3" else None
            bayes = (2 * _bayes_w3(pan)[1] - 1).astype(np.float32) if w == "W3" else None
            preds: dict[str, list] = {}
            objs: dict[str, list] = {}
            for s in SEEDS:
                z = np.load(OUT / "capture" / f"{w}_p{p}_s{s}.npz")
                fb = z["fb_feats"].astype(np.float32)
                preds.setdefault("deep_stock_path", []).append(z["preds"])
                variants = [("", truth)] if w == "W3" else [("", None)]
                for tag, extra in variants:
                    days, tr, te = build_xy(pan, fb, w, extra)
                    d = next(iter(days.values()))[1].shape[1]
                    f0 = ridge_L0(days, tr)
                    preds.setdefault("L0_ridge", []).append(predict(days, te, f0, T, N))
                    for name, kw in (("L1_listnet_loop", {}), ("L2_mse_loop", {"loss": "mse"}), ("L3_listnet_noEMA_30ep", {"epochs": 30, "ema": False})):
                        f, mdl = loop_fit(days, tr, d, seed=s, **kw)
                        preds.setdefault(name, []).append(predict(days, te, f, T, N))
                        objs.setdefault(name, []).append(train_objective(days, tr, mdl))
                    f4, m4 = lbfgs_fit(days, tr, d, seed=s)
                    preds.setdefault("L4_listnet_lbfgs", []).append(predict(days, te, f4, T, N))
                    objs.setdefault("L4_listnet_lbfgs", []).append(train_objective(days, tr, m4))
                if w == "W3":
                    for name, extra in (("L0_ridge_x_bayes", bayes), ("L0_ridge_no_ctx", None)):
                        days, tr, te = build_xy(pan, fb, w, extra)
                        preds.setdefault(name, []).append(predict(days, te, ridge_L0(days, tr), T, N))
            for arm, pl in preds.items():
                e = _rank_average_ensemble(pl, pan["g2_context_mask"])
                r = float(np.nanmean(ic_fn(e[sl], pan["y_hold_resid5"][sl], pan["loss_mask"][sl]))) / oic
                single = [float(np.nanmean(ic_fn(x[sl], pan["y_hold_resid5"][sl], pan["loss_mask"][sl]))) / oic for x in pl]
                per_arm.setdefault(arm, []).append({"ens": r, "single_mean": float(np.mean(single)),
                                                    "train_listnet_obj": float(np.mean(objs[arm])) if arm in objs else None})
            print(f"[e063b linear] {w} p{p}: " + ", ".join(f"{a}={v[-1]['ens']:.3f}" for a, v in per_arm.items()), flush=True)
        res[w] = {a: {"ens_med": round(float(np.median([x["ens"] for x in v])), 4),
                      "single_med": round(float(np.median([x["single_mean"] for x in v])), 4),
                      "train_obj_med": (round(float(np.median([x["train_listnet_obj"] for x in v])), 5) if v[0]["train_listnet_obj"] is not None else None),
                      "per_panel": [round(x["ens"], 3) for x in v]} for a, v in per_arm.items()}
    (OUT / "e063b_results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("capture", "linear"), required=True)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1)
    a = ap.parse_args()
    if a.phase == "capture":
        capture(a.worker, a.n_workers)
    else:
        print(json.dumps(run_linear(), indent=1))


if __name__ == "__main__":
    main()
