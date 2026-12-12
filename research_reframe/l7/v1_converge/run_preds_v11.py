"""V1.1 walk-forward prediction driver (spec `l7_design/L7_V1_1_NN_SPEC_v0.1.md`): N_V1 / L_V1 inputs + Block G / B6 arms.

Arms (2x2): base (107) | G (+82 Block G ranks) | B6 (+V0, TOPRED) | GB6 (+both). Training eligibility is identical across
arms and identical to N_V1 / L_V1 (`exclude_pre_bse=False`, architect 2026-12-12); N005 rows are excluded at evaluation.
The NN base arm is N_V1 itself (not re-run); the LGBM base arm is L_V1 seeds 20261128..30.

Machine independence: every (leg, seed, fold) is a pure function of its inputs (seeded per fold exactly as N_V1:
`seed + 1009 * fold`), so any machine may compute any fold. With `--claim-store`, machines pull work dynamically:
a fold is skipped if its checkpoint exists (locally or in the store) or a fresh claim by another machine exists;
otherwise this machine claims it, trains, uploads the checkpoint. Claims older than `--stale-hours` are re-taken.
Rented GPUs simply run the same command with their own `--vm-tag`.

STRICT ZERO-OUTCOME RULE for training/assembly (as run_preds.py). `--gate-f046` is the only outcome-touching mode: one
fold (2024-10-08 .. 2024-12-31, replication span), compared with the existing N_V1 checkpoint (bug checks only).

    python -m research_reframe.l7.v1_converge.run_preds_v11 --gate-f046 --vm-tag a
    python -m research_reframe.l7.v1_converge.run_preds_v11 --model nn --arm G --seeds 20261205,20261206,20261207 \
        --claim-store gdA:quant_colab/results/V11 --vm-tag a
    python -m research_reframe.l7.v1_converge.run_preds_v11 --assemble --model nn --arm G --claim-store gdA:quant_colab/results/V11
"""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np

from research_reframe.common.paths import quant_root
from research_reframe.common.resources import tree_rss_gib
from research_reframe.common.walkforward import build_refit_schedule, select_pred_indices, select_train_indices

ARMS = {"base": (), "G": ("G",), "B6": ("B6",), "GB6": ("G", "B6")}
NN_SEEDS = (20261205, 20261206, 20261207)
LGBM_SEEDS = (20261128, 20261129, 20261130)
PRED_START, PRED_END = dt.date(2013, 4, 1), dt.date(2024, 12, 31)
OUT_DEFAULT = quant_root() / "research_reframe" / "l7" / "v1_converge" / "results" / "preds_v11"
F046_REF = quant_root() / "research_reframe" / "l7" / "v1_converge" / "results" / "preds" / "_ckpt_N_V1"
GATE = {"min_pooled_corr": 0.70, "max_abs_ic_diff": 0.01}


def leg_name(model: str, arm: str) -> str:
    return f"{'N' if model == 'nn' else 'L'}_V11_{arm}"


def ckpt_name(seed: int, fi: int, t_k: Any) -> str:
    return f"s{seed}_f{fi:03d}_{t_k}.npz"


# --------------------------------------------------------------------------------------------- claim stores
class Store(Protocol):
    def exists(self, rel: str) -> bool: ...
    def get(self, rel: str, dst: Path) -> bool: ...
    def put(self, src: Path, rel: str) -> None: ...
    def read_text(self, rel: str) -> str | None: ...


class LocalDirStore:
    """Shared directory (tests, Kaggle dataset dir, a mounted Drive)."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def exists(self, rel: str) -> bool:
        return (self.root / rel).exists()

    def get(self, rel: str, dst: Path) -> bool:
        if not self.exists(rel):
            return False
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.root / rel, dst)
        return True

    def put(self, src: Path, rel: str) -> None:
        (self.root / rel).parent.mkdir(parents=True, exist_ok=True)
        tmp = self.root / (rel + ".part")
        shutil.copy2(src, tmp)
        os.replace(tmp, self.root / rel)

    def read_text(self, rel: str) -> str | None:
        p = self.root / rel
        return p.read_text(encoding="utf-8") if p.exists() else None


class RcloneStore:
    """rclone remote (Colab / rented GPU). One rclone call per fold event (VM side; not the local Windows box)."""

    def __init__(self, remote: str) -> None:
        self.remote = remote.rstrip("/")

    def _run(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["rclone", *args], capture_output=True, text=True, check=False)

    def exists(self, rel: str) -> bool:
        r = self._run("lsf", f"{self.remote}/{rel}")
        return r.returncode == 0 and bool(r.stdout.strip())

    def get(self, rel: str, dst: Path) -> bool:
        dst.parent.mkdir(parents=True, exist_ok=True)
        return self._run("copyto", f"{self.remote}/{rel}", str(dst)).returncode == 0 and dst.exists()

    def put(self, src: Path, rel: str) -> None:
        self._run("copyto", str(src), f"{self.remote}/{rel}", "--checksum")

    def read_text(self, rel: str) -> str | None:
        r = self._run("cat", f"{self.remote}/{rel}")
        return r.stdout if r.returncode == 0 and r.stdout else None


def make_store(spec: str | None) -> Store | None:
    if not spec:
        return None
    return RcloneStore(spec) if ":" in spec and not Path(spec).exists() else LocalDirStore(Path(spec))


def try_claim(store: Store, rel_claim: str, vm_tag: str, stale_hours: float, now: float | None = None,
              confirm_wait: float = 2.0) -> bool:
    """Claim a work item. False if a fresh claim by ANOTHER tag exists. Write-then-reread guards simple races."""
    now = time.time() if now is None else now
    txt = store.read_text(rel_claim)
    if txt:
        try:
            c = json.loads(txt)
            if c.get("vm_tag") != vm_tag and now - float(c.get("t", 0)) < stale_hours * 3600:
                return False
        except Exception:
            pass
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "claim.json"
        p.write_text(json.dumps({"vm_tag": vm_tag, "t": now, "host": os.environ.get("HOSTNAME", "")}), encoding="utf-8")
        store.put(p, rel_claim)
    if confirm_wait:
        time.sleep(confirm_wait)
    c2 = store.read_text(rel_claim)
    try:
        return json.loads(c2 or "{}").get("vm_tag") == vm_tag
    except Exception:
        return False


def plan_order(n_folds: int, f_lo: int, f_hi: int) -> list[int]:
    """Largest (latest) folds first: shortens the tail when several machines share one seed."""
    return list(range(min(f_hi, n_folds) - 1, max(f_lo, 0) - 1, -1))


# --------------------------------------------------------------------------------------------- training legs
def _load(arm: str, data_root: Path | None):
    from research_reframe.l7.v1_converge.features_v11 import load_v11_matrix

    return load_v11_matrix(ARMS[arm], data_root, exclude_pre_bse=False)


def _fit_fold(model: str, x_all, y, row_dates, label_end, elig, fold, fi: int, seed: int, a) -> tuple[np.ndarray, np.ndarray, dict]:
    from research_reframe.l7.noise.study_noise import FC_START, L1_N_EST, L1_PARAMS

    if model == "nn":
        import torch

        from research_reframe.l7.v1_converge.n_v1 import fit_and_predict_n_v1_fold, make_n_v1_config

        cfg = make_n_v1_config(n_features=int(x_all.shape[1]), loss_type="pearson_ic", epochs=a.epochs, seed=int(seed) + fi * 1009,
                               micro_days=(a.micro_days or None), amp_dtype=a.amp_dtype)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        return fit_and_predict_n_v1_fold(x_all, y, row_dates, label_end, elig, fold, cfg, fc_start=FC_START, device=dev,
                                         max_gpu_dataset_gib=a.max_gpu_dataset_gib, monitor_train_val=False)
    from lightgbm import LGBMRegressor

    tr_idx, tr_w = select_train_indices(row_dates, label_end, elig, np.isfinite(y), fold.t_k, "expanding", fc_start=FC_START)
    pr_idx = select_pred_indices(row_dates, elig, fold.t_k, fold.t_next)
    if len(tr_idx) == 0 or len(pr_idx) == 0:
        return pr_idx, np.empty(0, np.float32), {"skipped": True}
    mcs = max(200, int(round(L1_PARAMS["min_child_frac"] * len(tr_idx))))
    mdl = LGBMRegressor(n_estimators=L1_N_EST, num_leaves=L1_PARAMS["num_leaves"], min_child_samples=mcs, learning_rate=0.05,
                        colsample_bytree=L1_PARAMS["colsample_bytree"], subsample=0.8, subsample_freq=1, reg_lambda=L1_PARAMS["reg_lambda"],
                        n_jobs=int(a.n_jobs), random_state=int(seed), feature_fraction_seed=int(seed), bagging_seed=int(seed),
                        data_random_seed=int(seed), deterministic=True, force_col_wise=True, verbosity=-1)
    mdl.fit(np.asarray(x_all[tr_idx], dtype=np.float32), y[tr_idx], sample_weight=tr_w)
    return pr_idx, mdl.predict(np.asarray(x_all[pr_idx], dtype=np.float32)).astype(np.float32), {"n_train_rows": int(len(tr_idx))}


def run_leg(a) -> dict[str, Any]:
    from research_reframe.l7.v1_converge.n_v1 import N_V1_LABEL_NAME, assert_rank_target, v1_code_fingerprint

    meta, x_all, y, row_dates, label_end, elig, feat_names = _load(a.arm, a.data_root)
    assert_rank_target(y[elig], f"run_preds_v11:{a.model}:{a.arm}")
    cal = [dt.date.fromisoformat(str(d)) for d in np.unique(row_dates)]
    folds = build_refit_schedule(cal, start_date=PRED_START, end_date=PRED_END, step="quarterly" if a.model == "nn" else "monthly")
    leg = leg_name(a.model, a.arm)
    ck = a.out_dir / f"_ckpt_{leg}"
    ck.mkdir(parents=True, exist_ok=True)
    store = make_store(a.claim_store)
    f_hi = len(folds) if a.fold_end < 0 else a.fold_end
    print(f"[{leg}] {x_all.shape[0]:,} x {x_all.shape[1]} ({len(feat_names)} names), {len(folds)} folds, seeds={a.seeds}, store={a.claim_store}, vm={a.vm_tag}", flush=True)
    done = 0
    for sd in a.seeds:
        for fi in plan_order(len(folds), a.fold_start, f_hi):
            fold = folds[fi]
            name = ckpt_name(sd, fi, fold.t_k)
            local = ck / name
            rel = f"_ckpt_{leg}/{name}"
            if local.exists() or (store is not None and store.exists(rel)):
                continue
            rel_claim = f"_claims/{leg}/{name}.claim.json"
            if store is not None and not try_claim(store, rel_claim, a.vm_tag, a.stale_hours):
                continue
            t0 = time.time()
            pr_idx, pr_vals, info = _fit_fold(a.model, x_all, y, row_dates, label_end, elig, fold, fi, sd, a)
            if info.get("skipped"):
                continue
            np.savez_compressed(local, pr_idx=pr_idx.astype(np.int64), preds=pr_vals.astype(np.float32), label=np.array(N_V1_LABEL_NAME),
                                arm=np.array(a.arm), model=np.array(a.model), n_features=np.array(int(x_all.shape[1]), dtype=np.int32),
                                feature_names=np.array(feat_names), code_fingerprint=np.array(v1_code_fingerprint()), vm_tag=np.array(a.vm_tag),
                                micro_days=np.array(int(a.micro_days), dtype=np.int32), amp_dtype=np.array(a.amp_dtype))
            if store is not None:
                store.put(local, rel)
            done += 1
            print(f"[{leg} s{sd}] fold {fi} ({fold.t_k}) {time.time() - t0:.0f}s rss={tree_rss_gib():.2f}GiB {info.get('peak_vram_reserved_gib', '')}", flush=True)
            gc.collect()
    return {"leg": leg, "folds_trained_here": done}


def assemble(a) -> dict[str, Any]:
    """All folds of every seed present (pulled from the store if needed) -> per-seed parquet + manifest (zero outcomes)."""
    from research_reframe.l7.v1_converge.n_v1 import load_2011_2024_107_matrix
    from research_reframe.l7.v1_converge.run_preds import _load_verified_ckpt, _save_seed_parquet

    meta, _x, _y, row_dates, _le, _el = load_2011_2024_107_matrix(a.data_root)
    del _x
    gc.collect()
    cal = [dt.date.fromisoformat(str(d)) for d in np.unique(row_dates)]
    folds = build_refit_schedule(cal, start_date=PRED_START, end_date=PRED_END, step="quarterly" if a.model == "nn" else "monthly")
    leg = leg_name(a.model, a.arm)
    ck = a.out_dir / f"_ckpt_{leg}"
    store = make_store(a.claim_store)
    out = {}
    for sd in a.seeds:
        preds = np.full(len(row_dates), np.nan, dtype=np.float32)
        missing = []
        for fi, fold in enumerate(folds):
            name = ckpt_name(sd, fi, fold.t_k)
            if not (ck / name).exists() and store is not None:
                store.get(f"_ckpt_{leg}/{name}", ck / name)
            if not (ck / name).exists():
                missing.append(fi)
                continue
            idx, v = _load_verified_ckpt(ck / name)
            preds[idx] = v
        if missing:
            out[str(sd)] = {"missing_folds": missing}
            continue
        out[str(sd)] = _save_seed_parquet(a.out_dir / f"{leg}_s{sd}.parquet", meta, row_dates, preds)
    (a.out_dir / f"MANIFEST_{leg}.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return out


def gate_f046(a) -> dict[str, Any]:
    """Re-run N_V1 fold 46 (seed 20261205) through THIS driver's loader (arm base) and compare with the stored N_V1
    checkpoint: identical pr_idx, pooled corr >= 0.70 (catches misalignment; GPU runs are not bit-reproducible) and
    |mean daily rank IC diff| <= 0.01 (y_rank5, replication span). Bug checks only, not a precision gate."""
    from scipy.stats import spearmanr

    from research_reframe.l7.v1_converge.run_preds import _load_verified_ckpt

    meta, x_all, y, row_dates, label_end, elig, _ = _load("base", a.data_root)
    cal = [dt.date.fromisoformat(str(d)) for d in np.unique(row_dates)]
    folds = build_refit_schedule(cal, start_date=PRED_START, end_date=PRED_END, step="quarterly")
    fi = 46
    ref_p = next(F046_REF.glob(f"s20261205_f{fi:03d}_*.npz"))
    r_idx, r_val = _load_verified_ckpt(ref_p)
    pr_idx, pr_vals, info = _fit_fold("nn", x_all, y, row_dates, label_end, elig, folds[fi], fi, 20261205, a)
    same_idx = bool(np.array_equal(np.asarray(r_idx), np.asarray(pr_idx)))
    corr = float(np.corrcoef(r_val.astype(np.float64), pr_vals.astype(np.float64))[0, 1]) if same_idx else float("nan")

    def daily_ic(idx, v):
        d = row_dates[idx]
        ics = []
        for u in np.unique(d):
            m = d == u
            yy = y[idx][m]
            ok = np.isfinite(yy)
            if ok.sum() > 30:
                ics.append(spearmanr(v[m][ok], yy[ok]).statistic)
        return float(np.mean(ics))

    ic_ref, ic_new = daily_ic(r_idx, r_val), daily_ic(pr_idx, pr_vals)
    res = {"fold": str(folds[fi].t_k), "same_pr_idx": same_idx, "pooled_corr": round(corr, 4), "ic_ref": round(ic_ref, 4),
           "ic_new": round(ic_new, 4), "abs_ic_diff": round(abs(ic_ref - ic_new), 4), "train_sec": info.get("train_sec"),
           "peak_vram_reserved_gib": info.get("peak_vram_reserved_gib"), "vm_tag": a.vm_tag, "gate": GATE}
    res["pass"] = bool(same_idx and corr >= GATE["min_pooled_corr"] and res["abs_ic_diff"] <= GATE["max_abs_ic_diff"])
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / f"GATE_f046_{a.vm_tag or 'local'}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    from research_reframe.common.logging import log_attempt

    log_attempt("V1_1", {"experiment_id": "V1_1_gate_f046", **res}, experiment="V1_1", kind="replay")
    return res


def parse(argv: Sequence[str] | None = None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("nn", "lgbm"), default="nn")
    ap.add_argument("--arm", choices=tuple(ARMS), default="G")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--fold-start", type=int, default=0)
    ap.add_argument("--fold-end", type=int, default=-1)
    ap.add_argument("--claim-store", default=None, help="rclone remote dir or shared local dir for checkpoints + claims")
    ap.add_argument("--stale-hours", type=float, default=4.0)
    ap.add_argument("--vm-tag", default=os.environ.get("QUANT_VM_TAG", "local"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--micro-days", type=int, default=4, help="N_V1 frozen micro_days=4 (0 -> full days_per_batch)")
    ap.add_argument("--amp-dtype", choices=("bf16", "fp16"), default="bf16")
    ap.add_argument("--max-gpu-dataset-gib", type=float, default=20.0)
    ap.add_argument("--n-jobs", type=int, default=7)
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--gate-f046", action="store_true")
    a = ap.parse_args(argv)
    if a.arm == "base" and not a.gate_f046:
        raise SystemExit("arm 'base' is N_V1 / L_V1 itself (architect 2026-12-12): not re-trained")
    a.seeds = [int(s) for s in a.seeds.split(",") if s] or list(NN_SEEDS if a.model == "nn" else LGBM_SEEDS)
    return a


def main(argv: Sequence[str] | None = None) -> None:
    a = parse(argv)
    if a.gate_f046:
        r = gate_f046(a)
        print(f"[gate f046] {r}", flush=True)
        raise SystemExit(0 if r["pass"] else 2)
    r = assemble(a) if a.assemble else run_leg(a)
    print(json.dumps(r, default=str), flush=True)


if __name__ == "__main__":
    main()
