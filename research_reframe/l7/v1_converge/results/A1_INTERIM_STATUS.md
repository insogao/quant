# L7 V1-CONVERGE (E065 / Amendment A1) — Interim Status & Ops Handoff

Date: 2026-12-10 18:45 +08:00  
Spec: `D:\quant\research_reframe\l7_design\L7_V1_CONVERGE_SYNTHESIS_v0.2.md` (§3, §9 Amendment A1)  
Ops Ticket: `D:\quant\OPS_QUEUE.md` → **J001**

---

## 1. Completed Milestones

### 1.1 Local RTX 4060 Note (DO NOT REPEAT LOCALLY)
- The local RTX 4060 late-2024 profile run (`n_v1_profile_late2024.json`, `cpu_stream`) paged RAM (`16.65 GiB` committed private, `minimum_system_available = 782 KB`, `train_sec = 4564.3s`) and contributed to the 2026-12-10 BSOD. **No `N_V1` work is run on the local GPU.**

### 1.2 Colab L4 Profile Gate (`b/v1prof`, late-2024 fold `2024-12-02`, `11,331,399 × 107`, GPU-resident, zero subsample)
- File: `D:\quant\research_reframe\l7\v1_converge\results\n_v1_profile_L4_late2024.json`
- `storage_mode`: `gpu` (`dataset_gib = 3.388 GiB`), `rss_gib = 4.78 GiB`
- `train_gpu_util_pct`: **`99.75%`** (gate `>= 70%`), `val_gpu_util_pct`: **`95.50%`**
- `train_peak_vram_alloc_gib`: **`14.691 GiB`** (`<= 20 GiB`); `train_peak_vram_reserved_gib`: `21.576 GiB` (under `--micro-days 0`; switched all production runs to unified **`micro_days=4`** + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`)
- `train_sec`: `3115.2 s` (`51.92 min`, `155.76 s/epoch`), `val_sec`: `0.59 s`, `finite_preds`: `118,056 / 118,056`
- Session `b/v1prof` self-unassigned cleanly (`Active assignments: 0`).

### 1.3 Local CPU `L_V1` (5 seeds, 141 monthly folds, `2013-04-01..2024-12-31`) — 100% COMPLETE
- Single process (`n_jobs=16`, peak RSS `4.07 GiB`), total wall time `19,947.8 s` (`5.54 h`), **zero outcome metrics computed**:
  - `L_V1_s20261128.parquet`: `10,387,722` rows, `2,858` dates, `nan_rate=0.0`, `sha256=1f54f7b1de18d9d6cdd6ff1e1c6faf1fcea7b435111732115f2ca080c330a3b5`
  - `L_V1_s20261129.parquet`: `10,387,722` rows, `2,858` dates, `nan_rate=0.0`, `sha256=5d8f4fe8ee1a09a6f302a6ac71e73906311c9d190cbc937f1d47003f0fba911b`
  - `L_V1_s20261130.parquet`: `10,387,722` rows, `2,858` dates, `nan_rate=0.0`, `sha256=cf6c132d7dec58c2164c8d866a0e3c343c3301bad6cfb1e5c5d636886b7eaa33`
  - `L_V1_s20261131.parquet`: `10,387,722` rows, `2,858` dates, `nan_rate=0.0`, `sha256=b82cb9a76e880040acafd16903fbe47ff1d44e374312290b67590ce0da3d62b4`
  - `L_V1_s20261132.parquet`: `10,387,722` rows, `2,858` dates, `nan_rate=0.0`, `sha256=d3f3237bfefe75968e64152ad65984d4019813a953098618db8749f4f9e94a51`

### 1.4 Kaggle T4 `bf16` Probe (Obsolete / Superseded by `fp16 + GradScaler`)
- `insoga/quant-e065-t4-probe` (`bf16` emulated on T4, `micro_days=2`, `z_mse`, late-2024 fold): `train_sec = 7,450.6 s` (`124.2 min` = `2.39× L4`), `train_peak_vram_reserved_gib = 6.926 GiB`, `train_gpu_util_pct = 99.96%`. Confirmed T4 `bf16` emulation is too slow (`> 2× L4`).

### 1.5 Code Changes & Unit Tests
- Added `amp_dtype: str = "bf16"` (`"bf16"` | `"fp16"` + `torch.amp.GradScaler`) to `common/tabular_nn.py`, wired through `n_v1.py` and `run_preds.py` (with per-fold `amp_dtype`, `micro_days`, `vm_tag` saved in `.npz` checkpoints, plus `--fold-start`/`--fold-end` sharding).
- Added `test_tabular_nn_amp_dtype_fp16_switch` to `l7/v1_converge/test_s0c.py`: **10/10 passed** on CPU (`CUDA_VISIBLE_DEVICES=""`).
- Added `l7/v1_converge/check_micro_parity.py` (per-day `corr(preds) >= 0.999` gate) and `l7/v1_converge/run_zmse_2gpu.py` (50/50 2×T4 launcher).
- Verified `s20261205` folds `f000–f002` from the initial launch already used `micro_days=4`.

---

## 2. Root-Cause Notes (Colab Preemptions & Ckpt Gap)
1. **Why `b/v1n3` left no ckpt:** The first version of `run_preds.py` synced checkpoints to Drive only every 6 folds; `b/v1n3` was reclaimed at ~25 min (before fold 6). Fixed: `run_preds.py` now syncs every single fold immediately.
2. **Why detached jobs were reclaimed (~25 min) & `15:35→16:34` ckpt gap on account `a`:** Colab Pro reclaims L4 runtimes after ~25 min without a live client `colab exec` touch, even when the GPU is at 100% or a blocking Python `while` loop occupies the kernel (`colab ls` does not reset the timer; `colab exec` does). Account `a` hit this disconnect at `15:35` (after syncing `f004`), and recreating + re-bootstrapping the 5.83 GiB mirror + completing fold `f005` (`508s`) produced the `15:35→16:34` gap. Since switching to 10-min `colab exec` keepalives (with `timeout 45`), `a/v1n1` has run continuously for >2.2 hours (`f005..f015` synced cleanly).

---

## 3. Live Jobs Handed Off to Ops (`OPS_QUEUE.md` J001)
- **`a/v1n1` (Colab L4, `bf16`, `micro_days=4`):** `N_V1` seed `20261205` (past fold 16/47), then `20261206` (or fold-range split `0..33` / `33..47` with `b`).
- **`b/v1par` (Colab L4, `bf16`, `micro_days=4`):** `micro_days=4` vs `None` (`pearson_ic`, `2024-12-02`) parity gate (`per-day corr >= 0.999`), then chains `N_V1` seed `20261207` (and assists with `20261206` fold split).
- **`insoga/quant-e065-zmse-2t4` (Kaggle 2×T4, `fp16 + GradScaler`, `micro_days=4`):** `N_V1_zMSE` seed `20261205` (GPU 0 folds `0..33`, GPU 1 folds `33..47`), status `RUNNING`.
- **CU budget:** `~56.0 CU/seed` on L4 (`275.5 s / M rows` × `260.8M` rows/seed = `~20.5h/seed`); Account `a` (`172.3 CU`) needs `~73 CU`, Account `b` (`137.4 CU`) needs `~90 CU` — both fit comfortably.

---

## 4. `micro_days=4` Parity Escalation, Exactness Proof & Replacement Gate (`J002`, 2026-12-10 21:05)
- **What happened on J001:** `micro_days4_pearson_parity_late2024.json` failed the `0.999` exact-equivalence gate (`per-day corr mean=0.8143, min=0.6988`, `max|diff|=24.32`, `ic_diff=+0.001668`). Ops cleanly stopped and released both Colab VMs (`a=161.59 CU`, `b=132.32 CU`, `Active assignments: 0`), with `s20261205` `f000..f022` (23/47) and `s20261207` `f000` (1/47) preserved on Drive.
- **Step 1 — Mathematical Exactness Proof (CPU unit test `test_micro_days_exact_grad_and_param_equivalence`, `test_s0c.py` 14/14 passed):**
  - With `dropout=0.0`, deterministic mode, and identical initialization, `micro_days ∈ {4, 2}` vs `None` matches on 1-step gradients to **`rel = 7.09e-7`** (`rtol=1e-5, atol=1e-6`) across ALL parameters for both `pearson_ic` and `z_mse`.
  - After 6 AdamW steps: `z_mse` matches to `< 1e-6` on 100% of parameters and predictions; `pearson_ic` matches to `< 1e-6` on all non-null-space parameters and achieves `corr(preds) = 0.99999999985` (only the 3 shift/scale-invariant zero-grad null-space params `out_ln.bias`, `head.bias`, `head.s` drift `~3e-4` from fp32 `±3e-9` sign noise in AdamW).
  - **Conclusion:** Zero bug in `common/tabular_nn.py`. The `0.8143` divergence under `dropout=0.25` + scale-free `pearson_ic` is purely stochastic dropout-mask trajectory divergence plus free raw-scale drift.
- **Step 2 — Final Policy Decision (User/Architect Revision, 2026-12-10 21:19, `OPS_QUEUE.md` → J002):**
  - The seed-noise baseline and replacement parity gate are **dropped**.
  - **`micro_days=4` is part of the frozen `N_V1` recipe**, judged end-to-end in discovery rather than by equality to another stochastic run; the exactness unit test (`rel = 7.09e-7`) confirms there is no implementation bug.
  - Ops resumes production immediately under `J002` (retaining the 23 completed `s20261205` folds `f000..f022`, `s20261207` `f000`, and adopting the Kaggle `insoga/quant-e065-zmse-2t4` output).
  - This exactness test result and frozen-recipe note will be recorded verbatim in `PRED_MANIFEST.json` at harvest.

---

## 5. V1 Amendment A4 — Implementation Correction (`label = y_rank5`, `J003`, 2026-12-11)
- **Diagnostic finding (`REPORT_LV1_DIAG.md`):** `load_2011_2024_107_matrix()` in `n_v1.py` had loaded raw unbounded `hold_resid5` (`[-0.697, +3.267]`, `+53σ` right tail) instead of `y_rank5` (daily cross-sectional percentile rank of `hold_resid5` minus `0.5`, bounded in `[-0.5, +0.5]`), which every prior L1/N1/N2/N4 model trained on (`l1_surface_and_report_w.py`, `study_noise.py`, `n1_select.py`, `n_rungs.py`). Pure 1-factor swap `y_rank5 → hold_resid5` collapsed 2022–24 RankIC by `-0.0252` (`0.1167 → 0.0916`) and M=30 5-phase LogG by `-19.86 pp/yr` (`+16.28% → -3.58%`), exploding 2024-06-03 Top-30 ST count from `6/30` to `21/30` (`23/30` monthly).
- **Amendment A4 fix:**
  - `load_2011_2024_107_matrix()` patched to return `y_rank5` (`y_ok = isfinite(y_rank5) & isfinite(hold_resid5)`).
  - Loud guard `assert_rank_target(y)` (`max(|y|) <= 0.5001`) enforced in `load_2011_2024_107_matrix()`, `fit_and_predict_n_v1_fold()`, `run_l_v1()`, and `run_n_v1()`.
  - Every fold `.npz` checkpoint now records `label="y_rank5"`, and `PRED_MANIFEST.json` records `label="y_rank5"` and `amendment="A4"`.
  - Unit tests `test_y_rank5_bounds_and_exact_percentile_rank` and `test_raw_return_label_guard_fails_loudly` added to `test_s0c.py` (**16/16 passed**).
- **Invalidation & re-run (`J003`):**
  - Old `L_V1` preds and `_ckpt_L_V1` moved aside as `*_INVALID_hold_resid5`; 5-seed `L_V1` (`y_rank5`) re-launched locally on CPU.
  - Old `N_V1` / `N_V1_zMSE` checkpoints from `J001`/`J002` invalidated (`hold_resid5` training target); re-queued under `OPS_QUEUE.md` **J003** on Colab a/b (`N_V1` 3 seeds, `y_rank5`, `micro_days=4`, `bf16`) and Kaggle 2×T4 (`N_V1_zMSE` 1 seed, `y_rank5`, `micro_days=4`, `fp16`, unbuffered `[GPU0]`/`[GPU1]` logs).
