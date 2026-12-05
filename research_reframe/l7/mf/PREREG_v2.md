# L7 S5 Module MF (I029; queued as E028) Pre-Registration v2 — Option A Cross-Stock Amendment (`l7/mf`)

- **Date:** 2026-12-04
- **Amends:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/mf/PREREG.md) (preserved unmodified; original `sha256` recorded in `controls_summary_v1`).
- **Idea ID:** `I029` · **Trial Family:** `l7_mf` · **Hard Data Cutoff:** Strictly `<= 2024-12-31` asserted on every load.

## 1. Record of v1 Blocking Control Stop
Under `PREREG.md` (v1), `controls.py` was executed on Fold 2023 (`train = 2020..2021`, `val = 2022`):
- **GPU Profile & Precision Gate:** **PASS** (`379,986 rows/s`, `bf16` vs `fp32` `|ΔIC| = 0.000002 < 1e-3`, peak VRAM `0.12 GiB`).
- **PC-1 (4-strength MDE curve):** **PASS** (`s=0.05..0.50`: `t = +39.51, +55.99, +60.09, +65.11`).
- **PC-2 (Descriptive single-leader pair):** `Δ = +0.02617 (t = +19.14)`.
- **NegCtrl-shuffle:** **PASS** (all 4 models `|IC| < 2·SE`, all `|Δ| < 2·SE`).
- **NegCtrl-swap (Amendment v0.2a #4):** **FAIL** — `MF-full(swapped g_τ) − MF-lat = -0.00540` (`SE = 0.00103`, `t = -5.25`), failing two-sided `|Δ| < 2·SE`.
- **Diagnosis:** Feeding unregularized cross-stock group inputs directly into the shared first hidden layer memorizes cross-day noise at `N_eff ≈ 2,400` contexts, biasing `MF-full` downward OOS.

## 2. Architect Ruling (Option A — No One-Sided Relaxation, Pre-Registered Final Stop)
Only the cross-stock pathway of `MF-full` (and `Placebo`) is amended; `MF-own`, `MF-lat`, and `MF-owngroup` remain **100% unchanged**:
- **(a) Gated residual branch:** `y = f_lat(own, lat) + g · h(G_pca, d_i)`, with scalar gate `g = 0` and the last layer of `h` both zero-initialized so training starts identically at `MF-lat`. (Low-rank bilinear `d_i^T (U V^T) g_p` inside `h` uses small non-zero init so `∂(g·h)/∂g != 0` on step 1 while `g·h == 0` at step 0.)
- **(b) Weight decay:** `10×` the trunk weight decay (`1e-2` vs `1e-3`) applied to all cross-stock pathway parameters (`g`, `h`, and rank-4 bilinear `U, V`).
- **(c) Input dropout:** `p = 0.30` applied directly to `G_pca` inputs before `h` and bilinear `W`.
- **(d) Cross-stock parameter budget & parity:** Cross-stock pathway `<= 4,000` parameters (`2,570` params; `G_pca = 20` dims, bilinear `rank = 4`); total parameters across all 5 rungs (`MF-own`, `MF-lat`, `MF-owngroup`, `MF-full`, `Placebo`) matched within `±10%` via trunk hidden width (`57,877..58,997`, spread `1.9%`).

## 3. Blocking Re-Test Protocol (Fold 2025: `train = 2020..2023`, `val = 2024`)
Re-run all controls on **Fold 2025** (`inner val = 2023` with 1-day purge, `val = 2024`):
1. **GPU Profile & Precision Gate:** `bf16` vs `fp32` `|ΔIC| < 1e-3`.
2. **PC-1 (all 4 strengths `0.05, 0.15, 0.30, 0.50`):** `MF-owngroup − MF-own` reaches `HAC6 t > 3.0` at the two strongest levels (also log `MF-full − MF-lat` on PC-1 to verify non-zero cross-stock learning).
3. **NegCtrl-shuffle:** Independent within-`τ` label shuffle per seed; `|IC| < 2·SE` for every model AND `|Δ| < 2·SE`.
4. **NegCtrl-swap (two-sided, NO relaxation):** Replace `G_pca` with random *other day* at the same `τ`; require `|MF-full(swapped G_pca) − MF-lat| < 2·SE`.

### Hard Branching Rule (No Further Fixes Allowed)
- **Proceed to real folds ONLY if ALL THREE pass** (`PC-1 PASS`, `NegCtrl-shuffle PASS`, `NegCtrl-swap |Δ| < 2·SE PASS`).
- **Otherwise CLOSE MF immediately (Option C):** report as *"cross-stock minute information not learnable at our N_eff ≈ 2,400 contexts"* (citing DR8/DR10 where the census found real group→stock lead–lag), update `attempts.jsonl`, `experiments.csv`, and `ideas.csv`, and do NOT attempt another fix.
