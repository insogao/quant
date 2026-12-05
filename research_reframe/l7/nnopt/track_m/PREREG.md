# Pre-Registration: L7 NNOPT Track M — Un-Shackling Minute `MF-owngroup` (`I046`)

- **Date:** 2026-12-05 (frozen BEFORE any Track M control run or real fold)
- **Design reference:** `D:\quant\research_reframe\l7_design\L7_NNOPT_DESIGN_v0.1.md` (Section "Track M")
- **Parent module reused:** `D:\quant\research_reframe\l7\mf\` (`PREREG_v3.md`, `data_build.py`, `dataset.py`, `models.py`, `controls.py`, `run_mf.py`)
- **Idea ID:** `I046` (Track M component)
- **Trial family:** `l7_nnopt_track_m`
- **Selection channel disclosure:** **8th selection channel declared** (`L7_NNOPT_DESIGN_v0.1.md`). Because 2022–2024 validation data is already spent across prior L5–L7 iterations, every Track M result is strictly **descriptive / candidate-only**; final confirmation requires a single untouched out-of-sample test (2025+).

---

## 1. Motivation & Baseline Audit

In Module MF (`E039 / I029`, `l7/mf/REPORT.md`), `MF-owngroup` passed every pre-fold control and significantly beat `MF-own` (`ΔIC = +0.00457`, `t = +4.76`) and `MF-lat` (`ΔIC = +0.00346`, `t = +4.62`), but trailed `LGBM-owngroup` (`0.05970` vs `0.06426`, `ΔIC = -0.00455`, `t = -6.55`).

**Exact audit of original `l7/mf/models.py`:**
- Original `MF-owngroup` was a 3-layer MLP of width `196` (`58,997` total parameters) taking concatenated `[f_own(32), f_desc(14), g_mkt(8), f_lat(12), g_own_sw(16), f_cl(16)]` (`98` dims), with uniform `weight_decay = 1e-3` (in `models.py`, `CROSS_WD_MULT = 10.0` was only wired to `MF-full`'s gated residual branch, not `MF-owngroup`).
- To test both trunk capacity AND own-group cross-branch regularisation cleanly in Track M without breaking nonlinear interactions between `f_own` and `(g_own_sw, f_cl)`, we factor the first linear layer of `MF-owngroup` into two additive linear projections:
  $$h_1 = W_{\text{trunk}} x_{\text{lat}} + b + W_{\text{cross}} x_{\text{og}}$$
  where $x_{\text{lat}} = [f_{\text{own}}, f_{\text{desc}}, g_{\text{mkt}}, f_{\text{lat}}] \in \mathbb{R}^{66}$ and $x_{\text{og}} = [g_{\text{own\_sw}}, f_{\text{cl}}] \in \mathbb{R}^{32}$, followed by `LayerNorm(w) -> GELU -> Dropout(0.15) -> Linear(w, w) -> LayerNorm(w) -> GELU -> Dropout(0.15) -> Linear(w, 1)`.
- Both `trunk_in` and `cross_in` are initialised with uniform `[-1/sqrt(98), +1/sqrt(98)]` so that at `(58k, 1x)` the architecture, parameter count (`58,997`), forward pass, and AdamW updates are **mathematically identical** to original `l7/mf` `MF-owngroup`.
- `trunk_in`, both `LayerNorm`s, `fc2`, and `out` receive `weight_decay = base_wd = 1e-3`; `cross_in` (`32 × w` weights) receives `weight_decay = base_wd * cross_wd_mult`.

---

## 2. Frozen 3×3 Capacity × Cross-Branch Weight-Decay Grid

| Capacity Label | `MF-owngroup` Width `w` | `MF-owngroup` Params | `cross_in` Params | Matched `MF-own` Width / Params | Matched `MF-lat` Width / Params |
|---|---:|---:|---:|---|---|
| **`58k`** (current) | 196 | 58,997 | 6,272 | 212 / 57,877 | 208 / 58,449 |
| **`250k`** | 448 | 247,745 | 14,336 | 472 / 251,577 | 464 / 249,169 |
| **`1M`** | 952 | 1,006,265 | 30,464 | 976 / 1,012,113 | 968 / 1,007,689 |

- **Cross-branch weight-decay multiplier:** `cross_wd_mult ∈ {10x, 3x, 1x}` (`wd_cross ∈ {1e-2, 3e-3, 1e-3}` with `base_wd = 1e-3`).
- **Total grid:** 3 capacities × 3 multipliers = **9 cells**:
  `{(58k, 10x), (58k, 3x), (58k, 1x), (250k, 10x), (250k, 3x), (250k, 1x), (1M, 10x), (1M, 3x), (1M, 1x)}`.
- **Training hyperparameters (frozen from `l7/mf`):**
  - Optimiser: `AdamW`, `lr = 1e-3`, `base_wd = 1e-3`, gradient clip `1.0`, `batch_size = 8192`, `bf16` autocast (loss in `fp32`), `max_epochs = 10` (controls: `8` for PC-1 & NegCtrl-swap, `6` for NegCtrl-shuffle, matching `l7/mf/controls.py`), `patience = 2` on inner-val mean per-`τ` RankIC.
  - Data: exact cached `l7/mf/cache/` minute arrays (`date <= 2024-12-31` asserted), tradeable-only rows, exact same folds, 1-day purge before inner val, and deterministic stratified subsampling (`3.5M` for Fold 2025 controls; `4.0M` with `subsample_seed = 202612040 + fold_year` for real folds).
  - Engineering: GPU-resident `float16` feature packing (`<= 3 GiB` VRAM cap; zero per-batch CPU indexing / H2D stall) with `common.resources.Monitor` profiling gate.

---

## 3. Blocking Pre-Fold Controls on Fold 2025 (RUN BEFORE ANY REAL FOLD)

### 3.1 GPU Profiling & Precision Gate
- Run `common.resources.Monitor()` on RTX 4060 Laptop GPU (only when no other Python GPU training process is active).
- Requirements: `bf16` vs `fp32` validation `|ΔIC| < 1e-3`, peak VRAM `<= 3.0 GiB`, finite loss, and steady-state `Monitor` mean GPU utilization `>= 70%` on compute-bound `1M` training.

### 3.2 Per-Cell Controls Matrix (ALL 9 Cells on Fold 2025: `train = 2020..2023`, `inner_val = 2023` with 1-day purge, `val = 2024`)

Every cell `(cap, cross_wd_mult)` MUST independently pass ALL THREE controls below on Fold 2025. **Any cell failing ANY single control is permanently EXCLUDED from real folds — zero fix-and-retry.**

1. **PC-1 (Positive Control — Planted Own-Group Leader Signal):**
   - Exact `l7/mf/controls.py` synthetic orthogonalised own-group leader signal added to within-`(day, tau)` shuffled labels at strengths `s ∈ {0.05, 0.15, 0.30, 0.50}`, 3 seeds `(42, 43, 44)`.
   - **Pass rule:** `MF-owngroup(cell) − MF-own(cap)` achieves paired daily mean per-`τ` RankIC `HAC6 t > 3.0` at BOTH top strengths (`s = 0.30` and `s = 0.50`).

2. **NegCtrl-shuffle (Within-`(day, tau)` Label Permutation):**
   - 3 seeds `(42, 43, 44)`, independent within-`(day, tau)` label shuffles on train and val (`2026120800 + s_i*31` / `2026120900 + s_i*31`).
   - **Pass rule:**
     - `|IC(cell)| < 2 * SE` (`|HAC6 t| < 2.0`), AND
     - `|IC(cell) − IC(MF-own(cap))| < 2 * SE` (`|HAC6 t| < 2.0`), AND
     - `|IC(cell) − IC(MF-lat(cap))| < 2 * SE` (`|HAC6 t| < 2.0`).

3. **NegCtrl-swap (Destroyed Own-Group Alignment on Real Labels & Real `MF-lat` Inputs):**
   - Swap `G_sw` to a random OTHER day at the SAME `tau` (`make_other_day_swap_map`, seed `2026120950`), AND swap `f_cl` to a random row from a different day at the same `tau` (preserving exact marginal distribution while zeroing true own-group/cluster information), while keeping `x_lat` and `y_rg` 100% real. Train 3 seeds `(42, 43, 44)` and compare against param-matched `MF-lat(cap)` on the exact same real labels.
   - **Pass rule (strict two-sided, no relaxation):**
     - `|MF-owngroup(cell, swapped own-group) − MF-lat(cap)| < 2 * SE` (`|HAC6 t| < 2.0`).
     - Rejects both leakage (`t >= +2.0`) and noise-overfitting degradation from uninformative cross-stock inputs (`t <= -2.0`).

---

## 4. Real Folds, Selection Protocol, 5-Seed Ensemble & Statistical Tests

- **Folds (exact `PREREG_v3.md`):**
  - Fold `2023`: train `2020–2021` (inner val = last 120 train days, 1-day purge) → val `2022`
  - Fold `2024`: train `2020–2022` (inner val = `2022`, 1-day purge) → val `2023`
  - Fold `2025`: train `2020–2023` (inner val = `2023`, 1-day purge) → val `2024`
- **Passing cells:** Every cell passing all 3 Fold-2025 controls runs across all 3 real folds with 3 seeds `(42, 43, 44)`. Also run `LGBM-owngroup` (3 seeds, `LGBM_N_JOBS = 6`, identical `4.0M` stratified subsample) and original `MF-owngroup` (`58k, 1x`, 3 seeds) as exact paired baselines.
- **Best-cell selection (strictly on Fold 2023 / val 2022 ONLY):**
  - Select the single passing cell maximising **Fold 2023 (val `2022`)** daily mean per-`τ` RankIC. Do NOT inspect `2023` or `2024` for selection.
- **5-seed ensemble:**
  - Train a **5-seed ensemble** (`seeds = (42, 43, 44, 45, 46)`) of the Fold-2023-selected best passing cell across all 3 real folds (`2023, 2024, 2025`).
- **Primary comparison:**
  - **`MF-owngroup(best_5seed) − LGBM-owngroup`**, paired daily mean per-`τ` RankIC, Newey-West **HAC6**, **TOST equivalence bound `±0.003`**.
  - Report BOTH `2022–2024` pooled (all 3 folds) AND `2023–2024` (post-selection folds only) for transparency.
- **Secondary comparisons:**
  - `MF-owngroup(best_5seed) − MF-owngroup(orig 58k, 1x)` (and vs `(58k, 10x)` if passing, plus `best_3seed` vs `LGBM-owngroup` and vs `orig`).
  - Full surface of all passing cells vs `LGBM-owngroup` and vs `orig MF-owngroup`.
- **Required breakdowns:**
  - Liquidity quintiles `Q1..Q5` and **`Q3–Q5` (liquid)**;
  - Three lenses: **`Full`**, **`ex-BSE`**, **`ex-2024-09..11`**;
  - Per year: **`2022`**, **`2023`**, **`2024`**;
  - By decision time `τ` and leader-down vs leader-up;
  - Descriptive daily translation (`0.75·rank(C1_POS) + 0.25·rank(MF_best_5seed)` via V4 net ledger, 242-day annualisation, log-growth / MDD / Calmar, 3 lenses + per year).

---

## 5. Stop / Decision Rules (Candidate-Only)

- If **0 / 9 cells** pass Fold-2025 controls → stop immediately, record `ALL_CELLS_FAILED_CONTROLS`, do not run real folds.
- Otherwise, classify the primary test (`MF-owngroup(best_5seed) − LGBM-owngroup`, `TOST ±0.003`, HAC6):
  - **`NN_BEATS_LGBM_CANDIDATE`:** `ΔIC > 0` and two-sided `p < 0.05` (with `Q3–Q5` non-negative);
  - **`NN_EQUIVALENT_TO_LGBM_CANDIDATE`:** TOST `p < 0.05` (`90% CI` inside `[-0.003, +0.003]`) and not significantly worse;
  - **`NN_IMPROVED_STILL_TRAILS_LGBM`:** Beats original `MF-owngroup` (`p < 0.05`) but still trails `LGBM-owngroup` (`ΔIC < 0`, `p < 0.05`);
  - **`NN_NO_GAIN_OVER_ORIG`:** Does not beat original `MF-owngroup` and trails `LGBM-owngroup`.
