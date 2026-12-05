# L7 Module X Report — Cross-Sectional Neural Ladder (G0 / G1 / G1b / G2)

> **STATUS: HALTED AT STEP 2 (POSITIVE-CONTROL VALIDITY GATE FAILED)**
> Per `L7_SYNTHESIS_v1.0.md` Ruling 4, `L5_ROUND1_SYNTHESIS.md` §7, `L7_REVIEW_opus.md` (F7), and `L7_REVIEW_gemini.md` (C4), real validation folds (`2023/2024/2025` -> val `2022–2024`) and cross-fitted stacking were **NOT executed** because `G2` (`2×ISAB`) failed Positive Control (b) (pair-specific asymmetric lead–lag).

## Executive Summary & Backtest Returns Table (`decision_v3.py`: V0 / V4)

Real folds (`G0/G1/G1b/G2`), 4-block cross-fitted `stack(G2, C1_POS)`, and the `decision_v3.py` net backtest were **not run** because the pre-registered positive-control validity gate failed (`pipeline_valid = False`).

| Strategy / Variant | Period | Net Ann | MDD | Sharpe | Status |
|---|---|---:|---:|---:|---|
| `stack(G2, C1_POS)` vs `C1_POS` (V0) | ALL (2022–2024) | — | — | — | Not run (halted at Step 2 gate) |
| `stack(G2, C1_POS)` vs `C1_POS` (V0) | 2022 | — | — | — | Not run (halted at Step 2 gate) |
| `stack(G2, C1_POS)` vs `C1_POS` (V0) | 2023 | — | — | — | Not run (halted at Step 2 gate) |
| `stack(G2, C1_POS)` vs `C1_POS` (V0) | 2024 | — | — | — | Not run (halted at Step 2 gate) |
| `stack(G2, C1_POS)` vs `C1_POS` (V4) | ALL (2022–2024) | — | — | — | Not run (halted at Step 2 gate) |
| `stack(G2, C1_POS)` vs `C1_POS` (V4) | 2022 | — | — | — | Not run (halted at Step 2 gate) |
| `stack(G2, C1_POS)` vs `C1_POS` (V4) | 2023 | — | — | — | Not run (halted at Step 2 gate) |
| `stack(G2, C1_POS)` vs `C1_POS` (V4) | 2024 | — | — | — | Not run (halted at Step 2 gate) |

---

## 0. Governance, Spec Compliance & Verification
- **Binding specs:** `L7_SYNTHESIS_v1.0.md` Rulings 4 & 7; `L5_ROUND1_SYNTHESIS.md` §4 & §7; reviews `L7_REVIEW_opus.md` & `L7_REVIEW_gemini.md`.
- **Registered overrides / amendments:** Logged in `research_log/attempts.jsonl` (`trial_family="l7_x"`, 55 total records: 1 `governance_override` + 27 control fits × 2 `started`/`completed`, 0 real-fold fits): (1) Architect override of L6 Ruling 10 (R3 after R2) at user request (I012); (2) Amendment to L5 §7 adding `G1b` (learned `k=32` soft-group pooling), internal purged 10% early stopping (never validation years), per-day rank-Gaussian standardization + training-frozen market-level CS means/stds + missingness masks, exact C1_POS training-row matching, and Positive Control (b) pair-specific lead-lag gate.
- **Hard boundaries:** Zero reads dated `>= 2025-01-01` or `>= 2026-10-01` (asserted in loader & pytest); B-shares excluded (asserted 0 rows); no interpolation of missing features; same-date-only attention; `D:\quant\qmt` untouched.
- **Pytest verification (`test_module_x.py`):** **18 / 18 passed** (`D:\quant\.venv\Scripts\python.exe -m pytest -v D:\quant\research_reframe\l7\x\test_module_x.py`, 3.70s) covering forward/backward cross-day isolation, padding invariance, within-day permutation equivariance, NULL SW-L1 isolation, parameter-budget parity (`±10%`), date-boundary assertions, rank-Gaussian ties/NaNs/outliers, internal purged ES & crossfit embargo, and causal market-down days.
- **Inputs (identical across G0, G1, G1b, G2):** 89 `C1_POS` features (74 L3 + 15 POS) standardized per day via exact average-rank Gaussian over contemporaneous quality stocks (`NaN -> 0`), 89 binary missingness channels, 178 training-frozen standardized per-day CS means/stds (market-level context), and 8-d PIT SW-L1 industry embedding (`padding_idx=0` for NULL/unseen; vocabulary frozen per fold on training period).
- **Training protocol:** Shared 3-layer width-128 per-stock trunk; parameter counts matched within `±1%` across all 4 tiers; per-day rank-normalised label MSE computed strictly on C1_POS's exact training subsample (`even day_id`, deterministic hash `<= 1024` stocks/day) while full contemporaneous quality cross-sections supply context; early stopping strictly on internal purged last-10% training split (`>= 12d` purge, `label_end < es_start - 6`).

---

## 1. Profiling Gate (10-Step Profile on Fold 2025)
- **Device:** `NVIDIA GeForce RTX 4060 Laptop GPU` | **Batching:** `4` days/batch (strictly independent across batch dim), `bf16` autocast.
- **Runtime budget rule:** If estimated full schedule exceeds `12.0 h`, apply pre-declared reduction (`max_epochs -> 25`, then `seeds -> 3`).
- **Estimated total runtime (full schedule):** **1.58 h** (controls `18.7 m` + 3-fold main `34.8 m` + 4-block G2 cross-fit `41.1 m`) -> **Decision:** `KEEP_FULL_BUDGET (5 seeds, 40 max epochs, patience 7)` (seeds=`[20261128, 20261129, 20261130, 20261131, 20261132]`, max_epochs=`40`, patience=`7`). All VRAM (`<= 3.32G`) and RSS (`<= 3.52G`) limits satisfied.

| Model | Params | Δ vs G2 | Train GPU Util (mean / p50) | Infer GPU Util (mean / p50) | Peak VRAM (res / smi) | Peak RSS | Est. s/epoch (train+ES) | Est. Val Infer (s) | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **G0** | 291,053 | -0.64% | 70.2% / 77.0% | 64.7% / 67.0% | 2.14G / 3.06G | 3.40G | 1.62s | 0.30s | **PASS** |
| **G1** | 291,017 | -0.66% | 70.7% / 74.0% | 67.2% / 67.0% | 2.21G / 3.14G | 3.46G | 1.63s | 0.37s | **PASS** |
| **G1b** | 293,321 | +0.13% | 78.6% / 82.0% | 71.7% / 72.0% | 2.39G / 3.32G | 3.51G | 2.05s | 0.46s | **PASS** |
| **G2** | 292,937 | +0.00% | 74.9% / 81.0% | 76.8% / 78.0% | 2.19G / 3.12G | 3.52G | 3.06s | 0.45s | **PASS** |

---

## 2. Positive & Negative Controls (Fold 2025, Synthetic / Shuffled Labels)
- **Pipeline Validity Gate:** **`pipeline_valid = False`** (`pc_a_pass = True`, **`pc_b_pass = False`**, **`negctrl_pass = False`**). All 27 control runs (`PC-(a)` 4×3, `PC-(b)` 4×3, `NegCtrl-G2` 1×3) completed cleanly and are recorded in `results/controls_summary.json` and `research_log/attempts.jsonl`.
- **PC-(a) Spec:** `(ret1_std - sw_l1_mean(ret1_std)) * sign(log_amount_ema2_std) + N(0, sigma^2)` (`sigma=3.0`, oracle val corr `0.316`).
- **PC-(b) Spec (Pair-Specific Asymmetric Lead-Lag):** `sum_{j in top5%_liq} softmax(-||q_i - k_j||^2 / (2*tau^2)) * (overnight_j - mean_L(overnight)) + N(0, sigma^2)` (query=`['vol20', 'ret20']`, key=`['range', 'close_location']`, leaders=`log_amount_ema2_std > 1.645` avg `236`/day, `tau=0.5`, `sigma=1.5`, oracle val corr `0.554`, corr with own overnight `+0.0571`, SW-L1 R² `0.0804`).

### 2.1 Positive Controls Standalone IC (Fold 2025 Validation, `ex_open_limit` / `all`)
| Control | Model | IC (`ex_open_limit`) | SE | HAC6 t | IC (`all`) | SE | HAC6 t |
|---|---|---:|---:|---:|---:|---:|---:|
| PC-(a) Industry Mean | **G0** | +0.25958 | 0.00155 | +167.28 | +0.26077 | 0.00155 | +168.76 |
| PC-(a) Industry Mean | **G1** | +0.28030 | 0.00100 | +279.08 | +0.28144 | 0.00095 | +294.73 |
| PC-(a) Industry Mean | **G1b** | +0.27866 | 0.00125 | +223.69 | +0.27982 | 0.00121 | +230.88 |
| PC-(a) Industry Mean | **G2** | +0.28018 | 0.00107 | +260.97 | +0.28131 | 0.00103 | +274.43 |
| PC-(b) Pair Lead-Lag | **G0** | +0.16848 | 0.01245 | +13.53 | +0.16957 | 0.01249 | +13.57 |
| PC-(b) Pair Lead-Lag | **G1** | +0.15055 | 0.01267 | +11.88 | +0.15171 | 0.01263 | +12.02 |
| PC-(b) Pair Lead-Lag | **G1b** | +0.16082 | 0.01210 | +13.29 | +0.16190 | 0.01214 | +13.33 |
| PC-(b) Pair Lead-Lag | **G2** | +0.16078 | 0.01208 | +13.31 | +0.16188 | 0.01206 | +13.42 |

### 2.2 Positive Controls Paired Comparisons (`ex_open_limit`)
| Control | Comparison | Δ IC | SE | Paired HAC6 t | Two-sided p | Gate Check |
|---|---|---:|---:|---:|---:|---|
| PC-(a) Industry Mean | `G1 - G0` | +0.02071 | 0.00112 | +18.52 | 1.322e-76 | PASS (`t > 3`) |
| PC-(a) Industry Mean | `G2 - G0` | +0.02059 | 0.00109 | +18.82 | 5.524e-79 | PASS (`t > 3`) |
| PC-(a) Industry Mean | `G2 - G1` | -0.00012 | 0.00027 | -0.44 | 0.6583 | Expected ~0 |
| PC-(a) Industry Mean | `G2 - G1b` | +0.00152 | 0.00059 | +2.56 | 0.01038 | — |
| PC-(b) Pair Lead-Lag | `G1 - G0` | -0.01792 | 0.00737 | -2.43 | 0.01509 | `G1` degrades below `G0` |
| PC-(b) Pair Lead-Lag | `G2 - G0` | -0.00770 | 0.00581 | -1.32 | 0.1855 | **FAIL** (`G2 < G0`) |
| PC-(b) Pair Lead-Lag | `G2 - G1` | +0.01022 | 0.00378 | +2.71 | 0.006812 | **FAIL** (`t = 2.71 < 3.0`; artifact of `G1 < G0`) |
| PC-(b) Pair Lead-Lag | `G2 - G1b` | -0.00004 | 0.00467 | -0.01 | 0.9937 | **FAIL** (zero separation vs `G1b`) |

### 2.3 Negative Control (G2 Within-Day Shuffled Labels, Fold 2025)
- `ex_open_limit`: IC = `-0.05138` (SE `0.01601`, t = `-3.21`, p = `0.00133`, `|IC| < 2SE` = **`False`**)
- `all`: IC = `-0.05158` (SE `0.01589`, t = `-3.25`, p = `0.00117`, `|IC| < 2SE` = **`False`**)
- Per-seed validation `ex_open_limit` IC: `seed_0 = -0.05175` (`t=-2.76`, pred `std=0.00205`), `seed_1 = -0.03357` (`t=-2.35`, pred `std=0.00109`), `seed_2 = -0.03404` (`t=-2.61`, pred `std=0.00152`); inter-seed correlations `+0.075` to `+0.382`.

### 2.4 Root-Cause Diagnostics (Why Both `PC-(b)` and `NegCtrl` Failed)

Direct read-only diagnostics on the Fold 2025 control checkpoints and noiseless synthetic ablations identified the exact mechanisms:

1. **Why `PC-(b)` failed — two compounding failures (label confound + genuine `ISAB` optimization failure):**
   - **Own-feature confound in `PC-(b)`:** Because `overnight` correlates with `(range, close_location)` on leaders, the conditional expectation `E[overnight_j | k_j ≈ q_i]` is a strong day-independent function of each stock's own query `q_i = (vol20_i, ret20_i)` (`own vol20 IC = -0.09822, t = -6.47`; `own ret20 IC = +0.08774, t = +6.21`). Pure per-stock `G0` therefore achieves `IC = +0.16848` without any cross-stock access.
   - **`G2` (`2×ISAB`) never learned cross-stock attention:** All four models converged to essentially the same per-stock predictor (`corr(G0, G2) = +0.9354`, `corr(G1, G2) = +0.9551`, `corr(G1b, G2) = +0.9555`) and early-stopped at epochs 5–9 (`best_es_ic ≈ +0.198..+0.201`) far below the oracle IC (`+0.554`). `G2` (`+0.16078`) performed worse than `G0` (`+0.16848`) and identically to `G1b` (`+0.16082`, `Δ = -0.00004, t = -0.01`). The small positive `G2 - G1 = +0.01022` (`t = +2.71`) reflects `G1` overfitting more than `G0` (`G1 - G0 = -0.01792`), not `G2` detecting lead–lag.
   - **Noiseless synthetic ablation confirms a real `ISAB` learnability/saddle-point failure:** On pure i.i.d. Gaussian features (`F=89`, `D_tr=400`, `N=256`, **zero noise**, **zero own-feature confound**), `models.py` `G2` (`2×ISAB`, `d_model=64`, `m=128`, 3-layer 128-d trunk) achieved:
     - Clean `PC-(b)` (5% leaders, 0 noise): `G1 = +0.0020`, `G1b = -0.0074`, **`G2 = +0.0066`** (zero detection).
     - Simpler noiseless asymmetric 4-quadrant lead–lag (`means[q_id]` from `k_id`-matched peers, 0 noise): `G1 = -0.0013`, `G1b = -0.0028`, **`G2 = -0.0003`** (zero detection).
   - **Mechanism:** With 89 high-dimensional inputs fed through a 3-layer trunk (`364 -> 128 -> 896 -> 64`) into `ISAB(m=128)` over `N` stocks, `MAB1(inducing, X)` starts nearly uniform across stocks, making the second-order bilinear gradient connecting leader keys `k_j` (in `MAB1`) to follower queries `q_i` (in `MAB2`) through the inducing bottleneck vanishingly small at initialization, while the 3-layer per-stock trunk immediately overfits finite-sample noise in the 400 training days and triggers early stopping.

2. **Why `NegCtrl-G2` failed (`IC = -0.05138, t = -3.21`) — scale-invariant rank-IC artifact, NOT data leakage:**
   - Verified **zero label leakage**: `corr(shuf_y, y_rank) = +0.00082` on the 435,200 `fit_sup` rows; internal ES MSE `= 0.08337 ≈ 1/12 = Var(U[-0.5, 0.5])`; internal ES IC `= -0.0017` to `+0.0003`; validation prediction `std = 0.0011–0.0020` (essentially flat zero).
   - All 3 seeds trained on the **single identical permutation** `seed = SEED + 7099`, which by finite-sample chance across 89 correlated features had a small spurious correlation on `fit_sup` with momentum/reversal features (`ret1_ema32: r = +0.00387, t = +2.55`; `pos_ma_60: r = +0.00402, t = +2.65`).
   - `G2` fit a tiny `~0.0015`-scale linear tilt along `+ret1_ema*` (`corr(seed_0, ret1_ema8) = +0.333`, `corr(seed_2, ret1_ema8) = +0.261`). Because `ret1_ema32` has a strong real reversal IC (`-0.0766`) on 2024 validation and Spearman rank IC is completely scale-invariant, ranking that tiny `0.0015` noise output against real 2024 labels yields `-0.051` (`t = -3.21`).

---

## 3. Real 3-Fold Validation Results (Folds 2023/2024/2025 -> Val 2022–2024, 672 Days)
_Intentionally not executed: halted at Step 2 because the pre-registered positive-control validity gate (`pipeline_valid = False`) failed. Running real folds on an unvalidated `G2` pipeline would produce an uninterpretable null for `G2 - G1`._

---

## 4. Verdict & Recommended Next Action for Architect
- **Positive-control outcome:** **FAILED (`pipeline_valid = False`)**.
  - `PC-(a)` (industry-mean interaction): **PASS** (`G1 - G0 = +0.02071, t = +18.52`; `G2 - G0 = +0.02059, t = +18.82`).
  - `PC-(b)` (pair-specific asymmetric lead–lag): **FAIL** (`G0 = +0.16848 > G2 = +0.16078 ≈ G1b = +0.16082 > G1 = +0.15055`; `G2 - G0 = -0.00770, t = -1.32`; `G2 - G1 = +0.01022, t = +2.71 < 3.0`; `G2 - G1b = -0.00004, t = -0.01`). Verified by noiseless synthetic ablations to be a genuine `ISAB` optimization/learnability failure under high-dimensional (89-feature) 400-day training, compounded by an own-feature correlation confound in `PC-(b)`.
  - `NegCtrl-G2` (within-day shuffled labels): **FAIL** (`ex_open_limit IC = -0.05138, t = -3.21`), diagnosed as a single-permutation × scale-invariant Spearman rank-IC artifact (zero label leakage; `corr(shuf_y, y_rank) = +0.00082`, pred `std = 0.0015`).
- **Verdict:** **HALTED — DO NOT RUN REAL FOLDS.** The current `G2` (`2×ISAB`, `m=128`, `d_model=64`) pipeline fails to demonstrate capacity to detect pair-specific cross-sectional interactions even on noiseless synthetic data. Any `G2 - G1 ≈ 0` outcome on real 2022–2024 folds would therefore be scientifically uninterpretable (unable to distinguish "no cross-stock alpha" from "ISAB failed to optimize").
- **Options for architect decision before any re-run:**
  1. **Close Module X now** (if `ISAB` under the `L5 §7` spec cannot break symmetry on `N ~ 4,500`, `F = 89`, `~425` days even without noise, then realistic low-SNR `IC ~ 0.02` pair interactions in A-shares are even less learnable by this architecture); OR
  2. **File an explicit design amendment** testing whether an alternative cross-sectional attention mechanism (e.g., linear/kernel attention, low-rank feature-gated cross-attention without the `MAB1(inducing)` saddle point, or direct `kNN`/sparse-graph attention over a compact projection) passes a de-confounded `PC-(b)` (using orthogonalized leader signal `s_j ⊥ k_j` so `G0 ≈ 0`) and an independent-per-seed shuffled `NegCtrl`, before authorizing real folds.
