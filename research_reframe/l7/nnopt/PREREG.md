# Pre-Registration — L7 NNOPT (`I046`, `l7/nnopt`)

- **Authoritative Spec:** [`L7_NNOPT_SYNTHESIS_v0.2.md`](file:///D:/quant/research_reframe/l7_design/L7_NNOPT_SYNTHESIS_v0.2.md)
- **Step 0 Audit:** [`STEP0.md`](file:///D:/quant/research_reframe/l7/nnopt/STEP0.md)
- **Hard Boundaries:** Data strictly `<= 2024-12-31` (`assert_max_date_le_2024` on every load). Never touch `D:\quant\qmt`, `>= 2025-01-01`, or `>= 2026-10-01`. Annualise returns with `242` trading days. `2022–2024` is spent, so all results are **candidates / descriptive only**.
- **Resource Caps:** `POOL_WORKERS = 8`, `POLARS_MAX_THREADS = 10`, `LGBM_N_JOBS = 10`, `OPENBLAS_NUM_THREADS = 1`, `MKL_NUM_THREADS = 1`, tree RSS guard `<= 12 GiB`, GPU gate `mean_gpu_utilization >= 70%` via `common.resources.Monitor`.

## 1. Frozen Data & Walk-Forward Protocol (`common/walkforward.py`)
- **Features (`89` `C1_POS` features):** `BASE_74` (20 classic + 54 multi-scale filters) + `POS_15` (`pos_{range,high,ma}_{5,20,60,120,250}` warmed up with `2018-06..2019-12` `daily_ext_2011_2019.parquet` following 100.00% `3,748/3,748` hfq continuity verification). Partition: `62` daily-only + `27` intraday.
- **`FC_START`:** `2020-04-10`.
- **Selection Span:** `2021-07-01 .. 2021-12-31` (`~125` trading days, 6 monthly refits). All hyperparameters, iteration/epoch counts per `(model, W)`, NN loss, and architecture are chosen ONCE on this span and frozen.
- **Test Span (Candidate-Only):** `2022-01-01 .. 2024-12-31` (`726` trading days; 36 monthly refits, ~150 weekly refits).
- **Strict Causality Rule:** A row `(s, d)` trains a model scored on `[t_k, t_{k+1})` iff `label_end_date(d) < t_k` (offset `+6` trading days for `hold_resid5`, `+11` trading days when `hold_resid10` multi-task head is active). Prediction-time universe uses ONLY `eligible = (bars >= 200) & (amount > 0)` (`<= t`), never `isfinite(label)`.
- **No Per-Refit Validation:** Every refit trains on 100% of its training window using its frozen iteration/epoch count (`SWA/EMA` over final 25% of epochs + cosine LR for NNs).

## 2. Window & Step Surface
- **Windows (`8`):** `3m`, `6m`, `12m`, `expanding` (from `FC_START`), `exp_hl3`, `exp_hl6`, `exp_hl12` (exponential weights with half-life `{3, 6, 12} × 30.4375` calendar days, mean-normalized to `1.0`), and `stale_3m_12m` (exact equal-rows stale control: most recent `N(3m)` valid rows with `label_end_date < t_k - 12m`).
- **Steps (`S`):**
  - `monthly`: all 8 windows.
  - `weekly`: `3m`, `6m`, `expanding`, plus continual `L3-warm` / `N3`.

## 3. L-Ladder & N-Ladder Selection Budgets (Parity: <= 24 Configs Each)
- **`L0`:** Frozen `C1_POS` (`load_explicit_predictions()`), legacy reference ONLY (never a test baseline).
- **`L1` Selection (24 configs on selection span, monthly `W = expanding`):**
  - `num_leaves ∈ {31, 63, 127}` × `min_child_frac c ∈ {0.001, 0.004}` (`min_child_samples = max(200, round(c * rows))`) × `colsample_bytree ∈ {0.5, 0.7}` × `reg_lambda ∈ {5.0, 20.0}` = `24` configs (`learning_rate = 0.05`, deterministic).
  - Iteration count `n_estimators(W) ∈ {50, 100, 150, 200, 250, 300}` selected per `W` on selection span (`stale_3m_12m` inherits `n_estimators(3m)`).
  - Input 2×2 (`raw` vs `rank-gauss`) and `1024/day` subsample lever reported on selection span (and `1024/day` also reported on `expanding` & `3m` in test span).
- **`L2`:** 5-seed bag of `L1` (feature/bagging seeds).
- **`L3-warm`:** Weekly continual mode (`init_model` from previous refit, adding `k` trees on newest week + window replay; `k` frozen on selection span).
- **`L4-pre`:** Pretrain trees on `2011..t_k` daily-only `62` features, then `init_model` boosting on last `W` with all `89` features.
- **`N1` Selection (<= 24 configs on selection span):**
  - Pre-norm residual MLP (LayerNorm + SiLU) + PLR periodic numeric embeddings (`depth ∈ {2, 4}`, `width ∈ {256, 512}`), loss `∈ {per-day Pearson-IC, ListNet}`, multi-task heads `∈ {h5-only, ret1+h5+h10}`, weight decay / dropout grid (`<= 24` total configs). Inputs: per-day rank-gauss `89` features + `89` NaN indicators + `6` causal market-state scalars (`mkt_ew_vol20, mkt_cs_disp, mkt_breadth, mkt_amt_z, mkt_ew_ret5, mkt_ew_ret20`). Input 2×2 (`raw` vs `rank-gauss`) reported on selection span.
- **`N2`:** TabM-style 8-member batched ensemble × 3 independent seeds.
- **`N3`:** Weekly warm-start continual update on newest week + replay (`new:replay ∈ {1:1, 1:4}`, step count frozen on selection span).
- **`N4`:** Pretrain on `2011..t_k` (2011–2019 with 27 intraday features masked + NaN indicator), fine-tune on last `W` with L2-SP (`λ ∈ {small, large}` frozen on selection span).
- **`N5` (Conditional):** Cross-sectional attention (`N5a` PIT `sw_l1` group; `N5b` ISAB full-day), gated residual zero-init. **Stop rule:** skip `N5` if best `N` on selection span is `> 0.005` IC below best `L`. If run, must pass ALL 7 pre-declared controls on selection span + fold 2022 before real folds; any failed control closes that variant with no fix-and-retry.

## 4. Pre-Declared Tests (Holm `m = 3`, `2022–2024`, Daily Paired HAC `>= 6` Lags + Stationary Bootstrap)
- **P1:** Best `N` (`N2–N4`, selected on selection span) − Best `L` (`L1–L4-pre`, selected on selection span), each at its own selected `(W, S)`. (Same-cell comparison reported descriptively.)
- **P2:** In-window optimised blend of `N` and `L` (weight fitted strictly on trailing 6m OOS predictions) − Best `L`.
- **P3 (Fixed Contrast):** `mean(IC of L1 at W=3m and W=6m) − L1 expanding`, at monthly `S`. Companion mechanism contrast: `L1 W=3m − stale_3m_12m`.
- **TOST equivalence bound:** `±0.003` IC.
- **Pre-test MDE80 rule:** Compute MDE80 from selection span residual dispersion scaled to `N = 726` days before inspecting test-span contrasts; if `MDE80 > 0.006`, label that contrast descriptive-only.
- **Economics (Descriptive):** B-ledger (`Module B` primary `M=100, q=30%, h=5d` AND `V4` `N=50, H=10, 2N buffer`) three lenses (`Full`, `ex-BSE`, `ex-2024-09..11`) + per year (`2022, 2023, 2024`) with CAGR, Log-Growth (`×242`), MDD, Calmar, Sharpe, Ann. Turnover, and Cost Drag.

## 5. Compute Cap & Fallback Order (§6)
- Projected L1 stage time from Step 2 profiling: `~3.0–4.0h <= 6.0h` (no fallback needed for L1).
- If any stage's projected wall time exceeds `6.0 hours`, thin the grid strictly in order: (1) drop weekly cells first, (2) drop half-life 12, (3) drop `W = 12m` NN cells, and record the exact fallback in the report.

---

## Amendment v0.2b (2026-12-07 — Received AFTER v0.2 P1/P2 Test-Span Results Were Viewed; Strictly Post-Hoc / Descriptive Only)

> **Transparency Notice:** This amendment arrived after v0.2 `REPORT.md` (`E045`) had already evaluated and viewed `2022–2024` P1/P2 test-span results. Per the coordinator's explicit governance rule, ALL v0.2b results below are treated as **strictly descriptive only**, while all v0.2b hyperparameters and neutralization strengths `φ` are still selected strictly on the `2021-07..2021-12` selection span.

Verbatim architect specification:

> Architect amendment NNOPT v0.2b (do NOT interrupt what you are running; fold these in at the next natural point, before any P1/P2 test-span result is viewed). Record it verbatim in PREREG.md as "Amendment v0.2b (2026-12-06, before P1/P2 results)". Motivation: Kaggle/Numerai winning-solution patterns (Jane Street 2021 supervised denoising AE+MLP; Jane Street 2024 multi-responder; Numerai era-robustness + feature neutralization). REPORT_W is read: short windows lose on sample size, not recency; no change to Track W.
>
> 1. N1 adds 6 configs (and L1 gets 6 matched extra configs, e.g. extra_trees / dart / larger num_leaves, to keep trial parity), all chosen on 2021-07..12 only:
>    a. Supervised denoising AE trunk: Gaussian input noise sigma ∈ {0.1, 0.3} on rank-gauss inputs, decoder reconstruction head (loss weight 0.5) + the existing multi-task heads; prediction uses only the hold_resid5 head.
>    b. Era-robust loss: per-day IC loss with penalty, L = −mean_d(IC_d) + κ·std_d(IC_d) over days in the batch (batch = whole days), κ ∈ {0.5, 1.0}.
>    c. Auxiliary-target expansion (JS-2024 style): add heads for hold_resid1, hold_resid10, ret5 rank, and vol5 rank (prediction head unchanged); label_end purge uses the longest horizon used.
> 2. New Track U: Numerai-style partial neutralization (post-hoc, no retraining). For a prediction p on day d: p_neut = p − φ·X(XᵀX)⁻¹Xᵀp, cross-sectionally per day, X = [rank amount20, rank vol20, rank IVOL20, rank ret20, rank sg0-beta(60d), board dummies, sw_l1 dummies]; φ ∈ {0, 0.25, 0.5, 0.75, 1.0}; also an "X without sw_l1" variant. Apply to L1_expanding and (later) best N. φ chosen on 2021-07..12 by daily-IC Sharpe; report the full φ surface on 2022–2024 descriptively with B-ledger log-growth / MDD / Calmar, three lenses, and compare against DR11 liquidity-balanced B (l7/dr/DR11) and the combination (neutralized score + liquidity-balanced B). Also report the per-day exposure of raw vs neutralized scores to each X column, and the max-drawdown-window attribution.
> 3. Primary family unchanged (P1, P2, P3; Holm m=3). Track U and the new N1 variants are descriptive / feed selection only.
