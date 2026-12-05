# L7 Module A (I025 / E020) — Pre-Registration

- **Date frozen:** 2026-12-04 (written BEFORE training any Module A model)
- **Authoritative spec:** `D:\quant\research_reframe\l7_design\L7_AB_MA_SYNTHESIS_v0.2.md`
- **IDs:** Idea `I025`, Experiment `E020`, `trial_family = "l7_A"`.
- **Governance & Candidate Framing:**
  - `2022–2024` is spent. Passing this gate produces a **candidate**, NOT a finding.
  - At most one stock design proceeds to the one-shot test, in fixed order: (1) Module A (`I025`) if A passes; (2) otherwise Module B (`I023`) if B passes; (3) otherwise none. (Note: Module B `E021` failed its gate; thus only Module A remains eligible for the stock one-shot test if it passes.)
  - Six selection channels acknowledged up front: (1) `C1_POS` selected on 2022–2024; (2) `V4` selected on 2022–2024; (3) `E019` motivated both A and B; (4) B's top-N context; (5) lens choices; (6) reviewer edits in synthesis v0.2.

## 1. Data, Features & Reproduction Gate
- **Hard boundary:** Strictly `<= 2024-12-31` (`assert_max_date_le_2024`). Folds `2023` (val `2022`), `2024` (val `2023`), `2025` (val `2024`), each strictly reading rows `<= (fold_year - 1)-12-31`. Zero access to `>= 2025-01-01` or `>= 2026-10-01`.
- **Features (89):** Exact `C1_POS` feature set (`BASE_74` with training-period median imputation + 15 causal multi-window `POS` features `pos_range_{w}, pos_high_{w}, pos_ma_{w}` for `w ∈ {5, 20, 60, 120, 250}` with native NaNs).
- **Arms & Hyperparameters:**
  - **A0:** `C1_POS` recipe retrained (L2 regression on `cross_rank(hold_resid5)`), 5 deterministic seeds (`42..46`), predictions averaged across the 5 seeds.
  - **Reproduction Gate (HARD STOP):** A0's mean daily Rank IC must match frozen `fold{2023,2024,2025}_POS.parquet` within `0.005` on EVERY fold (`2023, 2024, 2025`), or Module A halts immediately.
  - **A1:** Uses **A0's selected hyperparameter cell per fold, frozen** (Fold 2023: `num_leaves=15, min_child_samples=2000`; Fold 2024: `num_leaves=63, min_child_samples=200`; Fold 2025: `num_leaves=63, min_child_samples=200`). No re-selection on the spent validation years (`2022–2024`). Early stopping stays strictly inside the training fold (last 10% of sampled training days, purged by `6` trading days, refit on full sampled training days at `best_iter`). 5 seeds (`42..46`), daily z-scored predictions averaged across the 5 seeds.

## 2. A1 Tail-Refined Target & Whole-Day Subsampling
- **Five tail-refined grades** by within-day percentile of `hold_resid5`:
  - `[0%–50%) -> 0`
  - `[50%–80%) -> 1`
  - `[80%–95%) -> 2`
  - `[95%–99%) -> 3`
  - `[99%–100%] -> 4`
- **LightGBM LambdaRank parameters:** `objective="lambdarank"`, `label_gain=[0, 1, 2, 4, 8]`, `lambdarank_norm=True`, `lambdarank_truncation_level=100`, `eval_at=[50, 100]`, `learning_rate=0.05`, `colsample_bytree=0.7`, `reg_lambda=10.0`, `deterministic=True`, `force_col_wise=True`, `n_jobs=12`.
- **Whole-day subsampling:** Sample **whole trading days** (evenly spaced across the training calendar) so every query stays 100% intact (all eligible stocks on each sampled day are kept), with day count chosen so total training rows match A0's effective sample size (`~243k / 367k / 490k` rows for folds 2023/2024/2025 within `±5%`).

## 3. Descriptive Cells
- **A1x:** Same as A1, except training queries are restricted to buyable names (`ex_open_limit`, `~is_buy_blocked` at `t+1 open`) before assigning the 5 within-day grades.
- **A2:** Binary `objective="xentropy"` (`y = 1` if stock is in day's top decile `[90%–100%]` of `hold_resid5`, else `0`), frozen A0 HP cell, 5 seeds.
- **A3:** `hold_resid10` target (recomputed strictly within each fold's truncated `<= (fold_year-1)-12-31` panel) with **11-day purge** (`day_id <= val_start_day - 12`), 5 tail-refined grades + LambdaRank, frozen A0 HP cell, 5 seeds. **Explicitly marked as using a validation-selected horizon (`H=10`).**

## 4. Primary Tests, Pre-Registered MDE80 & Gate
- **Family:** Holm–Bonferroni (`m = 2`), two-sided `α = 0.05`, evaluated on **`ex-2024-09..11`** lens using paired Politis–Romano stationary bootstrap (`mean_block = 20`, `B = 10,000`):
  - **P-A1:** Paired `(A1 − A0)` in **cost-free top-50 gross excess** over `EW_univ` using the `H = 5` `sleeves` cohort book (`structure="sleeves", buffer=False, lots=False, costfree=True`), matching the 5-day target.
  - **P-A2:** Paired `(A1 − A0)` in **V4 ledger net excess** over `EW_univ` (`H = 10, 2N buffer, single, lots=True, costfree=False`).
- **Pre-registered MDE80 (computed from frozen `C1_POS` baseline BEFORE running A1):**
  - **P-A1 (`H5 sleeves gross top-50`):** `A0` single-arm NW20 SE = `3.08 bp/d` (single-arm MDE80 = `8.63 bp/d`). For expected paired correlation `ρ ∈ [0.80, 0.90]` across two 5-seed models on identical features: paired `SE = 1.38–1.95 bp/d`, unadjusted two-sided **`MDE80 = 3.86–5.46 bp/d`** (Holm `α/2 = 0.025` MDE80 = `4.25–6.01 bp/d`; `6.68 bp/d` if `ρ = 0.70`, `2.73 bp/d` if `ρ = 0.95`).
  - **P-A2 (`V4 net`):** `A0` single-arm NW20 SE = `3.49 bp/d` (single-arm MDE80 = `9.77 bp/d`). For `ρ ∈ [0.80, 0.90]`: paired `SE = 1.56–2.20 bp/d`, unadjusted two-sided **`MDE80 = 4.37–6.18 bp/d`** (Holm `α/2 = 0.025` MDE80 = `4.81–6.80 bp/d`; `7.56 bp/d` if `ρ = 0.70`, `3.09 bp/d` if `ρ = 0.95`).
- **Gate:** **BOTH** `mean(A1 − A0) > 0` (in P-A1 and P-A2 on `ex-2024-09..11`) **AND** at least one test is significant after Holm adjustment (`p_Holm < 0.05`).

## 5. Descriptive Outputs
- Three-lens (`Full`, `ex-BSE`, `ex-2024-09..11`) + per-year (`2022, 2023, 2024`) returns table
- Top-N curve (`N ∈ {20, 50, 100, 200, 500}` cost-free H5 sleeves gross excess)
- `D10 − EW` vs `EW − D1` decile asymmetry split
- `ex-BSE` guard
- `NDCG@50` (with `label_gain = [0, 1, 2, 4, 8]`) and daily Rank IC
- Entry-block rate comparison (`blocked_buy` rate across `A0, A1, A1x, A2, A3`)
- 5-toggle exact Shapley attribution reused from `l7/diag` comparing `A1` vs `A0`
