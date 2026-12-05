# L7 CONF v0.2 synthesis (I042)

- **Author:** architect, 2026-12-04. Written before any result.
- **Supersedes:** `L7_CONF_DESIGN_v0.1`.
- **Reviews:** both rated Major.
  - `reviews/L7_CONF_REVIEW_opus.md`: 6 blocking items.
  - `reviews/L7_CONF_REVIEW_gemini.md`: 6 blocking items.
- **Convergence:** the two reviews converge on every blocking point, and all of them are adopted.
- **Rules:**
  - Use `common/` and the fixed 242-day annualisation.
  - Data ≤ 2024-12-31. Never touch `D:\quant\qmt`.
  - Lenses: full / ex-BSE / ex-2024-09..11, plus per year.
  - 2022–2024 is spent, so results are candidates only.
- **Selection channels:** a 7th channel is declared. The C2 features were already examined in `l7/t` and `l7/bdyn`.

## C1 uncertainty head

**Step 0: cheapest measures first (no quantile training yet).** All three are uncertainty measures:
- (a) **Vintage disagreement:** |rank(fold2024 model) − rank(fold2025 model)| on 2024. Both models score 2024 out of sample.
- (b) **Seed disagreement:** the cross-seed std of the 5 A0 seeds. This needs a per-seed re-run of A0, about 265 s.
- (c) **Single |residual| head:** LightGBM predicting log(|hold_resid5 − pred_A0| + ε) on the C1_POS features, with frozen A0 hyperparameters and the same folds.

**Residualise each measure (fixes B1/B2 in both reviews).**
- For each day, run a cross-sectional OLS on the tradeable set (ex-BSE run separately).
- Regressors: rank and rank² of:
  - score;
  - vol20 and vol5;
  - IVOL (20-day residual vol vs the EW market);
  - MAX5_21;
  - price level;
  - amount20, which is the size proxy; there is no true historical market cap, and this limitation is stated;
  - IPO age.
- Also include board and limit-band dummies and `st_proxy`.
- Do not include both `size_proxy` and `amount20`: they are the same column (`dataset.py:82`).

**T1 test**
- Inside the top score decile (D10), do a 5×3 double sort: score quintiles × residual-width terciles.
- Statistic: narrow − wide, averaged across the score sub-bins, on a daily paired basis.
- Metrics: cost-free H5 sleeve excess and log-growth.
- **Power first:** estimate MDE80 from a placebo split into random terciles. If MDE80 > 4 bp/d, T1 is descriptive only.

**Main economic control.** Penalised books z = rank(score) − λ·rank(R), λ ∈ {0.5, 1, 2}, with R ∈ {vol20, IVOL, MAX}.
- A width book run on the B rules must beat the **best of these risk-penalty books**, not just B and random skip.

**Quantile models only if step 0 passes.**
- Some measure in (a)–(c) must show T1 narrow − wide > 0 with p < 0.10 and beat the risk-penalty books.
- If so, train quantile models with:
  - a documented change of target;
  - rearranged quantiles;
  - early stopping on pinball loss for each α;
  - `min_child_samples` chosen inside the training folds;
  - coverage reported on **unwinsorised** labels by board × vol.

## C2 IC predictability

**Proxy universe (stage 1).** The bottom amount20 tercile, as in `l7/t`. The signal is −rank(ret5).
- Stage-1 labels must have `label_end ≤ 2021-12-31`.

**Leakage controls**
- Ridge α is chosen by purged time-series CV with a gap of at least 6 days.
- Standardisation is fitted within each fold.
- The own lagged IC must end at least 6 days before t, and is z-scored on a causal rolling window. This keeps it scale-free across signals.

**Primary test (stage 1, 2014–2021 OOS)**
- Out-of-sample R² and a Clark–West test against an **own-lagged-IC-only** baseline.
- Inference by block bootstrap (mean block 20) or HAC with at least 20 lags.

**Stage 2 (C1_POS 2022–2024).** Descriptive. The frozen model is applied with no refit.

**Economics (descriptive)**
- (i) **Active-part timing diagnostic:** r = r_EW + e_t·(r_B − r_EW), with e_t ∈ {0.6, 1.0}. Report the alpha-timing part separately from beta.
- (ii) **Long-only implementable version:** when the predicted IC is in the bottom tercile, pause B's exits and entries (hold).
- Compare both with matched constant or random controls.
- Nulls: an exhaustive circular-shift null (≥ 60 days).
- The CB lens is dropped.

## Family and order
- **Holm m = 2 across:**
  - the C1 step-0 primary: the best pre-declared measure, with (a) vintage disagreement as the frozen primary;
  - the C2 stage-1 Clark–West test.
- **Order:**
  1. C1 step 0, measure (a), then (c), then (b);
  2. the risk-penalty books;
  3. C2 stage 1;
  4. C2 stage 2 and the economics.
