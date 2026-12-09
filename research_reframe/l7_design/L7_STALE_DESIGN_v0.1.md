# L7 STALE v0.1: model staleness curve (I068). Descriptive only

**Author:** architect, 2026-12-08. Pending dual review, which is bundled with INTRAT v0.1.

## 0. Question

**The user's challenge:** the "train on N years, validate on later years" approach assumes a model keeps its edge without continual retraining.

**What we already know** (REPORT_W, Track W, 2022–2024):
- Monthly and weekly refits are equivalent.
- Short windows (3 and 6 months) are much worse: IC 0.072 vs 0.116.
- With equal data volume, recent and one-year-old data perform the same: 0.069 vs 0.074.
- An expanding window refit monthly showed no decay over 36 months.

**What we have never measured:** how fast a model *that stops being retrained* loses IC. That rate decides the refit cadence that is actually needed, and how much a one-year-frozen model would lose.

## 1. Design

**Data.** `research_reframe/data/hist_oos` only: the 89 features in x_raw, meta, and the `hold_resid5` labels. The hard cap is 2021-12-31.

**Anchors.** 28 anchors, one at each quarter start from 2013-01 to 2019-10.
- At each anchor a, fit `L1_expanding_M`: frozen LightGBM config, expanding window from fc_start = 2011-03, and the same NNOPT purge (`label_end_h5 < a`).
- **Freeze the model.** Score every trading day from a to min(a + 24 months, 2021-12-31).

**Reference.** The existing quarterly-refit hist predictions (`preds/L1_expanding_M_hist.parquet`), which are "always fresh within ≤ 1 quarter".

**Metric.** Daily RankIC against `hold_resid5`, over all eligible stocks.
- Bucket the results by months since freeze, k = 1..24.
- For each k, average over the anchors that reach that k. Report the count of anchors per k.
- Also report ΔIC(k) = IC_frozen(k) − IC_fresh over the same days, paired by day, with HAC t per k.

**Fits.** The anchors' first-quarter models are *identical* to the hist_oos quarterly refits. Assert equality on one anchor as a check, so only re-scoring is needed. In practice that means refitting 28 models: cheap.

## 2. Outputs (descriptive; no pass/fail)

1. **Staleness curve.** IC_frozen(k) and ΔIC(k), with 95% CIs, for k = 1..24.
2. **Half-life.** The fitted exponential or linear decay rate of ΔIC in k, and the k at which ΔIC crosses −0.01 and −0.02.
3. **Regime check.** The curve split by anchors before 2016 and from 2016 on. This shows whether 2015 alters it.
4. **Per-feature-group drift (optional).** The change in SHAP-group importance between the anchor and a + 12 months, on one anchor per year.

**Guard.** No portfolio returns are computed. This study does **not** choose anything for the 2013–2021 discovery studies.

## 3. Compute

- 28 LightGBM fits on 1–6M rows each, plus scoring.
- Kaggle or Colab CPU, 4–8 threads, roughly 1–2 h.
- Memory: x_raw is about 2.9 GB float32. Memory-map it.
- Portable via `common/paths.py`.
