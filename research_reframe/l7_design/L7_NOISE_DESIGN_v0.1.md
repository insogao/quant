# L7 NOISE v0.1: market/industry/idiosyncratic decomposition features (I071). Pending dual review

**Author:** architect, 2026-12-08. Written before any result.

## 0. Motivation

**The user's intuition.** A trader discounts a stock's small move as noise when its sector and the market are calm.

**What the current model does**
- L1, our main ranker, uses 89 stock-level features with no market or industry context. NN models get 6 market scalars.
- The target `hold_resid5` is cross-sectionally demeaned, so market noise is removed from the *target* but not from the *features*.

**Literature**
- Residual momentum (Blitz, Huij & Martens 2011): momentum on factor-residual returns is more robust.
- Idiosyncratic volatility (Ang et al. 2006).
- Industry momentum and lead-lag (Moskowitz & Grinblatt 1999; Hou 2007).

## 1. New features: block D, 20–24 features, all causal from data at or before t

**Exposures**
- Estimate 60-day rolling betas of the stock's daily return on (a) the EW market return and (b) its SW-L1 industry EW return, excluding itself.
- Daily residual: e_t = r_t − β_m·m_t − β_i·(ind_t − m_t).

**Residual momentum** = the sum of e over windows {5, 20, 60}, scaled by the residual vol.

**Decomposed recent moves (5 and 20 days)**
- The market part, the industry part and the residual part, kept separate.
- The industry return relative to the market.
- The stock return relative to its industry.

**Idiosyncratic vol (20 and 60 days)** and its ratio to total vol.

**Agreement flags**
- The sign agreement of stock, industry and market over 5 days.
- |residual| / |total| over 5 days, the "own-move share".

**Intraday (daily aggregates from minute data)**
- The stock's minute returns regressed on the EW-market minute return the same day.
- Features: the intraday residual realised vol, and the residual 14:30–15:00 move.
- Windows are built only from data at or before the t close.

**ETF proxy.** Not used in v0.1: sector-ETF coverage before 2019 is thin. Industry EW stands in for it.

## 2. Test

**Data.** 2011–2021 hist panel. Refit **L1 quarterly** (the frozen config) on 89 + D features, against the base L1, which is the existing hist preds. Same folds, same purge.

**Primary (m = 1).** The paired daily ΔRankIC (L1+D − L1) on 2013–2021.
- One-sided p_joint = max(HAC with 10 lags, bootstrap p), required < 0.05.
- Also required:
  - the ex-2015 lens has the same sign;
  - ΔIC > 0 in at least 6 of the 9 years.

**Replication (no-reversal).** On 2022–2024: build D on the 2020–2024 panel and refit L1 monthly as in NNOPT. Required: ΔIC ≥ 0 and t > −1.

**Secondary (descriptive, Romano–Wolf)**
- The Module B Δlog-growth and ΔMDD under EXEC_v2.
- An ablation by sub-block: residual momentum, decomposed moves, idio vol, agreement, intraday.
- Excess vs EW_MicroCap.
- The exposure audit: the correlation of the new score with size and vol.

**Control.** Re-run L1 with block D shuffled across stocks within each day. ΔIC must be ≈ 0, which shows that the gain isn't from extra trees or capacity.

## 3. Compute

- 36 quarterly LightGBM fits × 2 arms, plus the feature build.
- Build the features locally on CPU in a single process with threads, ≤ 12 GB.
- Fits run on Kaggle CPU, sharded by arm and fold.
- No GPU needed. NN variants are follow-ups only if L1 shows a gain.
