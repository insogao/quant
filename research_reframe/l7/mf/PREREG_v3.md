# MF PREREG v3: post-control scope amendment (architect, 2026-12-04, before any real fold)

## Controls v2 result (fold 2025; `results/controls_summary.json`, `controls_v2_run.log`)

| Control | Result |
|---|---|
| GPU gate | PASS |
| PC-1, four strengths | PASS. MF-owngroup − MF-own: Δ = +0.017 … +0.150, t = 33–71 |
| NegCtrl-swap (MF-full with swapped G_pca vs MF-lat) | **PASS**: Δ = −0.00020, t = −0.47. The v1 failure is fixed by Option A |
| NegCtrl-shuffle, absolute IC of all four rungs | PASS |
| NegCtrl-shuffle, MF-owngroup − MF-own | PASS: Δ = +0.00009, t = +0.40 |
| NegCtrl-shuffle, **MF-full − MF-lat** | **FAIL**: Δ = +0.00040, t = **+2.01** (threshold \|t\| < 2) |

Two further observations:
- Under PC-1, MF-full − MF-lat is only +0.0015 to +0.0020 even at the strongest planted signals. The all-group branch adds almost nothing beyond a stock's own group, and its gate stays near zero (|g| ≈ 0.03–0.09).
- The v2 ruling was "if any control fails, close MF; no further fix".

## Ruling
1. **MF-full and the Placebo are closed, as pre-registered.** The all-group cross-stock branch failed a control and will not be run on real folds or reported as a finding.
2. **The MF-own / MF-lat / MF-owngroup ladder continues.** Every control on those rungs passed. MF-owngroup holds the stock's **own** `sw_l1` and own-cluster leader/rest minute vectors, which is the user's hypothesis that a stock's sector and its leaders move it.
   - This scope reduction is conservative: it removes the failed component and loosens no threshold.
   - It is recorded here before any real-fold result.
3. **Primary tests on real folds:**
   - (1) MF-owngroup − MF-own;
   - (2) MF-owngroup − MF-lat, which asks whether own-group leader information adds anything beyond the stock's own lagged response to the market and its group;
   - Holm m = 2, HAC6, equivalence bound max(0.002, 0.1·IC_own);
   - LGBM-own and LGBM-owngroup stay as tree baselines.
4. **Breakdowns as in v0.2/v0.2a:** liquidity quintiles (a pass must also hold in Q3–Q5), τ, leader-up vs leader-down, three lenses and per year.
5. The report must state this amendment, and the MF-full closure, prominently.
