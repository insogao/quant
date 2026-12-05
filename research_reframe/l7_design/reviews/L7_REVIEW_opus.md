# L7 Design v0.1 — Independent Review (Opus 5.5, 2026-12-03)

Scope: `l7_design/L7_DESIGN_v0.1.md`, checked against L5/L6 designs and reports, `dataset.py`, `benchmark.py`, `decision_v2.py`, the R0 ledger output (`l6/r0/results/r0_daily.parquet`, data ≤ 2024-12-31 only), `l6/ls_regime/results/`, `research_log/attempts.jsonl` and the ideas/experiments CSVs. Nothing dated ≥ 2025-01-01 was read. I opened no results reports from the earlier S4/S5/S6 runs, which covered 2022 to 2026-09; I used only their pre-registrations and one-line verdicts from `attempts.jsonl`.

## Overall rating: **MAJOR REVISION**

The three ideas are legitimate and none is a straight re-run. But in their current form:
- **Module T's** headline test cannot answer the question it poses.
- **Module X's** new primary test no longer tests I012.
- **Module P's** go/no-go gate measures a persistence that the feature cannot use.

All three problems can be fixed cheaply. The revised plan at the end keeps the scope and changes the evaluation design.

### Key facts verified from data (all ≤ 2024)
Computed from `l6/r0/results/r0_daily.parquet`, C1 N50 carry net_tick vs `MarketEW_H5_carry`, 720 days:

- **Beta and correlation.** C1_POS has **beta 1.01** to the equal-weight (EW) market and **correlation 0.80**. Its top-50 book is **85.6% in the small-liquidity tercile** (`l6/ls_regime/results/part1_shortability_diag.json`, `Top50.sg0_small_liq_share`). Timing C1_POS is therefore essentially timing small-cap EW beta.
- **Drawdown.** The −37.3% MDD is a single episode: peak **2023-02-13**, trough **2024-02-07**, recovered **2024-09-30**. It was not in 2022.
- **2024 returns.** The +102% in 2024 is mostly **Sep–Nov 2024**: monthly strategy returns were +19.7%, +45.0% and +34.1%, with alpha of +33% and +27% in Oct and Nov. Roughly 45 trading days decide any 2022–2024 timing comparison.
- **Base predictions are not clean out-of-sample.** The 2022–2024 C1_POS predictions are *validation* predictions: each year's grid and early stopping were picked on that same year (`l6/r0/REPORT.md:139`). The P&L that T would sit on is optimistic.
- **Market state.** C1_POS has **no market-state inputs**. The feature lists are `dataset.py:9-11` plus POS. `market_ret` and `market_vol` exist in the panel (`dataset.py:121-123`) but are not features.
- **Exposure in the ledger.** `decision_v2.run_ledger` has no exposure control: the buy budget is all available cash (`decision_v2.py:140`). An exposure layer needs a ledger change. The current design does not specify one.
- **Industry data.** `sw_industry_pit.parquet` has **38 distinct L1 codes** across history, because of the 2014 and 2021 Shenwan reclassifications. SW-L1 industry series over 2011–2024 are therefore not one consistent classification.
- **Market data file.** `market_daily_2011_2024.parquet` does not exist yet, and no build script exists under `research_reframe/`. `data_quark/daily` also contains 2025 and 2026 files.

## Findings

| # | Sev | Module | Finding | Evidence | Recommended change |
|---|---|---|---|---|---|
| 1 | **Critical** | T | **The 2022–2024 full-system headline is unpowered and decided by one episode.**<br>• 720 days give 36 blocks of 20 days.<br>• SE of a Sharpe difference between two correlated overlays is about √(2(1−ρ)/2.86 yr); at ρ≈0.85 that is ≈0.32, so the MDE is ≈0.9 Sharpe.<br>• MDD has one episode: 2023-02→2024-02.<br>• The result hinges on whether exposure was on during 2024-09-24..11-30. A 200-DMA rule (B2) and vol-management (B1) would both be under-exposed exactly then.<br>• The base P&L is validation-tuned. | R0 ledger stats above; `l6/r0/REPORT.md:139`; L7:22-24 | Make 2022–2024 full-system **descriptive only**. Report it with and without 2024-09-24..2024-11-30, plus an episode table (2022-04, 2024-01/02, 2024-09/11). Move the primary test to the longer history (F2). |
| 2 | **Critical** | T | **Wrong evaluation asset.**<br>• "Index-level P&L" on EW or amount-weighted market does not match the book: 86% small-liquidity, beta 1.01.<br>• Uniform exposure scaling also scales away **alpha**: ~24 pp/yr net over a flat market. At average exposure 0.7 you give up about 7 pp/yr of alpha. The design never states this trade-off. | ls_regime diag json; R0 table 1.1–1.2 | Primary asset for 2016–2024 is **(a)** the EW small-liquidity-tercile index (portfolio-matched beta). Also run **(b)** a walk-forward "strategy proxy": the C1_POS recipe on the EXT 2011+ panel, OOS top-50 P&L for 2016–2024, so T is evaluated on strategy-like returns over 9 years. State the objective explicitly (Sharpe, Calmar or CVaR) and report alpha leakage. |
| 3 | **High** | T | **Exposure-change costs are not modelled, and naive implementation is expensive.**<br>• A daily-updated e_t on 50 names hits the 5 RMB minimum commission on every trim: 50×5 = 250 RMB ≈ 2.5 bp NAV per adjustment, about 6%/yr if adjusted daily.<br>• Lots (100 shares, STAR 200) make trims under ~25% infeasible for higher-priced names.<br>• At about 44 bp round-trip (`l6/r0/REPORT.md` §3.3), 24 swings of Δe=0.3 per year cost ≈3%/yr.<br>• Vol-managed strategies are known to lose much of their edge to costs (Barroso & Detzel 2021 JFE; Cederburg et al. 2020 JFE). | `decision_v2.py:57-62,140,154-158`; R0 §3.3 | Implement exposure **inside the ledger**:<br>• investable budget = e_t·NAV;<br>• reduce exposure first by **withholding cash from scheduled re-buys** (book turnover is ~13%/day, so this is free);<br>• forced trims only when the invested gap exceeds a 0.2 band;<br>• quantise e ∈ {0, 0.25, 0.5, 0.75, 1}.<br>For proxy assets, use proportional cost per unit |Δe| calibrated to R0 (~22 bp one-way). Credit cash at a stated rf. |
| 4 | **High** | T | **Primary comparison has confounds.**<br>• "Sharpe *and* MDD vs B1" uses two metrics with no multiplicity rule. MDD cannot be meaningfully bootstrapped: it is path-dependent and comes from 1–2 episodes.<br>• Baselines B2 and B3 are binary rules with different average exposures, so return and MDD comparisons are confounded by exposure level.<br>• μ̂/(γσ̂²) collapses to vol-management when μ̂ has no skill. Learned-T vs B1 is really a test of μ̂ skill, where the literature prior is near zero OOS (Goyal & Welch 2008; Goyal, Welch & Zafirov 2024). | L7:13,22-24 | One primary: ΔSharpe(learned-T − B1), one-sided, using a Ledoit–Wolf (2008) HAC Sharpe test or stationary bootstrap. MDD, Calmar and CVaR are descriptive. Match baselines to the same average exposure (or the same realised vol). Shrink μ̂ toward the training mean and apply Campbell–Thompson (2008) sign restrictions. Default decision: **adopt the simplest literature rule unless learned-T beats it**. |
| 5 | **High** | T | **Missing obvious literature baselines for *strategy* timing.**<br>• The book is a high-turnover long-only quant strategy, not the market.<br>• The canonical precedents for scaling a strategy by μ̂/σ̂² are Daniel & Moskowitz (2016, momentum crashes: bear-market indicator × variance) and Barroso & Santa-Clara (2015, strategy-own vol targeting).<br>• Kaminski & Lo (2014) cover strategy-level stop-loss rules. | L7:14-18 | Add **B4** strategy-own vol targeting (σ̂ of proxy-strategy P&L) and **B5** Daniel–Moskowitz bear×variance. **B6**, a drawdown or stop-loss rule, is optional and descriptive. Cap the total at 4 tested rules. |
| 6 | **High** | X | **The new primary test does not test I012.**<br>• `stack(G2, C1_POS) − C1_POS` would also be positive for a G0 stack: NN-vs-GBM diversity plus full-cross-section training (Gemini M3).<br>• The frozen L5 §7 primary was G2 − G1 with a stop rule (`L5_ROUND1_SYNTHESIS.md:103,107`). L7 demotes it to "reported", after A0 results were seen.<br>• The E0′-A audit already showed that a NN with orthogonal IC 0.052 blended for only +0.0014 (`l5/e0/REPORT.md` §2). | L7:36 | Primary Holm family = **{G2 − G1 (I012), stack(G2,C1_POS) − stack(G1,C1_POS)}**, or keep §7's G2 − G1 as the sole primary on 2 measures. `stack(best,C1_POS) − C1_POS` is secondary. Record the changes from §7 as a dated amendment. |
| 7 | **High** | X | **The positive control does not validate G2's unique capacity.**<br>• The planted effect λ·(x_a − industry_mean(x_a))·sign(x_b) is inside G1's function class, since G1 pools industry means.<br>• Passing "G2 − G0 detects it" therefore says nothing about whether G2 − G1 can detect a genuine cross-stock interaction. | `L5_ROUND1_SYNTHESIS.md:105`; L7:35 | Keep PC-1 as the pipeline check. Add **PC-2**, an effect outside G1's class: a hidden latent grouping not given as input, or a kNN-in-feature-space mean of x_a. Require G2 − G1 to detect PC-2 (t > 3) and G1 to fail on it. Otherwise the G2 − G1 null is uninterpretable. |
| 8 | Medium | X | **Normalisation change creates new confounds (Q3).**<br>• The F3 confound (attention merely computing x − mean_t) is *largely resolved*, because G1 already pools mean and std per market, size and industry.<br>• But L7 now CS-standardises the inputs (L7:34), whereas §7 used frozen training-period scaling (`L5_ROUND1_SYNTHESIS.md:90`). That deletes market-level information from every tier and changes what G1's pools carry.<br>• Separately, ISAB (m=128 induced points) is *learned soft-cluster pooling plus a per-stock readout*. G2 > G1 may mean "learned groups beat SW/size groups", not pairwise interaction. | L7:34; §7 | Give every tier both channels: [frozen-scaled raw, CS-rank]. Add **G1b**, a DeepSets/PMA model pooling onto k learned seeds with no per-stock query. Make the claim "cross-stock interaction" only if G2 > G1b. Do early stopping on an inner time split of training, not on the validation years (§7 line 100 uses validation-year early stopping across 3 tiers × 5 seeds). |
| 9 | Medium | X | **Low prior; a direct proxy has already failed.** G1 is the neural analogue of E0′ C1 L3_CS: market, size and industry means and residuals. L3_CS was −0.0055 vs C0 (`l5/e0/REPORT.md` §1). PCA residual C2 and the code-neighbour overlay S6 were also null. | E001; E0′ C2; s6 attempts | Not a reason to skip: §7 was approved and never run. It is a reason to run the small ladder only, with a pre-declared stop, and no G3. |
| 10 | **High** | P | **The step-1 persistence gate tests an unusable lag.**<br>• The feature uses payoffs of triggers at ≤ t−6. For a trailing-20 window that means triggers in [t−25, t−6].<br>• Adjacent non-overlapping-week autocorrelation (lag 1 week) is *not implementable*: week-w triggers' H5 labels end in week w+1/w+2.<br>• The gate also uses 2022–2024, the same days later used for the step-2 test. | L7:49,51; `dataset.py:116-120` | Gate = predictive slope of payoff(triggers on day t) on the *exact* feature (trailing window [t−25, t−6] and [t−65, t−6]), HAC t > 2, pooled across patterns. Estimate it on **2011–2021 only**. Pre-declare a numeric stop threshold. |
| 11 | Medium | P | **The PATMOM-specific claim is confounded with generic market state.**<br>• "LightGBM cannot know which patterns pay now" (L7:53) is true only because C1_POS has *no* market-state inputs.<br>• Vol, breadth or dispersion regimes would let trees condition factor slopes, and may explain any PATMOM gain.<br>• D2 (time-decay weights) and D3 (quarterly retrain) were null or equivalent (`l5/e0b/REPORT.md`). That is weak prior evidence against generic "recency". | `dataset.py:9-11,121-123` | Add a control arm **C1_POS+MKT** (≈6 market-state features). Primary becomes (C1_POS+MKT+PATMOM) − (C1_POS+MKT) on 2 measures. Report C1_POS+MKT − C1_POS descriptively. |
| 12 | Medium | P | **Pattern payoffs measured on untradable and too-sparse cells.**<br>• P4 (limit-up previous day) is often blocked at the T+1 open. Payoff on `hold_resid5` over all stocks measures untradable returns.<br>• Industry × pattern × 20-day cells are sparse (P1 at the SW-L1 level).<br>• The user's idea is sector-conditioned and has a 1–2 day horizon ("buy the expectation, sell on reality"). P1 is stock-level and the label is H5.<br>• The P1 definition is ambiguous ("up ≥2 of last 3 days, today down"). | L7:41-49; `dataset.py:114-117` | Compute payoffs on `ex_open_limit` rows. Use empirical-Bayes shrinkage of the industry payoff toward the market payoff, with a minimum count of 30. Add a sector-run-up variant of P1 (industry up on ≥2 of t−3..t−1, stock down at t, amount_t < mean(t−5..t−1)). Report H1 payoffs (`hold_resid1`, label_end ≤ t) descriptively. |
| 13 | Medium | All | **Multiplicity across L7 and validation-panel reuse.**<br>• Three Holm m=2 families plus T, with no L7-level control.<br>• The 672 validation days are already reused by L4 (34 tasks), E0′, E0″, A0, A0-VOL, A0-ACC and IMG (2,000+ logged attempts).<br>• `ex_open_limit` and `all` are near-duplicates, so m=2 adds little protection. | `attempts.jsonl` tallies | Declare one L7 family of the three module primaries (Holm m=3 on `ex_open_limit`; `all` confirmatory). Publish the running count of validation-panel uses in each report. |
| 14 | Medium | T / I014 | **I014 descriptive check is confounded by beta.**<br>• In >1σ down weeks, low-beta or defensive industries fall less by construction (Frazzini & Pedersen 2014).<br>• Relative strength and crowding must beat trailing industry beta.<br>• Industry series cross the 2014 and 2021 SW reclassifications.<br>• "Weeks down >1σ" needs a causal σ, and the gate should use ≤2021 only. | L7:25; sw_pit (38 L1 codes) | Regress next-week industry relative return on RS20/60 and crowding, *controlling for trailing 60-day industry beta*. Use the ~110 down-weeks of 2011–2021. Map to SW2021 via PIT membership, or restrict industry-level work to 2014+. Lou & Polk (2022, comomentum) is the crowding reference. |
| 15 | Medium | Process | **Priority.** Cost drag is ~13.9%/yr (R0 §3.3) against ~25% net. I016 (no-trade bands, partial rebalancing; Gârleanu & Pedersen 2013) is the larger and more certain lever, with no forecasting risk. It also builds the ledger machinery T needs. | L7:60; R0 §3.3 | Move I016 (ledger band + exposure hook) **before** the T full-system run. Build both on one ledger change. |
| 16 | Low | T | **Market-series hygiene.**<br>• Limit-up and limit-down counts break structurally: 10% → 20% for ChiNext on 2020-08-24, STAR 20%, BSE 30%, ST 5%. The universe also grows from about 2.3k to 5.3k stocks.<br>• Walk-forward labels need a 5-day boundary embargo.<br>• The build must hard-cap at 2024-12-31, because `data_quark/daily` contains 2025 and 2026 files. | `decision_v2.at_limit`; `data_quark/daily` listing | Use shares of eligible stocks with board-specific bands. Assert `max(date) ≤ 2024-12-31` in the builder and log `max_date_read`. Purge 5 sessions at each walk-forward boundary. |
| 17 | Low | Constraints | **The test years are not pristine for pattern ideas.**<br>• S4 (limit-up "giveback" verdict stands), S5, S6 and the Phase-1 P0 overlays ran on 2022-01..2026-09 (`attempts.jsonl` S4 prereg `test_period`; R0 §4 note 2).<br>• P4 and the S6-like neighbour effects were therefore chosen with test-year knowledge. | attempts.jsonl | In the final one-shot check, flag which L7 hypotheses had prior test-year exposure (P4 especially), and do not count them as clean confirmations. |
| 18 | Low | X | The I014 ΔIC check on "market-down days (EW < −1σ)" (L7:37) must define the conditioning day. Day t is causal. The forward window is descriptive only. | L7:37 | State "day-t EW return < −1σ (causal σ)". |

## Answers to the reviewer questions

**Q1. Is T statistically meaningful? What is the minimum sound design?**

Not as designed. The 2022–2024 full-system test has an MDE of about 0.9 Sharpe, one drawdown episode, and one decisive rally window. The 2016–2024 market-only test is better (MDE about 0.4–0.5 ΔSR at ρ≈0.85), but on the wrong asset.

Minimum sound design:
1. Freeze one learned spec (linear; the GBM counts as a second trial) plus B1–B5 before any OOS look. γ and bands are fixed on training data.
2. Primary asset: EW small-liquidity tercile **and** the walk-forward C1_POS-recipe proxy P&L, 2016–2024, rolled yearly on 2011+ data.
3. Primary statistic: one-sided ΔSharpe(learned − B1) via Ledoit–Wolf. Before running, compute the MDE from training-period correlations. If the MDE exceeds 0.3, label T as decided by the literature default (B1 or B4), not by a test.
4. Costs: per-|Δe| cost with a band and quantisation. Exposure is implemented through cash withholding.
5. 2022–2024 on real C1_POS: descriptive, with an episode table and the result excluding 2024-09-24..11-30.

**Q2. Is the PATMOM embargo (trigger ≤ t−6) correct?**

Yes for `hold_resid5`. The label is `adj_open[s+6]/adj_open[s+1]−1`, minus the date mean (`dataset.py:116-117`), with `label_end = day_id+6` (`dataset.py:120`). The open of t is known at the close of t, when features are formed. The date de-meaning and suspect-action masks (`dataset.py:115`) are realised by s+6 as well.

Caveats:
- Implement the rule in `day_id` (session) units and as "label_end ≤ t", so it stays correct if the label changes. For `close_resid5` the end is s+5 at the close; for H1 it is s+2.
- The embargo has no slack. Add a unit test that shifts all labels forward one session and asserts the feature changes nowhere before t+1.
- The step-1 gate must use the same lag (F10).

**Q3. Is G2 vs G1 still confounded by F3?**

Mostly no. G1's DeepSets mean and std pools over market, size and industry already give "x − mean_t" and group de-meaning.

New or remaining confounds:
- **(a)** L7's CS-standardisation strips market-level information from all tiers. This is a change from the frozen §7 scaling.
- **(b)** G2 may win through *learned* soft grouping (ISAB is low-rank pooling), not pairwise interaction. A G1b control with learned-seed pooling is needed.
- **(c)** The planted positive control is inside G1's class, so it cannot certify G2 − G1 power. PC-2 is needed.
- **(d)** The new primary, stack − C1_POS, is confounded by model diversity.
- **(e)** Early stopping on the validation years.

**Q4. Is anything a re-run of rejected work?**

No straight re-runs, but there are overlaps the design should cite:
- **X:** the coarse version (E001, L3_CS −0.0055), PCA residuals (C2, equivalent) and the code-neighbour overlay (S6, no increment) were null. G-ladder §7 was preregistered and approved but never run, so it is a revival. It must be logged as an amendment, because the inputs and primary changed.
- **P:** D2 and D3 (recency weighting and rolling retrain) were null or equivalent. That is related but not identical. The P4 average limit-up giveback was established in S4 on test-period data (F17).
- **T:** no prior timing test exists. `l6/ls_regime/run_study.py` (Part 2, causal regime-conditional IC and returns with ≤2021 terciles) overlaps the descriptive work. Its Part-2 outputs are absent from `results/` (only part1 files exist). Finish or cite it rather than rebuild it.

## Concrete minimal revised plan (v0.2)

**0. One ledger change (prerequisite, CPU)**
- Add an exposure hook to `decision_v2.run_ledger`: invested-value cap = e_t·NAV.
- Reduce exposure by cash-withholding first; force trims only beyond a 0.2 band.
- Quantise e to {0, 0.25, 0.5, 0.75, 1} and credit rf on cash.
- Fold I016's no-trade band into the same change.
- Regression test: e ≡ 1 reproduces R0 to < 1e-6.

**1. Data**
- Build `market_daily` 2011–2024 with a hard date assert.
- Board-specific limit bands; breadth and limit counts as shares; SW2021-mapped PIT industries (industry work 2014+).
- EW small-liquidity tercile index.
- EXT panel → walk-forward C1_POS-recipe proxy predictions for 2016–2024, giving a top-50 proxy P&L via the ledger.

**2. Gates, descriptive, ≤2021 data only**
- **P-gate:** predictive slope of the day-t pattern payoff on the exact trailing feature ([t−25, t−6] and [t−65, t−6]), on `ex_open_limit` rows, pooled HAC t > 2. Otherwise stop P.
- **I014-gate:** industry next-week relative return on RS and crowding in down-weeks, controlling for industry beta. Industry-level T only if t > 2.

**3. T (CPU)**
- Rules: B0, B1, B4 (strategy vol-target), B5 (Daniel–Moskowitz), plus one learned linear μ̂ (shrunk).
- Primary: one-sided ΔSharpe(learned − B1), Ledoit–Wolf, on the small-cap EW index **and** the proxy P&L, 2016–2024. Both must agree.
- Exposure-matched comparisons.
- MDE stated up front. Default to the literature rule if the result is not significant.
- 2022–2024 real C1_POS: descriptive, with an episode table and an exclusion of 2024-09-24..11-30.

**4. P step 2 (CPU, only if the gate passes)**
- Arms: C1_POS, C1_POS+MKT, C1_POS+MKT+PATMOM.
- Primary: the third minus the second. Industry payoffs shrunk; H1 payoff descriptive.

**5. X (GPU, small ladder only)**
- Tiers: G0, G1, G1b, G2. Inputs [frozen-scaled raw, CS-rank] + PIT industry embedding.
- Early stopping on an inner training split. 5 seeds.
- PC-1 must pass, and PC-2 must be detected by G2 − G1. Otherwise the run is void.
- Primary: G2 − G1. Secondary: stack(G2) − stack(G1) and stack(best) − C1_POS.
- §7 stop rule kept. Amendment logged.

**6. Multiplicity**
- One L7 confirmatory family = {T primary, P primary, X primary}, Holm m=3 on the primary measure.
- Report the running count of validation-panel uses.
- Flag P4 as having had test-year exposure ahead of the one-shot final check.
