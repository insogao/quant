# Review: L7 SIZING v0.1 (I070) and L7 NOISE v0.1 (I071)

**Reviewer:** Opus 5.5, independent and skeptical. 2026-12-08. No compute was run beyond reading schemas and one coverage count (`sw_l1` unique codes per year in `hist_oos/cache/meta_2011_2021.parquet`).

**Context read:**
- E056 `REPORT_HISTX.md`;
- `hist_oos/README.md`;
- `L7_HISTX_SYNTHESIS_v0.2.md`;
- E057 `REPORT_STALE.md`;
- `ideas.csv` rows I013, I024, I038, I070 and I071, plus I028/E025 as a prior for NOISE;
- `cleaning.attach_sw_pit_unified`.

| Doc | Verdict |
|---|---|
| SIZING v0.1 (I070) | **Blocking.** As written, the calibrated μ carries no day-level information. So V1, V2 and V3 do not test the mechanism the doc claims. The drawdown pass branch has no test statistic, and the Kelly arithmetic saturates the cap. |
| NOISE v0.1 (I071) | **Major.** The design is sound and can be fixed. However, the 60-day in-window residual momentum is degenerate, the inference ignores fold-level seed noise, the shuffle control leaks day-level context, and the industry series crosses two taxonomy breaks. |

---

## Part A. SIZING v0.1 (I070): BLOCKING

### A1 [Blocking]. The isotonic μ is a function of the within-day percentile only. It cannot time, and it is the same for every day of the year.

**Problem.** §2 maps the L1 score's *within-day percentile* to the pooled realised raw 5-day return, then refits yearly. Between refits, a given percentile therefore gets the **same μ on every day**.
- Only the per-stock cost and σ_i vary day to day.

**Consequences:**
- **V1's cash share is almost constant within each year.** It moves only at the yearly refit, roughly in step with the trailing expanding-mean *market* return in the calibration window. 2013 is a microcap year at +42%, and 2015 is a boom-and-crash year.
  - That is a slow trend-follower on the equity premium. It belongs to the family that already failed in I013, I024 and I038.
  - I038's mode (b), "cash-scaled dynamic M", was weaker than `Const(e_bar)` in 7 of 8 cells.
- **The Stage 0 input "top-N mean calibrated edge" is also near-constant per year.** Its predictive IC can come only from year steps.
- **V2/V3 reduce to w ∝ 1/σ_i² over a static set of percentile buckets** (see A4). The "Kelly" result would then be a low-vol tilt (Ang et al. 2006), not growth-optimal sizing.

**Fix.** Split μ explicitly into a relative edge and a market forecast, and test the two legs separately:
- μ_i,t = α̂(pct_i,t) + m̂_t − c_i.
  - α̂ is the isotonic fit on the **residual** label (`hold_resid5`/`y_base`). This is the relative edge and the only thing L1 can know.
  - m̂_t is a walk-forward forecast of the next-5-day EW-universe return from the Stage 0 predictor that was pre-declared to win.
  - Without a passing Stage 0, set m̂_t = the expanding mean, and declare that **no timing leg exists**.
- State the two legs as separate primaries:
  - **Tilt:** fully invested, weights from α̂ and σ.
  - **Exposure:** the cash share driven by m̂_t. It runs only if Stage 0 passes.
- This matches the house rule "hedge vs rotation separate" (`feedback-optimize-not-preset`).

### A2 [Blocking]. Kelly on diagonal total variance saturates the 3% cap, which makes V2 and V3 near-identical.

**Problem.** Rough orders of magnitude for a microcap top-100: μ_5d net ≈ 0.3–0.8%, and daily σ ≈ 3% gives σ²_5d ≈ 0.0045.
- μ/σ² ≈ 0.7–1.8, so ¼-Kelly gives 0.17–0.45 per name.
- Almost every passing name hits the **3% cap**. With more than 33 passing names, Σw > 1, so everything is scaled down to 1.
- V2 and V3 then collapse to "equal weight over passing names". The Kelly fraction and the cap are not separately identified, and the secondary grid over {0.1, 0.33} × {2%, 5%} mostly measures the cap.

**The deeper issue.** Single-asset f = μ/σ² is the wrong object for a 100-name book. The growth-optimal portfolio is w = f·Σ⁻¹μ. With a one-factor Σ = σ_m²ββ′ + D, this splits into two legs:
1. a market-exposure leg ∝ (β′D⁻¹μ)/(1 + σ_m² β′D⁻¹β), whose level is driven by **m̂_t / σ_m²**;
2. an idiosyncratic leg ∝ α_i/d_i.

The long-only, no-futures constraint means leg 1 is the *only* lever on total exposure, and leg 1 needs m̂_t (A1). Using total σ_i² on the diagonal ignores the common factor. That **overstates diversification and therefore exposure**.

**Fix.**
1. Use a one-factor covariance: EW-market β_i, market variance σ_m², and idiosyncratic d_i. Compute w = f·Σ⁻¹μ with a long-only, cap-respecting projection, solved by a small QP or by iterative clipping.
2. **Before unblinding, add a blinded degeneracy diagnostic to Stage 0.** It uses only causal μ and σ and no evaluation returns. Report, per day:
   - the number of passing names;
   - Σw before scaling;
   - the fraction of names at the cap;
   - the exposure series (mean, sd and min).
3. **Pre-declare the consequences:**
   - If more than 70% of weights sit at the cap, or the exposure sd is below 3 pp, the variant is degenerate.
   - A degenerate variant is either merged (for example V2 ≡ V3, so m drops) or re-parameterised **before** any outcome is seen.

### A3 [Blocking]. The "drawdown route" pass branch has no test statistic. It is also a forking path that cash mechanically satisfies.

**Problem.** "Holm applies across both branches" is not executable: ΔMDD is a single-path order statistic with no p-value.
- Base MDD is −41.7%, set by **one** episode (2015), so the effective n is 1.
- Any variant with mean exposure ē gets roughly (1 − ē)·41.7 pp of MDD reduction for free. At ē = 0.85 that is about −6 pp, which clears the −5 pp threshold.
- Meanwhile Δlog-growth ≥ −1 pp/yr can be met in a good year mix. The cash yield alone (A7) moves it by about 0.5–1 pp.
- An OR of two branches, one of them untestable, inflates the false-positive rate. It is exactly the "pick whichever looks good" path the house rules forbid.

**Fix.** Do one of the following:
- **(a) Drop the branch.** Report drawdown as a co-reported geometric gate, as in HISTX rule 4: ΔMDD ≤ +1 pp.
- **(b) Replace it with a testable, many-episode drawdown endpoint** and put it inside Holm with m = 2 × (number of variants). Candidates:
  - CDaR₉₅ or the Ulcer index of the daily log-wealth path;
  - the mean return on the worst-decile EW-market weeks.

  Use a stationary-bootstrap p-value, and measure it **against `Const(e_bar)`, not V0**. Otherwise it only measures "held less".

Under either option, also require that the improvement holds ex-2015 and on the 2016 and 2018 drawdown windows separately. Each window gets a direction check, not a test.

### A4 [Major]. The exposure-matched controls are needed but not sufficient. A composition control and a low-vol-tilt control are missing.

**Problem.** `Const(e_bar)` and the block-shuffled exposure control isolate *timing* from *holding less*. Two other differences remain confounded:
- **Composition.** The variants hold fewer, different names, and drop the V0 q = 30% rank buffer (the doc does not say whether the buffer is kept).
- **Weighting.** μ/σ² ≈ c/σ² within a percentile bucket, so the weights are inverse-variance.

**Fix.** Add two controls, both conjunctive, which keeps them free of multiplicity cost:
1. **Composition-matched, fully invested.** The variant's own names and relative weights, normalised so Σw = 1. This separates the selection and tilt effect from the exposure effect.
2. **Inverse-variance top-100.** V0's names weighted ∝ 1/σ_i², or 1/d_i, with the same cap. This is the no-μ control: Kelly must beat it, or "Kelly" is just a low-vol tilt.

Also make the existing controls executable:
- Give the shuffle control a block length (for example 20 days, matching the bootstrap), B = 500 draws, and a pass threshold (the variant above the 90th percentile).
- State whether the buffer and the Module B `due` gate apply to V1–V3, and **keep the buffer identical** to V0.

### A5 [Major]. Look-ahead and target definition in the isotonic calibration.

Specify each of the following:
1. **Purge.** Use `label_end_hcap` (or `label_end_h5` plus the t+1 entry day). Fit only on rows with `label_end` < the refit date. "Yearly" must name the refit date, for example the first trading day of January, with the labels of the last 6–7 trading days of December excluded.
2. **Fillable target only.** Top-percentile names over-represent limit-up opens and suspensions.
   - The calibration target must be the **EXEC_v2-fillable** return: `skipped` or `ex_open_limit` rows excluded, and the stale write-off applied.
   - Otherwise μ at the top tail includes returns that cannot be realised.
3. **Percentile universe.** Define it (`eligible`, and whether `ex_open_limit` is included) identically for fitting and for use.
4. **Tail estimation.** Top-100 of about 3,000–3,500 names is the top ~3%. Isotonic PAV pools the extreme block into a few heavy-tailed, 2015-dominated points.
   - Calibrate **log** returns, or winsorise at 1/99, and use a minimum block size, for example ≥ 2% of the fit sample.
   - Kelly needs E[log], roughly μ − σ²/2, not the arithmetic mean of a lottery-like right tail.
5. **2013 calibrates 2014 alone.** One microcap bull year is a fragile anchor. Report 2014 separately, and consider starting the primaries in 2015, with 2013–14 used for calibration.
6. **Naming.** §1 says "calibrated residual edge" and §2 says "raw 5-day return". Pick one and define each quantity once (see A1).

### A6 [Major]. μ net of cost is asymmetric between entry and hold, and the cost depends on the weight.

**Problem.** Subtracting a full round-trip from every name every week treats a held name as if re-bought.
- For a held name the relevant decision is: sell if μ_gross < −c_sell (that is, the stock is expected to underperform by more than the cost of exiting).
- For a new name it is: enter if μ_gross > c_rt.
- Using "μ_net ≤ 0 ⇒ sell" for both creates churn and contradicts the rank buffer.
- Separately, impact depends on the trade size, which depends on w, so the cost and the weight are circular.

**Fix.**
- Use a no-trade band: enter at μ > c_buy + c_sell, and exit at μ < −c_sell.
- Evaluate the cost at the capped weight, with one fixed-point iteration.
- Use the **historical stamp duty**: 0.1% on sells until 2023-08-27, then 0.05%. Confirm that `decision_v3` is date-aware, and add a unit test.
- Lot rounding: apply 100-share lots in the ledger for the small-capital case.

### A7 [Major]. Cash yield and σ details.

1. **Cash yield.** State it. The primary uses 0%. Add a sensitivity with a money-market or reverse-repo yield, for example the historical 7-day GC/MMF rate, or a flat 2%/yr.
   - At ē = 0.7 this is worth about 0.6 pp/yr, which is comparable to the −1 pp/yr threshold.
2. **"EWMA, 60-day half-life".** This is an effective memory of about 87 days. Confirm whether "span" was meant.
3. **Untradable rows.** Exclude zero-volume suspension rows, which are zero-filled in both the hybrid and the 2020+ panel, from the EWMA. Treat the first post-resumption return as a multi-day return, not a one-day one.
4. **Limit-locked days** censor returns and understate σ for exactly the names the ranker likes. Floor σ at the cross-sectional 10th percentile *within the size group*, not globally.
5. **5-day scaling.** daily × 5 ignores the A-share short-term reversal that E056 documented. Use a non-overlapping 5-day realised variance shrunk to daily × 5, or apply a pre-declared variance-ratio correction estimated on the calibration window only.

### A8 [Major]. Multiplicity and forking in the Stage 0 routing.

1. **Stage 0 has about 20 predictor-by-target cells:**
   - 4 model inputs × 2 models;
   - 6 `mkt_state` variables;
   - 2 targets.

   "Best OOS R² ≤ 0" is a max over all of them, so it is selection-biased upward. Pre-declare **one** primary predictor per target. A sensible choice is the cross-sectional score dispersion of L1, since the top-N edge is constant (A1). Everything else is Romano–Wolf descriptive.
2. **Holm m = 3 must not change with Stage 0.** If V1 is demoted, Holm stays at m = 3 with V1's slot spent, or m = 2 is declared now. It must not drop after the fact.
3. **V2 and V3 also hold cash when Σw < 1**, so they contain the same timing leg as V1. If Stage 0 fails, run V2 and V3 **fully invested** (normalised Σw = 1) as primaries, with the cash versions as secondaries. Otherwise the gate is cosmetic.
4. **Count M_sec explicitly**, as HISTX did with M_sec = 29. The doc lists Kelly fraction × cap × add-on-dip × exit frequency × {N2, L1+N2}. Report the full pre-declared grid with stability, per `feedback-parameter-surface`.
5. **Add-on-dip.** The user asked for "an explicit answer", but a Romano–Wolf secondary cannot deliver one.
   - Either make it a co-primary with its own Holm slot, or state upfront that the answer will be descriptive, with its blinded MDE.
   - Pre-register the paired test either way: target-rebalance vs drift within V2.

### A9 [Major]. What Stage 0 should require. Proposed replacement for §1.

**Pre-declared primary predictor and benchmark.**
- One predictor per target (A8.1).
- The 5-day target is sampled on **non-overlapping rebalance days** (about 420 weeks). Alternatively, use overlapping data with HAC lag ≥ 5 + 10.
- The benchmark is the walk-forward expanding mean (Campbell & Thompson 2008).

**Pass rule: all must hold.**
1. OOS R² > 0, with a **Clark–West** one-sided p < 0.05.
2. The same sign ex-2015.
3. OOS R² > 0 in at least 5 of the 8 years from 2014 to 2021.
4. Economic significance: a mean-variance timing rule built from m̂_t beats `Const(e_bar)` on log growth in the *descriptive* report.

**Also required, but not part of the timing pass rule:**
- **Cross-sectional reliability of α̂.** The pooled within-day slope of realised residual return on α̂ is in [0.5, 1.5], with HAC t > 3. This shows the calibration is usable for a stock-level pass line at all.
- **The blinded degeneracy diagnostic** from A2.

**Routing.**
- Stage 0 fails → there is no exposure leg. V1 is dropped, not demoted, and V2/V3 run fully invested.
- Stage 0 passes → the exposure primary runs against `Const(e_bar)` and the shuffle control.

Prior evidence (I013, I024, I038) says the timing leg will probably fail. Write that expectation in, so a failure closes the line cleanly.

### A10 [Major]. Drift from the user's spec in I070.

**Problem.** The `ideas.csv` I070 record holds a user correction dated 2026-12-08: do not use a "fixed 5-day expected return". Instead, estimate p and b under the **actual exit rule**, and size with the discrete Kelly f = p − (1−p)/b.
- The draft silently reverts to a continuous μ/σ² on a fixed 5-day horizon.
- E056 killed the price exits, so the operative exit is now the Module B time exit (h = 5). The two forms then nearly coincide, but that should be **stated and shown**, not assumed.

**Fix.**
- Add a §0 note: "Under the h = 5 time exit (the only exit surviving E056), discrete Kelly on (p, b) and continuous μ/σ² agree to second order. We use μ/σ² for its tractability with covariance." Show that the binary form is reported as a secondary.
- Surface this to the user as a plain-language decision.

### A11 [Minor]. Missing house conventions.

Add the following:
- **Blinded MDE80** in pp/yr, computed from treatment-blind dispersion as in HISTX §2.
- **VWAP5 and NearLimit50 (CRN) robustness** as a pass rule.
- **ex-BSE and ex-2024-09..11 lenses** on 2022–2024, named exactly as in HISTX. "ex-ep" is ambiguous.
- **Execution steps:**
  - the warm-up and burn-in (start the books in 2012-10 as in HISTX);
  - a profile run;
  - a frozen `PREREG_SIZING.md` sha256.
- **Size- and vol-adjusted α** of the daily difference (HISTX §5). This matters especially here, because of the inverse-variance tilt.
- **The model-based exit is a no-op for V1.** V1 already holds only names with μ > 0, so its "exit" adds nothing. State what the exit adds in each variant.
- **2022–2024 replication preds.** The calibration must be carried into 2022–2024 using the main-pipeline `L1_expanding_M` preds. Check level continuity across the QDC→panel seam (2020) before relying on raw-return calibration.

---

## Part B. NOISE v0.1 (I071): MAJOR

### B1 [Major]. Residual momentum over the 60-day window, using in-window 60-day betas, is identically zero. Use out-of-window betas.

**Problem.** With an OLS intercept, in-sample residuals sum to exactly zero over the estimation window. So Σ₆₀ e = 0 for every stock: the 60-day residual-momentum feature is degenerate.
- Without an intercept, it equals 60·α̂ instead, which is a different quantity.
- The 5-day and 20-day sums are also partly mechanical, because they are sub-windows of the fit.
- Blitz, Huij & Martens (2011) estimate betas on a long window (36 months) and form momentum on a shorter, lagged sub-window.

**Fix.**
- Estimate β on [t−250, t−21], or at least [t−120, t−21]. Compute the *out-of-window* residuals e_s = r_s − β̂·f_s for s in the formation windows, using the betas known at t.
- Scale by the out-of-window residual sd.
- Shrink the betas: Vasicek-style, with β_m toward 1 and β_ind toward 0.
- Require a minimum of 40 traded observations, otherwise NaN.
- Add a unit test: a synthetic stock with a known α and β recovers residual momentum ≈ α·window.

### B2 [Major]. The industry series crosses two Shenwan taxonomy breaks inside the span. The PIT audit is incomplete.

**Evidence.** The number of unique `sw_l1` codes in `hist_oos/cache/meta_2011_2021.parquet` changes over the span:

| Years | Unique `sw_l1` codes | Note |
|---|---:|---|
| 2011–13 | 23 | SW2003 |
| 2014 | 35 | mixed, switch on 2014-02-21 |
| 2015–20 | 29 | 28 SW2014 codes plus null |
| 2021 | 33 | mixed, switch on 2021-07-30 to SW2021 |

**Problem.** A 60-day or 250-day beta window on "the industry EW return" therefore spans a definition change. The industry factor jumps for every stock in early 2014 and mid-2021.

**Fix.**
1. Build the industry factor **using the membership at t applied over the whole trailing window**: the peers are those in the stock's industry as of t, with their past returns, excluding the stock itself. This is causal, because membership at t is known at t, and it is break-free.
2. **PIT audit.** `attach_sw_pit_unified` takes `keep="last"` by `update_time` per (symbol, `start_date`). Report:
   - the count of intervals with `update_time` − `start_date` > 30 days (back-dated revisions);
   - the null rate per year, overall and for BSE in 2022–2024;
   - an assertion that on every date all codes belong to the active taxonomy.

   If back-dated revisions are material, lag the membership by the revision delay or use `update_time` as the effective date.
3. **Small industries.** Some SW2003 L1 industries are small in 2011. For industries with fewer than 15 names, fall back from LOO industry EW to the market, and flag it.

### B3 [Major]. The inference ignores fold-level seed and refit noise, so HAC with 10 lags understates the SE. Add an A/A arm.

**Problem.** E049 measured an IC seed sd of about 0.0007. Each quarterly fold's seed and fit effect persists for about 60 trading days, so the paired daily ΔIC has a fold-level random effect. HAC with 10 lags does not capture that.
- The effective sample is closer to 36 folds than to 2,132 days.
- The plausible ΔIC from such a block is about 0.002–0.005, against an IC of about 0.155. That is the same order as the fold noise.

**Fix.**
1. **Primary SE.** Use the max of three p-values:
   - HAC p;
   - a p clustered by refit fold (36 clusters);
   - a fold-block bootstrap.

   Alternatively, average ≥ 3 seeds per arm, with **matched seeds across arms**.
2. **Add an A/A arm.** Refit base L1 with a different seed to get the null distribution of ΔIC under "no new information".
3. **Blinded MDE80.** Compute it from the A/A dispersion before running the D arm. Declare the test descriptive-only if MDE80 > 0.004.
4. **Label and universe.** Specify the ΔRankIC label (`hold_resid5` vs `y_base`) and the universe (`eligible` and the `ex_open_limit` treatment), identically for both arms.
5. **2013.** It is a partial year. "6 of 9 years" should be "6 of 9 calendar years, with 2013 from its first OOS day". State that explicitly.

### B4 [Major]. The within-day shuffle control leaks day-level context and is not the right control for capacity.

**Problem.** Several block-D features carry day-common information:
- β_m·m₅ and β_m·m₂₀ contain m_t;
- ind − m is common within an industry;
- the agreement flags depend on the market sign.

A within-day permutation keeps that day-level and industry-level content. The trees can still learn regime interactions from it, such as "rank differently when the market moved −5%", and this matters because the IC is cross-sectional while L1 has no context.
- So "shuffled ΔIC ≈ 0" is not guaranteed even when the stock-level decomposition is worthless.
- The tolerance "≈ 0" is also undefined. With fixed hyperparameters, 24 noise features can also *dilute* the fit through column sampling, which pushes the shuffled ΔIC negative and makes the control easy to "beat".

**Fix.** Use three controls, each with a stated tolerance:
1. **A/A seed arm** (B3) for capacity and noise.
2. **Context-only arm.** L1 + the 6 `mkt_state` scalars + the industry-relative-to-market return only. This separates "giving L1 context", the user's real intuition, which is an interaction, from "decomposing the stock's own move".
3. **Within-day shuffle** using one permutation per day applied jointly to all D columns. The pass criterion: the real arm's ΔIC exceeds the shuffled arm's ΔIC with the same p rule as the primary.

The primary becomes L1+D − L1. Pre-declare that the context-only arm is a secondary explanatory decomposition.

**Also note the structural limit.** Within a day, r_i − m_t is a rank-preserving shift of r_i. So any information in the market part comes only through **heterogeneity in β**. Expect the residual-momentum and industry sub-blocks to carry the gain, and the market part ≈ 0.

### B5 [Major]. The intraday residual construction crosses the 2018-08-20 SH close-auction break, and it is biased for illiquid names.

**Problem.**
1. **"Residual 14:30–15:00 move".**
   - For SZ throughout, and for SH after 2018-08-20, this window includes the 14:57–15:00 closing call auction.
   - Before the break, SH has no auction: the close was the last-minute VWAP.
   - That is exactly the regime break in the README, which already flagged about 646,000 mismatching rows.
2. **Thin trading.** Same-day OLS on 1-minute bars for thin microcaps suffers from non-synchronous trading (the Epps effect). Many zero-return minutes bias β toward 0, so the "residual vol" is just the total vol.
   - E056 P3 shows the ranker's edge **sits in the illiquid tail**, so this bias lands exactly where it matters.
3. **Contaminated minutes.** The 09:30 first bar and limit-locked minutes contaminate the regression.

**Fix.**
- End every intraday window at **14:56**, which is minute-internal and consistent across both regimes and exchanges. Name the feature "14:30–14:56 residual".
- Use **5-minute bars** with a Dimson (1979) one-lead/one-lag sum-β, and exclude:
  - the first 5 minutes;
  - minutes in which the stock is limit-locked;
  - days with fewer than 120 traded minutes.
- Build the EW-market minute return from stocks traded in that minute.
- Add a check: report the per-year mean and sd of the intraday features for SH and SZ around 2018-08, as in `CHECKS.json["5"]`.

### B6 [Major]. The 2022–2024 replication is not like-for-like with discovery. Its data needs are unstated.

**Problem.** Discovery is a quarterly expanding refit trained from 2011. The replication uses "monthly refit on the 2020–2024 panel, as in NNOPT", which trains on only 2020 onward. That differs in:
- the cadence (E057: monthly vs quarterly is a small but real ΔIC);
- the history length;
- the data source.

A failure or pass would therefore be confounded.

**Fix.** Do one of the following:
- **(a)** Extend the hist pipeline to 2011–2024 with the same quarterly refit. This needs the QDC→panel seam at 2020-01: check return continuity of the adjusted prices across the seam for the beta windows that straddle it.
- **(b)** Keep NNOPT's monthly refit, but refit **both** arms there, with the base L1 refit in the same run rather than taken from existing preds.

**Data checklist to add:**
- `sw_industry_pit` coverage, and the null rate for BSE in 2022–2024 (all SW2021);
- minute data for 2022–2024 through the panel pipeline;
- 250 trading days of warm-up before 2022 for the out-of-window betas (B1);
- the replication lenses **Full, ex-BSE and ex-2024-09..11**, each with ΔIC ≥ 0 and t > −1, per the house convention. The doc gives no lenses.

### B7 [Minor]. Prior evidence and expected size.

**Problem.** I028/E025 is the closest prior. Cluster and industry lead-lag features **significantly lowered** the IC: Δ = −0.005, HAC t = −2.36. That shows feature additions can dilute L1.
- The A-share literature also finds short-horizon *industry reversal* rather than momentum at 1–4 weeks.

**Fix.**
- Cite E025 in §0.
- State the expected magnitude (+0.002 to +0.004 ΔIC) next to the MDE (B3).
- Make the hyperparameters **identical** between arms, including `feature_fraction`, so that dilution shows up as an effect rather than being tuned away.

### B8 [Minor]. Other items.

1. **Warm-up NaNs.** The training start `fc_start` = 2011-03-01 comes before the ~250-day warm-up that B1 requires, so the early folds see mostly-NaN block-D features. Start the D features after warm-up, and confirm the first test fold (2013-01) has full coverage.
2. **Untradable and resumption rows.** Exclude zero-filled suspension rows and limit-locked days from the daily regressions, and treat post-resumption returns as multi-day (as in A7.3).
3. **Exposure audit.** Also report the correlation of D with the existing 89 features (max |ρ|), and the SHAP share of D. The latter ties in with I028.
4. **Profile run before the full run.** The minute aggregation over 2011–2021 is the heavy step: report the wall time and RSS on one year, per `feedback-profile-before-long-runs`.
5. **Freeze `PREREG_NOISE.md` with a sha256** before building the D features on the evaluation span.

---

## Top items

**SIZING (Blocking)**
1. **A1.** The percentile-only isotonic μ is the same on every day of a year. There is no timing, and Kelly then reduces to a 1/σ² tilt. Split μ into α̂(pct) + m̂_t and run Tilt and Exposure as separate legs.
2. **A2.** Diagonal Kelly saturates the 3% cap, so V2 ≈ V3. Use a one-factor Σ⁻¹μ and a blinded degeneracy diagnostic before unblinding.
3. **A3.** The drawdown OR-branch has no statistic and is mechanically met by holding cash. Drop it, or replace it with a bootstrapped CDaR or Ulcer endpoint versus `Const(e_bar)` inside Holm.
4. **A4 + A9.** Add composition-matched and inverse-variance controls. Make Stage 0 a single pre-declared predictor with a Clark–West test plus a calibration-reliability check, with routing "fail → V1 dropped, V2/V3 fully invested".

**NOISE (Major)**
1. **B1.** In-window 60-day residuals sum to zero. Use out-of-window, shrunk betas on [t−250, t−21].
2. **B2.** Two Shenwan taxonomy breaks (2014-02-21, 2021-07-30) inside the span. Use membership-at-t applied over the trailing window, plus a back-dated-revision PIT audit.
3. **B3.** Fold-persistent seed noise means HAC with 10 lags understates the SE. Use a fold-cluster or bootstrap p, an A/A seed arm, and a blinded MDE80.
4. **B4 + B5.** The within-day shuffle leaks day-level context. Use A/A plus a context-only arm plus a joint shuffle with a tolerance. Also cut the intraday windows at 14:56 (because of the SH close-auction break) and use a Dimson β on 5-minute bars for illiquid names.
