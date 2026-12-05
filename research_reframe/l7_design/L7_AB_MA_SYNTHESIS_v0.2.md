# L7 A / B / MA v0.2: synthesis

- **Author:** architect, 2026-12-04.
- **Supersedes:** `L7_AB_DESIGN_v0.1` and `L7_MA_DESIGN_v0.1`. Written before any result.
- **Reviews and ratings:**
  - `reviews/L7_AB_MA_REVIEW_opus.md`: A Minor, B Major, MA Major.
  - `reviews/L7_AB_MA_REVIEW_gemini.md`: A/B Major, MA Major.
- **Rule:** every point both reviews agree on is adopted. Where they differ, the ruling is stated.
- **Shared code:** use `research_reframe/common/` (read `common/README.md` first; import, don't rewrite). Never read data ≥ 2025-01-01. Use the benchmarked CPU defaults.

## IDs and governance
- **Idea IDs:**
  - I022 is Module D;
  - **A = I025** (top-tail target), **B = I023** (wide hold with loser exit), **MA = I024**;
  - experiments are E020 (A), E021 (B) and E022 (MA).
- **Path to the one-shot test (stocks).** At most one design goes. The order is fixed now:
  1. A, if A passes its gate below;
  2. otherwise B, if B passes;
  3. otherwise none.
- **What a pass means.** A pass here is a **candidate**, not a finding, because 2022–2024 is spent. Six selection channels are acknowledged in the report:
  - C1_POS was selected on these years;
  - V4 was selected on these years;
  - E019 motivated both A and B;
  - B's top-N context;
  - lens choices;
  - this round of reviewer edits.
- **MA** is a separate family. Its candidate goes to its own pre-registered one-shot test on index data from 2025-01 to 2026-09.

## Module A (I025): top-tail target
1. **Arms and hyperparameters.**
   - A0 = the C1_POS recipe retrained.
   - **Reproduction gate:** A0's daily IC must match the frozen C1_POS predictions within 0.005 per fold, or Module A stops.
   - A1 uses **A0's selected hyperparameter cell, frozen**. There is no re-selection on the spent years.
   - Any internal selection stays inside the training folds.
   - Both arms run **5 seeds**, and the predictions are averaged.
2. **A1 grades (both reviews: 2^g−1 over 20 grades is pathological).**
   - Five tail-refined grades by within-day percentile of `hold_resid5`: [0–50%), [50–80%), [80–95%), [95–99%), [99–100%].
   - `label_gain` = [0, 1, 2, 4, 8]; `lambdarank_norm` = True; `lambdarank_truncation_level` = 100; `eval_at` = [50, 100].
3. **Subsampling.** Sample **whole days**, so queries stay intact. The day count must match A0's effective sample.
4. **Descriptive cells.**
   - A1x: graded on buyable names only.
   - A2: top-decile `xentropy`.
   - A3: `hold_resid10` with an 11-day purge, marked as using a validation-selected horizon.
5. **Primary tests (Holm, m = 2, two-sided α = 0.05, ex-2024-09..11 lens).**
   - P-A1: the paired difference (A1 − A0) in **cost-free top-50 gross excess** over EW_univ, using the H5 sleeves cohort book, which matches the 5-day target.
   - P-A2: the paired difference (A1 − A0) in V4 ledger **net** excess.
   - Method: stationary bootstrap, mean block 20.
   - **Gate:** both tests are positive and at least one is significant after Holm. The minimum detectable effect (MDE80) of each test is stated before running.
6. **Descriptive outputs.**
   - the top-N curve;
   - the D10−EW vs EW−D1 split;
   - an ex-BSE guard;
   - NDCG@50;
   - Shapley channels reused from `l7/diag`.

## Module B (I023): wide hold with loser exit
1. **Ledger.** Add a new wrapper in `common/ledger.py`. Do not edit `decision_v3`. The wrapper provides:
   - a percentile-based loser exit;
   - backfill from the best-ranked names not held, subject to `is_buy_blocked`;
   - equal-weight target sizing on entry.
   - **Equivalence test:** with the wrapper configured to V0 rules, it must reproduce V0 exactly.
2. **Frictions decide the primary M, and the reason is stated before any result.**
   - At 1M RMB, the 5 RMB minimum fee and the 100/200-share lots make anything under about 10k RMB per name punitive:
     - names above about 50 RMB (above about 25 RMB on STAR) cannot fill a lot;
     - the minimum fee costs ≥ 10 bp per side.
   - **Primary cell:** M = 100, q = 30% (sell only when a name falls into the bottom 30%), 5-day review, 1M RMB.
   - **Surface:** M ∈ {50, 100, 200, 400} × q ∈ {10, 20, 30, 50}% × capital ∈ {1M, 3M}.
   - **Friction breakdown:** lot-skip count, cash drag, minimum-fee share, and weight drift.
3. **Primary test.** Paired B − V4 net excess over EW_univ, ex-2024-09..11 lens, two-sided α = 0.05, stationary bootstrap.
   - **Gate:** a positive difference with p < 0.05, **and** B beats the random-exit control (below) at p_perm < 0.05.
4. **Controls.** Each control uses ≥ 200 replicates, and p is computed as (1 + count) / (B + 1).
   - **Random exit:** the same number of exits per review, with the names drawn at random. This isolates the value of the loser exit itself.
   - **Random entry + loser exit.**
   - **No-exit arm:** buy the top M and hold, refreshing only names delisted or halted ≥ 60 days.
   - **Null B-wide:** strata include price ≥ 50; turnover and round-trip cost must match within ±15%.
   - **EW-minus-bottom-q index:** an ideal, cost-free ceiling.
5. **Mechanism check.**
   - **Exit-event study:** the forward excess return of exited names against the names kept.
   - **Expected steady-state gain, written into PREREG:** low single-digit bp/d. Liquidity share (34% of IC lies between liquidity groups) is reported per review.

## Module MA (I024): moving-average exposure rules
1. **Execution, with no look-ahead (both reviews, critical).**
   - The signal uses closes up to t. Exposure changes at the **t+1 open**.
   - Returns on day t+1 are split:
     - overnight return × old exposure;
     - intraday return × new exposure.
   - This requires an open-based sg0 build: equal-weight overnight and intraday returns from the same members.
   - **Robustness:** the decision is applied from t+2 as well. The primary cell's ΔSharpe must stay > 0 under this lag.
2. **Grid.**
   - L ∈ {15, 20, 30, 60}, so the primary cell sits inside the grid; S ∈ {3, 5, 10} with S < L; e_low ∈ {0, 0.5}; signal index ∈ {sg0, EW}.
   - Families R1, R2 and R3 together give 112 unique cells; the exact count is asserted in code.
   - The moving average is a simple MA on the index NAV.
   - The report notes that R1 is equivalent to a dual time-series momentum rule: P_t < P_{t−5} and P_t < P_{t−20}.
3. **Primary cell (frozen):** R1, S = 5, L = 20, e_low = 0.5, signal = sg0, t+1 open execution, 20 bp per unit |Δe|.
4. **Test.**
   - Compare against constant exposure at the rule's own realised mean exposure.
   - Statistic: ΔSharpe; one-sided paired stationary bootstrap (mean block 20, B = 10,000) at 0.05.
   - **Candidate requires all of:**
     - p < 0.05 under t+1 execution;
     - ΔSharpe > 0 under t+2 execution;
     - ΔSharpe > 0 on the ex-2015 lens;
     - ΔSharpe > 0 on the 2016–2024 lens, which is comparable with Module T;
     - matching signs in all four neighbouring cells (S ± 1 step, L ± 1 step).
   - **Surface-wide claims** use a **studentized** Romano–Wolf test only, with HAC Sharpe-difference SEs, mean block 20 and a block-40 sensitivity.
5. **Secondary metrics (descriptive):**
   - ΔCDaR(95%) and the Ulcer index;
   - capture asymmetry (up-capture − down-capture);
   - switches per year;
   - 40 bp cost sensitivity.
6. **Random-timing null.** Circularly shift the rule's exposure-state sequence by a random offset of at least 60 days (B ≥ 1,000). This keeps the same switch count and mean exposure. Report the percentile of the observed ΔSharpe.
7. **Literature.** Cite in the report: Faber (2007); Moskowitz, Ooi & Pedersen (2012); Han, Yang & Zhou (2013); Zakamulin (2017).
8. **V4 overlay (descriptive, 2022–2024, spent).** Run it through `decision_v3` using its exposure input, not a NAV multiplier.

## Outputs and execution order
- **Output folders:** `l7/A/`, `l7/B/` and `l7/ma/`, each with PREREG.md (including a sha256) written first.
- **Reports:** each opens with the three-lens returns table (and for MA, the full / ex-2015 / ex-2024-09..11 / 2016–2024 lenses, plus per year).
- **Logging:** attempts.jsonl and the ideas/experiments CSVs.
- **Order:**
  1. MA, which runs on CPU in minutes;
  2. B, CPU with ledger nulls;
  3. A, CPU LightGBM: 2 arms × 5 seeds × 3 folds, plus the descriptive cells.
