# Review: L7 HISTX v0.1 (I061 exit overlay + I057 universe filters, 2013–2021)

**Reviewer:** Opus 5.5, independent, 2026-12-08
**Inputs read:** `L7_HISTX_DESIGN_v0.1.md`, `data/hist_oos/README.md` + `CHECKS.json`, `zge/ZGE_INSIGHTS_v0.2_addendum.md` §1.1 / §3, `l7/ind1/AUDIT.md` §0–§0.4, `l7/exitlabel/results/pilot/PILOT_REPORT.md`, `common/exec_v2.py`, `decision_v2.py` fee schedule.
**Data touched:** one coverage-only query on `panel_2011_2021.parquet`: delisted-symbol counts and the number of sub-2-RMB rows per year. No labels, predictions or returns were read.

## Verdict: **MAJOR. Do not freeze yet.**

The design is causal in principle. I found no look-ahead in Rule 1 or Rule 2 as written. It still has six must-fix defects (items 1–6), and any one of them could make a pass or fail spurious, or make it uninformative:

- an execution hook that silently cancels the overlay;
- a desynchronised RNG in the paired lens;
- raw versus adjusted prices around ex-rights dates;
- a placebo and a shuffle control that cannot isolate the mechanism;
- an incoherent MDE gate on top of a probable power shortfall;
- replication lenses for P3 that line up with the already-seen E050 signs.

All six can be fixed in v0.2 without redesigning the study.

**Severity key:** **[MUST]** fix before freeze; **[SHOULD]** fix, or justify in the text; **[NIT]**.

---

## Numbered items

### 1. [MUST] EXEC_v2 cannot execute overlay exits before `due`, so the overlay will silently no-op
**Problem.** In `run_exec_v2_ledger`, a pending exit sells only when `i >= pos["due"]`, and `due = entry_i + h` with h = 5. See the `if i < pos["due"]: continue` in the exits loop.

Rule 2 sells at the open of t+4, which is entry index +3. Rule 1 sells as early as entry +1. If the overlay is wired in by setting `pending_exit=True`, both rules are deferred to day +5. On day +5 Module B's own review usually decides anyway, so P1 would test roughly nothing.

**Fix.**
- Add one shared, flag-gated hook in `common/exec_v2.py`: `overlay_exit_fn(i, sym, pos, arrays) -> bool`, plus a `force_exit_ignores_due=True` path. Do not fork the ledger.
- Store `entry_i`, `entry_fill_adj`, `S_adj`, `rule_fired` in `pos`.
- Add unit tests:
  - a Rule 2 exit fills at entry +3;
  - a Rule 1 exit fills at d+1;
  - a limit-down block carries the position to the next day;
  - a stopped name that the ranker re-selects at the next review is handled per item 12.
- Half-exit variants (§3) need partial-quantity sells, which the ledger does not support today. Either implement that in the same hook with tests, or drop half-exit from v0.2.

### 2. [MUST] The NearLimit50 RNG desynchronises between paired arms
**Problem.** `rng = np.random.default_rng(seed)` is one sequential stream, consumed once per near-limit check. The overlay arm and the base arm make different numbers of checks, so from the first divergence on, the two arms get different random fills for the same (date, symbol). The daily paired difference under NearLimit50 then contains pure simulation noise and can flip sign. P2 and P3 have the same issue, and so does every placebo draw.

**Fix.** Replace the stream with a counter-based draw: `u = hash64(seed, date_idx, sym_idx, side) / 2**64`. Common random numbers then hold across arms and placebo draws. Add a test that two arms with identical holdings get identical fills.

### 3. [MUST] Corporate actions: the overlay must compare factor-adjusted prices
**Problem.** S, entry, close(d) and close(t+3) are not specified as adjusted. 2013–2017 is the peak period for 高送转 (bonus-share and capitalisation issues) and ex-dividend events. A raw close after a 10-for-10 bonus share is about −50%, so a raw comparison fires Rule 1 and Rule 2 spuriously. The resulting forced sells look like information but are artefacts.

**Fix.** State explicitly that every overlay comparison uses `raw × factor`, as `px()` in the ledger does. Only the F1 price floor uses the raw close, and the design already says so correctly. Add a unit test in which an ex-rights day between t+1 and t+3 does not trigger either rule.

### 4. [MUST] S is almost a fixed 2–3% stop, which makes the time-shuffle control nearly useless
**Problem.** Entry is the open of t+1, and low(t+1) ≤ open, so:
- if low(t+1) ≥ 0.9898·E, then S = 0.98·low ∈ [0.97E, 0.98E];
- otherwise S = 0.97E.

So **S ∈ [0.97E, 0.98E] always**. The "structural" content of the entry candle's low moves the stop by at most 1 pp. Shuffling S within a stock (§4) therefore only permutes numbers inside that 1-pp band: the placebo is degenerate and has no power to reject anything. The same holds for the 0.97 and 0.99 multiplier variants: both are capped at 0.97E, and the 0.99 variant moves S only within [0.97E, 0.99E].

**Fix.**
- Replace the time-shuffle control with a **fixed-percentage stop control**, S = 0.975·E, using the same trigger and refill. This is the honest test of whether "structural" adds anything over a plain tight stop.
- Report the realised distribution of (S/E) and the share of entries that hit the 3% cap.
- State in §1 that Rule 1 is in effect "a 2–3% close stop". That is what the wiki's B1 rule ("单笔控制在 3% 以内", i.e. keep each trade's loss within 3%) says anyway.

### 5. [MUST] The MDE gate is incoherent, and P1 is probably underpowered
**Problem.**
- "Minimum detectable IR > 1.0 ⇒ descriptive" is almost tautological. With iid daily differences, the MDE80 in IR units is (z_α + z_β)/√years, whatever the noise level:
  - Holm-first two-sided α = 0.0167 on 9 years: (2.39 + 0.84)/3 ≈ **1.08**;
  - one-sided: ≈ 0.99.
- The gate therefore sits on a knife edge that the placebo cannot move. HAC widens it slightly. The placebo noise matters only in return units.
- In return units the outlook is poor. Back-of-envelope, labelled as a prior and not a result:
  - StdB turnover is about 2.9×, which gives about 290 entries a year at 1% NAV each;
  - the overlay fires on roughly half of them;
  - the E053 lens difference is about 15–20 bp per trade;
  - so the effect is about **0.2–0.3 pp/yr**;
  - the paired-book tracking error is likely 1.5–4 %/yr, so IR ≈ 0.1–0.2 and the expected 9-year t ≈ 0.3–0.6.
  - The pilot already reported an H1 MDE of about 20 %/yr on 2022–2024.
- Running the placebo on 2013–2014 only (a calm period) will also understate the noise of 2015–2016.

**Fix.**
- (a) Express MDE80 in **pp/yr of log growth**. Compare it with a pre-declared economically meaningful effect, for example 1.0 pp/yr, and with the E053-implied about 0.3 pp/yr.
- (b) Estimate the noise **blinded on the full span**. A separate script reports only the sd and autocorrelation of placebo-minus-base differences, never their means.
- (c) Add a pre-declared **trade-level co-primary** for P1, which has far more power:
  - for each overlay-triggered trade, take the path return (exit fill → cash until the base arm's own exit date, net of fees) minus the hold path return;
  - cluster by exit date and use HAC.
  - The book-level paired test stays as the geometric gate (item 9).
- (d) If the blinded MDE exceeds 1 pp/yr, label P1 descriptive **before** unblinding, and say so to the user. That is a key decision point, because it may not be worth the compute.

### 6. [MUST] Replication Rule 4 uses lenses that line up with already-seen E050 signs
**Problem.** AUDIT §0.2 shows "Exclude bottom amount20 D1" on L1 StdB at **−0.47 / +1.43 / +2.35** pp/yr for Full / ex-BSE / ex-ep. Pass rule 4 requires only ex-BSE and ex-ep, which are exactly the two lenses where E050 was positive, and drops Full, where it was negative.

The <2 RMB row (+0.22 / +0.92 / +0.75) shows the same pattern, more weakly. Whatever the intent, this is a forking-path choice made after seeing the data.

**Fix.**
- Require same sign in **Full, ex-BSE and ex-ep**.
- Because the span is contaminated, make the replication gate a **no-reversal gate**: point estimate ≥ 0 in all three lenses and t > −1. Don't make it a t > 1.5 significance gate, which costs power and adds little evidence on a span where the effect was first noticed.
- The real confirmatory test is 2025 (the one-shot). Say so in §2.

### 7. [SHOULD] P1 placebo: match on the dimensions that drive the result
**Problem.** "Same number of positions per day, chosen at random" controls average cash drag. It does not control:
- **timing:** overlay exits cluster on days +1 to +3 after entry;
- **conditioning on a loss:** A-share 1-week reversal is strong, so selling recent losers is a reversal bet in itself;
- **volatility:** a 2–3% stop fires far more often on high-vol names, so survivors tilt toward low vol. The A-share low-vol / IVOL anomaly would then show up as "overlay alpha".

**Fix.**
- Draw placebo exits from new entries that are not already pending, matched per day on the **count × days-since-entry × vol20 tercile** cell, with identical execution: next open, EXEC_v2 blocks, refill at review.
- Use ≥ 1,000 draws so the p-value can resolve below the Holm threshold of 0.0167.
- Add a secondary **loser-matched placebo** (random exits among positions whose return since entry falls in the same bucket). This separates "stop structure / timing" from "sell any loser".
- Define the pass formally as: overlay effect > 95th percentile of the placebo, Holm-adjusted.

### 8. [SHOULD] The P2/P3 placebo matches the wrong count, and the P2 gain can be a pure cost artefact
**Problem.**
- Random exclusions "matched on vol20 tercile" across the whole universe mostly remove names the ranker would never buy. The placebo distribution is then degenerately narrow around zero, and "beats placebo" becomes easy.
- The filters are explicitly size, liquidity and price tilts, and a vol-only match doesn't neutralise them.
- The canonical tick-spread engine charges a half-spread of about 0.01/price. A 1.5-RMB stock costs over 30 bp a side in spread alone. Excluding sub-2-RMB names therefore mechanically saves cost, independently of the delisting mechanism claimed in the rationale.

**Fix.**
- Match the placebo on the count among the **top-K ranked candidates** (K = 2M), stratified by **mcap decile × vol20 tercile**.
- Report P2 both gross (`costfree=True`) and net.
- Pre-declare the mechanism check: the share of the P2 gain that comes from names which later became ST, *ST, or hit 20 days below par within 250 days.

### 9. [SHOULD] Pass-rule wording is ambiguous
**Problem and fix, rule by rule.**
- **Rule 1.** "HAC t > 2 … after Holm" mixes a t threshold with adjusted p. Fix: "Holm-adjusted two-sided HAC p < 0.05 **and** Holm-adjusted stationary-bootstrap p < 0.05". Also specify the bootstrap mean block length: Politis–White automatic, or fixed at 10 days.
- **Rule 3.** "ΔMDD ≤ +1 pp" has an unclear sign, because MDD is reported as a negative number. Fix: "the overlay's max drawdown is not deeper than the base's by more than 1.0 pp".
- **Expected signs.** Declare them explicitly: + for P1, P2 and P3.
- **Rule 2 (ex-2015).** Say whether it removes 2015 days from the difference series (recommended) or reruns the book. A rerun would change the book's state.

### 10. [SHOULD] P2 is effectively a 2018–2021 test; say so and size it
**Problem.** The coverage query (no returns) gives these sub-2-RMB tradable symbols per year:

| Year | Symbols |
|---|---|
| 2013 | 24 |
| 2014 | 22 |
| 2015 | 1 |
| 2016 | 0 |
| 2017 | 8 |
| 2018 | 78 |
| 2019 | 109 |
| 2020 | 169 |
| 2021 | 166 |

So in 2015–2017 the two arms are identical, and the daily difference is exactly 0. That mixes structural zeros into the HAC variance, and it makes the "ex-2015" check vacuous for P2. The face-value delisting rule also first had real bite around 2019–2020.

**Fix.**
- Report the active-days count (days on which the holdings differ).
- Run the HAC and bootstrap on the full series, but pre-declare an "active-span 2018–2021" descriptive row.
- Replace the P2 ex-2015 rule with "same sign in 2018–2019 and 2020–2021 separately".
- Note that the 1.5-RMB variant will be almost empty.

**Survivorship looks OK.** 69 symbols stop trading before 2021-06, rising in 2019–2020, and 36 of them end below 1.2 RMB, so delisted names are present. Still, cross-check against an external delisting roster (P1-19) before unblinding.

### 11. [SHOULD] The 2015 suspension wave and the stale haircut can dominate both arms
**Problem.**
- In July 2015 more than 1,000 stocks suspended, many for longer than 60 trading days. EXEC_v2's 60-day / −50% haircut was designed for delistings. Here it writes off half the value of names that later resumed, and the panel has their resumption prices.
- The overlay changes which names sit in the book through the crash, so a haircut artefact can create a large paired difference.

**Fix.**
- Report stale events per arm, and the Δ attributable to write-offs.
- Add a pre-declared accounting lens that holds through the suspension and sells at the first tradable, non-limit-down open. This is reality, not look-ahead: you cannot sell either way. Apply the haircut only to series that never resume, i.e. delistings.
- The sign of P1 and P2 must survive this lens.

### 12. [SHOULD] Re-entry and refill policy for stopped names is unspecified
**Problem.** The L1 ranker probably favours short-term losers (reversal features), so a name stopped out on day +2 is likely re-bought at the next review. That is a round trip (stamp duty 0.1% before 2023-08-28, plus spread and impact) that changes nothing economically.

**Fix.** Pre-declare one policy: no cooldown (pure overlay), as the primary. Report the re-entry rate and its fee cost. A 5-day cooldown can be a secondary. Also state that buffer-retained positions keep their original S, that Rule 2 does not re-arm, and that a re-entry counts as a new entry with a fresh S.

### 13. [SHOULD] The exposure audit should be a regression, not mean correlations
**Fix.**
- Regress the daily paired difference on long-short returns for:
  - MicroCap_Q1 minus universe;
  - low-vol20 minus high-vol20 (tercile);
  - 5-day reversal;
  - market (CSI1000).
- Report the alpha and its HAC t.
- A pass is flagged "**tilt-explained**" if the alpha t drops below 1.5 while the raw t is above 2.
- Keep the mean-correlation table as descriptive.

### 14. [SHOULD] Run the VWAP5 lens on the discovery span too
**Problem.** Minute bars exist for 2011–2021 (README), and before 2019 official auction opens on small caps were thin. Restricting VWAP5 to 2022–2024 leaves the discovery fills at their most optimistic. 09:31–09:35 is continuous trading on both exchanges, so the pre-2019 open discrepancy doesn't contaminate it.

**Fix.** Compute `m5_vwap` for 2013–2021 from the existing minute aggregates. Make "sign survives VWAP5 on both spans" part of rule 5.

### 15. [NIT] Wording and timing of Rule 1
- "Computed once at entry" should read "**fixed at the close of t+1**", because low(t+1) is not known at the open.
- The code must assert that no Rule 1 evaluation uses S before the close of t+1. The intraday variant correctly starts at t+2, so the T+1 rule is satisfied.
- Close-confirmed trigger with the next-open fill is causal on both regimes. Pre-2018-08-20, the SH official close is the last-minute VWAP; the trigger reads it after the fact and trades the next morning, so nothing is filled at a price that was used to decide.
- The intraday variant's fill at S for a touch without a gap is optimistic. Add half a spread plus impact, and if the day closes limit-down after the touch, apply the NearLimit50-style 50% fill.

### 16. [NIT] Limit-rule edge cases for 2013–2021 in `exec_v2`
- `ipo_pre_2020` defaults to True. On the historical panel that makes 2019 STAR IPO days 0–4 "capped at 20%", when they were actually uncapped.
- The main-board IPO day 0 is treated as ±10%, but the rule was +44% / −36% from 2014 and different again before that.
- The ranker rarely picks day-0 IPOs, so the impact is small.
- **Fix:** add an `ipo_regime` derived from the listing date. Assert that the number of overlay or ranker trades on IPO days 0–4 is reported (expected ≈ 0).

### 17. [NIT] Benchmark availability
EW_MicroCap_Q1_Net and EW_Universe_Net have to be rebuilt for 2013–2021 from `panel_2011_2021` under the same EXEC_v2 fees. Add them to the build checklist. CSI1000 history before its 2014-10 launch is back-filled; note that.

---

## Answers to §6

**Q1. Close-confirmed or intraday as the primary?**
Keep **close-confirmed with the next-open fill** as the primary:
- it is causal on both SH close regimes;
- it doesn't assume stop-price fills;
- it matches 【去弱留强】 ("收盘破了就是真破了": if it breaks at the close, the break is real).

The most faithful version of the wiki rule is "check at 14:55 and sell before the close". Replace or augment the intraday-touch secondary with a **14:55 check, filled at the 14:55–15:00 VWAP from minute data**. Before 2018-08-20 on SH, this avoids relying on the last-minute VWAP close as a fill price. Keep the intraday-touch variant as a secondary with the cost add-ons from item 15.

**Q2. B1 exits on ranker picks: a fair test, or restrict to B1-like setups?**
Unrestricted is a fair test of a narrower claim: "Z哥-style early exits add value to an arbitrary short-horizon long book". It is **not** a test of the user's B1 insight, and the report must say that.

Don't restrict the primary, because it would cut N in an already underpowered test (item 5). Instead pre-declare **one** interaction secondary: overlay effect in B1-like picks versus the complement. Define B1-like by the frozen REARVIEW v0.2a quiet-pullback condition, so no new parameters are introduced. Report it descriptively under Romano–Wolf.

**Q3. Holm over m = 3, or separate families?**
Keep **m = 3**. All three feed the same decision (the Module B spec that goes into the 2025 one-shot), and Holm is valid under any dependence. P2 and P3 overlap positively (cheap names tend to be illiquid), so Holm is conservative here, not anti-conservative.

Splitting into two families (I061 vs I057) is defensible only if declared now, and it would not rescue P1's power anyway (item 5).

**Q4. Overlay only on new entries?**
Yes. On a 9-year span this only affects the warm-up and is immaterial. The real ambiguity is elsewhere: buffer-retained positions, re-entries, and the `due` gating. Pin those down as in items 1 and 12.

---

## Feasibility on Colab CPU

- **Memory.**
  - Panel arrays are T ≈ 2,190 (2013–2021) × S ≈ 4,755. That is about 100 MB per float64 array, and about 2 GB for the roughly 20 arrays the ledger needs.
  - Do **not** load `x_raw` (8.2 M × 89). Only the preds and the panel columns are needed.
  - This fits a standard 12.7 GB Colab VM.
- **Runtime.** Extrapolating from the AUDIT runs (726 days, many cells in 66 s with an 8-worker pool), one 2,190-day StdB ledger run is roughly 5–15 s on one core.
- **Run count.**
  - Primaries: 3 + 1 base, × 3 lenses (default, NearLimit50, VWAP5) × 2 spans.
  - Secondaries: about 20 specs × 3 lenses × 2 spans, about 120 runs.
  - Placebos: 1,000 draws × 3 primaries, about 3,000 runs. This term dominates.
  - Romano–Wolf is a bootstrap on the daily series and is cheap.
- **Total.** About 4–12 CPU-hours: feasible on 1–2 Colab CPU VMs within a day, or on Kaggle CPU in parallel shards by placebo seed.
- **Before launching:**
  - profile one full-span run (per the profile-before-long-runs rule);
  - precompute the placebo exit schedules;
  - write per-draw checkpoints to the CLI out dir;
  - load the tick engine once per worker.

---

## Top-5 summary

1. **(Item 1)** `exec_v2` defers any pending exit until `due = entry + 5`. Without a shared overlay hook, P1 silently tests nothing.
2. **(Item 5)** The MDE gate in IR units is about 1.0 by arithmetic, not by the placebo. In return units P1's plausible effect (about 0.2–0.3 pp/yr) is far below the MDE. Add a blinded full-span noise estimate and a trade-level co-primary, and decide on the descriptive label before unblinding.
3. **(Items 4 + 7)** S always lies in [0.97E, 0.98E], so the time-shuffle control is degenerate. Replace it with a fixed 2.5% stop control. Match the random-exit placebo on days-since-entry × vol tercile, with a loser-matched secondary, to rule out turnover, reversal and low-vol-tilt artefacts.
4. **(Item 6)** Replication rule 4 keeps ex-BSE and ex-ep and drops Full, which matches where E050 was positive or negative for D1 and <2 RMB. Require all three lenses, as a no-reversal gate.
5. **(Items 2 + 3)** Two mechanical spurious-result sources:
   - the sequential NearLimit50 RNG desynchronises the paired arms; use counter-based common random numbers;
   - overlay prices must be factor-adjusted, or the 2013–2017 bonus-share (高送转) ex-dates fire false stops.
