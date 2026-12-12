# Review: L7 V1-CONVERGE v0.1 (Opus 5.5, independent)

**Reviewer:** Opus 5.5 (review sub-agent), 2026-12-10.

**Scope.** I read the design doc, `OVERVIEW_FOR_REVIEW.md`, the external roadmap attachment (two parts), the cited reports (NNOPT `REPORT.md`, `REPORT_seedvar_E049.md`, E059 NOISE, E061 CONCN, E060 SIZING, E064 ADAPT v0.3.1), `DATA_AUDIT.md` and `data/fund/DATA_AUDIT.md`. I also read the code: `common/tabular_nn.py`, `common/exec_v2.py` (stale-exit logic), the `common/stats.py` function list, `holdout/gatekeeper.py`, `holdout/HOLDOUT_POLICY.md`, `l7/nnopt/n_rungs.py` (N4 pretrain window), the `l7/ind1/AUDIT.md` delisting sections, and the `common/fund_data.py` signatures.

I read and computed nothing on data dated 2025-01-01 or later. I changed no file except this one.

## Verdict: **Approve with changes**

The direction is right: converge, freeze, spend the exam, and start forward collection now. The rejection of "switch NN to z-MSE" is correct. `common/tabular_nn.py` defaults to `loss_type="pearson_ic"`, and ListNet was only ever used in ADAPT.

The doc cannot run as written, for four reasons:

1. **The cited exam tool cannot run this exam.** `holdout/gatekeeper.py` only serves dates ≥ 2026-10-01. It only scores IC-type metrics, caps input at 1M rows, and cannot refit models or run `exec_v2`.
2. **The NN leg has a pretrain/discovery overlap.** The validated N4 pretrains on a fixed 2012–2019 pool, which overlaps the discovery span.
3. **The Block F decision comes after the discovery look.** That is a forking path.
4. **The shadow seal is honour-system only.** It can be made enforceable at almost no cost.

Several factual claims are also misquoted (§B). None of these needs a redesign. All are fixable before `PREREG_V1.md` is written.

---

## A. Answers to the §8 questions

**Q1. Spend the exam even if P_A fails the go rule?** Yes, spend it. The exam's job is to measure the deployable system, and holding it back gains nothing. Waiting does not make 2025-01..2026-09 any cleaner, and the shadow takes over as the forward test anyway.

Three fixes are needed first:
- **The fallback is inconsistent.** "If P_A fails, run the L1 baseline book plus P_B", but P_B is defined as P_A + LiqBal + `<2 RMB`, so it still contains the B_V1 stack that just failed. Define the fallback pair as {L1 baseline book, L1 baseline book + LiqBal + `<2 RMB`}. Or define P_B relative to whichever stack passed.
- **The go rule is close to automatic** (see §D). A "pass" therefore says little, so it should not be the thing that decides what the exam proves.
- **Pre-declare what the exam result decides.** That means acceptance floors, what happens on a fail, and which protocol is the default deployable. P_A versus P_B has no power on ~420 days, so the choice between them must not be made from the exam.

**Q2. Is S0b enough to answer beta versus selection?** No, not alone. Residualising the label removes size from the target, but the model can still reach size through `log(amt20)`, `vol20` and the reversal features. The book can then stay a micro-cap book. S0b also uses `log(amt20)`, a liquidity proxy, although point-in-time share counts already exist locally. `data/fund` has a `capital` table: 5,855 symbols from 2009, `available_date = max(change_date, ann_date)`, `fund_data.shares_asof` with `float_shares` and `free_float_shares`, and a lookahead assertion.

Required:
- (i) S0b on **PIT float mcap**, with `log(amt20)` as a sensitivity only.
- (ii) A **size-matched random-30 null**: 30 random names from the same PIT float-mcap quintile as the book, with the same q-buffer, H and LOT rules, and B ≥ 200. CONCN's null draws from the model's own top-100, so it measures the ranking inside the top-100, not selection versus size.
- (iii) Within-size-quintile RankIC.
- (iv) Yes, a **pre-declared exam co-metric**: excess versus `EW_MicroCap_Q1_Net` and versus a PIT size-decile-matched EW benchmark. It is descriptive only, with no selection rights.

**Q3. Is excluding `cb_resid_lead` and keeping D5 a hidden choice?**
- **Keeping D5 is correct.** The NOISE prereg passed Block D as a block, so trimming the sub-block with 0.8% gain share after the fact would be a selection.
- **Excluding `cb_resid_lead` is defensible.** It covers ~10% of names, and the "CB as transfer lens" convention applies. But it is a choice. As written, the reason ("portfolio value unproven") applies equally to Block D: at M=30 LOT on 2022–24, Block D made MDD worse, from −27.9% to −31.6% Full and from −28.9% to −34.8% ex-BSE (E059 §6.3). State a general entry rule now, before any V1 result, and apply it to both. For example: a feature block enters V1 only if it passed its own prereg on the full universe; partial-universe features wait for V1.1. Either choice is fine once the rule is written down first.

**Q4. Is the shadow seal consistent with the sealed-data rule? Are there leak paths?** It is consistent in intent but not enforceable as written. It also conflicts with `HOLDOUT_POLICY.md` rule 1, which says no analysis may read sealed rows before a freeze; the policy needs an explicit amendment. Leak paths:
- (a) **Plaintext P&L.** The ledger sits in the repo tree, where every agent greps and globs, and the repo has a public GitHub snapshot.
- (b) **Debugging.** Any RED or crash investigation means opening sealed-day files.
- (c) **Stale models.** It is unclear whether the shadow models refit monthly. A refit would train on the 2025–26 exam span before the exam.
- (d) **Shared caches.** Shadow features computed over windows that reach into 2025-01..2026-09 must not land in caches that research loaders read.
- (e) **Fill counts.** Integrity counts are harmless. Fill-outcome counts (blocked buys, limit-downs) carry weak market-state information.

The fix (change 5) is simple: **compute no fills and no P&L before the exam.** Store only targets, which contain no outcomes, in a hash chain. Then the seal can be enforced mechanically.

**Q5. Is the 2026-12-31 Block F deadline sensible?** It is sensible as a deadline, but not realistic for value-based F. BaoStock `fin_first` covers 293 of ~5,500 symbols, and only 9 of 280 delisted. The client was blacklisted on 2026-12-08 and is resuming slowly in a single session. Eastmoney `fin_latest` cannot stand in: the cninfo correction flag catches only 38.6% of BaoStock-confirmed value changes, and the Kangmei-type overwrite is exactly the failure mode. Recommendations:
- (i) Keep the date, but expect value-based F to miss it. Pre-commit now that a miss means V1.1.
- (ii) Consider a **PIT-safe "F-lite"** that can be built locally now:
  - cninfo announcement **titles and timing**: forecast type 预增 / 预减 / 首亏 / 扭亏 / 续亏, filing delay versus the prior year, correction-notice count, restructuring events. Titles are first-published by construction (93k forecast and 29k express rows).
  - PIT float mcap and turnover from QMT `capital`.

  This needs no restated values.
- (iii) The F gate should not rest on residual RankIC alone. Both external reviews say F's value is risk filtering and the tail. Make the tail metric a Holm co-primary (m=2), not a footnote: Ulcer or CDaR95 of the M=30 book, and the loss contribution of names flagged by F. A useful risk filter with little 5-day IC would otherwise be rejected.
- (iv) **Timing** is the bigger problem (change 3).

**Q6. What is missing from S0a?**
1. **Use the right reference date.** Compare against the official last trading day, including the 退市整理期, not the delisting date. Before 2020, 暂停上市 could last a year or more, so the "≤ 5 trading days before delist date" test marks legitimate long suspensions as missing.
2. **Check the actual delisting-period prices.** Confirm the panel holds the 退市整理期 bars and that they reach the feature panel used for training, not only the raw 1m files. Filters such as min-history or eligibility can drop them.
3. **Treat code changes and mergers separately.** These are absorptions (e.g. 000024 → 001979, 601313 → 601360) and backdoor listings. They are not failures, and the exec should convert them rather than write them off.
4. **Count relistings** after 暂停上市, which are pre-2020 cases.
5. **Bound the impact, don't just count.** The `exec_v2` default is a 50% haircut after 60 stale days (`DEFAULT_STALE_HAIRCUT = 0.50`), while real delisting-period losses are often 80–95%. Re-run the M=30 baseline book with haircut {0.5, 0.9, 1.0}. The machinery already exists (IND1 A1.2).
6. **Break counts down by year and reason** (face value, financial, major violation). Delistings in 2013–19 were few, so 95% of a small count can hide the few names that matter. Report how many roster names fell in the bottom PIT-mcap quintile in their last 250 days.
7. **Check IPO and listing-date completeness** for the warm-up and new-listing filters, and for BSE and STAR first days.

---

## B. Factual claims checked against the reports

| # | Doc claim | Report says | Status |
|---|---|---|---|
| B1 | §0.1 "tree+NN blend (+0.0058 IC)", "already validated" | NNOPT §3: `B1_50_50 − best_L = +0.00584`, t=2.59, p=0.0095. Here best_L is **`L3_warm_W`** (IC 0.11218), and B1 blends N4_pre with **L3_warm_W**. Against `L1_expanding_M` (IC 0.11580) the gap is about +0.0022. E049's "50/50 + L4_pre" ΔIC is +0.0026..+0.0031 (t 1.75–2.03). External roadmap 1 also quotes the DAE pair, +0.0048. **The V1 pair, L1_expanding_M(+D, 5-seed) + N4_pre, has never been measured.** All numbers are on spent 2022–24 data, and p=0.0095 is one of many reported comparisons. | **Misquote / overreach** |
| B2 | §0.1 "small, additive" gains | Additivity of Block D and the NN blend was never tested. The NN's orthogonal IC could overlap with Block D's relative-move information. | Unsupported; say "expected" |
| B3 | §0.2 "L1 book vs `EW_MicroCap_Q1_Net` is −2.45%/yr ... +5.31% ex-ep" | Those are the **L1 [DR11-LiqBal]** row. The L1 **StdB** row is −0.37% Full and +5.62% ex-ep. | Mislabelled; the conclusion survives |
| B4 | §1 "E049: IC seed sd 0.0009, book LogG sd 2–3 pp/yr" | N2 IC sd 0.00091, N4 0.00051. StdB LogG sd: N2 1.64 pp, N4 2.14 pp (ex-ep 2.95). | OK; say "0.0005–0.0009" and "1.6–3 pp" |
| B5 | §1 "E061: M=30 LOT gives the best risk-adjusted book of the descriptive set" | Discovery, q=30%: Calmar M10 1.185 > M20 1.119 > M30 1.080; Sharpe M10 1.711 > M20 1.646 > M30 1.624. Best Calmar overall is **M30 q50** (1.346, Sharpe 1.695). Replication q=30%: M20 Calmar 1.174 versus M30 0.757. M=30 has the lowest Ulcer of the concentrated books (11.4) and zero excess versus `EW_MicroCap_Q1_Net` (38.61 vs 38.95 LogG). | **Misquote.** M=30/q=30% is an a-priori choice (diversification, tail, lot drag). Say so, and report q=50% as a sensitivity |
| B6 | §1 "Target-vol / dynamic exposure: tested, E033/E034/E060 Leg B all failed" | E033 is a Grossman–Zhou drawdown floor, E034 a panic-state dynamic M, E060 Leg B an opportunity-scaled exposure `clip(O_t/O_ref)`. None is a Moreira–Muir volatility-managed rule. E060 Leg B failed Stage 0, but descriptively B_dyn − Const(ē) = +4.33 pp/yr (t=1.98, exposure-shuffle p=0.002). The E060 architect note says "the 2025 one-shot is the only clean place to test it". | **Inaccurate reason**, and it contradicts the earlier architect note (§F) |
| B7 | §1 "NNOPT already trains on a per-day Pearson-IC loss; ListNet never touched it" | `tabular_nn.py` defaults to `loss_type="pearson_ic"`. ListNet appears only in ADAPT (E062–E064). | **Correct.** External roadmap 1 misread E063b/E064 |
| B8 | §3 "D5 gain share 0.8%" | E059 §6.2: 0.80%. | OK |
| B9 | §0.1 "NOISE Block D +0.0051 RankIC" | +0.005083, p=0.0002, 9/9 years. But E059 used **quarterly** refits (36 discovery folds), while V1's L leg refits monthly. | OK; note the refit mismatch |
| B10 | §3 N_V1 "N4_pre_expanding_M ... as validated" | N4 was validated only on 2022–24. Its pretrain pool is a fixed **2012–2019** cache with the 27 intraday features masked (`n_rungs.py` L379–417; refresh semi-annual and < t_k only for 2020+). Hyperparameters were frozen on the selection span **2021-07..12**, which is inside discovery. | See change 2 |
| B11 | §6 "No new training code" | Running N4 over 2013–21 needs a per-fold pretrain pool (< t_k minus purge), rebuilt with the 2011–2019 minute features (`data_quark/minute`), and a new data-prep path. | **Not true**; budget for it |
| B12 | §1 "IND1 A1 checked only 4 CB issuers"; "No independent roster" | IND1 AUDIT A1.1: 4 CB-issuer delistings in 2023–24; no local official roster; request P1-19. | OK (the request id is P1-19; the doc says R002) |
| B13 | §1 "`<2 RMB` hygiene" | E056 P2: +0.35 pp/yr, t=1.0, size/vol-adjusted α t=2.2, placebo p=0.04; missed Holm and was "not adopted". I057 asked for a prereg on 2011–2019 first. | OK as a protocol B ingredient; note the I057 history |
| B14 | §0 / §3 "this batch is allowed **one** look" at 2013–21 | E051, E056, E059, E060, E061 and IND1 have already used 2013–21. | Wording: this is the **V1 batch's** one look, not the first look at the span |

---

## C. Leakage and forking-path risks

1. **N4 pretrain overlap (critical).** If the validated N4 is reused, its pretrain weights have seen 2013–2019 labels, so discovery IC for the NN leg (and the blend) is in-sample. The pretrain pool must be rebuilt per fold from data < t_k minus a 5-day purge, with a poisoned-future unit test for the NN path as well as the tree. Also report discovery ex-2021-H2, the NN's hyperparameter-selection span.
2. **Block F after the look (critical).** In §6 the order is prereg → discovery run → stop → F decision on 12-31 → freeze. F's increment test is against B_V1 on the same 2013–21 data, and the decision to add F is made after the P_A results are seen. The go rule is then never applied to the stack actually frozen. See change 3.
3. **Go-rule circularity.** Block D (p=0.0002 on 2013–21), M/q/H (CONCN on 2013–21) and `<2 RMB` (E056 on 2011–19) were all chosen on the discovery span. The discovery look is therefore an optimistic consistency check, not inference. The prereg should say so.
4. **Exam refit policy undefined.** The deployable system refits monthly. If the exam scores models frozen at 2024-12, it measures a 0–21-month-stale system (E057: about −0.0055 IC per year), not the deployable one. If the exam refits, the refits must run inside the one-shot gated run. Either way, state it.
5. **Shadow training data.** Shadow models must stay frozen as trained (label_end < 2024-12-31 minus purge) until the exam completes. Any refit before then trains on exam data.
6. **Public repository.** Shadow targets, fills and P&L for ≥ 2026-10 must never enter the public GitHub snapshot. Add the paths to `.gitignore` and to the pre-push scan.
7. **2022–24 gate.** This span is spent, and 44 prior results there were visible. "No sign reversal" is a weak gate, which is fine, but the metric must be named (see §D).

## D. Are the go rule and the two exam protocols well-posed?

**Go rule (P_A versus the L1_expanding_M baseline book).**
- **ΔRankIC > 0, p < 0.05.** This is almost guaranteed by Block D alone, which was found on the same span. The criterion is not informative, so keep it as a sanity check only. The informative criterion is non-inferiority of the book.
- **ΔLogG ≥ 0 as a point estimate.** At M=30, seed sd is 2–3 pp/yr and E059 shows that `seed_null − base` reaches −1.6 pp in discovery and −5.1 pp in replication. A point-estimate rule is mostly a coin flip on seed noise. Use the 5-seed and 3-seed bags (which the doc adopts), and state the rule as ΔLogG lower 80% bound ≥ −MDE80/2. Or keep ≥ 0, but on the bagged books only.
- **"MDD no worse by more than 2 pp".** One path statistic, dominated by 2015 (M30 2015: +112.6% with a −43.6% drawdown), with seed noise that has not been measured. Block D already made M=30 MDD worse by 3.7–5.9 pp on 2022–24. Replace it with Ulcer or CDaR95 (both in `common/stats.py`) with a seed-null-calibrated tolerance, or set the 2 pp from the seed-null MDD spread. Report ex-2015 (missing from §3, although NOISE and CONCN use it).
- **Baseline book.** Define it exactly: the same M, q, H, LOT, fee and lenses, the single-seed archived `L1_expanding_M_hist.parquet`, and no Block D.
- **2022–24 gate.** Name the metric and threshold, e.g. ΔRankIC ≥ 0 and t > −1, plus ΔLogG t > −1, on Full / ex-BSE / ex-2024-09..11. "Three lenses" in §3 is ambiguous: it says Full / ex-BSE / ex-ep in §0 but canonical / VWAP5 / NearLimit50 elsewhere.
- **P_B in discovery.** P_B (LiqBal at M=30 LOT plus `<2 RMB`) must also be run on 2013–21, descriptively. Otherwise the exam is the first execution of that code path.

**Exam protocols.** They are under-specified:
- (a) **No acceptance criteria.** External roadmap 1 §4.1 proposed floors: RankIC positive and stable, excess versus `EW_Universe_Net` positive under VWAP5 and NearLimit50, and MDD below the micro-cap index. The doc drops them and gives no decision consequence. Pre-declare them, with IC as the powered primary and book metrics as descriptive floors. State the power: on ~420 days, the SE of annual excess LogG is about 8–10 pp.
- (b) **No reference arms.** The L1 baseline, `EW_Universe_Net`, `EW_MicroCap_Q1_Net`, the size-matched null and `Const(ē)` should run in the same gated run as fixed references. They are not counted as candidate protocols.
- (c) **No default.** Say which protocol is the default deployable before the exam (I suggest P_B, on DR11 tail grounds), and that P_A versus P_B is descriptive.
- (d) **The tool cannot run it.** `holdout/gatekeeper.py` has `CUTOFF = '2026-10-01'`. It filters `_date >= CUTOFF` and rejects predictions dated before it. Its allowed metrics are `ic, rank_ic, mse, calibration…`, with no LogG, MDD or Calmar. It caps input at 1M rows, while 2025-01..2026-09 is about 420 days × ~5,300 names ≈ 2.2M. It scores close-to-close truth against pre-made predictions, with no model callback, so it can run neither `exec_v2` nor refits. The 2025-01..2026-09 data is protected only by the loader cutoffs (`common/config.py`), not by any gate. An **exam runner** is needed, a gatekeeper v2 or a separate script:
  - a range of [2025-01-01, 2026-10-01);
  - book metrics through `exec_v2`, with the refit policy from §C4;
  - SHA-256 manifests for the 2025–26 files;
  - the same reserve, run, append-only ledger and one-use-per-protocol semantics.

  It must be built, reviewed and dry-run on a pre-2025 window before the freeze. Its code hash goes into the prereg.

## E. Is the shadow seal rule enforceable?

Not as written ("not read by anyone, including me"). Many agents with broad read access work in this repo. Make it mechanical:
1. **No P&L before the exam.** The daily job writes only `targets_YYYYMMDD.parquet` (no outcomes) plus integrity counts. Fill simulation and P&L are computed in one batch after the exam completes. The inputs are append-only and hashed, so nothing is lost. Lot validity, suspended-name targeting and ST changes can all be checked on targets alone.
2. **Keep the store out of reach.** Write to `holdout/data/shadow/` (or a Drive-only path), outside every research loader's search path, gitignored, and appended to the same hash-chain ledger (`ledger.core.Chain`). Add a unit test: research loaders and `forbid_holdout` refuse that directory.
3. **Debug offline.** Fix RED or crash cases by replaying the job on pre-2025 dates, never by opening sealed-day files.
4. **Freeze the models.** The shadow uses the archived models with label_end before 2025, and does not refit until the exam is done. Write this down. After the exam, V1 with monthly refit replaces them.
5. **Separate caches.** Shadow feature caches stay separate from research caches.
6. **Amend `HOLDOUT_POLICY.md`** with this "mechanical read" exception and the conditions above, signed off by the user. This is a change to a durable rule.

Also define the behaviour after a hard stop: carry the previous targets or go to cash. Add the external roadmap's risk switches to the target checks: a single-name weight cap and an abnormal-turnover breaker.

## F. Was anything in the external roadmap wrongly rejected or deferred?

1. **True PIT mcap and turnover split (roadmap 1 §1.1.2): wrongly omitted.** The data exists locally (QMT `capital` plus `shares_asof`). Use it at least in S0b and in the benchmarks. As a V1 feature it would be a new selection, so it goes in the F-lite test or V1.1.
2. **Target-vol (Moreira–Muir): the rejection reason is wrong** (B6). With no leverage, a volatility-managed rule is a de-risking rule, and E012 suggests it will probably look like constant exposure. So "not now" is a reasonable call, but log it as *untested*. Better, add it to the exam as a **pre-declared descriptive overlay** on P_B's daily returns: one fixed rule (exposure = min(1, σ_target / σ̂_{t−1}), σ̂ = 20-day realised vol of the book, σ_target = its trailing 3-year median), compared against `Const(ē)`. It costs no model and no protocol slot, and honours the E060 note. Or retract that note explicitly.
3. **Adaptivity metrics (roadmap 1 §3.2): deferred too far.** The user's stated goal is adaptation speed (OVERVIEW §3), and the exam is the only clean span. Pre-declare a descriptive post-switch curve and worst-quadrant floor for P_A and P_B in the exam, using an ex-ante switch rule (e.g. Q1-vs-CSI300 20-day excess crossing −1.5σ). It is cheap, and useless if defined after the fact.
4. **F judged on the tail (both roadmaps): demoted to "reported".** Make it a co-primary (Q5 iii).
5. **Exam acceptance floors (roadmap 1 §4.1): dropped.** Restore them (§D a).
6. Correctly rejected or deferred: the z-MSE switch (B7), the D5 trim, regime-similarity weights (E045 P3 recency weighting lost −0.044 IC, and the prior is against it), FiLM, Epps / catch-up / CGO measurements (descriptive first; note that roadmap 2 placed them on 2020–21, which is discovery and spends look budget), and the ETF ballast as a separate allocation line.

---

## G. Required changes (numbered, with reasons)

1. **Specify and build the exam runner before the freeze.** Cover the range [2025-01-01, 2026-10-01), book metrics via `exec_v2`, a refit-in-exam policy, a row budget large enough for ~2.2M rows, sealed manifests for the 2025–26 files, and a one-use ledger. Dry-run it on pre-2025 data and record its hash in the prereg. *Reason:* `holdout/gatekeeper.py` is scoped to ≥ 2026-10, scores IC metrics only, caps at 1M rows and cannot refit or simulate. As written, the exam cannot be executed (§D d).
2. **Pre-declare the exam's acceptance floors, reference arms, default deployable and decision tree.** Floors: RankIC (powered primary), and descriptive floors for excess versus `EW_Universe_Net` under VWAP5 and NearLimit50 and MDD versus `EW_MicroCap_Q1_Net`. References: L1 baseline, EW benchmarks, size-matched null, `Const(ē)`. State that P_A versus P_B is descriptive, and give the power statement. Fix the fallback so it does not contain the failed stack. *Reason:* without these the exam measures but decides nothing, and an after-the-fact choice between P_A and P_B on ~420 days would be selection with no power (Q1, §D).
3. **Rebuild N4 for discovery with a per-fold pretrain pool (< t_k minus purge), and add an NN poisoned-future test.** Budget it as new code (with the profile/GPU gate). Report discovery ex-2021-H2. *Reason:* the validated N4 pretrains on a fixed 2012–2019 pool, so reusing it puts the NN leg and the blend in-sample on discovery. Its hyperparameters were also selected on 2021-07..12 (B10, B11, C1).
4. **Remove the Block F forking path.** Either decide on 12-31, before the discovery run, whether F is in the prereg, on data readiness only, so that F is a pre-declared arm in the same run and the go rule applies to the final stack. Or freeze V1 without F now and send F to V1.1. Make the F tail metric a Holm co-primary, and consider the PIT-safe F-lite (cninfo titles and timing plus `capital`). *Reason:* adding F after seeing P_A's discovery results means the frozen stack was never gated, and adds a second look at 2013–21 (C2, Q5).
5. **Make the shadow seal mechanical.** Targets only before the exam, with no fills or P&L. Store outside the repo and public git, hash-chained. Models frozen at label_end < 2025 with no refit. Debug by pre-2025 replay only. Separate caches. Amend `HOLDOUT_POLICY.md` with the user's sign-off. *Reason:* the current rule is honour-system in a multi-agent repo with a public snapshot, and it conflicts with policy rule 1 (Q4, §E).
6. **Run S0b on PIT float mcap from QMT `capital`**, with `log(amt20)` as a sensitivity. Add the size-matched random-30 null, within-size-quintile IC, and the size-decile-matched benchmark as a pre-declared exam co-metric. *Reason:* `amt20` mixes size with liquidity, the PIT share data exists, and label residualisation alone cannot separate selection from size tilt (Q2, F1).
7. **Fix the go rule.** Make IC a sanity check, and use non-inferiority of the bagged book as the substantive rule. Replace the raw "MDD + 2 pp" with Ulcer or CDaR95, or with a seed-null-calibrated MDD tolerance. Add ex-2015. Define the baseline book exactly. Name the 2022–24 gate's metric and threshold, and settle which "three lenses" are meant. Run P_B descriptively in discovery. *Reason:* the current rule is close to automatic on IC, dominated by noise on LogG and MDD, and ambiguous (§D).
8. **Correct the misquotes.** B1 (the +0.0058 pair and span), B3 (the LiqBal label), B5 (M=30 is not the best risk-adjusted book; call it an a-priori choice with q=50% and M=20 as reported sensitivities), B6 (target-vol was never tested), B11 ("no new code"), B14 ("one look" means this batch's look). *Reason:* a prereg built on misquoted evidence invites later after-the-fact defence of choices. The M and q choice in particular must be honest about being a prior.
9. **Write the feature-entry rule before any V1 result.** For example: full-universe block, passed its own prereg; partial-universe features go to V1.1. Apply it to `cb_resid_lead` and Block D alike. *Reason:* it turns two judgment calls into one declared rule (Q3).
10. **Expand S0a.** Use the official last trading day including the 退市整理期. Check that bars survive into the feature panel. Separate mergers and code changes, and relistings. Break counts down by year and reason with a bottom-quintile count. Run the stale-haircut sensitivity {0.5, 0.9, 1.0} on the M=30 book. Check IPO and listing dates. *Reason:* the current pass test misclassifies long suspensions, and counts alone do not bound the P&L effect (Q6).
11. **Re-label target-vol as "untested"**, and either add the one-rule descriptive overlay versus `Const(ē)` to the exam or explicitly retract the E060 note. *Reason:* the doc's stated reason contradicts the reports and the earlier architect note (B6, F2).
12. **Add pre-declared descriptive adaptivity metrics to the exam report**: post-switch curve and worst-quadrant floor with an ex-ante switch rule. *Reason:* adaptation speed is the user's stated goal, and the exam is the only clean span on which to measure it (F3).
13. *(Minor)* Drop the z-MSE descriptive arm, or limit it to one seed. Note that E059 Block D was validated with quarterly refits while V1 refits monthly. Use the right data-request id (P1-19 versus R002). Record the compute profile gate for the 3 × N4 discovery runs.
