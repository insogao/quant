# L7 V1-CONVERGE v0.1: freeze a V1 stack, spend the one-shot exam, start a shadow ledger (pending dual review)

**Author:** architect, 2026-12-10. Written before any V1 code or result.

**Inputs:**
- PR #1 (E045–E064);
- `OVERVIEW_FOR_REVIEW.md`;
- two external roadmaps (2026-12-10, summarised in §1);
- ADAPT closure (E064, §8 pivot).

**Data rules (unchanged):**
- 2011–12 is warm-up only.
- **2013–2021 is discovery.** This batch is allowed **one** look, under one prereg.
- 2022–24 is spent: no-reversal gate only (Full / ex-BSE / ex-2024-09..11).
- **2025-01..2026-09 is the one-shot exam** (`holdout/gatekeeper.py`), run once, ≤ 2 protocols.
- 2026-10 onward is sealed (§5 defines the only use allowed).

## 0. Why converge now

1. Sixty-four experiments have shown that the model is no longer the bottleneck. The 89 features are all price/volume.
   - Gains of the last rounds are small, additive and already validated: NOISE Block D (+0.0051 RankIC) and the tree+NN blend (+0.0058 IC).
   - Further architecture search mines the same information (ADAPT closed, N5 attention closed).
2. **The vital open question is beta versus selection.** In E046/E048 the L1 book versus `EW_MicroCap_Q1_Net` is −2.45%/yr (2022–24 Full) and +5.31% ex-ep. Most of the return may be small-cap beta with a risk filter. We must measure this before the exam, because it decides what the exam can prove.
3. The only data that never gets used up is forward data. It accrues one day at a time, so the shadow ledger must start now (§5), independent of V1 completion.

## 1. External suggestions: adopted, changed or rejected

| Suggestion | Decision | Reason |
|---|---|---|
| Freeze V1 at a fixed date, then the exam | **Adopt** | §3, §6 |
| Start shadow/forward collection now | **Adopt, changed** | QMT is data-only; trading is impossible. So the shadow is a simulated ledger (exec_v2 fills on next-day data), not a broker. Real TCA is out of scope until the user opens trading |
| Delisting completeness 2011–2021 | **Adopt as a Step 0 blocker** | IND1 A1 checked only 4 CB issuers. No independent full-market delisting roster exists locally (`DATA_AUDIT.md` P0). Data request R002 |
| Size-neutral label control | **Adopt (Step 0, descriptive)** | Answers §0.2 |
| Head metrics (top-10% IC, top-30 book) | **Adopt** as standard reporting in `common/stats.py` | We hold 20–30 names |
| PIT fundamentals Block F (first-disclosed values, announcement date, T+1) | **Adopt with a deadline** | §4. BaoStock blacklisted; R001 blocked |
| NN leg "switch to the E063b MSE dividend" | **Changed: descriptive only** | NNOPT already trains on a per-day **Pearson-IC** loss (`common/tabular_nn.py`). ListNet never touched it. z-MSE ≈ Pearson IC, so little gain is expected; one arm checks it |
| 3–5 NN seeds plus a tree seed bag | **Adopt** | E049: IC seed sd 0.0009, but book LogG sd 2–3 pp/yr |
| Fixed 50/50 rank blend | **Adopt** | No tunable weight, no new selection channel |
| M=20–30, q=30% | **Adopt M=30, q=30%** | E061: M=30 LOT gives the best risk-adjusted book of the descriptive set; M=20 is a sensitivity |
| DR11 LiqBal and the `<2 RMB` hygiene filter | **Adopt as protocol B**, the second exam protocol | One pre-declared comparison |
| Target-vol / dynamic exposure | **Reject now** | Tested: E033/E034/E060 Leg B all failed. Not re-run without a new mechanism |
| Regime-similarity sample weights, FiLM NN, low-DOF state gating | **Defer to after the V1 freeze** (§7) | Prior real-data evidence is against state features (E015 MKT6, E059 context arms) |
| Minute "catch-up gap", Epps curves, group shock × CGO | **Defer** | Descriptive measurements first, in a later batch |
| Top-level ETF ballast (bonds, gold) to cap MDD | **Separate line, later** | An allocation question with no forecasting content. Needs the user's preference on target MDD |

## 2. Step 0: blocking checks (2013–2021 and 2022–24 only; no exam data)

**S0a. Delisting and listing completeness**
- Per year 2011–2021: count symbols whose last observed trade falls in year y (panel and 1m).
- Compare with an independent roster: R002 to the data architect (official SSE/SZSE/BSE delistings and list dates). Until it arrives, compare with publicly reported annual delisting counts.
- **Pass:** ≥ 95% of roster delistings are present with data until ≤ 5 trading days before the delist date.
- **Fail:** report, and **every discovery result carries a survivorship caveat**. V1 still proceeds; the exam period (2025–26) is checked separately by the data side.

**S0b. Size-neutral label control (descriptive)**
- Label residualised per day on log(float mcap). Until true float mcap exists, use the current `log(amt20)` proxy, and note it.
- Train L1_expanding_M on the residual label.
- Report: IC, top-10% IC, and the M=30 book versus `EW_Universe_Net` and `EW_MicroCap_Q1_Net`, over 2013–21 and 2022–24.
- This is the reference that tells us how much of V1 is selection.

**S0c. Head metrics.** Add `top_decile_ic` and `topM_book_excess` to `common/stats.py`, with unit tests.

## 3. V1 candidate stack (one prereg `PREREG_V1.md`)

**Features (fixed, no selection):** `F_V1` = 89 base + E059 Block D, all five sub-blocks as passed. No post-hoc D5 trim: its gain share is 0.8%, and trimming would be a selection.
- `cb_resid_lead` (E051): **excluded from V1**. It exists only for about 500 CB issuers, its portfolio value is unproven, and it would add a protocol. Logged for V1.1.

**Models**

| Leg | Spec |
|---|---|
| L_V1 | L1_expanding_M (monthly refit), **5-seed bag** (feature and bagging seeds), `label_end < t_k`, poisoned-future unit test |
| N_V1 | N4_pre_expanding_M (long-history pretrain plus expanding fine-tune), Pearson-IC loss as validated, **3 seeds, daily rank mean** |
| B_V1 | Fixed 50/50 daily cross-sectional rank blend of L_V1 and N_V1 |
| Descriptive arm | N_V1 with the z-MSE loss (no selection rights) |

**Book:** M=30, q=30% buffer exit, H=5 weekly rebalance, t+1 open, LOT (100 shares / STAR 200+1), 300k CNY, `EXEC_V2_USER_FEE`. Lenses: canonical, VWAP5, NearLimit50.

**Exam protocols (pre-declared, exactly two)**
- **P_A** = B_V1 + book.
- **P_B** = P_A + DR11 LiqBal + `<2 RMB` exclusion.

**Discovery evaluation (2013-04..2021-12, the one look)**, in the opening returns table: ALL / S1 / S2 / S3 LogG, MDD, Calmar, Sharpe; ex-BSE; ex-2024-09..11 where applicable.
- **V1 go rule** (P_A versus the L1_expanding_M baseline book):
  - ΔRankIC > 0 with fold-block bootstrap p < 0.05;
  - ΔLogG ≥ 0;
  - MDD no worse by more than 2 pp.
- **2022–24 gate:** no sign reversal on the three lenses.
- **If P_A fails:** the exam runs the L1_expanding_M baseline book plus P_B. We still spend the exam, because its job is to measure the deployable system, not to crown a winner.

## 4. Fundamentals (Block F) deadline

- Block F (≤ 15 columns): SUE, forecast/express surprise, deducted ROE, CFO/NI, leverage change, loss flags, EP/BP/SP (rank-gauss, missing flags).
  - Inputs are first-disclosed values only, at announcement date, usable from T+1.
  - Restated values are a control, never a feature.
- **Deadline 2026-12-31.** Block F enters V1 only if the data side has delivered by then a PIT dataset that passes `audit_fund.py` (delisted coverage, a 康美-type restatement probe, `pubDate ≤ t`) **and** an orthogonal-increment test on 2013–21 passes. The test: residual RankIC versus B_V1, p_boot < 0.05, ≥ 7/9 years same sign, shuffle fails, no 2022–24 reversal.
  - Tail check reported: MDD and Ulcer of the M=30 book in the 2018 and 2024-01/02 small-cap crashes.
- Otherwise V1 freezes without F. F becomes V1.1, judged on 2013–21 plus the forward shadow only, because the exam will be spent. This trade-off is accepted: waiting indefinitely is worse.

## 5. Shadow forward ledger (start now, independent of V1)

**Purpose:** collect unspent forward evidence, and catch engineering drift: dividends, suspensions, ST changes, lots, limit-up/limit-down.

**Daily job:** run after the datahub publish for day t is QA-green.
1. Build features for day t from the datahub with the same code as research (no re-implementation).
2. Score with the frozen candidate models:
   - initially `L1_expanding_M` and B1_50_50 as of E049/E061;
   - V1 replaces them at freeze.
3. Write `shadow/targets/targets_YYYYMMDD.parquet`: symbol, target_shares, score, rank, `git_sha`, `data_hash`, `pit_check_passed`.
4. On t+1 data, simulate fills with `exec_v2` (open, VWAP5, NearLimit50) into an append-only ledger.

**Seal rule:**
- Shadow P&L is written but **not read by anyone, including me, until the V1 exam is complete**. Only liveness and integrity counts are monitored: job ran, rows, PIT check.
- Reading sealed (≥2026-10) values to compute features is mechanical, like the datahub copy. It is allowed because no statistic is examined.
- After the exam, the shadow becomes the running out-of-sample record.

**Hard stop:** if the PIT check fails or data is missing, write no targets and log RED.

## 6. Order, compute and budget

1. Step 0 (S0a, S0b, S0c) and the shadow skeleton, in parallel.
2. `PREREG_V1.md` (sha256), then the discovery run, then **stop for architect review**.
3. Block F decision on 2026-12-31.
4. Freeze, then the exam (P_A, P_B) via the gatekeeper, then **stop**, then report to the user.

**Compute:**
- L_V1 is 5 seeds × about 108 monthly refits (CPU, local ≤ 24 threads or Kaggle).
- N_V1 is 3 seeds of N4_pre (4060 / Colab L4; NNOPT scripts `n_rungs.py`, `run_seedvar_job.py`).
- Roughly 1–2 days wall time.
- Reuse the NNOPT / NOISE / CONCN scaffolds and `common/exec_v2`. No new training code.

**Look budget:** this prereg is the only 2013–21 look for V1. New ideas from now on are batched, one prereg per batch.

## 7. After V1 (not part of this prereg)

- **State module** (replaces ADAPT pivot P): 3–4 economically labelled sub-scores (S_rev, S_fund, S_lowvol), gated by 3–5 ex-ante state variables. Examples: CSI1000/2000 versus CSI300 momentum spread, micro-cap turnover share, realised vol and cross-sectional dispersion, down-breadth.
  - The gate is bilinear or depth ≤ 2 only.
  - Synthetic W3 gate first.
  - Adaptivity metrics: post-switch curve, worst-regime floor, whiplash (lean_corr0).
- Regime-similarity sample weights and a FiLM NN trained on tree residuals (judged by blend gain).
- Minute structure, only after descriptive Epps/lag measurements.
- ETF ballast at the allocation layer (needs the user's input).

## 8. Questions for reviewers

1. Is it right to spend the exam even if P_A fails the discovery go rule (§3)? Or should a P_A failure block the exam?
2. Is S0b (size-neutral control) enough to answer beta versus selection? Should the exam also report a size-matched benchmark as a pre-declared co-metric?
3. Does excluding `cb_resid_lead` and keeping D5 respect the "no selection" principle, or is either a hidden choice?
4. Is the shadow seal rule (§5) consistent with the sealed-data rule? Is there any leak path from shadow integrity monitoring into V1 decisions?
5. Is the Block F deadline sensible, given that BaoStock (the first-disclosed source) is blacklisted?
6. Anything missing in S0a for the 2011–2021 survivorship check, for example suspended-then-delisted names or code changes?
