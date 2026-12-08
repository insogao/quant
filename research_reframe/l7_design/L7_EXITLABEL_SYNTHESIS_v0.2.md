# L7 EXITLABEL v0.2 synthesis (I056; folds in I058/I061 as evaluation lenses). Supersedes v0.1

**Author:** architect, 2026-12-07. Written before any result.

**Reviews:** both are read and their points are adopted.
- `reviews/L7_EXITLABEL_REVIEW_opus.md`: verdict Major.
- `reviews/L7_EXITLABEL_REVIEW_gemini.md`: verdict Blocking.

**Where the two reviews converge**
- The baseline was described wrongly: `hold_resid5` runs from the t+1 open to the t+6 open.
- The test needs a 2×2 of target × exit.
- The A2 score is unidentified under a Pearson-IC loss.
- `label_end` is unbounded and the purge leaks.
- The trading test lacks power, and the MDE80 can't be computed.
- The portfolio spec is undefined.
- The `tabular_nn` head weights are hard-coded and its output index is fixed.

## 0. Protocol

- Data is capped at ≤ 2024-12-31 (`assert_max_date_le_2024`). test_access = holdout_access = false.
- 2022–2024 is a dev span with prior results visible (the IND1 §0 sentence applies verbatim).
- **Execution follows EXEC_v2** (gate decision on AUDIT.md, 2026-12-07):
  - `at_limit_fixed`;
  - NEEQ pre-launch rows dropped;
  - stale_days = 60 with a −50% haircut;
  - every open sell at the limit-down price is blocked;
  - every limit-up open buy is blocked.

  Import these from the shared `research_reframe/common/` module that the IND1 implementer is extracting. Do not re-implement them.
- Costs use `decision_v3.compute_fees` (`spread_mode="tick"`) at a reference ticket of 10k RMB.
- **Mandatory lens:** VWAP5 fills.

## 1. Hypotheses

**H1 (primary).** "Train what you trade." Trained on the exit-realised return, A1 beats A0 when both are traded with exit E\*.

**H1-IC (co-primary, higher power).** The daily ΔRankIC of A1's score versus A0's score, both against `y_real`, over all eligible stocks.

**H0-exit (gatekeeper, reported first).** Does E\* itself beat the no-stop time exit for the *same* A0 model? The reason: small caps at a one-week horizon tend to revert, so the stop may lose money. E\* is recommended only if (A1, E\*) ≥ (A0, current no-stop exit).

**H2 (secondary).** A2's multi-head score beats A1 under E\*.

**Multiplicity.** Holm over H1, H1-IC and H2 (m = 3). H0-exit and everything else is descriptive and reported as a Romano–Wolf surface, with the total spec count stated.

## 2. Labels

**Entry.** Signal at the close of t; buy at the open of t+1.
- If open(t+1) ≥ limit_up_px(t+1) − 1 tick, the trade is skipped. This uses the EXEC_v2 board/ST-correct limits.
- A skipped entry's label = 0 (cash) for **both** A0 and A1, so both train on identical rows.
- If t+1 is suspended, the trade is skipped with label 0.

**Exit E\*.** The stop-loss is SL = entry × (1 − 2·ATR20%_t), fixed at entry.
- It is checked from t+2.
- A gap-through fills at min(SL, open).
- **Stop slippage:** one extra tick plus the decision_v3 impact on the stop fill.
- A limit-down lock carries to the next fill-able day. The limit-down open sell block from EXEC_v2 applies.

**Time-stop.** Exit at the **open of t+6**, which aligns the horizon exactly with `y_base`.

**Carry cap.** Carry is capped at C = 10 trading days past the nominal exit, so H_cap = 16.
- A position still unsold at the cap is marked at the last close with a −50% haircut, identically in the labels and the backtest.
- A delisted name follows the same haircut rule.

**Purge.** A row (s, t) trains a model for the block starting at t_k iff calendar[idx(t) + H_cap] < t_k.
- This is fixed per row, never based on the realised exit, so it does not condition on the outcome.
- A unit test checks `walkforward.verify_poisoned_future_invariance` on the exits module.

**Labels**

| Label | Definition |
|---|---|
| `y_real` | Net log return under E\*. Training target: per-day winsorise at 1/99%, then z-score. Not rank-gauss, which would erase the W/L asymmetry. |
| `y_mfe_R`, `y_mae_R` | MFE and MAE over t+1..exit, divided by ATR20%_t (R-multiples, which removes the pure vol proxy). Per-day z-score. |
| `y_base` | `hold_resid5`, unchanged, with the same skip rule. |

**Module.** `research_reframe/common/exits.py`, with unit tests on synthetic paths:
- T+1;
- a gap-through;
- a limit-down lock lasting several days, including the carry cap;
- suspension at t+1 and mid-hold;
- an ST 5% limit;
- the 20% board switch date;
- an uncapped IPO day;
- a delisting during the hold;
- purge invariance.

## 3. Arms and model

**Architecture.** N2_expanding_M, the exact config, run in fp16 on Kaggle T4 with `--vram-fraction 0.85`.

**Refits.** 42 monthly refits covering **2021-07..2024-12**. 2021-07..12 is the MDE/power span and is not used for any selection.

| Arm | Training target | Score |
|---|---|---|
| A0 | `y_base` | ŷ_base |
| A1 | `y_real` | ŷ_real |
| A2 | `y_real` primary head (weight 1) + `y_mfe_R`, `y_mae_R` auxiliary heads (0.5 each) | Primary score = ŷ_real head. Secondary (descriptive) = z_d(ŷ_real) − 0.5·z_d(ŷ_mae_R) |

**Code changes**, each unit-tested:
- `head_weights` and `primary_idx` become parameters in `tabular_nn.py`;
- export all heads;
- an A2-vol control: z_d(ŷ_real) − 0.5·z_d(vol20). This shows whether the MAE head is just a low-vol tilt.

**Seeds.**
- A0 and A1: 3 seed sets (101/202/303). The test uses the seed-averaged score.
- A2: 1 seed set (101). It is secondary, and the earlier aux-head prior is weak.
- That makes 7 GPU jobs.
- Pair the sessions as (A0, A1) on the same seed and the same hardware.

## 4. Stage 0: CPU pilot first (no GPU quota)

**What runs.** L1_expanding_M (LightGBM, frozen config) trained on `y_base` vs `y_real`, over the same 42 refits and labels.
- It runs on a **Kaggle CPU session** (no GPU quota) or a Colab CPU, not on the local PC.
- It produces the 2×2 table, H0-exit, ΔRankIC, and the MDE80 on 2021-07..12.

**What it decides.** The pilot is descriptive.

| Pilot result | Decision |
|---|---|
| The tree shows ΔRankIC ≤ 0 **and** H0-exit is negative | Stop. The GPU batch is not launched; report to the architect. |
| Otherwise | Launch the GPU batch with the frozen spec. |

This rule is pre-declared.

## 5. Portfolio and evaluation (2022–2024, 726 d; 2021-07..12 only for MDE)

**E\* portfolio.** 5 overlapping daily cohorts.
- Each day, cohort d buys the top N = 20 by score at the t+1 open, with 1/5 of capital split equally across 20 slots.
- Lots: 100 shares, or 200 for STAR.
- Positions exit by E\*.
- Freed cash waits for that cohort's next rebalance; there is no redeploy.
- Report the mean exposure e_bar and `Const(e_bar)` (equal-weight universe at constant exposure).
- Full `common.ledger` accounting under EXEC_v2.

**No-stop exit.** The same cohorts, exiting at the t+6 open.

**2×2 table**, plus the production comparator.
- The table is {A0, A1} × {E\*, no-stop}, plus `StdB` Module B (M=100, q=30%) for each arm.
- Primary H1 cell: A1 − A0 under E\*, as a daily paired net log return.
  - HAC with ≥ 6 lags, plus a stationary bootstrap.
- Interaction: (A1−A0 | E\*) − (A1−A0 | no-stop).

**Pass (H1).** After Holm, all of the following:
1. H1 has t > 2 **or** H1-IC has t > 2.
2. The sign is the same for each seed set individually.
3. The sign is the same, with t > 1.5, in the ex-BSE and ex-2024-09..11 lenses.
4. (A1, E\*) ≥ (A0, no-stop).

If the MDE80 (from 2021-07..12) for the H1 return contrast is above 5%/yr, H1 is decided by H1-IC alone and the return contrast is descriptive. If both are underpowered, the decision is deferred to the 2025 one-shot test, and this is stated in the report.

**Reported regardless.**
- The returns table led by Full / ex-BSE / ex-ep, plus the VWAP5 lens.
- Benchmarks:
  - **excess vs EW_MicroCap_Q1_Net and EW_Universe_Net, both traded with the same exits**. This is the key question: does selection skill above microcap beta grow?
  - CSI300/500/1000.
- Per year.
- The exposure audit (amt20/vol20/IVOL20).

**I061 evaluation lenses (descriptive, no retraining, from the Z哥 study).** Apply these to the A0 and A1 scores:
- (a) 3-day "no rise, sell": exit at the t+4 open if the close(t+3) is not above the entry;
- (b) a break-even stop, armed once MFE ≥ 1R;
- (c) a structural stop at min(low over 5d, the EMA(EMA(C,10),10) "white line") in place of the ATR stop.

They are reported as a surface only.

**Controls.**
- Random entry with E\*: same eligible universe, vol-matched, 200 draws.
- A within-day label shuffle on one refit should give IC ≈ 0.

## 6. Budget

| Item | Cost |
|---|---|
| Pilot | CPU only |
| GPU | 7 jobs × 42 refits ≈ 5–7 T4-h each, about 40–45 GPU-h. That spans 2 Kaggle weeks: week 1 = A0/A1 seed sets 101 and 202; week 2 = seed set 303 plus A2. |
| Smoke test | 1 refit of A0 (`--use-orig-seed`), compared with local N2 refit 1 (rank corr ≥ 0.98), plus 1 refit each of A1 and A2 |

If the smoke test projects more than 11 h per session, stop and report.

## 7. Order

1. `common/exits.py` and the tests, after the EXEC_v2 common module path is available.
2. Labels.
3. The Stage 0 pilot, then the pilot report.
4. The smoke test.
5. The GPU batch, if the pilot rule passes.
6. Archive the results. Then hand over to the architect, who writes the analysis.
