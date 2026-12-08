# L7 EXITLABEL v0.1: exit-aware / expectancy training labels (I056), Kaggle batch k2

**Author:** architect, 2026-12-07. This design is written before any result and is pending dual review.

**Compute:** Kaggle 2×T4, all arms fp16, self-contained. No arm is compared with L4-BF16 or local runs.

## 0. Why

**Finding (E048).** Versus `EW_MicroCap_Q1_Net`, the B1 blend's excess is only +1.9%/yr in the full lens and +7.5%/yr ex-ep. Most of the headline return is small-cap beta.

**What the model is asked versus how we trade.** The current target `hold_resid5` asks for the 5-day close-to-close residual rank. We actually trade by buying at the t+1 open, under A-share frictions, with an exit rule.

**User's insight.** It is backed by a discretionary chart-reader whose single indicators have poor win rates but whose picks are good. The edge is in entries with good risk/reward relative to a natural stop, not in the raw direction call.

**Literature.**
- Triple-barrier labels and meta-labeling: López de Prado 2018, ch. 3.
- Kaminski & Lo 2014, *When do stop-loss rules stop losses?*: stops add value only when returns are not a random walk. This means the label must be built *with* the stop, not have the stop applied afterwards.
- Expectancy decomposition: E = p·W − (1−p)·L.

## 1. Hypotheses (pre-declared)

**H1 (primary).** A model trained on the exit-realised net return gives a higher net log-growth than the baseline target, when both are traded with that same exit rule.

**H2 (secondary).** Arm A2 (multi-head) adds information. Its frozen score is `ŷ_real − λ·ŷ_MAE`, with λ fixed at 0.5, set before the run with no tuning. This score improves log-growth and MDD over A1.

No other claims are made. Everything else is descriptive.

## 2. Labels (causal, built from daily OHLCV, all ≤ 2024-12-31)

**Entry.** Signal at the close of t. Buy at the open of t+1. A one-price limit-up at the open is not bought: the label is NaN for training, and the trade is skipped in the backtest.

**Exit rule E\* (frozen).**

- **Stop-loss.** SL = entry × (1 − 2·ATR20%_t), where ATR20% is the 20-day ATR / close known at t.
  - The level is fixed at entry.
  - It is checked from t+2 (the T+1 rule).
  - If the low ≤ SL, fill at min(SL, open) when the open gaps through.
  - If the stock is locked at limit-down (a one-price bar at the limit), hold until the first fill-able day.
- **Time-stop.** Exit at the close of t+5 if the stop has not hit. If that day is limit-down locked, carry to the next fill-able day.
- **Suspension.** Hold through it, with the label end at the actual exit day.
- **Limit prices.** Use the board-correct limit prices, including the ST ±5% rule (from the IND1-A ST proxy) and the 20% rule for ChiNext/STAR (rule-switch dates) and BSE 30%.
- **Costs.** Commission, plus stamp duty of 0.1% before 2023-08-28 and 0.05% after, plus 5 bp/side slippage, as in `common.ledger`.

**Labels per row (s, t).**

| Label | Definition |
|---|---|
| `y_real` | Net log return of the trade under E\*. The training target is a per-day rank-gauss of it. |
| `y_mfe` | max(high)/entry − 1 over t+1..exit |
| `y_mae` | 1 − min(low)/entry over t+1..exit |
| `y_base` | The existing `hold_resid5` (unchanged) |

**Purge.** `label_end` is the actual exit date, which is at most t+5 plus any carry days. The walk-forward rule is unchanged: a row trains only if `label_end < t_k`. Use the max realised `label_end`, not a nominal +6.

**Shared module.** Implement it in `research_reframe/common/exits.py` and reuse it later for REARVIEW §5. Unit tests on synthetic paths must cover:
- T+1;
- the gap-through fill;
- a limit-down lock lasting several days;
- suspension;
- an ST 5% limit;
- the 20% board switch date;
- that `label_end` ≥ the exit day.

## 3. Arms

All arms use the N2_expanding_M architecture with the exact config of `run_seedvar_job.py`. There is no retuning: the same features, folds (36 monthly refits, 2022-01..2024-12), expanding window and epochs, with `AMP_DTYPE=fp16`.

| Arm | Target / heads | Score used for trading |
|---|---|---|
| A0 | `y_base` (baseline, fp16 parity) | ŷ_base |
| A1 | `y_real` | ŷ_real |
| A2 | Multi-head: `y_real` (primary head, weight 1), plus `y_mfe` and `y_mae` (each rank-gauss, weight 0.5 each) | ŷ_real − 0.5·ŷ_MAE |

**Seeds.** Seed sets 101 and 202 give 6 jobs. Pair the jobs per Kaggle session so that each session runs the same seed across two arms on the same hardware. A0 and A1 share a session; A2 runs with the other seed's A2.

**Budget.** About 4–6 T4-h per job, so roughly 3–4 sessions, which is within the ~30 GPU-h weekly quota.

## 4. Evaluation (2022–2024 dev span, 726 d; same protocol sentence as IND1 §0)

**Primary backtest.** Module B, with the existing standard construction (M=100, q=30%, 1M RMB). Every arm is traded with exit E\*: the same engine as the labels, entries at the t+1 open, an equal-weight slot per signal, and idle cash at 0.

**Primary contrast (H1).** The daily paired difference in net log return, A1 − A0.
- HAC t, with Newey–West using ≥ 6 lags.
- A stationary block bootstrap.

**Secondary contrast (H2).** A2 − A1, with the same test. Holm is applied over the two contrasts (m = 2).

**Pass (H1).** All of the following:
1. HAC t > 2 and bootstrap p < 0.05 after Holm.
2. The same sign for **both** seed sets.
3. The same sign with t > 1.5 in the ex-BSE and ex-2024-09..11 lenses.
4. The MDE80 is computed from the selection span 2021-07..12 before the test is looked at. If the MDE80 > 3%/yr, the result is labelled descriptive-only.

**Reported regardless (descriptive).**
- RankIC of each score versus `y_real` and versus `y_base`.
- Per-year results.
- The returns table (log-growth / MDD / Calmar), led by Full / ex-BSE / ex-ep, versus the standing benchmarks, **including the excess vs `EW_MicroCap_Q1_Net` and vs `EW_Universe_Net`, both traded with E\***. This is the key question: does the excess over microcap beta grow?
- Exposure audit as in REPORT_v02b §4: the correlation with amt20 / vol20 / IVOL20.
- Cross-evaluation: each arm is also traded with the plain h5 close exit (the existing Module B).

**Controls.**
- **Random entry with E\*.** Draw from the same eligible universe, vol-matched, with 200 draws. This shows that E\* alone does not create the excess.
- **Label-shuffle sanity check.** Shuffle within the day on one refit; the IC should be ≈ 0.

## 5. Guards

- `assert_max_date_le_2024` on every loaded frame.
- test_access = false and holdout_access = false.
- Log I056 with the next free E-number.
- The data used is 2011–2024 daily OHLCV plus the existing feature panel; no minute data is needed.
- No local GPU use: the user's display shares that GPU. Label building is light CPU work and may run locally or inside the Kaggle kernel.
- A smoke test of 1 refit for each of A0, A1 and A2 on T4 must pass before the full launch, with A0 rank corr ≥ 0.98 vs local N2 refit 1.

## 6. Open questions for reviewers

1. Is the 2·ATR20 stop a defensible single frozen choice versus a fixed −8%? Should stop sensitivity be descriptive only, evaluated on the A1 model without retraining?
2. Is λ = 0.5 in the A2 score acceptable as a frozen prior, or should A2's score be ŷ_real only, with the heads acting as auxiliary?
3. Does the T+1-open limit-up skip combined with the NaN label introduce selection bias into training?
4. Are 2 seed sets enough, given what E049 seed variance will show?
