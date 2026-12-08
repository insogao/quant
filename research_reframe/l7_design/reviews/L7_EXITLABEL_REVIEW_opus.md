# Review: L7 EXITLABEL v0.1 (I056) by Opus 5.5, independent

**Date:** 2026-12-07. **Inputs read:** the design; `l7/nnopt/PREREG.md`; `REPORT.md` §0 and §8; `L7_REARVIEW_SYNTHESIS_v0.2.md` §0, §5 and §6; `l7/nnopt/run_seedvar_job.py`; and, to check the baseline target, `common/bench_cpu.py`, `common/walkforward.py` and `common/tabular_nn.py`. No compute was run.

## Verdict: **Major**

The idea is sound and worth running: train the label you trade. The leakage risk is low. But as written, v0.1 has four problems:

1. It misdescribes its own baseline.
2. It cannot attribute any H1 win to the stop.
3. The A2 score combines heads with arbitrary scale.
4. The purge rule has an outcome-dependent censoring hole.

The H1 test is also almost certainly under-powered against its own 3%/yr MDE rule.

Items 1–4 below must be fixed before the Kaggle launch. None of them needs a redesign.

---

## A. Must fix before launch

### 1. The baseline is misdescribed. `hold_resid5` is already open-to-open from t+1, not close-to-close.

In `common/bench_cpu.py:109-113`, `hold_exec5 = adj_open[t+6]/adj_open[t+1] − 1`, and `hold_resid5` is that value demeaned per day. `walkforward.py:69` confirms the t+6 horizon. Training uses `y_rank5`, and a per-day rank ignores a per-day constant. So in rank space:

- y_base is the raw t+1-open → t+6-open return;
- costs are almost rank-invariant (proportional commission and stamp duty), and so is log vs simple return.

**Consequence.** y_real and y_base differ only by:

- (a) the exit at the t+5 close vs the t+6 open, i.e. the last overnight gap;
- (b) the stop path;
- (c) lock and suspension carries;
- (d) the limit-up-open NaN mask.

The motivation in §0 ("the target asks close-to-close, we trade from the t+1 open") is wrong. Most of the "alignment" the design expects is already there.

**Fix.**
- Correct §0.
- Set the E\* time-stop to the **t+6 open**, the same horizon and convention as y_base and Module B. Lock rule: if that open is a one-price limit-down, carry. Then y_real − y_base isolates (b)+(c) and confound (a) disappears.
- If the t+5 close is kept on purpose, run arm A1a from item 2.
- Before training, report descriptively:
  - Spearman(y_real, y_base) per day;
  - the share of rows whose label is changed by a stop.

  If the stop changes fewer than about 15% of rows and the rank correlation is above 0.9, state up front that the expected A1 − A0 effect is small. This makes the low-power result in item 5 the predicted outcome, not a surprise.

### 2. The arms cannot attribute an H1 win to "exit-awareness", and the decision-relevant comparison is missing.

Is training A1 on E\* and trading it with E\* a mechanical advantage for A1? Yes, and it is a legitimate one: "train what you trade" is the hypothesis. So it is not a flaw in itself.

It becomes a flaw in two cases:

- **(i) The H1 conclusion is phrased as "the stop-aware label carries the edge".** Without a no-stop control, an A1 win could come entirely from a different horizon or lock handling.
- **(ii) E\* is itself value-destroying.** Kaminski & Lo say stops add value only under momentum. At a 1-week horizon in A-share small caps, short-term **reversal** dominates. I020 already found that take-profit lagged holding. If E\* is value-destroying, "A1 beats A0 under E\*" could still leave both below the status quo, which is A0 traded with the h5 exit.

**Fix.**
- **(a)** Add arm **A1a**: the same E\* engine and lock and suspension rules, **with no stop** (time exit only). Then:
  - A1 − A1a is the stop-label effect, which is the user's insight;
  - A1a − A0 is the pure horizon and lock effect (zero by construction if item 1's t+6-open fix is adopted, in which case A1a ≈ A0 and can be dropped).
- **(b)** Promote the existing cross-evaluation to a 2×2 (train target × exit) for A0 and A1, and report the **interaction** with a HAC t:

  (A1 − A0 | E\*) − (A1 − A0 | h5).

  Kaminski–Lo predicts this interaction is positive. It is the cleanest test of "the label must be built *with* the stop".
- **(c)** Add a decision line, reported regardless: **A1×E\* vs A0×h5** (the status quo) on log-growth, MDD and Calmar. Even if H1 passes, adopt E\* only if this line is also non-negative.

### 3. The A2 score `ŷ_real − 0.5·ŷ_MAE` is not scale-identified, and it is a hidden low-vol tilt.

The loss is per-day **Pearson-IC** (`BEST_PARAMS["loss_type"]="pearson_ic"`), which is scale-invariant. Each head's output scale is therefore arbitrary and can differ between seeds and between refits. So λ = 0.5 has no fixed meaning.

There is also a second issue. y_mae is dominated by volatility, because MAE scales with σ. So ŷ_MAE is roughly a volatility forecast, and A2 is "A1 plus a low-vol tilt". In A-shares the low-vol and IVOL effects are strong and well known (they also cut MDD). An H2 "pass" would then be a known factor, not information from the multi-head.

**Fix.**
- **(a)** Z-score each head's prediction cross-sectionally per day before combining: score = z(ŷ_real) − 0.5·z(ŷ_MAE).
- **(b)** Define the risk label in ATR units: `y_mae_atr = MAE / ATR20%_t`, and do the same for MFE. This makes the risk head measure "adverse excursion relative to the stock's own volatility", which is the discretionary chart-reader's actual concept, instead of measuring vol.
- **(c)** Add a no-training control, **A2-vol**: z(ŷ_real) − 0.5·z(rank vol20), or IVOL20. H2 counts only if A2 also beats A2-vol, as a descriptive requirement.
- **(d)** Code hazard. `tabular_nn.py:244` hard-codes `head_weights=(0.25,1.0,0.25)`, and `:572` predicts `h5_idx=1` when `multi_task`. If A2 reuses the multi-task path with head order (real, mfe, mae), it would silently **trade the MFE head with the wrong weights**. Either:
  - order the heads as (mfe, real, mae) and parameterise `head_weights=(0.5,1.0,0.5)`; or
  - add an explicit `primary_idx`.

  A unit test should assert which head is predicted.

### 4. The purge has outcome-dependent censoring, and `label_end` is unbounded.

With a per-row realised `label_end < t_k`, look at signals from the last ~5 sessions before t_k:

- rows **stopped out early** (losers) are included;
- rows that run to the time-stop are excluded.

Per-day rank-gauss then re-spreads that loser-only subset over the full ±2σ range, so "the best of the stopped trades" get positive labels. This is label noise concentrated in the most recent days.

At the other end, "suspension: hold through" and the limit-down carry make `label_end` unbounded. Long suspensions occurred, as did delisting-consolidation lock runs. If instead "max realised label_end" means a *global* embargo, one long suspension pushes it to months and throws away the newest data.

**Fix.**
- Make inclusion **outcome-independent**: row (s, t) trains iff `t + 6 + C < t_k` in trading days, with a fixed carry cap C = 10.
- For a row whose fill-able exit has not happened by t+6+C, truncate the label at the close of t+6+C with a haircut. The haircut is pre-declared at −10% beyond the last close for a locked limit-down. Flag these rows, and report their count, which should be ≤ 0.2%.
- Apply the same truncation in the backtest engine so that labels and P&L stay identical.

---

## B. Major, fix in v0.2

### 5. Power: H1 will almost certainly be "descriptive-only" by its own rule, so pre-declare it honestly.

Under E\*, A0 and A1 portfolios will overlap heavily (y_real ≈ y_base in rank). Even so, the paired daily difference will have a TE of about 3–6%/yr. Over 3 years, MDE80 ≈ 2.8·TE/√3 ≈ **5–10%/yr**, well above the 3%/yr threshold.

For reference, NNOPT's P1/P2/P3 MDE80s were all above threshold (REPORT §0). On top of that:

- 2022–2024 is spent and visible (PREREG header; IND1 §0 sentence);
- E048 shows the total excess over microcap EW is only +1.9%/yr.

So the effect you hope to detect is smaller than the MDE.

Also, the MDE80 "from the selection span 2021-07..12" needs A0 and A1 runs on that span, which neither the runner (`TEST_START=2022-01-01`) nor the budget includes.

**Fix.**
- **(a)** Budget 6 selection-span refits per arm (about 1/6 of a job each) and compute the MDE before any test-span output is opened.
- **(b)** Add a **co-primary with more power**: the daily ΔRankIC of A1 vs A0 against the out-of-sample y_real, using the whole cross-section, with HAC6 and bootstrap.
  - This is not circular. Both models predict the same out-of-sample realised outcome, and y_real *is* the P&L-relevant outcome under E\*.
  - Pre-declare its MDE in IC units. For same-family target variants, expect an SE_726 of roughly 0.003.
  - Keep Holm over {ΔIC_H1, ΔPnL_H1, H2}, so m = 3.
- **(c)** Write the expected outcome into the design now: "a likely result is descriptive-only; the decision then rests on item 2c plus the forward test (2025 one-shot), not on 2022–2024."

### 6. Limit, ST and board microstructure: detect locks from the bars, and reuse the ledger's rules instead of re-deriving them.

**Problem.** `is_st` is 100% null (REARVIEW §0), so any ST classifier is a proxy. If a 5%-ST limit-down lock is misread under a 10% rule, the lock looks fill-able, and the result is phantom stop fills. In addition:

- **Entry rule mismatch.** `common.ledger` runs with `block_opening_limit=True` (`bench_cpu.py:308`), which blocks an *opening* limit-up, not only a one-price limit-up. The label's entry rule ("one-price limit-up") must match the ledger exactly, or the label and the backtest skip different trades.
- **Time-stop at a limit-down close.** A day that trades intraday but **closes** at limit-down does not reliably fill a sell at the close.
- **Stop fills inside a limit-down day.** A stop crossed on a day that ends locked limit-down: the intraday pass-through was probably fill-able, but with worse slippage.
- **Suspension at t+1.** "Hold through suspension" does not say what happens when **t+1 itself is suspended**. That entry is impossible.
- **Price adjustment.** Limit prices come from the *raw* previous close, i.e. the exchange's ex-rights reference price. ATR, the SL and the path must use adjusted (hfq) prices.

**Fix.**
- Lock rules:
  - A one-price bar (high == low) moving in the adverse direction is unfill-able, whatever the board or ST status (a board-agnostic primary rule).
  - Use the board and ST limit only to classify a close-at-limit.
  - Unit-test the ST proxy against a hand list of about 20 known ST names and dates.
- Import the ledger's limit helpers (`adjust_limit_reference`, `price_band`) into `common/exits.py` instead of re-implementing them (this is the reuse-scaffold rule).
- Edge cases:
  - The time-stop is unfill-able if close == limit-down. In that case carry, and exit at the next open.
  - Stop exits get an extra slippage of 20 bp beyond the standard 5 bp/side, pre-declared and the same for every arm.
  - If t+1 is suspended, there is no entry: the label is set to cash, as in item 7, and the backtest skips the trade.
- Extend the unit-test list in §2 with:
  - opening limit-up but not one-price;
  - close at limit-down after intraday trading;
  - an ex-dividend day inside the holding window;
  - suspended at t+1;
  - delisting (a carry beyond C).

### 7. Answer to open question 3: the limit-up skip with a NaN label is not leakage, but it is a mild mis-specification, and it makes A0 and A1 train on different rows.

These rows have label_end < t_k, so dropping them is not a causality breach. But the backtest economics of a skipped signal are "slot idle at 0". The optimal ranking target is therefore:

P(fill | x)·E[y | x, fill] + (1 − P(fill))·0

With a NaN label, the model learns only E[y | x, fill]. It over-ranks names that are likely to gap limit-up, which are momentum and news names. A0 trains on those same rows with finite labels, so the training populations differ.

**Fix.**
- Set the label for unfill-able entries to the **cash outcome** (0 net return, then rank-gauss) for A1 and A2.
- Keep NaN as a descriptive sensitivity.
- Report the share of affected rows; I expect about 0.5–2%, higher in the microcap quintile.

### 8. Undefined slot mechanics in the E\* backtest.

"Equal-weight slot per signal, idle cash at 0" is not the Module B construction (M=100, q=30%). It is left unspecified:

- how many new entries are made per day;
- how capital is split across the overlapping ≤5-day cohorts;
- whether a stopped slot's capital re-enters the next day or waits for its cohort.

These choices change exposure, and therefore log-growth and MDD, more than the labels do.

**Fix.** Pre-declare the engine:
- 5 overlapping daily cohorts, each with 1/5 of capital;
- each cohort buys the top M/5 = 20 names by score, equal weight, at the t+1 open;
- cash from stops and from skipped entries stays idle until that cohort's own t+6 rebalance.

Also:
- Report average exposure.
- Compare against `Const(e_bar)` (REARVIEW §5) so that a lower MDD caused only by lower exposure is not mistaken for skill.
- Use the same engine for A0, A1, A2, the random-entry control and the E\*-traded benchmarks.

---

## C. Minor

### 9. Multiplicity

Holm with m = 2 (m = 3 with item 5b) is fine inside I056. But this is the third target or label rework on the same visible span: v0.2 multi-task heads, v0.2b auxiliary targets plus DAE, and now exit labels.

**Fix.**
- Report a Deflated Sharpe for A1×E\*, with the honest trial count. That count includes the NNOPT N1 grid targets and the v0.2b auxiliary configs.
- State that "pass" means **candidate for the 2025 one-shot**, not adopted.
- Stop sensitivity and λ sensitivity are descriptive only (see Q1 and Q2) and are not counted as tests, but are listed in the ideas log.

### 10. Controls to add

- The random-entry control should also be run with **h5** and the null distribution reported for both exits. This shows how much E\* moves the null itself.
- Run the label-shuffle sanity check on A2's heads as well.
- Add an **A0-fp16 parity** check against the existing local BF16 N2 predictions over all 36 refits (rank corr), not only the smoke refit. If E050 jobs k1–k3 (plain N2, fp16, T4, seed sets 101/202/303) completed with the same code hash, **reuse them as A0**. That frees 2–3 jobs of budget for item 2a and Q4.

### 11. Pass criterion 2 is vague

"The same sign for both seed sets": on what statistic? Each seed set is already 3 seeds × 8 TabM members.

**Fix.**
- The primary test runs on the **seed-set-averaged score**: average z-scored predictions across seed sets, then trade.
- The per-seed-set sign is a consistency check. It must agree on all seed sets that were run.

### 12. Compute on Kaggle T4 fp16

The 4–6 T4-h per N2 job estimate is plausible. For reference, local N2 cells ran about 1–1.3 h, and T4 fp16 is about 3–4× slower.

What helps:
- Weekly quota is session time, so a 2×T4 session running two jobs, pinned one per GPU with `--device-index`, costs once.
- 3 sessions of ≤ 6 h each is about 18 h, within 30 h, **if** E050 has not already used up this week's quota. Check it.

What is not yet budgeted:
- **Selection-span refits** (item 5a): +~15%.
- **A1a** (item 2a): +2 jobs, unless dropped by adopting the t+6-open exit from item 1.
- **Label building:** about 5k × 1.2k days × ≤16 steps is vectorisable on CPU in minutes. Build it locally, sha256 it, and upload it as a dataset rather than rebuilding it per kernel. This keeps A0, A1 and A2 on byte-identical labels.

Code and numerics risks:
- **A2 multi-head:** this is new code on the fp16 GradScaler path. Run the three-head smoke test with `torch.autocast` and check that the per-head losses are finite. Keep the Pearson reductions in fp32: cast the predictions with `.float()` before the corr, as the DAE path already does.
- **`--max-hours`:** keep the default 10.5 h guard. Checkpoint resume exists, so a timed-out job can be continued in a second session without restarting.

### 13. Smaller points

- Specify ATR: simple 20-day mean of the true range on hfq prices, using the t−1 close; ATR% = ATR20/close_t.
- y_mfe and y_mae include the t+1 bar, on which an exit is impossible. That is fine for descriptives, but say so.
- Report "net" in y_real as cosmetic for ranking, because costs are almost rank-invariant. The cost effect appears only in the backtest.

---

## D. Answers to the §6 open questions

**Q1. 2·ATR20 vs a fixed −8%.**
- Keep 2·ATR20. A vol-scaled barrier is the López de Prado convention.
- A fixed −8% stops high-vol microcaps far more often. That turns the label into a volatility proxy, which confounds exactly the low-vol issue in item 3.
- **Sensitivity:** yes, descriptive only, with no retraining. Use {1.5, 2.5, 3.0}·ATR, a fixed −8%, and no-stop. Apply the grid to both A0 and A1. A1 is trained at 2·ATR, so it is mechanically favoured at 2·ATR, and only the A0 column shows the exit's own surface.
- Report the full surface, not a best cell (this is the parameter-surface rule).

**Q2. λ = 0.5 in A2.**
- Acceptable as a frozen prior **only after** per-day z-scoring of both heads (item 3a). Without it, λ has no meaning.
- I prefer this order:
  - **Primary A2 score = z(ŷ_real) only**, with MFE and MAE as auxiliary heads. This tests whether the auxiliary heads improve the representation, the JS-2024 multi-responder logic.
  - **z(ŷ_real) − 0.5·z(ŷ_MAE_atr)** as a pre-declared secondary score, together with the A2-vol control (item 3c).
- Note that v0.2b already tried auxiliary heads (ret5 and vol5 ranks, PREREG v0.2b 1c) without a clear win. Set the prior for H2 low and say so.

**Q3. Limit-up skip with a NaN label: selection bias?**
- It is not leakage. It is mild mis-specification, and it creates differing training rows between A0 and A1.
- Use the cash-outcome label (0) instead of NaN, with NaN as a sensitivity, and report the share of affected rows. See item 7.

**Q4. Are 2 seed sets enough?**
- Not for a sign-consistency criterion on an effect this small. With two sets, a sign flip from seed noise alone is plausible.
- Use 3 seed sets (101/202/303 are already defined in the runner) and test the seed-set-averaged score (item 11).
- Pay for it by reusing the E050 k1–k3 runs as A0 if their hashes match (item 10). Otherwise run A2 on one seed set only, as descriptive.
- When E049 finishes, compare the measured between-seed-set SD of ΔlogG (or of IC) with the expected effect. If that SD is more than half the target effect, add seeds before running more arms.

---

## E. Recommended v0.2 arm set (fits about 30 T4-h)

| Arm | Target | Seeds | Role |
|---|---|---|---|
| A0 | y_base (reuse E050 k1–k3 if hash-identical) | 3 | baseline |
| A1 | y_real, E\* with the t+6-open time-stop and C = 10 truncation | 3 | H1 |
| A2 | y_real + MFE_atr / MAE_atr auxiliary heads; score z(ŷ_real) | 1–2 | H2, descriptive if 1 seed |
| (A1a) | no-stop E\* | 1 | only if the t+5-close exit is kept |

Evaluation:
- Primary: ΔIC vs y_real, plus ΔlogG under the cohort engine (item 8), Holm m = 3.
- The 2×2 interaction (item 2b) and the status-quo line (item 2c) are always reported.

---

## Top 5

1. **Baseline misdescribed** (item 1). y_base is already t+1-open → t+6-open, so A1 vs A0 differs only by the stop, the last overnight gap and lock handling. Move the E\* time-stop to the t+6 open, or add the no-stop arm A1a, so a win can be attributed to the stop.
2. **Unfair or uninformative framing of H1** (item 2). Alignment favours A1 by design, which is fine. But you must report the train×exit 2×2 interaction, and the status-quo line A1×E\* vs A0×h5, because E\* may itself destroy value when short-term reversal dominates.
3. **A2 score not identified** (item 3). With a Pearson-IC loss, the head scales are arbitrary. MAE is a vol proxy. The runner hard-codes head weights and the predicted head index. Fix with per-day z-scoring, ATR-normalised MAE and MFE, an A2-vol control, and an explicit `primary_idx`.
4. **Outcome-dependent purge** (item 4). A realised `label_end` admits only the stopped losers from the last days before t_k, and suspensions make it unbounded. Fix with outcome-independent inclusion t + 6 + C < t_k and a carry cap C = 10 with pre-declared truncation.
5. **Power** (item 5). The PnL contrast MDE80 is about 5–10%/yr, against an E048 excess of about 2%/yr. Budget the selection-span refits for the MDE. Add a whole-cross-section ΔRankIC co-primary. Pre-declare that a descriptive-only outcome passes the decision to the 2025 one-shot.
