# L7 NNOPT v0.1: neural-network optimisation and walk-forward windows (I046)

- **Author:** architect, 2026-12-05. Written before any result.
- **User inputs (2026-12-05):**
  - Do not write off NNs because of early, deliberately constrained attempts.
  - More data is not automatically better. Short rolling windows are worth testing, e.g. Jan–May 2024 → predict the first week of June 2024. Training should work like video next-frame prediction: iterate forward and update.
- **Rules:**
  - Use `common/` (read `common/README.md` first). GPU work must reuse `l4/engineering_v2` (`engine.train`, `PackedDataset`, the Monitor GPU ≥ 70% gate).
  - Data ≤ 2024-12-31. Never touch `D:\quant\qmt`.
  - Annualise with 242 days. Primary metrics: log-growth, MDD, Calmar.
  - Lenses: full / ex-BSE / ex-2024-09..11, plus per year.
  - 2022–2024 is spent, so everything here is a **candidate**.
- **Selection channels:** an 8th channel is declared.

## Where things stand

All figures are daily RankIC vs `hold_resid5` unless noted.

| Setting | Tree | NN |
|---|---|---|
| Daily, 2024 | L3 LGBM 0.105 | L4 1M encoder 0.099 |
| Minute, own | LGBM-own 0.0547 | MF-own 0.0551 |
| Minute, own group | LGBM-owngroup 0.0643 | MF-owngroup 0.0597 |

The minute MF was deliberately small (~58k params, 10× weight decay, zero-init cross branch). The NN has never had:
- a capacity sweep;
- a seed ensemble;
- a tree + NN blend under the same walk-forward;
- pretraining followed by fine-tuning;
- a training-window-length study.

C1_POS is also limited: it uses annual folds and an even-day 1024-names/day subsample.

## Common protocol: walk-forward engine (WF)

**Shared module.** Write it once as `research_reframe/common/walkforward.py`, with tests.

**Schedule**
- Test span: 2022-01..2024-12.
- At each refit date t_k, train on the label-complete window `[t_k − W, t_k − 6 trading days]` (5-day label plus a 1-day gap) and predict `[t_k, t_{k+1})`.
- **Window W:** {3, 6, 12, 24 months, expanding from 2020-01}.
- **Step S:** {weekly, monthly}.
- Daily panel features stay C1_POS's 89 (74 L3 + 15 POS); label `hold_resid5`. Use **all names per day**: no 1024/day subsample, but report the subsample as a lever.

**Validation inside the window**
- Early stopping and hyperparameter choice use only the last 20% of each window's days.
- Purge 6 days between that slice and the training part.
- Never touch the test week.

**Outputs, per (model, W, S)**
- One prediction parquet of the same shape as `fold*_POS.parquet`.
- Daily RankIC.
- B ledger (V4 primary via `common.ledger`), three lenses, log-growth / MDD / Calmar.
- **Cost:** the B ledger reruns per cell. Use the POOL 8 parallel null machinery.

## Track W: training-window length (user hypothesis), LGBM and MLP

- **Grid:** W × S for LGBM (frozen C1_POS hyperparameters; only n_estimators is early-stopped in-window) and for the base MLP (Track N, rung N1).
- Report the full surface, never one cell. Include stability across neighbouring cells and per year.
- **Question:** do short windows (3–6 months) beat expanding windows?
  - Short windows track regime change.
  - Long windows give stable regularisation.
- **Mechanism readout**
  - Correlation of the W = 3-month and expanding prediction ranks, per month.
  - Whether short-window wins cluster in high-dispersion or high-turnover regimes. Use the C2 state features, descriptively.

## Track N: NN capacity and training ladder (daily, cross-sectional)

**Base architecture**
- MLP on cross-sectionally rank-gaussianised features, plus missing-indicator channels for NaN POS features.
- Loss: per-day cross-sectional loss, choosing either a Pearson-IC loss or a ListNet softmax-rank loss, pre-declared at the N1 pilot.
- BF16 via `engine.train`.

**Rungs.** Each rung keeps the previous rung's best setting.

| Rung | Change |
|---|---|
| N1 | Width {128, 256, 512} × depth {2, 3, 4} × dropout {0, 0.1, 0.3} × weight decay {1e-5, 1e-4, 1e-3}. Select on the in-window validation only, rule chosen per refit |
| N2 | Seed ensemble of 5 and 10 seeds |
| N3 | **Warm-start continual update ("video mode")** |
| N4 | **Pretrain + fine-tune** |
| N5 | **Cross-sectional attention ("stocks affect each other", daily)** |

**N3: warm-start continual update**
- At each weekly t_k, initialise from the t_{k−1} model.
- Fine-tune on the newest week plus a replay buffer: uniform over the last W months, ratio new:replay ∈ {1:1, 1:4}.
- Use a fixed small step count, chosen in-window.
- Compare with cold refit on the same W.

**N4: pretrain + fine-tune**
- Pretrain on the longest available history:
  - 2011–2019 via `daily_ext_2011_2019`, if the 89 features are reproducible there;
  - otherwise 2020 → t_k − W.
- Then fine-tune on the last W ∈ {3, 6, 12} months, with L2-to-pretrained (L2-SP) regularisation and λ chosen in-window.
- Target: the user's "long data for stable regularisation, short data for current style".

**N5: cross-sectional attention**
- Add 1–2 set-attention layers on top of the N2/N4 trunk:
  - within each `sw_l1` group (PIT);
  - across the whole day, with a capped number of inducing points.
- Use a gated residual with zero init, like MF Option A.
- **Controls before any real fold**
  - NegCtrl-shuffle: permute labels within day. The N5 − N4 gain must have |t| < 2.
  - NegCtrl-swap: randomise group membership. The gain must vanish.
  - PC-1: plant a group-level signal. It must be recovered.
  - If any control fails, close N5. No fix-and-retry.

**Track B: blends and stacking**
- B1: 0.5·rank(LGBM) + 0.5·rank(NN).
- B2: weight chosen in-window by an optimiser on validation IC, not a preset.
- B3: an NN on the LGBM residual, descriptive only.
- Report orthogonal IC and the NN–LGBM prediction-rank correlation.

## Track M (lower priority): un-shackle the minute MF-owngroup

- Capacity sweep: params {58k, 250k, 1M}, cross-branch weight decay {10×, 3×, 1×}, plus a 5-seed ensemble.
- Primary comparison: MF-owngroup vs LGBM-owngroup on the same folds (MF PREREG_v3 rules).
- Rerun the NegCtrl-shuffle / swap / PC-1 controls at **each** capacity. A capacity cell that fails a control is excluded.

## Pre-declared tests (Holm m = 3; 2023–2024, after selection on 2022)

All three are paired daily RankIC tests, HAC6, with TOST bound max(0.002, 0.1·IC_ref).

**Selection on 2022 only.** The best NN config and the best short W are chosen on the 2022 test weeks.

**Primary tests on 2023–2024**
1. **P1:** selected NN (best of N2–N4) − LGBM, at the same W and S.
2. **P2:** blend B2 − LGBM.
3. **P3:** the best short window (W ≤ 6 months, LGBM) − LGBM expanding, at the same S.

**Economics.** For P1–P3, the B-ledger log-growth / MDD / Calmar difference vs C1_POS frozen and vs LGBM-expanding, as descriptive results.

## Order and budget

1. Build the WF engine, with tests: purge, no lookahead, and a reproducibility check of the frozen C1_POS on annual folds.
2. Track W with LGBM, which is cheap at about 2 s per fit.
3. N1 pilot and GPU gate.
4. Track W with the MLP.
5. N2 → N3 → N4.
6. Track B.
7. N5 controls, then real runs.
8. Track M, if time allows.

Log every fit to `attempts.jsonl` and log ideas and experiments to the CSVs.

**Stop rule.** If N1–N2 at their best W are below LGBM by more than 0.01 IC on 2022, skip N5 and Track M. Report the gap honestly.

## Questions for reviewers
1. Is the in-window validation slice (last 20%, 6-day purge) enough for weekly refits with 5-day overlapping labels?
2. Does selecting on 2022 and testing on 2023–24 meaningfully reduce selection bias, given that 2022–24 is already spent?
3. Is N3 replay or N4 L2-SP the right way to test "short-window adaptation without forgetting"? Should EWC or online learning-rate schedules be added?
4. Are the controls for N5 sufficient, given the MF-full failure history?
5. Should the window surface also include W = 1 month and the 1024/day subsample, or does that over-expand the family?
