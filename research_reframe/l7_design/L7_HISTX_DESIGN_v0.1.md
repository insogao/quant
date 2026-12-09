# L7 HISTX v0.1: Z哥 exit overlay (I061) + universe filters (I057) on the 2013–2021 out-of-sample ranker

**Author:** architect, 2026-12-08. Written before any 2013–2021 performance was computed or viewed. Pending dual review.

## 0. Protocol

| Item | Rule |
|---|---|
| **Discovery span** | **2013-01..2021-12**. It uses only `research_reframe/data/hist_oos` (L1_expanding_M walk-forward out-of-sample predictions, quarterly refits) and the labels and panel there. Nobody has computed any IC or performance on this span yet. |
| **Replication** | 2022–2024, with the existing `l7/nnopt/results/preds/L1_expanding_M.parquet` and EXEC_v2. This span is contaminated: the IND1 §0 sentence applies verbatim. In particular, the I061 lens (E053) and the I057 exclusions (E050) were first noticed there. |
| **Final** | The 2025 one-shot test, only for specs that pass here. Not part of this study. |
| **Execution** | EXEC_v2 (`common/exec_v2.py`), with `decision_v3` fees. Lenses: VWAP5 on 2022–2024; NearLimit50 on both spans. |
| **Date guards** | Hard cap at 2024-12-31. The discovery code must assert max date ≤ 2021-12-31 on every frame. |
| **Portability** | Runs from `common/paths.py` / `QUANT_DATA_ROOT`; thread caps come from env vars; checkpoints go to a CLI out dir. The run executes on Colab or Kaggle CPU, not locally. |
| **Baseline book** | Module B **StdB** (M=100, q=30%, 1M RMB, h=5 rank buffer) on L1 scores. The same code runs on both spans; only the scores and the panel differ. |
| **Benchmarks (every table)** | EW_Universe_Net, EW_MicroCap_Q1_Net, CSI300/500/1000. Report the excess vs MicroCap_Q1. |

## 1. Primaries

Holm runs over m = 3.

### P1 (I061): Z哥 exit overlay on Module B
A held position is force-sold by the overlay when either rule below triggers. The freed slot is refilled at the next Module B rebalance, from ranks; nothing is redeployed intraday.

**Rule 1: initial structural stop.** It is computed once at entry, and entry is the open of t+1.
- S = max( low(t+1) × 0.98, entry × 0.97 ).
- Low(t+1) is the entry candle's own low, and 2% sits in the middle of the wiki's 1–3% band.
- The 3% cap means S is never more than 3% below the entry.
- **Trigger:** close-confirmed. If close(d) < S for some d ≥ t+1, sell at the open of d+1. The T+1 rule is satisfied automatically.

**Rule 2: no-rise exit (B1, m = 3).** The entry day counts as day 1. If close(t+3) ≤ entry, sell at the open of t+4. It is skipped if Rule 1 has already fired.

**Shared mechanics**
- All sells go through the EXEC_v2 sell blocks: a limit-down lock carries the position, and the stale haircut applies.
- Positions held from before the overlay's start keep running; the overlay applies only to new entries.

**Test.** The daily paired difference in net log return, (Module B + overlay) − (Module B).

### P2 (I057-F1): price floor
Exclude a stock from the candidate set at t when close(t) < 2.00 RMB (raw, unadjusted).
- **Ex-ante rationale:** the delisting rule for 20 consecutive closes below 1 RMB (面值退市), which tightened in 2020 and 2024.
- **Test:** the daily paired difference, (Module B with F1) − (Module B).

### P3 (I057-F2): liquidity floor
Exclude the bottom decile of amount20 (the causal 20-day mean amount at t), computed within the day's eligible universe.
- **Test:** same as P2.

## 2. Pass rules (each primary)

All of the following must hold:
1. **Discovery 2013–2021:** HAC t (≥ 6 lags) > 2, and stationary-bootstrap p < 0.05, after Holm over m = 3.
2. **Discovery ex-2015:** same sign, with t > 1.5.
3. **Discovery geometric gate:** Δ log-growth > 0 **and** ΔMDD ≤ +1 pp (not worse by more than 1 pp).
4. **Replication 2022–2024:** same sign, with t > 1.5 in **both** ex-BSE and ex-2024-09..11.
5. **Robustness:** the sign survives the VWAP5 lens (2022–2024) and the NearLimit50 lens (both spans).

**MDE.** Before the discovery test is looked at, compute the MDE80 from a placebo distribution: the same overlay or filter applied to randomly chosen positions or stocks at matched counts, 200 draws on 2013–2014 only. If the minimum detectable IR is above 1.0, the primary is labelled descriptive-only.

## 3. Secondary surface (Romano–Wolf, descriptive)

The total spec count is stated in the report.

**P1 components and variants**
- Rule 1 only.
- Rule 2 only.
- Rule 1 with an intraday trigger, filled at min(S, open) on gap-through, from t+2.
- The stop multiplier ∈ {0.97, 0.99} × low(t+1).
- Break-even after any MFE > 0 at the close, with arming level a ∈ {0⁺, 0.5R, 1R}, where R = entry − S. Two exit sizes: a full exit, and a **half-exit** that sells 50% and keeps the rest.
- The E053 lens as originally defined: min(5-day low, white line), ATR-free.

**P2 / P3 variants**
- F1 thresholds of {1.5, 3} RMB.
- F2 at the bottom quintile.
- F1+F2 combined.
- F1 combined with P1.

**Cross-book check.** Each primary is also run on the DR11-LiqBal book.

## 4. Controls

- **P1 placebo.** Force-sell the same number of positions per day, chosen at random, with refill identical to the overlay. The overlay must beat it. This shows that higher turnover or cash drag alone doesn't create the result.
- **P2/P3 placebo.** Exclude a random set of stocks of matched count each day, matched on the vol20 tercile.
- **Time-shuffle check.** Apply the overlay with the S levels shuffled within each stock.

## 5. Reporting

- Lead with the returns table: Full, ex-2015 (discovery), ex-BSE, ex-ep (replication), and per year.
- Columns: log-growth / MDD / Calmar / Sharpe / turnover. Report excess vs EW_Universe_Net and vs EW_MicroCap_Q1_Net.
- Exposure audit: the mean daily correlation with amt20 / vol20 / IVOL20 for each variant.

## 6. Open questions for reviewers

1. Is close-confirmed vs intraday trigger the right primary choice? The wiki is internally inconsistent on this.
2. Applying B1-setup exits to *ranker* picks, which are not B1 setups, is a transfer. Is it still a fair test of the user's insight, or should P1 be restricted to ranker picks that also satisfy a B1-like pullback condition? A restriction would add multiplicity and lower N.
3. Is the m = 3 Holm grouping right, or should I057 and I061 be separate families?
4. Is the overlay-only-on-new-entries choice OK?
