# L7 Module A/B v0.1: top-tail target (A) and wide-hold loser-exit (B)

- **Author:** architect, 2026-12-04. Written before any A/B result.
- **Why:** the user approved trying both branches after Module D (E019).
- **What E019 found:**
  - The signal is real: it beats Null B in 100% of runs, and IC within liquid names, ex-BSE, is 0.105.
  - 2/3 of the D10−D1 spread is on the short side: EW−D1 = +21.9 bp/d, while D10−EW = +9.8 bp/d.
  - Costs take ~5 bp/d.
  - The EW market drifted −8.6%/yr outside 2024-09..11.

## Constraints
- **2022–2024 is spent for design discovery** (E019). The rules that follow from this:
  - Each module freezes **one primary cell before any run**, on theory alone.
  - Each module's full surface is reported descriptively.
  - Only one design per module (A primary, B fallback) may go to the one-shot test, with the cell exactly as frozen here.
- **No earlier validation years.** Minute features start in 2020, so earlier validation years are not available for model-level designs.
- **Same as C1_POS:** features (C1_POS + POS), folds 2023/2024/2025 (validation 2022/2023/2024), training subsample, internal purged early stopping, and the 4-point hyperparameter grid.
- **Shared code:** use `research_reframe/common/` (read `common/README.md` first). Never read data ≥ 2025-01-01.
- **Results are always reported three ways:** full / ex-BSE / ex-2024-09..11. All results are net of the `decision_v3` costs.

## Module A: a top-tail target
**Literature:**
- Poh, Lim, Zohren & Roberts (2021), "Building cross-sectional systematic strategies by learning to rank": LambdaMART beats regression at decile portfolios.
- Song et al. (2017), learning-to-rank for stock selection.

| | Specification |
|---|---|
| A0 (control) | C1_POS as is (L2 regression on `cross_rank(hold_resid5)`), retrained with the same seed so that A and A0 differ only in the target |
| **A1 (primary)** | LightGBM `lambdarank`. Query = trading day. Grade = within-day 20-quantile of `hold_resid5` (0..19). `label_gain` = 2^grade − 1 (NDCG default). `lambdarank_truncation_level` = 100 (top ~2% of ~5,000 names; fixed, not tuned). |
| A2 (descriptive) | Binary `xentropy`: y = 1 if the name is in the day's top decile of `hold_resid5` |
| A3 (descriptive) | A1 with the `hold_resid10` target. H10 was chosen in Module E, so this cell is marked as using a validation-selected horizon. |

- **Primary contrast:** (A1 − A0), V4 ledger net excess over EW_univ, in bp/d, on the ex-2024-09..11 lens.
  - **Test:** paired stationary bootstrap (mean block 20), one-sided.
  - **Pass condition:** p < 0.05 **and** ΔIC_top (IC computed within the top 10% by score) > 0.
- **Secondary:**
  - top-N excess curve, N ∈ {10, 20, 50, 100, 200};
  - the D1 long/short split (D10 − EW vs EW − D1) for A1 vs A0;
  - Shapley channels reused from `l7/diag`.
- **Training:** CPU, LightGBM `n_jobs` = 12.

## Module B: wide hold with loser exit (I023)
The idea: use the short-side skill inside a long-only book by holding a **wide** set and exiting only predicted losers, instead of rotating into the top 50.

- **Scores:** frozen C1_POS predictions. There is no new model.
- **Book:**
  - Hold M names at equal target weight.
  - At each review (every 5 days), **sell** a held name only if its score rank has fallen below the q-th percentile of the day's universe.
  - **Fill** the vacancies with the highest-scored names not held (entry blocks per `is_buy_blocked`).
  - Initial fill: the top M.
  - Lots, minimum fee and costs come from `decision_v3`.
- **Primary cell (frozen):** M = 200, q = 30% (exit only from the bottom 30%), 5-day review, 1M RMB.
  - **Why q = 30%:** a deliberate hysteresis much wider than V0/V4's top-2N buffer.
  - **Why M = 200:** about 5k RMB per name at 1M RMB keeps most names ≥ 1 lot.
- **Surface (descriptive):** M ∈ {100, 200, 400} × q ∈ {10%, 20%, 30%, 50%} × capital ∈ {1M, 3M}. Report turnover, the minimum-fee share, and the lot-skip count.
- **Primary contrast:** B vs **Null B-wide**.
  - Null B-wide is the same M, q and review rule run on stratified, persistence-preserving permuted scores from `common.ledger` Null B. It isolates whether the loser exit adds value beyond "a wide low-liquidity basket".
  - Metric: net excess over EW_univ on the ex-2024-09..11 lens; p = share of null replicates ≥ observed (≥ 100 replicates).
- **Descriptive comparators:** V4; the ledger-matched sg0L; EW_univ.

## Shared outputs
- **Report:** each module's report opens with the three-lens returns table (net annual return, MDD, Sharpe, turnover, per year).
- **Logging:** attempts.jsonl with `trial_family` `l7_A` and `l7_B` (each module counts as one primary); ideas I022/I023 and experiments E020/E021.
- **Write-up rule:** state plainly that 2022–2024 has already been seen. A pass here only earns a place in the one-shot test; it is not a finding.

## Questions for reviewers
1. Is the frozen A1 cell (grades, gain, truncation level) a defensible a-priori choice, or does an established default exist that is better?
2. Is Null B-wide the right control for B, or does B need an EW-minus-bottom-q index benchmark too?
3. Any leakage or selection risk, given that the 2022–2024 window has already been spent?
