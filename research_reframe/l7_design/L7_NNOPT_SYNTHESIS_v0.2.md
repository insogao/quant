# L7 NNOPT v0.2 synthesis (I046)

- **Author:** architect, 2026-12-05. Written before any result.
- **Supersedes:** `L7_NNOPT_DESIGN_v0.1`.
- **Reviews:**
  - `reviews/L7_NNOPT_REVIEW_opus.md` (Major, 6 blocking items);
  - `reviews/L7_NNOPT_REVIEW_gemini.md` (Blocking, 6 blocking items).
- **Convergence:** the two reviews converge on:
  - validation-tail staleness and 12-day validation collapse;
  - NN vs LGBM tuning parity;
  - the TOST bound being too wide;
  - compute infeasibility;
  - a missing recency-weighted control;
  - incomplete N5 controls.

  All of these are adopted. Opus additionally found a baseline leak (frozen C1_POS picks its grid and early stopping on its own scored year), which is also adopted.
- **Rules:**
  - Use `common/` (read the README first). Data ≤ 2024-12-31. Never touch `D:\quant\qmt`. Use 242-day annualisation.
  - Primary metrics: log-growth, MDD, Calmar. Lenses: full / ex-BSE / ex-2024-09..11, plus per year.
  - 2022–2024 is spent, so results are candidates only.

## 0. Data facts and step 0 (implementer verifies first, writes `STEP0.md`)

**Step 0a: feature warm-up.**
- The panel starts 2020-01.
- Find the first date each of the 89 C1_POS features is non-NaN for at least 90% of tradeable names.
- POS{120, 250} may use `daily_ext_2011_2019` price history if the hfq adjustment is continuous across 2019→2020; verify on overlapping symbols.
- Define `FC_START` as the first feature-complete date.

**Step 0b: which features `daily_ext` can reproduce.**
- Classify the 89 features as daily-only (computable from 2011–2019 daily OHLCV/amount) or intraday (needs minute bars).
- Intraday features stay masked (NaN plus a missing-indicator) in 2011–2019 rows. This is used only by N4 pretraining.

**Step 0c: label boundary.**
- Confirm the exact `label_end_date` of `hold_resid5` (t+1 open entry → exit), including execution lag.
- **Training rule everywhere:** a row (date d) may train a model used from t_k only if `label_end_date(d) < t_k`.
- This is enforced by code, not by a "t−6" constant.
- Write a **poisoned-future unit test**: corrupt every row with label_end ≥ t_k and assert the predictions are bit-identical.

**Step 0d: no future-dependent universe.**
- The prediction-time universe and attention masks must depend only on information ≤ t.
- Use `eligible = quality ≤ t`, never `isfinite(label)`.
- A NaN label only masks the loss.

## 1. Walk-forward engine (`common/walkforward.py` + tests)

**Spans**
- **Selection span:** 2021-07..2021-12, or `FC_START`+6 months..2021-12 if later.
- **Test span:** 2022-01..2024-12, all candidate-level.
- Everything that is chosen gets chosen once on the selection span and then frozen:
  - hyperparameters;
  - iteration or epoch count per (model, W);
  - NN loss;
  - architecture.

**No per-refit validation (fixes staleness and 12-day validation collapse)**
- Each refit trains on 100% of its window, with the frozen iteration count.
- For NNs use cosine LR and SWA/EMA over the last 25% of epochs, so no early stopping is needed.
- Regularisation that scales with sample size must be frozen as a rule. For LGBM: `min_child_samples = max(200, c·rows)`, with c chosen at selection.

**Window surface W** (row cutoff by label_end rule)
- 3, 6 and 12 months;
- expanding from `FC_START`;
- recency-weighted expanding: exponential weights, half-life {3, 6, 12} months;
- **equal-rows stale control:** the 3-month window ending 12 months before t_k. This separates *recency* from *sample size*.
- Note in the report: until 2023, expanding ≈ 24 months, so W = 24 is dropped.

**Step S**
- Monthly is the default for the whole surface.
- Weekly only for W ∈ {3, 6 months} and expanding, plus N3 / L3-warm continual modes.

**Outputs per cell**
- A prediction parquet, daily RankIC, and signal turnover (day-to-day rank autocorrelation).
- B-ledger V4 three lenses with log-growth / MDD / Calmar and cost drag.
- Use POOL 8 for ledgers.

## 2. Tree reference with equal treatment ("L-ladder")

| Rung | What it is |
|---|---|
| **L0** | The frozen C1_POS, reported **only as a legacy reference**. Its grid and early stopping were picked on its own scored years, so it is never a test baseline |
| **L1** | LGBM-WF with C1_POS features. All names per day, and also the 1024/day subsample as a lever. Hyperparameters picked on the selection span with **the same trial budget as N1** (≤ 24 configs, Optuna or grid) |
| **L2** | L1 with a 5-seed bag (feature/bagging seeds) |
| **L3-warm** | Weekly continual mode: `init_model` from the previous refit, adding k trees on the newest data with replay. k is frozen at selection |
| **L4-pre** | Long-history first: trees on 2011..t_k on the daily-only feature subset, then `init_model` boosting on the last W with all features. This is the analogue of NN N4 |

Every L rung runs the same W × S surface as its N counterpart.

## 3. NN ladder (daily tabular; `common/tabular_nn.py`)

**Engine note.** `l4/engineering_v2` `PackedDataset`/`engine.train` are hardwired to minute tensors.
- The daily tabular NN uses its own GPU-resident loop in `common/tabular_nn.py`.
- It reuses the engineering conventions: fused AdamW, BF16 autocast with FP32 master weights, `common.resources.Monitor`, RSS guards and the GPU ≥ 70% gate.
- It trains several seeds per launch in one batched forward pass (TabM / BatchEnsemble style) so the GPU stays busy.

**N1: architecture and loss, chosen once on the selection span (≤ 24 configs, the same budget as L1)**
- Inputs: per-day rank-gauss features, NaN indicators, and **4–6 causal market-state scalars broadcast to every name**. These are EW vol20, cross-sectional dispersion, breadth, amount z-score, EW ret5 and ret20. They restore the regime level that rank-gauss strips out.
- Trunk: pre-norm residual MLP (LayerNorm + SiLU) with PLR periodic numeric embeddings (Gorishniy 2022); depth {2, 4}, width {256, 512}.
- Loss: pre-declared candidates {per-day Pearson-IC, ListNet}, picked at selection.
- **Multi-task heads:** ret1, hold_resid5 and hold_resid10. Prediction uses only the hold_resid5 head. When the h10 head is on, the label_end rule uses the **h10** label end.
- **Input 2×2:** raw vs rank-gauss inputs for both LGBM and NN, reported at selection.

**Later rungs**

| Rung | What it is |
|---|---|
| N2 | TabM-style ensemble of 8 members, plus 3 independent seeds |
| N3 | Weekly warm-start "video mode": fine-tune the previous model on the newest week plus replay from the window, new:replay ∈ {1:1, 1:4}. The step count is frozen at selection |
| N4 | Pretrain on 2011..t_k (2011–2019 rows with intraday features masked), then fine-tune on the last W with an L2-SP penalty. λ ∈ {small, large} is frozen at selection |
| N5 | Cross-sectional attention (§5), conditional on the stop rule |

## 4. Pre-declared tests (Holm m = 3, on 2022–2024; daily paired; HAC ≥ 6 lags plus stationary block bootstrap)

**Contrasts**
- **P1:** best N config (N2–N4, selected on the selection span) − best L config (L1–L4-pre, selected on the selection span). Each is at its **own** selected (W, S).
  - The same-cell comparison is reported descriptively.
- **P2:** an in-window optimiser blend of N and L (weight fitted on the trailing 6 months of OOS predictions only) − the best L.
- **P3:** **a fixed contrast, not selected:** mean(IC of L1 at W = 3 and 6 months) − L1 expanding, at monthly S.
  - Its mechanism companion, also descriptive: L1 W = 3m − the equal-rows stale control.

**Thresholds**
- TOST equivalence bound ±0.003 IC.
- **Before any test-span result**, report MDE80 for each contrast, estimated from the selection span's residual dispersion and scaled to N = 726 days. If MDE80 > 0.006, that contrast is labelled descriptive-only.

**Economics (descriptive)**
- B-ledger log-growth, MDD, Calmar, turnover and cost drag for P1–P3 against L1-expanding.

**Mechanism readouts for the user's hypothesis (descriptive)**
- A model-age decay curve: IC of a model frozen k weeks earlier, for k = 0..26.
- Recency-weighted vs equal-weight expanding.
- The equal-rows stale control.
- An ensemble across windows.
- Whether short-window wins are predictable from the C2 market-state features.

## 5. N5 cross-sectional attention (only if the stop rule passes)

**Variants**
- **N5a:** attention within the PIT `sw_l1` group.
- **N5b:** full-day attention with induced points (ISAB).
- Both use a gated residual with zero initialisation.

**Controls** (fixed epochs; 3 seeds each; selection span plus fold 2022 only)

| Control | Pass condition |
|---|---|
| Self-only placebo (each name attends only to itself) | N5 − placebo must be the effect |
| N4 + explicit group mean/std features | N5 must beat it, or the attention is just group averages |
| NegCtrl-shuffle: labels shuffled within day | \|t\| < 2 and \|ΔIC\| ≤ 0.0005 |
| NegCtrl-swap (N5a): random group membership | ΔIC ∈ [−0.001, +0.0005] and \|t\| < 2 |
| NegCtrl-wrong-day (N5b): keys/values from a random other day | ΔIC ∈ [−0.001, +0.0005] and \|t\| < 2 |
| Permuted-neighbour features | Same bounds |
| PC-1: a planted within-group lead-lag signal | Must be recovered, t > 5 |

- Report Q3–Q5 liquidity and ex-BSE breakdowns.
- **If any control fails, close that variant. No fix-and-retry.**

## 6. Stop rules, order, budget (~1 day)

**Order**
1. Step 0 and the WF engine with tests: the poisoned-future test, plus a reproduction check that L1 on annual folds lands near C1_POS.
2. L1 selection, then the L1 W × S surface. The LGBM fit time on all names, about 2.4–5.8M rows, must be profiled first.
3. P3 and the mechanism readouts.
4. N1 selection with the GPU gate.
5. N2, then N-surface (monthly; weekly only for 3m/6m/expanding).
6. L2, L3-warm and L4-pre alongside N3 and N4.
7. P1 and P2.
8. N5 (conditional).

**Stop rules**
- If the best N on the selection span is more than 0.005 IC below the best L, skip N5. Still run N2–N4 for the honest gap report.
- **Compute cap:** if any stage's projected wall time exceeds 6 hours, thin the grid along a pre-declared fallback and record it. The fallback order is: drop the weekly cells first, then half-life 12, then the W = 12m NN cells.

**Logging.** Every fit goes to `attempts.jsonl`. Log I046 and its experiments to the CSVs.

**Track M** (minute MF capacity sweep) is deferred to a separate dispatch; see the v0.1 text.
