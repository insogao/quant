# L7 NNOPT v0.1 review (Opus 5.5, independent)

**Severity: MAJOR.** The design asks good questions, but six items must be fixed before any fit.

## Blocking

**B1. The C1_POS reference uses its own evaluation year for selection.** In `stage_a_pos.py:252-334`, each fold's 4-point `GRID` and `early_stopping` are scored on `eval_set=(xv, y_valid)`. `xv` is the year whose predictions (`pv`) are saved as `fold*_POS.parquet`, so fold 2023 is tuned on 2022 and that is the 2022 prediction. Consequences:
- (a) "Reproduce frozen C1_POS" reproduces an optimistically biased number.
- (b) "Frozen C1_POS hyperparameters" carry information from 2022–2024 into Track W LGBM.
- (c) The "vs C1_POS frozen" economics favour the reference.

Fix: keep C1_POS only as a historical label. Define the real tree reference as **LGBM-WF-annual**: the same annual folds, with ES and grid choice made inside the training window. Pick Track W LGBM hyperparameters on ≤2021 data only (a WF pass over 2021 weeks).

**B2. Leakage contract for WF is underspecified.** Replace "t_k − 6 trading days" with a rule keyed on `label_end`:
- train/val rows need `label_end < t_k`, measured at the decision timestamp;
- the purge between train and val is `max_horizon + exec_lag` days, also keyed on `label_end`.

Multi-task heads (S4) with 20-day labels need a 21+ day purge.

Also state:
- (a) Whether the final model is refit on train+val with the chosen n_estimators/epochs, or kept at 80%. If kept at 80%, the effective W shrinks to 0.8W and the train-end-to-test gap grows by 0.2W. That confounds recency, most of all for short W.
- (b) Imputation medians, rank-gauss parameters and blend weights are fit in-window only.
- (c) `eligible = quality & isfinite(raw)` (`data.py`) depends on future label availability. It is harmless row-wise but a **lookahead leak for N5 set attention**: build the test-day set from information at t, and mask by label finiteness only in the loss.

Add a "poisoned future" test: set labels with `label_end ≥ t_k` to ±1e6 and assert bit-identical predictions.

**B3. The in-window validation slice cannot carry the selection load placed on it.** At W=3m, 20% is about 12 days. With 5-day overlapping labels that is roughly 2–3 independent IC observations, yet N1 selects 81 configs per refit on it. The result is selection noise and config churn, which inflates turnover.

Fix:
- Choose N1 architecture/regularisation **once**, on a pre-2022 WF pilot (2021 test weeks).
- Per refit, select only epochs/ES, on a validation slice of `max(20%, 40 days)`.
- For short W, take the validation slice from the most recent 40 days and refit on all W.

**B4. The tuning budget is asymmetric in the NN's favour.** LGBM is frozen, has one seed and uses an L2-on-rank objective. The NN gets an 81-point grid, 5–10 seeds, warm start, pretraining and a different loss. Give the tree a matching ladder:
- T1: the same number of trials (random/TPE over num_leaves, min_child_samples, feature_fraction, lambda, lr), selected under the same rule;
- T2: a 5-seed bagging ensemble (subsample/colsample seeds);
- T3: warm start via `init_model` continued boosting, the analogue of N3;
- T4: the recency weights from S1.3.

Also run a 2×2 of representation (raw+impute vs daily rank-gauss) × model. Rank-gauss destroys any day-constant (market-state) feature, so feed those to the NN as context inputs.

P1 must compare each model at **its own** 2022-selected (W, S) and also at a common (W, S).

**B5. The statistics plan cannot resolve the effects of interest.**
- (a) The TOST bound max(0.002, 0.1·IC_ref) is about 0.0105 for daily IC_ref≈0.105. Every effect in the target range (0.003–0.01) would be declared "equivalent". Use 0.003 for the daily ICs.
- (b) Power: MF's paired SE was 0.0007–0.0011 over 720 days for correlated models, which gives MDE80 ≈ 0.003–0.004 over the 484 days of 2023–24. For NN vs LGBM (rank-ρ≈0.6–0.8), expect MDE80 ≈ 0.005–0.006. Compute it on 2022 with `stats.mde_80` before unblinding, and state the powered range. P2 is best-powered, so rank it first.
- (c) P3 compares window regimes whose differences persist for months. HAC6 understates SE. Use a stationary block bootstrap (mean block 40–60 days) as primary for P3, with HAC6 as a sensitivity check.
- (d) Remove the selection from P3. Pre-declare the contrast `mean(W=3m, W=6m) − expanding`, which needs no 2022 choice.
- (e) Everything outside P1–P3 is descriptive; use `fwer_max_stat_pvalues` across the W×S surface.
- (f) Stop rule: "−0.01 on 2022" is lax relative to MDE. Replace it with: continue to N3–N5 only if, on 2022, the NN ensemble is within 0.005 of LGBM-T2 **or** B2 − LGBM ≥ +0.002 with NN–LGBM rank-ρ < 0.85.

**B6. The W axis confounds recency with sample size and with feature warm-up.**
- (a) `PANEL_START_DATE = 2020-01-02`. 250-day POS features (≥80% valid days) are mostly NaN through ~2020-12, so long windows include rows with structural missingness.
- (b) In 2022, "expanding" equals W≈24m, so 2022 selection cannot separate them.
- (c) Frozen `min_child_samples` (tuned for ~500k rows) is mis-scaled for a 3m all-names window.

Fix:
- Start feature-complete rows at 2021-01 (or use `daily_ext_2011_2019` if all 89 features reproduce there).
- Scale leaf/regularisation hyperparameters with row count, or tune per W on 2021.
- Add three disentangling arms (see S1).

## Non-blocking suggestions

**S1. Mechanism readouts that would make "short recent beats long" convincing.**
1. **Model-age decay curve:** freeze the model at t_k and score it at gaps of 0, 1, 2, 4, 8, 13, 26 weeks. The IC half-life measures recency value directly, and it is cheap with LGBM.
2. **Recency vs quantity:** with equal rows, compare the last 3m, a random 3m-equivalent sample from the expanding window, and a block from 12–15m ago. If only the last 3m wins, recency is the cause.
3. **Exponential recency weights** on the expanding window, with half-life ∈ {1, 3, 6, 12m, ∞}. This is the smooth version of W, it usually beats hard truncation, and it should be a primary arm.
4. **W-ensemble:** take the rank-average across W. If it beats every single W, report that rather than a "winner".
5. **Ex-ante predictability:** regress the weekly short-minus-long IC on lagged factor-IC instability, dispersion and turnover. If that is predictable, it gives a deployable switch. If not, the clustering by C2 state is narrative only.
6. Report the day-to-day prediction-rank autocorrelation and turnover per W, because short windows can win on IC and still lose on log-growth.

**S2. Ladder order.** Run N1 (small grid, pre-2022) → N2 seeds → recency weights → N4 pretrain+L2-SP → N3 warm start (which needs a good initialisation) → N5. A rung keeps the previous best setting only if it improves 2022 by ≥ 0.5·MDE80; otherwise keep the simpler one. Drop EWC: L2-SP is EWC with identity Fisher.

**S3. Missing NN levers, by priority:**
- (a) **TabM/BatchEnsemble**, which gives k=8–32 implicit members at about 1.3× cost;
- (b) periodic or piecewise-linear **numerical embeddings** (Gorishniy 2022);
- (c) a ResNet-MLP with LayerNorm;
- (d) EMA/SWA of weights with a cosine LR;
- (e) target = daily rank-gauss of `hold_resid5`, with loss MSE + λ·(−IC) and λ ∈ {0, 1} pre-declared. Pure IC/ListNet losses are unstable on short windows;
- (f) whole-day batches of 4–8 days.

**S4. Multi-horizon multi-task.** Add auxiliary 1-, 2-, 10- and 20-day heads as one rung. This is a good regulariser for short W, but it needs the B2 purge.

**S5. Engineering.** `engine.train`/`PackedDataset` were built for the L4 minute SSL encoder. A 12m all-names window is about 0.2 GB in F16 and fits in VRAM, so the memmap DataLoader would fail the 70% gate for the wrong reason. Request a README exemption for a GPU-resident path that keeps `Monitor`, BF16 and fused AdamW.

**S6. Compute: the plan as written is about 10–50× over a day.**
- The 2 s LGBM fit is for 493k rows. All-names windows of 2.4–5.8M rows take roughly 10–25 s per fit.
- (156 weekly + 36 monthly refits) × 5 W ≈ 960 fits per config. That costs hours on CPU, which is fine.
- N1 as written is about 10⁵ fits. With B3 it is about 960 × 5 seeds × 20–60 s, or 1–3 GPU-days.
- To fit the budget: restrict the NN to W ∈ {3, 6, 12m, expanding} and weekly S, and run ledgers on POOL 8 in parallel with GPU training.
- Budget N5 and Track M outside the one-day plan.

**S7. N5 controls**, adding to shuffle/swap/PC-1:
- (a) a self-only attention-mask placebo with the same parameters;
- (b) a permutation of neighbour features, under which the gain must vanish;
- (c) a PC-1 that plants **within-group lead-lag**, not only a group-level signal;
- (d) information at t only in the set and in the softmax normaliser (B2c);
- (e) controls on a 2021 window only;
- (f) the gain must hold in liquidity Q3–Q5;
- (g) given the MF-full t=+2.01 failure, 3 seeds per control, with median |t| < 2 and no seed above 2.5.

**S8. Track B.** Fit the B2 weights on the validation slice using the 80% models, constrain w ∈ [0, 1], and shrink toward 0.5 when the slice is short. Report the NN–LGBM rank-ρ per year. If ρ > 0.9, Track B is moot.

**S9. Answers to the design's questions.**
- Q1: no; see B3.
- Q2: it reduces only within-study selection, so keep the "candidate" label.
- Q3: replay plus L2-SP plus recency weights is enough; drop EWC.
- Q4: not sufficient; see S7.
- Q5: add W=1m to the LGBM surface only, as descriptive and inside the max-stat family. Keep the 1024/day subsample as an LGBM-only lever.

**S10. Reporting.** Open with the ALL/S1/S2/S3 return/MDD/Calmar table, then the ex-BSE and ex-2024-09..11 lenses. Put the ex-BSE ΔIC beside every IC delta.
