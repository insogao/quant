# E063b: ADAPT engine sanity check — the ListNet loss is the defect (`REPORT_E063b_ENGINE.md`)

**Scope:** TUNING block 20261208 only (p0–p4 × seeds 101/202/303). Descriptive; block 20281208 untouched.

**Features:** for each (world, panel, seed), the frozen v0.3 config's own learned filter-bank features (36 per stock-day), captured from a stock-path fit with the cold `off` schedule (60 GPU fits). Added inputs:
- W8: + the 10 gather tokens (×40);
- W3: + feature × TRUE regime products.

**Metric:** IC/oracle on test days, from a 3-seed rank ensemble, median over 5 panels.

## 1. Results

| Model | W1 | W2 | W3 (with x·regime) | W8 (with gather) |
|---|---:|---:|---:|---:|
| **L0 closed-form ridge** (λ = 1, standardised; per-day z label) | **0.82** | **0.90** | **0.80** | **0.63** |
| **L1 linear, exact engine loop, ListNet** | 0.41 | 0.57 | 0.48 | 0.25 |
| **L2 linear, exact engine loop, per-day MSE** | **0.80** | **0.91** | **0.84** | 0.35 |
| L3 = L1, no EMA, 30 epochs, cosine | 0.45 | 0.55 | 0.48 | 0.42 |
| L4 = L1 objective, full-batch L-BFGS to convergence | 0.45 | 0.51 | 0.45 | 0.41 |
| Deep v0.3 stock path, same fits (no context / no gather) | 0.43 | 0.54 | 0.09 | 0.20 |
| Deep v0.3 with TRUE regime as c̃ (E063 U2-oracle) | | | 0.45 | |
| LGBM_89D / LGBM_plus (same panels, E062D) | 0.72 / 0.78 | 0.86 / 0.84 | 0.28 / 0.45 | 0.27 / 0.25 |

W3 extra L0 rows:
- ridge on [x, x·Bayes(2p−1)]: 0.56;
- ridge on x alone (no context): 0.36.

Median training ListNet objective (lower is better; uniform prediction ≈ log n ≈ 4.49):

| | W1 | W2 | W3 | W8 |
|---|---:|---:|---:|---:|
| L1 | 4.4992 | 4.4918 | 4.4944 | 4.5067 |
| L3 | 4.4937 | 4.4870 | 4.4879 | 4.5017 |
| **L4** | **4.4898** | **4.4839** | **4.4809** | **4.4980** |
| L2 (MSE-trained, scored on ListNet) | 4.5144 | 4.5058 | 4.5070 | 4.5195 |

## 2. Reading against the pre-declared rule

**L1 sits well below L0: by 0.41 / 0.33 / 0.32 / 0.38 of oracle, all more than the 0.1 threshold. So the NN training engine has a defect.** The ladder locates it:

1. **The loss is the defect, not the loop.**
   - Swapping only the loss to a per-day MSE on the z-scored label, in the **same** loop (same optimiser, LR, EMA, 6 epochs, accumulation, batching and label tensors), recovers ridge on W1/W2/W3: 0.80 / 0.91 / 0.84 vs 0.82 / 0.90 / 0.80.
   - So the label pipeline, alignment, optimiser and EMA are sound for these worlds.
2. **It is not under-optimisation of ListNet.**
   - L-BFGS reaches the **lowest** ListNet training objective of every arm, yet its test IC (0.45 / 0.51 / 0.45 / 0.41) is no better than L1's.
   - The MSE-trained model, which is near ridge on test IC, has a **worse** ListNet objective.
   - The ListNet optimum is simply not the IC-optimal ranking on these labels.
3. **Why** (descriptive, W1/W3/W8 train days, `listnet_target_stats.json`):
   - The target is softmax(clamp(z, ±4)) at temperature 1. It puts **~41% of its mass on the top decile**; the effective number of stocks is only ~57% of the day's cross-section, and the bottom half gets almost no weight.
   - The labels are heavy-tailed (kurtosis ≈ 4.2–4.4), so the loss mostly learns to pick out a few extreme winners and ignores most of the rank information that IC scores. The planted signals are linear across the whole cross-section.
   - The ListNet objective also barely moves from uniform (4.48–4.51 vs log n ≈ 4.49), so its gradient signal is weak.
4. **It explains the earlier puzzles quantitatively.**
   - The linear ListNet model reproduces the deep model almost exactly: W1 0.41 vs 0.43; W2 0.57 vs 0.54; W3 with the true regime 0.48 vs U2-oracle 0.45.
   - The deep architecture was not the binding constraint; the objective was.
   - With MSE, a linear model given the true regime reaches 0.84. That is well above the U2-oracle bar of 0.6, and above LGBM_plus (0.45).
5. **There is a second, smaller issue on W8: under-convergence with the gather inputs.**
   - MSE in the 6-epoch EMA loop gets 0.35 vs ridge 0.63.
   - ListNet gains from 30 epochs without EMA (0.25 → 0.42).
   - So the current 6-epoch EMA schedule is too short for the ×40-scaled gather inputs. This is separate from the loss problem.

**The second branch does not apply:** L1 ≉ L0. No conclusion about deep-architecture capacity can be drawn from E062/E063 until the loss is fixed.

## 3. Label audit (what the loss actually sees)

- **Label:** `y_hold_resid5[t]` = log(open_{t+6} / open_{t+1}) − the mean over that day's label set.
  - The label set is `loss_mask` = context at t, t+1 and t+6, with finite opens.
  - The horizon is 5 trading days; entry is the next open.
- **Independent rebuild:** the label was rebuilt from the G2 inputs as oc[t+1] + Σ_{d=t+2..t+5} cc[d] + co[t+6]. Across all 364 days × ~31k rows per world (W1, W3, W8), the stored label matches up to the day mean within **max |Δ| = 2.2e-8**.
- **Feature alignment:** the features at t use `g2_daily[t−249..t]`; the last bar is the close of t. There is no overlap with the label window.
- **Train purge:** train days satisfy t < t_split − 6, so label_end = t + 6 < t_split.
- **Worked example (W1, panel 0, stock index 0, t = 415):**
  - t = 2019-08-06; feature window 2018-08-22 → 2019-08-06.
  - Label = open 2019-08-07 → open 2019-08-14; `label_end_idx` = 421.
  - Raw open-to-open log return +0.088452; the day mean removed is +0.005080, giving the stored label +0.083373.
  - The ListNet z on that day is +1.689 (89 label stocks out of 94 context stocks).
- **ListNet as implemented** (`l7/adapt/model.py:526 listnet_loss`):
  - target = softmax(clamp((y − mean)/std, −4, 4) / 1.0) over `loss_mask`;
  - prediction = log_softmax(μ / 1.0);
  - no scale normalisation on μ; the per-day losses are averaged over each 4-day accumulation window.
  - The variance NLL uses μ.detach(), so it does not affect the ranking.

## 4. Which earlier results share the defective path

- **Shared:** `l7/adapt/model.py:listnet_loss` is the only ranking loss in every ADAPT engine:
  - `l7/adapt/train.py` (v0.2, E062 Stage 0 gate), including the G2/G3 pretraining aux heads;
  - `l7/adapt/diag/diag_train.py` (E062D diagnostics D1–D4);
  - `l7/adapt/v03/engine_v03.py` (E063 unit checks and ablations).
- **Consequence:** the E062, E062D and E063 NN negatives are confounded by the loss. In particular, v0.2's "underperforms trees on W1/W2/W4" (and D3's "not underfit") and v0.3's U1/U2-oracle failures are all consistent with the ListNet ceiling measured here.
  - Conclusions that compare arms within the same loss stay valid as relative statements: the D1 lag mechanism, the W7 canary fix, the slot diagnostics, and the gather-path effect on W8.
- **Not shared:** NNOPT (E045–E049) runs on `common/tabular_nn.py`, a separate implementation. Its default and selected configs use a per-day Pearson-IC loss. Its ListNet arms use a different form (raw label / τ_y = 0.10). This check does not implicate NNOPT, and its ListNet form was not tested here.

## 5. Caveats

- The features are each seed's learned filter bank, trained under ListNet. The ridge result shows those features are already good enough. A bank trained under MSE could differ, but that cannot lower L0.
- L0 uses the same fixed λ = 1 rule as the E063 ROCKET reference, with no tuning.
- One capture worker hit the recurring transient CUDA "illegal instruction" fault; it resumed from checkpoints.
- Process rule kept: one Python process per worker; the linear phase ran in a single CPU process.

**STOP.** Files:
- `results/v03_unit/e063b/e063b_results.json`, `label_audit.json`, `listnet_target_stats.json`, `capture/`
- code: `l7/adapt/v03/e063b.py`, `e063b_label_audit.py`
