# Review of `L7_NNOPT_DESIGN_v0.1.md` (I046)

- **Severity:** **Blocking**
- **Compliance:** No data `>= 2025-01-01` accessed; no existing files modified.

---

## Blocking Items

### B1. Validation-tail staleness confound, 12-day val collapse, and N3/boundary leakage
1. **Staleness confound breaks Track W.** Holding out the last 20% of `[t_k − W, t_k − 6]` drops **18 days** (~1 month) before `t_k − 6` for `W = 3m` (42 train days), but **~218 days (~11 months)** for `expanding` by mid-2024. Any `3m` win over `expanding` confounds window length with a 10-month recency lag.
2. **Validation collapse.** On `W = 3m` (~60 days), 20% is **12 days** (~2.4 independent 5-day labels). Early-stopping LGBM, sweeping N1's 81 configs per refit, or tuning B2 weights on 12 days overfits noise.
3. **N3 warm-start leakage.** At `t_k`, the `t_{k−1}` model was already trained through `t_{k−1} − 6`, overlapping almost the entire in-window val slice; tuning N3 steps/replay ratio there leaks train into val.
4. **Purge boundary & causal transforms.** Verify `hold_resid5`'s exact exit timestamp in `common.data` and unit-test `max(label_end_date) < t_k` in `common/walkforward.py`. Define windows as `W` label-complete days `[t_k − purge − W + 1, t_k − purge]`. Fit L3 median imputation inside each train fold; run rank-gaussianisation per-day over non-NaN names (NaNs → `0` + missing indicators).

**Fix:**
- **Remove tail staleness:** Use (a) **4–5-fold purged chronological block CV** inside `[t_k − purge − W + 1, t_k − purge]` (6-day purge both sides of each val block) and **ensemble the K fold models** (trains through `t_k − purge`; validates across all `W` days), or (b) calibrate `n_estimators`/epochs/HPs via lagged OOS/CV and **refit on 100% of the window** with fixed schedule/SWA.
- **N3:** Never tune in-window; pick a small `(steps, lr, replay_ratio)` set on 2022 OOS weeks (or causal prequential OOS IC `< t_k`).
- **B2:** Estimate blend weights on trailing **OOS** daily IC (`>= 60–120` days, `label_end_date < t_k`), shrunk toward `0.5`.

---

### B2. Compute infeasibility (>100 h) and `l4/engineering_v2` API mismatch
1. **Run-count explosion.** 2022–2024 has ~150 weekly + 36 monthly = **186 refits** per `(model, W)` (**930** across 5 windows). Sweeping N1's `3⁴ = 81` configs per refit across `W × S` is **75,330 NN fits** (>100 h at 5 s/fit on an RTX 4060 Laptop at ~40 W quiet mode), before N2 (10 seeds = 1,500 fits/window), N3, N4, N5, or Track M. Expanding all-names LGBM (~4.5M rows, 9× the `493k`-row `common/README.md` benchmark) takes ~10–18 s/fit (~1.5–2.5 h for 930 fits, feasible).
2. **`l4/engineering_v2` cannot run daily tabular MLPs.** `data.py:53` (`PackedDataset`) hardcodes `(n, 17, 15, 8)` minute memmaps; `engine.py:12-66` hardcodes L4's minute SSL/fine/frozen objectives. The `5.76M × 89` daily panel is only **~1.0 GiB in FP16/BF16** (~2.0 GiB FP32) and fits directly in VRAM/pinned RAM; memmap workers will CPU-starve small MLPs and fail the `GPU >= 70%` gate (cf. `S_STAGE_REPORT.md`: even the 1M transformer hit 59% util on short kernels).

**Fix:**
- **Cut N1 search:** Run a **12–16 config** pilot on 2022 (monthly refits, `W ∈ {6m, expanding}`), lock 1–2 configs globally, and run Track W MLP with the locked config.
- **Fit inside ~1 day (~12–16 h):** Run the 5-window NN surface + N4/N5 at **monthly** `S` (36 refits/cell); reserve **weekly** `S` (150 refits) for LGBM Track W, best short `W` vs `expanding` MLP/N2, and N3. Defer Track M unless Track W/N finish in <12 h.
- **Adapt `engineering_v2`:** Reuse `common.resources.Monitor`/RSS guards, fused AdamW, BF16 autocast, device-accumulated loss, and the `GPU >= 70%` gate, with a **GPU-resident day-indexed tensor loader** (`l7/nnopt/tabular_engine.py`) and **batched multi-seed execution** (`[K_seeds, B, D]` via `torch.bmm`/`vmap`, 8–32 days/step).

---

### B3. Unfair NN-vs-LGBM comparison (parity violations)
P1 pits **"best of N2–N4"** (81-config tuned, 10-seed, cross-sectional rank loss, rank-gaussianised + NaN indicators, potentially 2011–2019 pretrained) against **single-seed LGBM** with frozen HPs from annual 1024/day subsamples (`min_child_samples=2000`, `num_leaves=63`) and MSE loss.
- **Ensembling:** 5–10 LGBM seeds (`colsample_bytree=0.7`) typically add +0.002–0.004 IC.
- **Data parity:** `2011–2019` pretraining for N4 vs `2020+` LGBM breaks parity.
- **HP scaling:** `min_child_samples=2000` is 4.4× looser per day on all-names (~4,500/day) than on 1024/day.
- **Selection-axis ambiguity:** P1 ("same W and S") and P3 ("same S") leave `(W, S)` unspecified before viewing 2022.

**Fix:**
1. Upgrade baseline to **5-seed LGBM** with a matched HP grid (`num_leaves ∈ {31, 63}`, `min_child_samples ∈ {1000, 2000, 4000}`, `reg_lambda ∈ {10, 50}`) selected on 2022, plus a rank-gaussianised + NaN-indicator (or `lambdarank`) ablation.
2. Enforce **data parity** in P1: if N4 uses `2011–2019`, give LGBM `2011–2019` (expanding + recency `sample_weight`); else isolate `2011–2019` pretraining as secondary.
3. Pre-declare P1 as **best-vs-best** at `S = weekly` (2022-selected NN `(rung, W_NN)` vs 2022-selected LGBM `(HP, W_LGBM)`, plus matched-`W` diagnostic), and `S = weekly` for P3.

---

### B4. Mis-calibrated TOST bound and underpowered 2023–2024 tests
1. **TOST bound is ~3× too wide.** `max(0.002, 0.1·IC_ref)` gives `±0.0105` on daily `IC_ref ≈ 0.105` (vs `0.004` in `stage_a_pos.py:15`), labelling a `+0.008` daily IC gain "trivial".
2. **Power (`MDE80`) on 2023–2024 (`N = 484`).** Scaling `l7/mf/REPORT.md` paired HAC6 SEs (`0.0007–0.0010` over 720 days) to daily cross-model/window pairs over 484 days yields `SE_484 ≈ 0.0015–0.0020` (P1) and `0.0020–0.0035` (P3). Under Holm `m = 3` (`α/3 = 0.0167`, `3.24 × SE`), **`MDE80 ≈ 0.005–0.0065` (P1) and `0.0065–0.011` (P3)**—underpowered for `ΔIC = 0.003–0.005` (only P2, with high blend–LGBM correlation, likely achieves `MDE80 ≤ 0.004`).

**Fix:**
- Pin daily TOST to **`±0.004`** (`DEFAULT_EQ_BOUND`), not `0.1·IC_ref`.
- Report empirical **`MDE80`** via `common.stats.newey_west_mean`; flag `MDE80 > 0.005` as low-power and interpret nulls via CI/TOST.
- Report pooled 2022–2024 descriptively alongside 2023–2024 primary tests, noting 2022 selection variance (236 days ≈ 47 non-overlapping 5-day blocks).

---

### B5. Incomplete N5 cross-sectional attention controls (given `MF-full` failure)
1. **Branch conflation:** `NegCtrl-swap` randomises `sw_l1`, leaving **full-day ISAB** untested.
2. **Missing sector-aggregate control:** Without **`N4 + explicit sw_l1 group mean/std`** (and `LGBM + sw_l1 mean/std`), N5 gains may reflect simple sector-mean features (cf. `l7/mf`: `LGBM-owngroup` beat `MF-owngroup` by `+0.0046 IC`, `t = +6.55`).
3. **Unquantified bounds & early-stopping bias:** "Must vanish" lacks bounds, and per-model early stopping on shuffled val biases higher-capacity N5 upward (risking `MF-full`'s `t = +2.01` failure).

**Fix:**
- Gate **N5a (within-`sw_l1`)** and **N5b (full-day ISAB)** separately before combining.
- Add **`NegCtrl-wrong-day`** for N5b (keys/values from random date `t' ≠ t`, own day-`t` query). Require `|t| < 2`, `ΔIC ≤ 0.0005`, and `ΔIC ≥ −0.001` (catching `MF` v1's `-5.25` collapse) on both `NegCtrl-swap` (N5a) and `NegCtrl-wrong-day` (N5b).
- Run `NegCtrl-shuffle` across full 2022 with **fixed epochs**, requiring `|t| < 2` on absolute IC and `N5 − N4`.
- Orthogonalise `PC-1` planted peer signal to own 89 features + market mean (`t > 5`).
- Add **`N4 + sw_l1 mean/std`** control and require positive N5 increment in **`Q3–Q5`** and **ex-BSE**.

---

### B6. Missing recency-weighted baseline in Track W; N4 2022 pretrain gap
1. Hard truncation (`3m` vs `expanding`) confounds **forgetting old regimes (bias)** with **smaller sample size (variance)**.
2. If `daily_ext_2011_2019` cannot reproduce all 89 features cleanly (`hfq_factor`, `suspect_action`, PIT `sw_l1`), the `2020 → t_k − W` fallback leaves **0–12 months** of pretraining in 2022, biasing 2022 selection against N4.

**Fix:**
- Add **expanding + exponential recency weighting** (`H ∈ {3m, 6m, 12m}`) to Track W for **both LGBM (`sample_weight`) and NN (per-day loss weight)**.
- Audit `daily_ext_2011_2019` in Step 1; if incomplete, exclude N4 from 2022-selected P1 or enforce a pretrain floor with `W ∈ {3m, 6m}`.

---

## Non-Blocking Suggestions

1. **Higher-ROI tabular NN levers & DAG ordering:**
   - Replace the 81-config MLP with **Pre-Norm Residual MLP (LayerNorm + SiLU)** + **Periodic/PLR embeddings** (Gorishniy et al., 2022), **cosine LR + SWA/EMA**, and **multi-task heads** (`ret1`, `hold_resid5`, `hold_resid10`, `vol5`).
   - **Loss targets:** Compute Pearson-IC/ListNet on **rank-normalised (clipped `±3`) or winsorised `hold_resid5`**, never raw returns (BSE/limit outliers hijack gradients); test top-decile-weighted ListNet to match B-ledger concentration.
   - **Market-state cues:** Broadcast 4–6 causal market scalars (vol20, CS dispersion, breadth) to restore cross-day regime levels stripped by rank-gaussianisation.
   - Treat N3 and N4 as parallel branches (`N1 → N2 → {Recency-Exp, N3, N4} → N5`).

2. **Stronger Track W mechanism readouts:**
   - Report **signal turnover & cost survival** (day-to-day rank autocorr + V4 turnover/cost-drag across `W × S`), since weekly `3m` refits can lift gross IC while bleeding net log-growth.
   - Plot **cumulative `ΔIC_t` around regime breaks** (Feb 2024 crash, Sep–Nov 2024 rally, 2022 reversals) and **rolling feature-importance drift** to confirm real factor rotation.

3. **Direct answers to Questions 1–5:**
   - **Q1:** No — 11-month expanding staleness, 12-day `3m` noise, and N3 leakage (B1).
   - **Q2:** Curbs overfitting of *new* picks, but 2022 is 1 regime, cuts power (`N = 484`), and leaves 2023–24 spent (B4).
   - **Q3:** Baseline with **exponential recency weighting** (B6), prefer **N4 L2-SP** over N3 replay, **skip EWC**.
   - **Q4:** Insufficient — split N5a/N5b, add wrong-day swap, `sw_l1` mean control, fixed-epoch shuffle, numeric bounds (B5).
   - **Q5:** Add `W = 1m` as a cheap **LGBM-only descriptive boundary** outside Holm; keep `1024/day` as a single `C1_POS` reconciliation ablation. *(Decouple Track M's stop rule from daily MLP results.)*
