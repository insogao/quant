# E064: L7 ADAPT v0.3.1 Unit Checks (`REPORT_V031_UNIT.md`) — Per-Day MSE Loss

**Verdict: `UNIT_FAIL_STOP` (3/5 checks pass: U1 PASS, U4 PASS, U5 PASS; U2 FAIL, U3 FAIL).**
Per `L7_ADAPT_SYNTHESIS_v0.3.md` §7–§8, the frozen v0.3.1 config (`v031_A`, hash `7d439c65c6276c59`) fails U2 (regime switch W3) and U3 (cross-stock leader W8) on the tuning block. **No PREREG is written, gate block `20281208` is untouched, and execution stops here for architect review.**

---

## 1. U1–U5 Pass/Fail Table (Frozen `v031_A` vs Candidates, L0 Ridge Ceiling & LGBM)

All numbers are medians across the 5 tuning panels (`base_seed = 20261208`, `p0–p4`), evaluated on the 3-seed (`101/202/303`) rank-average ensemble, schedule `off`, S rung.

| Check | World(s) | Pre-declared Rule | Frozen `v031_A` (6 ep, EMA 0.90) | Runner-up `v031_B` (30 ep, EMA off, `h_skip`) | L0 Ridge Ceiling (same features) | LGBM Reference (same panels) | `v031_A` Verdict |
|---|---|---|---|---|---|---|---|
| **U1** Stock path | W1 / W2 / W4 | ≥ 0.9× `LGBM_89D` each & ≥ 0.70 on W1/W2 | **0.778 / 0.872 / 0.913** | 0.271 / 0.667 / 0.656 | 0.818 / 0.851 / 0.804 | `LGBM_89D`: 0.715 / 0.858 / 0.793 | **PASS** |
| **U2** Regime switch | W3 (full) | lean L0 ≥ +0.50; IC/oracle ≥ 0.8× `LGBM_plus` (0.358); sign acc d6–10 ≥ 0.60; PostSw20 ≥ `LGBM_plus` (1.309) | lean **+0.175**; IC/oracle **0.259**; acc **0.667**; PostSw20 **1.069** (≥ Bayes/1.5 = 0.974) | lean +0.406; IC/oracle 0.100; acc 0.600; PostSw20 −0.136 | plain: **0.350**; ×truth: **0.764**; ×bayes: **0.512** | `LGBM_plus`: +0.639 / 0.447 / 0.800 / 1.309 (`LGBM_89D`: +0.040 / 0.281) | **FAIL** (2/4 parts) |
| **U2-oracle** (diag) | W3 (injected regime) | Diagnostic: isolates fusion head from G1 regime encoder | truth **0.768**; bayes **0.527** | truth 0.469; bayes 0.351 | truth **0.764**; bayes **0.512** | — | Fusion head matches L0 ridge |
| **U3** Cross-stock leader | W8 (`U3A` / `U3B` / `U3C`) | `U3C` > `LGBM_89D` (0.273); `U3B` > `LGBM_89D` & leader R² > 0; `U3A` > `LGBM_89D` | `U3A` **0.268**; `U3B` **0.102** (R² `0.032`); `U3C` **0.317** (R² `−0.234`) | `U3A` 0.251; `U3B` −0.026; `U3C` 0.117 | gather: **0.612 / 0.609 / 0.610** | `LGBM_89D`: 0.273 (`LGBM_plus`: 0.245) | **FAIL** (`C` PASS; `A`,`B` FAIL) |
| **U4** Null / Canary | W0 / W7v2 | ≥ 4/5 panels within ±2·SE | W0 **5/5** (IC `+0.0011`); W7v2 **5/5** (IC `+0.0027`) | W0 5/5 (`+0.0092`); W7v2 4/5 (`+0.0067`) | W0 `+0.0068`; W7v2 `+0.0009` | — | **PASS** |
| **U5** Intraday G3 | W9 (full) | Diagnostic / sentinel (≥ 0.9× `LGBM_89D`) | **0.888** | 0.676 | fb+G3: **0.753** | `LGBM_89D`: 0.741 | **PASS** |

**Selection (pre-declared rule: `n_checks_passed` desc, then median IC/oracle over U1–U3 desc):**
1. **`v031_A`** (frozen, `7d439c65c6276c59`): `n_checks_passed = 3`, `median_ratio_U1_U3 = 0.7775`.
2. **`v031_B`**: `n_checks_passed = 2`, `median_ratio_U1_U3 = 0.2710` (30 fusion epochs + EMA off overfits severely across U1, U2, U3, and U5).

---

## 2. Key Scientific Findings (What MSE Fixed vs What Remains Broken)

1. **Per-day MSE completely fixes the stock path (U1) and intraday path (U5):**
   - Replacing ListNet with per-day MSE on cross-sectionally z-scored labels lifts `v031_A` from E063's `0.43 / 0.53 / 0.54` to **`0.778 / 0.872 / 0.913`** on W1/W2/W4 (beating `LGBM_89D` on all three worlds and beating L0 ridge on nonlinear W2 and W4) and lifts W9 from `0.64` to **`0.888`** (beating `LGBM_89D` 0.741 and L0 ridge+G3 0.753 by +0.14).
   - Even `v02_baseline` with MSE reaches `0.757 / 0.821 / 0.869` on W1/W2/W4 — confirming that E062/E062D/E063 stock-path underperformance was entirely the ListNet loss defect.
2. **U2 (W3) failure is isolated to the G1 regime encoder, NOT FiLM/bilinear fusion:**
   - Under `U2oracle_truth` and `U2oracle_bayes`, `v031_A` achieves **`0.768`** and **`0.527`**, matching/exceeding the L0 ridge ceiling (`0.764` and `0.512`).
   - Without oracle regime injection (`U2`), `v031_A` drops to `0.259` (`lean_corr0 = +0.175`, vs `LGBM_plus` `0.447` / `+0.639`, and below even plain L0 ridge `0.350`). The architecture uses a regime vector optimally once given one, but fails to extract the regime from the raw G1 sequence.
3. **U3 (W8) failure is dual: compressor collapse + NN under-extraction of gather features:**
   - `U3C` (`0.317`) clears `LGBM_89D` (`0.273`), and turning gather off (`abl_gather_off`) collapses W8 to `0.048`, proving the direct cross-stock gather path carries essentially all of the W8 signal.
   - However, `U3C` (`0.317`) and `U3A` (`0.268`) still capture only ~half of the L0 ridge ceiling on the exact same gather features (`0.610–0.612`).
   - Meanwhile, the slot-competition compressor (`U3B = 0.102`, `leader_r2_c_t = 0.032`, `slot_entropy_stocks = 0.995`) fails to isolate leaders and adds zero over v0.2 mean-pooling (`abl_comp_v02 = 0.321` vs frozen `0.317`).

---

## 3. Full Ablation Table on Frozen `v031_A` (Including In-Situ `loss=listnet`)

All rows run on the frozen `v031_A` config (`6` fusion epochs, EMA `0.90`, `wd = 1e-4`), 5 tuning panels × 3 seeds (`360/360` fits). Values are median IC/oracle across panels (`n = 5` everywhere).

| Variant | Override vs Frozen `v031_A` | W1 (stock) | W2 (stock) | W4 (stock) | W3 IC/oracle | W3 lean L0 | W8 IC/oracle |
|---|---|---:|---:|---:|---:|---:|---:|
| **`frozen (v031_A)`** | MSE, filterbank, bilinear, gather, v0.3 slot comp, ctx_skip | **0.778** | **0.872** | **0.913** | 0.259 | +0.175 | 0.317 |
| **`abl_listnet_stock`** | `loss="listnet"` (stock-only) | **0.427** (−0.351) | **0.542** (−0.330) | **0.529** (−0.384) | — | — | — |
| **`abl_listnet`** | `loss="listnet"` (full model) | — | — | — | **0.080** (−0.179) | +0.067 | **0.173** (−0.144) |
| `abl_fb_off` | `filterbank="off"` | 0.751 | 0.844 | 0.856 | — | — | — |
| `abl_fb_hardrank` | `filterbank="hardrank"` | 0.756 | **0.882** | **0.921** | — | — | — |
| `abl_film` | `head="film"` (no bilinear) | — | — | — | **0.284** | +0.104 | 0.239 (−0.077) |
| `abl_gather_off` | `gather="off"` | — | — | — | **0.289** | +0.197 | **0.048** (−0.268) |
| `abl_comp_v02` | `compressor="v02"` (mean-pool) | — | — | — | 0.225 | +0.192 | **0.321** (+0.005) |
| `abl_skip_off` | `ctx_skip="off"` | — | — | — | 0.258 | **+0.309** | 0.262 |
| `v02_baseline` | `film` + `gather=off` + `fb=off` + `comp=v02` + `skip=off` (with MSE) | 0.757 | 0.821 | 0.869 | 0.228 | +0.237 | 0.082 |
| *Ref: `LGBM_89D`* | Same-panel GBDT | 0.715 | 0.858 | 0.793 | 0.281 | +0.040 | 0.273 |
| *Ref: `LGBM_plus`* | Same-panel GBDT + G1 rolling | 0.778 | 0.845 | 0.778 | **0.447** | **+0.639** | 0.245 |
| *Ref: L0 Ridge* | Closed-form ridge on same features | 0.818 | 0.851 | 0.804 | 0.350 (×truth 0.764) | — | **0.610** |

**Ablation takeaways:**
- **ListNet defect confirmed in situ:** switching only `loss` from `mse` to `listnet` drops IC/oracle by `−0.33` to `−0.38` on W1/W2/W4, `−0.18` on W3, and `−0.14` on W8 — reproducing E063 almost identically.
- **Filterbank:** adds `+0.026 / +0.029 / +0.057` on W1/W2/W4 vs `abl_fb_off`; `hardrank` is comparable or slightly better on W2/W4 (`0.882 / 0.921`).
- **Gather + Bilinear head:** gather is essential for W8 (`0.317 → 0.048` when off), and the bilinear head adds `+0.077` on W8 (`0.317` vs `0.239` for FiLM), though FiLM slightly edges bilinear on W3 (`0.284` vs `0.259`).
- **Slot-competition compressor:** adds zero over v0.2 mean-pooling on W8 (`0.317` vs `0.321`) and only `+0.034` on W3 (`0.259` vs `0.225`).

---

## 4. Slot & Compressor Diagnostics (W8)

| Check (Frozen `v031_A`) | IC/oracle | `leader_r2_c_t` | `leader_r2_c_tilde` | `static_partition_r2` | `assignment_turnover_l1` | `active_slot_perplexity` | `slot_entropy_stocks` | `tau` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `U3A` (gather only) | 0.268 | — | −0.233 | — | — | — | — | — |
| `U3B` (compressor only) | 0.102 | +0.032 | +0.032 | 0.703 | 0.061 | 7.69 / 8 | 0.995 | 0.432 |
| `U3C` (full) | 0.317 | −0.104 | −0.234 | 0.613 | 0.060 | 7.59 / 8 | 0.997 | 0.433 |

Slot entropy remains ~`0.996` (near-uniform across stocks) and `leader_r2` in `c_t` is near zero (`+0.032` in `U3B`, negative in `U3C`).

---

## 5. Provenance & Audit Trail

- **Code & tests:** `research_reframe/l7/adapt/v03/{model_v03.py,engine_v03.py,run_unit.py,analyze_unit.py}` (`28/28` unit tests pass, including L2-on-linear vs ridge within `0.05` of oracle on `W1 p0`).
- **Inputs:** Tuning panels `base_seed = 20261208` (`p0–p4`, seeds `101/202/303`) ONLY. Gate block `20281208` untouched. Zero real-market data accessed.
- **Compute:** `720` fits total (`360` in `v031` + `360` in `v031_ablation`), 3 single-process GPU workers on local RTX 4060 (`--max-vram-gib 1.6` / `1.5`, `OMP_NUM_THREADS=4`).
- **Artifacts:**
  - `research_reframe/l7/adapt/results/v031_unit/FROZEN_CONFIG.json`
  - `research_reframe/l7/adapt/results/v031_unit/v031/analysis_final.json`
  - `research_reframe/l7/adapt/results/v031_unit/v031_ablation/analysis.json`
- **Historical reports updated with E063b ListNet-confound note:**
  - `research_reframe/l7/adapt/results/stage0/REPORT_STAGE0.md` (E062)
  - `research_reframe/l7/adapt/results/diag/REPORT_STAGE0_DIAG.md` (E062D)
  - `research_reframe/l7/adapt/results/v03_unit/REPORT_V03_UNIT.md` (E063)
- **Next step:** **STOP** per v0.3 §8 (frozen v0.3.1 failed U2 and U3). Awaiting architect review.
