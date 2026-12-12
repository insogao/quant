# L7 HOP Phase 0 Report (E066 / I078–I079)

Date: 2026-12-10  
Spec: `D:\quant\research_reframe\l7_design\L7_HOP_SYNTHESIS_v0.2.md` (§2, Phase 0 only)  
Scaffold: `l7/adapt/v03/` (untouched) wrapped by `D:\quant\research_reframe\l7\hop\phase0.py`  
Config: Frozen `v031_A` (`hash = 7d439c65c6276c59`, `loss = z_mse`, `schedule = off`, 6 epochs, EMA 0.90)  
World & Seeds: `nullmarket/adapt_worlds_v2.py` W3, **tuning block `base_seed = 20261208` only** (5 panels × 3 seeds `101/202/303` = 225 fits; gate/exam blocks `20281208` / `20291210` untouched)

---

## 1. Pre-Declared §2 Conclusion Table (Filled In)

| Pre-Declared §2 Rule | Observed Result | Triggered? | Implication (per §2) |
|---|---|---|---|
| **Rule 1:** `P0-1` or `P0-2` brings U2 to `≥ LGBM_plus` (`0.4472`) | `P0-1` (`SKIP_DAYS=20/60`): `0.2424 / 0.2255` (FAIL — hurts). **`P0-2` (`train_days=1200`): `IC/oracle = 0.5961` (`lean = +0.7378`, `PostSw20 = 1.4315`, all 5 panels `0.573–0.860`)** vs `LGBM_plus` `0.4472` (`+0.6386`, `1.3093`). | **YES (`P0-2` only)** | E064 U2 failure was a **training-length / regime-count bottleneck** (185d ≈ 3–4 regime switches), not a window-length defect. **Downgrade H2b; deprioritize loop route (Q2).** |
| **Rule 2:** `P0-3 ≥` tree comparator | **H2a:** `P0-3 = 0.4869` (`lean +0.7397`, `PostSw20 1.3189`) vs `LGBM_plus = 0.4472` (`+0.6386`, `1.3093`). **H2b:** `P0-3 = 0.4221` (`lean +0.6261`, `PostSw20 1.0072`) vs `LGBM_ic = 0.3389` (`+0.5407`, `0.6963`) and `LGBM_plus = 0.2376`. | **YES (both H2a & H2b)** | **"NN cannot do `B→C`" is ruled out.** At the exact same `train_days=185`, NN with causal `B̂` beats the tree comparator in both worlds. On real data, the bottleneck is **where `B` comes from** → **prioritize I078a**. |
| **Rule 3:** `P0-4` or `P0-5` fixes `A→B` while `P0-1` and `P0-2` both fail | `P0-4` (`0.2513` H2a / `0.2524` H2b) and `P0-5` (`0.2536` H2a / `0.2585` H2b) give **zero `IC/oracle` gain** over `orig` (`0.2613` / `0.2697`), while `P0-2` already succeeded. | **NO** | Aux-head supervision (`B̂` or LUPI) does **not** fix `A→B` at `t=185`. |
| **Rule 4:** All fail | Both Rule 1 (`P0-2`) and Rule 2 (`P0-3`) triggered decisively. | **NO** | Phase 2 / H2b-heavy exploration is not warranted from Phase 0. |

**Bottom Line:** Stop after Phase 0 for architect review. Two pre-declared rules fired cleanly:
1. **Sample/regime-count bottleneck (`P0-2`):** At `train_days = 1200`, the unmodified E064 `v031_A` NN jumps from `0.2613 → 0.5961` `IC/oracle` (`lean_corr0 +0.1716 → +0.7378`, `PostSw20 1.0681 → 1.4315 > bayes 1.2339`), beating `LGBM_plus` (`0.4472`) across all 5 panels (`0.573–0.860`).
2. **`B→C` works (`P0-3`):** Feeding causal hand-made `B̂` into `c̃` at `train_days = 185` immediately beats the tree comparator in **both** `H2a` (`0.4869` vs `0.4472`) and `H2b` (`0.4221` vs `LGBM_ic 0.3389`, `LGBM_plus 0.2376`).
3. **Aux state heads (`P0-4`, `P0-5`) fail to move `IC/oracle`:** In `H2a`, the aux head learns the regime sign (`head_auroc = 0.855` / `0.854`), nudging `lean_corr0` slightly (`+0.172 → +0.218 / +0.276`), but `IC/oracle` stays flat (`0.251 / 0.254` vs `0.261`). In `H2b` (where `G1_0` is replaced by pure noise and the encoder has no lagged realized-IC feedback channel), `P0-4` and `P0-5` are at chance (`head_auroc = 0.454 / 0.479`, `probe_auroc = 0.429 / 0.422`).

---

## 2. Full Per-Arm Results (5 Panels Median, 3-Seed Rank Ensemble)

All values from `D:\quant\research_reframe\l7\hop\results\phase0\PHASE0_SUMMARY.json`.

### 2.1 H2a (W3 with `G1_0` intact)

| Arm | `train_days` | `IC/oracle` (med) | Per-Panel `IC/oracle` | `lean_corr0` | `lean_acc_6_10` | `PostSw20` | `Bayes PostSw20` | `probe_r2_truth` | `probe_auroc_truth` | `probe_r2_bayes` | `head_r2_truth` | `head_auroc_truth` |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `orig` (E064 repro, `SKIP=5`) | 185 | 0.2613 | `[0.138, 0.261, 0.401, 0.415, 0.217]` | +0.1716 | 0.6667 | 1.0681 | 1.4609 | 0.3794 | 0.9174 | 0.2814 | — | — |
| `p0_1_s20` (`SKIP=20`) | 185 | 0.2424 | `[0.085, 0.242, 0.424, 0.430, 0.242]` | +0.1368 | 0.6667 | 1.1915 | 1.4609 | 0.2444 | 0.8398 | 0.1733 | — | — |
| `p0_1_s60` (`SKIP=60`) | 185 | 0.2255 | `[0.070, 0.226, 0.430, 0.415, 0.207]` | +0.1302 | 0.6000 | 1.1754 | 1.4609 | -0.0399 | 0.8030 | -0.1842 | — | — |
| `p0_2_t500` (`train=500`) | 500 | 0.3516 | `[0.257, 0.492, 0.211, 0.352, 0.384]` | +0.4249 | 0.4118 | 0.4805 | 1.2646 | 0.5023 | 0.9344 | 0.3340 | — | — |
| **`p0_2_t1200` (`train=1200`)** | **1200** | **0.5961** | **`[0.774, 0.596, 0.596, 0.860, 0.573]`** | **+0.7378** | **0.6667** | **1.4315** | **1.2339** | **0.5467** | **0.9449** | **0.4488** | — | — |
| **`p0_3_bhat` (NN + `B̂` in `c̃`)** | **185** | **0.4869** | **`[0.214, 0.384, 0.546, 0.513, 0.487]`** | **+0.7397** | **0.6667** | **1.3189** | **1.4609** | **0.4929** | **0.9374** | **0.3745** | — | — |
| `p0_4_aux` (aux biased `B̂`) | 185 | 0.2513 | `[0.134, 0.251, 0.434, 0.410, 0.247]` | +0.2176 | 0.6667 | 1.1962 | 1.4609 | 0.3808 | 0.9144 | 0.2867 | -0.0088 | 0.8548 |
| `p0_5_lupi` (aux ex-post LUPI) | 185 | 0.2536 | `[0.158, 0.230, 0.429, 0.419, 0.254]` | +0.2757 | 0.6667 | 1.1762 | 1.4609 | 0.4036 | 0.9165 | 0.2862 | +0.0212 | 0.8536 |
| `lgbm_plus` (tree comparator) | 185 | 0.4472 | `[0.261, 0.447, 0.500, 0.460, 0.314]` | +0.6386 | 0.8000 | 1.3093 | 1.4609 | — | — | — | — | — |

### 2.2 H2b (W3 with `G1_0` replaced by N(0, 1) noise; `B̂` = lagged ≥ 6d rolling factor IC `{10, 20, 40}`)

| Arm | `train_days` | `IC/oracle` (med) | Per-Panel `IC/oracle` | `lean_corr0` | `lean_acc_6_10` | `PostSw20` | `Bayes PostSw20` | `probe_r2_truth` | `probe_auroc_truth` | `probe_r2_bayes` | `head_r2_truth` | `head_auroc_truth` |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `orig` (E064 config, no `G1_0`) | 185 | 0.2697 | `[0.130, 0.270, 0.407, 0.437, 0.223]` | +0.1499 | 0.6667 | 1.1112 | 1.4609 | -0.5716 | 0.4700 | -0.5979 | — | — |
| **`p0_3_bhat` (NN + lagged IC `B̂`)** | **185** | **0.4221** | **`[0.114, 0.378, 0.481, 0.459, 0.422]`** | **+0.6261** | **0.6667** | **1.0072** | **1.4609** | **-0.0815** | **0.7147** | **+0.0792** | — | — |
| `p0_4_aux` (aux sign of lagged IC) | 185 | 0.2524 | `[0.110, 0.250, 0.430, 0.404, 0.252]` | +0.1598 | 0.6667 | 1.1960 | 1.4609 | -0.5964 | 0.4287 | -0.5947 | -0.0198 | 0.4536 |
| `p0_5_lupi` (aux ex-post LUPI) | 185 | 0.2585 | `[0.110, 0.259, 0.438, 0.428, 0.253]` | +0.1691 | 0.6667 | 1.2244 | 1.4609 | -0.5086 | 0.4221 | -0.4912 | -0.0133 | 0.4791 |
| `lgbm_plus` (no `G1_0`) | 185 | 0.2376 | `[0.088, 0.273, 0.321, 0.238, 0.032]` | -0.1139 | 0.3333 | 0.5352 | 1.4609 | — | — | — | — | — |
| `lgbm_ic` (LGBM + factor-IC grid) | 185 | 0.3389 | `[0.151, 0.517, 0.367, 0.339, 0.338]` | +0.5407 | 0.2667 | 0.6963 | 1.4609 | — | — | — | — | — |

---

## 3. Verification, Reproduction & Resource Profile

### 3.1 E064 U2 Reproduction Check (`--mode repro`, all switches off)
- `H2a:orig`: `IC/oracle = 0.2613` (E064: `0.259`), `lean_corr0 = +0.1716` (E064: `+0.175`), `lean_acc_6_10 = 0.6667` (E064: `0.667`), `PostSw20 = 1.0681` (E064: `1.069`).
- `H2a:lgbm_plus`: `IC/oracle = 0.4472` (E064: `0.447`), `lean_corr0 = +0.6386` (E064: `+0.639`), `PostSw20 = 1.3093` (E064: `1.309`).
- **PASS** — reproduces E064 U2 within seed/environment precision with `l7/adapt/v03/` untouched.

### 3.2 Unit Tests (`D:\quant\research_reframe\l7\hop\test_phase0.py`)
- **`8/8 passed`** in `8.38s`:
  - Tuning-block seed guard (`20281208` / `20291210` rejected).
  - No audit/regime fields in model inputs.
  - `H2b` shortcut removal (`G1_0` uncorrelated with true regime).
  - Append-invariance of inputs and `B̂` (both `H2a` and `H2b`: appending future days leaves all `≤ t` values bit-identical).
  - Strict ≥ 6-day purge of realized factor-IC features (`B̂` at day `t` unaffected by returns/labels after `t-6`).
  - Strict LUPI purge across `t_split` (every training day with `B_end_idx ≥ t_split` masked out; future regime perturbations after `t_split` do not change any kept LUPI label).

### 3.3 Local RTX 4060 Profile Gate (`PHASE0_PROFILE.json`, single process, VRAM ≤ 5 GB)
- `base_t185_s5`: `60.49s`, peak VRAM alloc `0.574 GiB` / reserved `0.900 GiB`, RSS `1.84 GiB` — **PASS**.
- `heavy_t1200_s5`: `365.47s`, peak VRAM alloc `1.367 GiB` / reserved `1.873 GiB`, RSS `1.88 GiB` — **PASS** (`1.873 GiB ≤ 5 GB`).
- `skip_t185_s60`: `73.62s`, peak VRAM alloc `0.579 GiB` / reserved `0.883 GiB`, RSS `1.88 GiB` — **PASS**.

---

## 4. Diagnostic Notes for Architect Review
1. **Why `P0-2 (t=1200)` works so well:** In W3 with `t=185`, a panel has only ~3–4 regime transitions in train, so the FiLM/bilinear fusion head cannot reliably separate the regime-interacting signal from noise; with `t=1200` (~20+ regime transitions), `c_t` already recovers `B` (`probe_r2_truth = 0.547`, `probe_auroc = 0.945`) and the fusion head learns `B→C` cleanly (`IC/oracle = 0.596`, `PostSw20 = 1.432`).
2. **Why `P0-3` beats trees on both H2a and H2b:** Given explicit causal `B̂` in `c̃`, the NN's bilinear/FiLM interaction immediately leverages `B̂` without needing 1,200 days to discover it from raw `G1` (`0.487` vs `0.447` on H2a; `0.422` vs `0.339` on H2b).
3. **Why `P0-4` / `P0-5` fail in H2b (and stay flat in H2a):** In `H2b`, removing `G1_0` leaves no macro shortcut; the encoder does not receive realized factor-IC history, so supervising an aux head on `B̂` or LUPI has no informative input to map from (`AUROC ≈ 0.45–0.48`). In `H2a`, `c_t` already encodes `G1_0` (`probe_auroc = 0.917` even in `orig`), so adding an aux head on `c_t` does not cure the 185-day fusion sample-size bottleneck.
4. **Status:** **STOPPED after Phase 0** per spec. No Phase 1 code or worlds (`hop_worlds.py`) started. No git commit.
