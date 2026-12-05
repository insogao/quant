# L7 Module X Amendment v1.1 — Independent Critical Review (Gemini, 2026-12-03)

**Scope reviewed:** `D:\quant\research_reframe\l7_design\L7_X_AMENDMENT_v1.1.md`, audited against `L7_SYNTHESIS_v1.0.md` (Rulings 4, 7, 8), `l7/x/REPORT.md`, `l7/x/{config,data,models,positive_controls,train_engine,runner,eval_stack}.py`, `l7/x/results/{profile,controls}_summary.json`, `research_log/attempts.jsonl`, `l5/e0/REPORT.md`, `l7/t/REPORT.md`, and `l7/p/results/step2_summary.json`. Read-only empirical checks were run strictly on training data `<= 2023-12-31` (asserted in code; zero reads `>= 2025-01-01` or `>= 2026-10-01`) and synthetic GPU micro-benchmarks on the host RTX 4060 Laptop GPU.

## Overall Rating: **MAJOR REVISION**

Amending Module X after a synthetic positive-control failure — with **zero** real validation folds executed — is scientifically legitimate, not p-hacking. However, `L7_X_AMENDMENT_v1.1.md` cannot be executed as written because of four blocking design flaws:
1. **Internal contradiction between the synthetic gate/PC-(b) and `G2-graph`:** a random-leader rule cannot be detected by a top-20 graph model, while a graph-edge rule cannot be detected by `G2-full`.
2. **Input-parity confound in the proposed Primary (`G2-graph - G1`):** `G2-graph` injects a new 60-day historical correlation graph that `G1` never sees, confounding *graph information* with *neural attention*.
3. **Confounded and mispositioned LightGBM graph-feature control:** uncentered neighbour means inject a toxic day-level market-regime confound (which already degraded LightGBM by `-0.0055` in L5-E0 and `-0.0081` in L7-P) and are heavily collinear with own `ret20`/`POS` (`r = 0.70–0.80`) and SW-L1 industry (`r = 0.60`). Once cross-sectionally centered/residualized and nested against SW-L1 means, **tabular LightGBM should be Primary / Stage 1** (5 min CPU on champion `C1_POS`), not a descriptive afterthought.
4. **Holm `m = 3` conditional-switching loopholes & `14.7×` industry-edge blowup:** v1.1 leaves primary assignment ambiguous if only `G2-full` passes or if Step 5 falls back to LightGBM, and adds `1.57M` all-pairs SW-L1 industry edges per day that are redundant with `DeepSetsContext`.

---

## 1. Key Audits & Empirical Verifications

### 1.1 Governance Audit (`attempts.jsonl`, `trial_family == "l7_x"`)
- **Verified zero real-fold execution:** `attempts.jsonl` (6,028 lines total) contains **exactly 55 records** with `trial_family == "l7_x"` (`lines 5611–5792`):
  - `1` `governance_override` (`line 5611`, `status="registered"`),
  - `24` `control_pc_a` (`4 models × 3 seeds × started/completed`, Fold 2025 only),
  - `24` `control_pc_b` (`4 models × 3 seeds × started/completed`, Fold 2025 only),
  - `6` `control_negctrl` (`G2 × 3 seeds × started/completed`, Fold 2025 only).
- **Zero** `main_train`, `main_ensemble`, `crossfit_g2`, or `crossfit_stack_lgbm` records exist; `l7/x/results/predictions/` does not exist. Halting on `pipeline_valid == False` (`runner.py:229-232`) worked as designed.

### 1.2 Co-Movement Graph Structure & Feature-Confound Audit (`2023-12-29`, strictly `<= 2023-12-31` training data)
Computed causally over `[t-60, t-1]` on contemporaneous quality stocks (`bars >= 200 & amount > 0`, `N = 5,328`, `N_ok = 5,287` with `>= 45` valid days; 41 quality stocks had `< 45` valid days, `min = 0`):

| Graph / Feature Property | Raw 60d Return Corr (`top-20`) | Market-Demeaned 60d Corr (`top-20`) | Takeaway |
|---|---:|---:|---|
| Directed co-movement edges (`N × 20`) | `106,560` | `106,560` | Compact (`~456 MB/fold` as `int16` + `fp16`) |
| Directed SW-L1 industry edges (`Σ n_g(n_g-1)`) | **`1,566,498` (`14.7×`)** | **`1,566,498` (`14.7×`)** | Largest SW-L1 = `564` stocks; all-pairs edges blow up sparse attention |
| Same-SW-L1 edge fraction | `40.5%` | `41.0%` | ~9× random chance across 31 industries |
| Same-`size_group` edge fraction | `50.6%` | `49.2%` | Strong size/liquidity clustering |
| In-degree hubness (p90 / p99 / max / zero-deg) | `46 / 107 / 234 / 70` | **`42 / 83 / 127 / 27`** | Raw corr creates severe `sg0` hubs (`34/50` top hubs); market-demeaning cuts max hubness ~46% |
| `corr(nb_ret1, own_ret1)` / `corr(nb_ret1, sw_ret1)` | `+0.483` / **`+0.599`** | `+0.489` / `+0.593` | `R²(nb ~ own + sw) = 0.438` (`56%` distinct) |
| `corr(nb_ret5, own_ret5)` / `corr(nb_ret5, sw_ret5)` | **`+0.661`** / `+0.429` | — | `R²(nb ~ own + sw) = 0.488` |
| `corr(nb_ret20, own_ret20)` / `corr(nb_ret20, sw_ret20)` | **`+0.773`** / `+0.215` | `+0.769` / `+0.226` | Mechanical `[t-60, t-1]` window overlap (`R² = 0.600`) |
| `corr(nb_pos_ma_60, own_pos_ma_60)` | **`+0.795`** | — | Highest own-feature confound (`R² = 0.633`) |
| `corr(nb_pos_ma_250, own_pos_ma_250)` | **`+0.746`** | — | `R² = 0.560` |
| `corr(nb_pos_range_20, own)` / `corr(..., sw_mean)` | `+0.638` / **`+0.630`** | — | `R² = 0.545` |

**Diagnosis:** There is genuine cross-industry co-movement variance (`37–56%` unexplained by `own + SW-L1`), **but** naive neighbour averages are heavily confounded with own recent trajectory (`r = 0.66–0.80`), SW-L1 industry (`r = 0.50–0.63`), and the uncentered daily market mean.

### 1.3 Full Self-Attention Feasibility Benchmark (`RTX 4060 Laptop GPU`, `7.996 GiB` VRAM, SM 8.9, PyTorch `2.11.0+cu128` Windows)
Note that actual cross-section size reaches **`N = 5,328`** by late 2023 (not `4,500`). Empirical forward+backward benchmarks (`bf16`, `H = 4`, `dh = 16` [`d_model = 64`], `dropout_p = 0.15`, boolean key padding mask `[B, 1, 1, N]`):

| Kernel / Mode | Config | Latency (fwd+bwd) | Peak Alloc | Peak Reserved | Feasibility |
|---|---|---:|---:|---:|---|
| `FLASH_ATTENTION` | `B=1, N=4500` | — | — | — | **UNAVAILABLE** (`Torch not compiled with flash attention` on Windows) |
| `EFFICIENT_ATTENTION` (`MEM_EFF`, default) | `B=1, N=4800, 1L` | `7.08 ms/day` | `0.009 GiB` | `0.025 GiB` | **FEASIBLE** |
| `EFFICIENT_ATTENTION` (`MEM_EFF`) | `B=1, N=5350, 2L` | `18.88 ms/day` | `0.012 GiB` | `0.027 GiB` | **FEASIBLE** (~8–10 s/epoch; well under `7.0 GiB` with `GPUFoldCache`) |
| `CUDNN_ATTENTION` | `B=1, N=5350, 2L` | `12.61 ms/day` | `0.010 GiB` | `0.027 GiB` | **FEASIBLE** (first-call JIT ~0.6s, then fastest) |
| `MATH` fallback (DANGER) | `B=1, N=4800–5200, 1L` | `44–86 ms/day` | **`1.40–1.64 GiB`** | **`1.66 GiB`** | **OOM TRAP** (2L + `GPUFoldCache` 1.9G + trunk/AdamW breaches `7.0 GiB`, instant OOM at `B=4`) |
| Sparse `top-20` gather (`G2-graph`) | `B=1, N=5350, 1L` | `1.49 ms/day` | `0.064 GiB` | `0.076 GiB` | **FAST & LOW VRAM** (provided all-pairs industry edges are NOT materialized) |

**Verdict on feasibility:** `G2-full` **is feasible** on the 8 GB RTX 4060 **only if** code explicitly restricts SDPA to `MEM_EFF` / `CUDNN` (forbidding `MATH` fallback), uses `bf16` + `B = 1` day/batch (`grad_accum_steps = 8` for effective batch = 8 days), and never constructs a dense `[B, H, N, N]` float attention bias. The real risk for `G2-full` is **statistical learnability** (softmax over `5,350` keys starts at entropy `8.58` nats on `425` training days), not VRAM.

### 1.4 Combined L7 Holm `m = 3` Family Status
Per `L7_SYNTHESIS_v1.0.md:21` (Ruling 7), one combined Holm family `m = 3` covers `{T, X, P}` on `ex_open_limit`:
- **Module T (`l7_t`):** Completed (`l7/t/REPORT.md:6,114`), `ΔSharpe = -0.0018`, raw two-sided **`p = 0.9863`** (null).
- **Module P (`l7_p2`):** Completed (`l7/p/results/step2_summary.json`), `(C1_POS+MKT6+PATMOM) - (C1_POS+MKT6)`, `ΔIC = -0.00140`, `t = -0.52`, raw two-sided **`p = 0.6041`** (null). Note also `C1_POS+MKT6` dropped from `0.11179` to `0.10366` (`-0.00813`).
- **Module X (`l7_x`):** Unrun (`0` real folds). Because both T and P have `p > 0.60`, the single pre-registered Module X primary must achieve **`p_raw < 0.05 / 3 = 0.01667` (`|t| > 2.394`)** to pass Holm `m = 3` at `α = 0.05`.

---

## 2. Findings Table

| # | Severity | Topic | Finding | Evidence (`file:line`) | Required Change |
|---|---|---|---|---|---|
| **F1** | **Critical** | Synthetic Gate & PC-(b) Contradiction | **One shared random-leader rule cannot validate both `G2-graph` and `G2-full`, and `val_corr >= 0.5` is too loose for a noiseless oracle (`1.0`).** `G2-graph` restricts attention strictly to top-20 co-movement neighbours (`~0.38%` of `N = 5,328` stocks), so a random-leader rule (`leaders assigned at random, independent of all features`) gives `G2-graph` `IC ≈ 0` by construction. Conversely, on a graph-edge rule, `G2-full` lacks the 60-day correlation graph and scores `≈ 0`. Moreover, `val_corr >= 0.5` has no specified metric (`Spearman` vs `Pearson`), no real-scale requirement (`N ≈ 5,300, F = 89, D_tr = 425` vs toy `N = 256`), and no margin over `G1-graph` (uniform neighbour average can easily clear `0.5` noiseless without attention selectivity). | `L7_X_AMENDMENT_v1.1.md:14-17`; `l7/x/REPORT.md:88-91`; `l7/x/positive_controls.py:123-210` | Define **architecture-matched synthetic gates** at real Fold-2025 scale (`N ≈ 5,300, F = 89, D_tr = 425`):<br>• **For `G2-graph`:** graph-selective rule (only the top-volume / positive-shock subset of each stock's top-20 neighbours drives the label, orthogonal to `x_i`) requiring noiseless `val_IC >= 0.70`, `G0 |IC| < 0.03`, and **`G2-graph - G1-graph >= 0.25`**; then noisy PC-(b) (oracle IC `~0.30`) requiring `G2-graph - G1-graph > 0, t > 3`.<br>• **For `G2-full`:** feature-addressed global-leader rule with orthogonalized `s_j ⊥ (q_i, k_j)` so `G0 |IC| < 0.03`, requiring noiseless `val_IC >= 0.70` and noisy PC-(b) `G2-full - G1b > 0, t > 3`. |
| **F2** | **Critical** | Input-Parity Confound in Primary | **`G2-graph - G1` confounds new relational data with neural attention.** In `L7_SYNTHESIS_v1.0.md` Ruling 4, `G2` and `G1` took identical inputs. In v1.1, `G2-graph` receives the trailing 60-day return-correlation graph while `G1` does not. A positive `G2-graph - G1` cannot distinguish "60-day neighbour averages help" from "attention beats pooling." Worse, beating neural `G1` does not imply beating champion LightGBM `C1_POS` (`0.11179`). | `L7_X_AMENDMENT_v1.1.md:16,20`; `L7_SYNTHESIS_v1.0.md:18`; `l7/x/models.py:335-388` | Add parameter-matched **`G1-graph`** (DeepSets/correlation-weighted mean+std pooling over the exact same top-20 graph, zero Q-K attention). Decompose neural gains as `(G1-graph - G1)` (graph value) + `(G2-graph - G1-graph)` (attention value). Even better: elevate the fixed tabular LightGBM graph test to **Module X Primary** (see F3). |
| **F3** | **High** | LightGBM Baseline Confounds & Primary Role | **Graph-feature LightGBM is confounded by market regime, SW-L1 industry, and own-feature overlap, and should be Primary / Stage 1 instead of descriptive.** Empirically on `2023-12-29`, raw neighbour means correlate `+0.77` with own `ret20`, `+0.80` with own `pos_ma_60`, `+0.60` with `sw_ret1`, and inject uncentered daily market averages into `C1_POS` (which has zero market features; raw market features degraded LightGBM by `-0.0055` in `L5-E0 C1` and `-0.0081` in `L7-P MKT6`). Meanwhile, 18 raw features (`3 rets + 15 POS`) invite collinear dilution. Testing a clean tabular graph feature set on `C1_POS` takes ~5 min CPU and directly tests I012 on the production baseline. | `L7_X_AMENDMENT_v1.1.md:21-22`; `l5/e0/REPORT.md:13`; `l7/p/results/step2_summary.json`; `l5/img/stage_a_pos.py:61-68`; §1.2 above | Promote tabular LightGBM to **Stage 1 / Primary** in the L7 Holm `m = 3` family: **`(C1_POS + GRAPH_CS) - C1_POS`** on `ex_open_limit`, with a **nested SW-L1 control** `C1_POS + IND_CS` (same variables aggregated over SW-L1) to isolate co-movement beyond industry. Replace raw 18 neighbour means with a compact pre-declared set of **8 cross-sectionally centered/residualized features** (e.g., within-day centered corr-weighted neighbour mean of `ret1, ret5, ret20, pos_ma_60, pos_high_250` plus lead-lag spreads `own - nb` for `ret1, ret5, pos_ma_20`). |
| **F4** | **High** | Multiple Testing & Forking-Path Loopholes | **Conditional primary switching across neural/fallback paths threatens Holm `m = 3` integrity.** Zero real folds ran (`attempts.jsonl:5611-5792`), so one pre-registered replacement of the X slot preserves `m = 3`. However, v1.1 leaves two loopholes: (a) if `G2-full` passes the synthetic gate while `G2-graph` fails, primary assignment is undefined; (b) Step 5 runs LightGBM as the "last test" if neural fails, without stating whether it inherits the `m = 3` slot or adds a 4th test — while Step 4 ALSO runs LightGBM descriptively if neural passes (creating post-hoc promotion temptation). Separately, `attempts.jsonl` has reached `6,028` lines (including `328` `l7_p2` runs) on the same 672-day validation panel. | `L7_X_AMENDMENT_v1.1.md:19-22`; `L7_SYNTHESIS_v1.0.md:21`; `attempts.jsonl:5611-6028`; `l7/t/REPORT.md:6`; `l7/p/results/step2_summary.json` | Freeze **exactly ONE** Module X primary in the L7 Holm `m = 3` family (pre-declared required threshold `p_raw < 0.01667`, `|t| > 2.394`) with **zero real-fold branching**: either (Recommended) `C1_POS + GRAPH_CS - C1_POS` unconditionally as Primary (and GPU `G2-graph` / `G2-full` strictly Secondary/Descriptive), OR a deterministic synthetic-only decision tree specifying the exact single primary for all 4 pass/fail outcomes of `(G2-graph, G2-full)`. Log cumulative validation-panel fit count and require one-shot 2025+ test-year verification before adoption. |
| **F5** | **High** | Graph Construction Hygiene & `14.7×` Industry-Edge Blowup | **All-pairs industry edges explode graph size `14.7×`, and causal graph edge cases are unspecified.** On `2023-12-29`, directed SW-L1 edges = `1,566,498` (max industry = `564` stocks) vs `106,560` top-20 edges, while `DeepSetsContext` (`models.py:90-175`) already pools SW-L1 mean+std and `40.5%` of top-20 edges are already same-SW-L1. Additionally, v1.1 does not specify: (i) market-demeaning of returns before correlation (raw corr causes `234`-in-degree `sg0` hubs vs `127` demeaned), (ii) minimum pairwise overlap (`41` stocks had `< 45` valid days, `min = 0`; never zero-fill halts/suspect actions), (iii) node universe = day-`t` quality stocks (never `eligible`), or (iv) early-2020 60-day warm-up for Fold 2023. | `L7_X_AMENDMENT_v1.1.md:16`; `l7/x/models.py:90-175`; `l7/x/data.py:7-8,375`; `dataset.py:77`; §1.2 above | Build the causal graph from **market-demeaned, corporate-action-adjusted, non-suspect `ret1`** strictly over `[t-60, t-1]` (warmed up from `daily_ext_2011_2019.parquet` for early 2020), restricted to day-`t` quality stocks, requiring **`>= 40` common valid days** (never zero-fill halts; isolated nodes get masked zero neighbour context). **Drop all-pairs SW-L1 edges**; retain SW-L1 in shared `DeepSetsContext` and pass a binary `same_sw_l1` edge attribute on the top-20 co-movement edges (`int16` indices + `float16` correlations). Add a causality unit test shifting day-`t` returns and asserting graph invariance. |
| **F6** | **Medium** | GPU Feasibility & Silent `MATH` Fallback Trap | **`G2-full` fits in 8 GB VRAM ONLY with explicit fused-SDPA guards; `N` is up to `5,328`, not `4,500`.** On the host RTX 4060 Laptop (PyTorch `2.11.0+cu128` Windows), `FLASH_ATTENTION` is not compiled, but `MEM_EFF` (`18.9 ms/day`, `0.012 GiB` alloc for 2L at `N=5,350`) and `CUDNN` (`12.6 ms/day`, `0.010 GiB`) work cleanly with `bf16` + bool mask + dropout. However, any silent fallback to `MATH` allocates `1.40–1.64 GiB/layer` and will breach the `7.0 GiB` cap (`config.py:93`) alongside `GPUFoldCache` (`~1.9 GiB`). | `L7_X_AMENDMENT_v1.1.md:15`; `l7/x/config.py:61,93`; `l7/x/models.py:265-268`; `l7/x/train_engine.py:86-110`; §1.3 above | Wrap `G2-full` SDPA in `torch.nn.attention.sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION])` (explicitly forbidding `MATH`), enforce `DAYS_PER_BATCH = 1` + `GRAD_ACCUM_STEPS = 8` (matching effective batch = 8 days), use `bf16`, forbid dense `[B, H, N, N]` float attention bias, and run the 10-step profile gate (`VRAM <= 7.0 GiB`, `RSS <= 5.0 GiB`, runtime `<= 12h`) before full runs. |
| **F7** | **Medium** | Missing NegCtrl Pass/Fail Criterion | **NegCtrl specifies 5 shuffles but drops the pass/fail rule.** `REPORT.md:93-96` proved the prior `t = -3.21` failure was a single-permutation × scale-invariant Spearman rank artifact on `pred_std = 0.0015` flat noise (`ES MSE = 0.08337 ≈ 1/12`, zero leakage). Simply "reporting the distribution" across 5 shuffles removes an objective leakage gate. | `L7_X_AMENDMENT_v1.1.md:18`; `l7/x/REPORT.md:93-96`; `l7/x/positive_controls.py:346-403,421` | Freeze explicit NegCtrl pass criteria across 5 independent within-day shuffles (1 seed/shuffle = 5 fits): (i) `|mean(IC_1..5)| < 2 * SE_shuffles` (two-sided `p > 0.05` across shuffles), (ii) mean internal ES MSE in `[0.0825, 0.0845]` (`≈ 1/12`), and (iii) existing `test_module_x.py` leakage/isolation unit tests `100%` passing. |

---

## 3. Minimal Revised Plan (Amendment v1.2)

### Step 0 — Causal Co-Movement Graph Builder & Unit Tests (CPU/GPU, ~10 min, no labels)
- Construct strictly causal trailing 60-day `[t-60, t-1]` **market-demeaned** adjusted `ret1` top-`k` (`k = 20`) neighbour graph over contemporaneous quality stocks (`bars >= 200 & amount > 0`, `>= 40` common valid days, no zero-filling, early-2020 warm-up from `daily_ext_2011_2019.parquet`). Store per fold as `int16` local indices + `float16` correlations + `uint8` `same_sw_l1` indicator (`~500 MB/fold`).
- **Unit tests:** strict `date <= 2024-12-31`, day-`t` return perturbation leaves day-`t` graph bit-identical, suspended/short-overlap stocks excluded without NaN/Inf propagation, NULL `sw_l1` never matched as `same_sw_l1`.

### Step 1 — Primary Confirmatory Test of I012: Tabular Graph-Feature LightGBM (CPU, ~10 min)
- **Why Primary:** Tests I012 directly on champion `C1_POS` (`0.11179`), zero neural optimization risk, avoids `G2-graph - G1` input-parity confound, and cleanly occupies the **sole remaining slot** in the combined L7 Holm `m = 3` family `{T, X, P}` (`p_raw < 0.01667` required at `α = 0.05`, TOST bound `0.004`).
- **Compact pre-declared feature set `GRAPH_CS` (8 features, all cross-sectionally centered within day to eliminate the toxic market-regime confound):**
  - 5 correlation-weighted top-20 neighbour means, cross-sectionally demeaned within day `t`: `nb_cs_ret1`, `nb_cs_ret5`, `nb_cs_ret20`, `nb_cs_pos_ma_60`, `nb_cs_pos_high_250`.
  - 3 peer lead-lag residuals (stock minus its correlation-weighted top-20 neighbour mean): `ll_ret1 = ret1 - nb_ret1`, `ll_ret5 = ret5 - nb_ret5`, `ll_pos_ma_20 = pos_ma_20 - nb_pos_ma_20`.
- **Arms (exact `C1_POS` 3-fold 2023/2024/2025 LightGBM protocol, 4-point grid, native NaN for new cols):**
  1. `C1_POS` (89 features; must reproduce `0.11179` to `0.0` diff).
  2. `C1_POS + IND_CS` (97 features; exact same 8 transformations computed over PIT SW-L1 peers — **nested industry control**).
  3. `C1_POS + GRAPH_CS` (97 features — **Primary vs `C1_POS`** on `ex_open_limit`; also report `(C1_POS + GRAPH_CS) - (C1_POS + IND_CS)` to verify gain is beyond SW-L1 industry).
  4. `C1_POS + IND_CS + GRAPH_CS` (105 features — descriptive incremental check).
- **NegCtrl:** 5 independent within-day shuffles on Fold 2025 `C1_POS + GRAPH_CS` (fast on CPU).

### Step 2 — Secondary / Architecture Test: Neural Graph & Full Attention (GPU, strictly gated)
Run GPU models as **secondary (non-primary)** architecture experiments to test whether nonlinear learned cross-stock attention adds alpha beyond `G1-graph` and `C1_POS + GRAPH_CS`:
- **Profile gate first:** Verify `VRAM <= 7.0 GiB`, `RSS <= 5.0 GiB`, runtime `<= 12h`. For `G2-full`, hard-assert `sdpa_kernel([EFFICIENT_ATTENTION, CUDNN_ATTENTION])`, `B = 1`, `grad_accum = 8`, `bf16`. For `G2-graph`, use sparse top-20 gather (`same_sw_l1` as edge feature; no all-pairs industry edges).
- **Architecture-specific synthetic gates (Fold 2025 real `N ≈ 5,300, F = 89, D_tr = 425`, no real labels):**
  - `G2-graph`: noiseless graph-selective leader rule (`val_IC >= 0.70`, `G0 |IC| < 0.03`, `G2-graph - G1-graph >= 0.25`) + noisy PC-(b) (`G2-graph - G1-graph > 0, t > 3`).
  - `G2-full`: noiseless feature-addressed orthogonalized leader rule (`val_IC >= 0.70`, `G0 |IC| < 0.03`) + noisy PC-(b) (`G2-full - G1b > 0, t > 3`).
  - `NegCtrl`: 5 independent within-day shuffles passing F7's criterion.
- **Real 3-fold ladder (only for candidates passing their own gates):** `G1` → **`G1-graph`** (parameter-matched top-20 DeepSets pool) → `G2-graph` (and `G2-full` if it passed). Primary neural decomposition: `G2-graph - G1-graph` (attention value) and `G1-graph - G1` (graph value). Stack with `C1_POS + GRAPH_CS` (4-block cross-fit) only if the neural candidate beats `G1-graph` (`t > 2`).
- **Hard stop rule:** No further Module X amendment. If Step 1 is TOST-equivalent (`|Δ| < 0.004`) and no neural candidate clears its synthetic gate or beats `G1-graph`, close Module X / I012 permanently.
