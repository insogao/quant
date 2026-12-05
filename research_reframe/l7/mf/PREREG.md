# L7 S5 Module MF (I029; queued as E028) Pre-Registration — Minute Cross-Stock Feedforward Network (`l7/mf`)

- **Date:** 2026-12-04
- **Design Source:** [`L7_MIN_SYNTHESIS_v0.2.md`](file:///D:/quant/research_reframe/l7_design/L7_MIN_SYNTHESIS_v0.2.md) + Amendment v0.2a (exact implementation).
- **Idea ID:** `I029` · **Trial Family:** `l7_mf` · **Queued Exp ID:** `E028` (logged to next collision-free ID in `experiments.csv`).
- **Status:** **Descriptive / Candidate-Only on 2022–2024** (strictly `<= 2024-12-31` asserted on every load; never touches `>= 2025-01-01` or `>= 2026-10-01`).

## 1. Shared Minute-Data & Universe Rules (Blocking + Unit-Tested)
- **Bars:** 241 one-minute bars/day, right-labelled, unadjusted (`09:30` auction bar = input only, never inside a target; `14:57..15:00` closing-auction bars = input only, never inside a target — Amendment v0.2a #5).
- **5-minute buckets:** Morning `(09:31..09:35] = b 0 .. (11:26..11:30] = b 23`; lunch `11:31..13:00` has zero bars; afternoon `(13:01..13:05] = b 24 .. (14:56..15:00] = b 47`. All horizons count **trading minutes**.
- **Universe:** Exclude B-shares (`2xxxxx.XSHE`, `9xxxxx.XSHG`). Keep BSE in primary and report **ex-BSE** alongside. Leaders ranked by trailing 20-day amount strictly `<= d-1`.
- **PIT `sw_l1` Crosswalk (Amendment v0.2a #3):** Deterministic 28-bucket canonical Shenwan L1 mapping reconciling the `2021-07-30` (`28 → 31`) code transition (`740000/750000 → 210000`, `760000 → 410000`, `770000 → 360000`, legacy pre-2014 codes mapped to 2014 successors). Asserted populated both before and after `2021-07-30` in `test_mf.py`.
- **Monthly Causal Correlation Clusters (`k = 30`):** Trailing 250 trading days, warm-started from `daily_ext_2011_2019.parquet` (`2018-10..2019-12`) so Jan 2020 has full 250-day history. Enters strictly as own-cluster features (never as cluster one-hot).
- **Limit & Tradeability:** Limit-up leaders stay **in** the input vectors. Rows whose entry bar `τ+1` is limit-locked (`high == low` at upper/lower limit) or has `volume == 0` are tradeability-masked (excluded from primary IC and counted); rows are never dropped based on `τ+2..τ+6` status.

## 2. Decision Times, Target & Factorized Storage
- **Decision times (`6/day`):** `τ ∈ {10:00, 10:30, 11:00, 13:30, 14:00, 14:30}` (`11:30` dropped so `h = 30m` never crosses lunch).
- **Target (`MSE` loss):** `y_raw = VWAP(τ+1..τ+6, ex 14:57..15:00) / VWAP(τ+1) - 1` (skips bar `τ`, controlling for stale prices — Opus B4), residualised by same-`(day, τ)` EW mean over tradeable rows and rank-gaussianised across the cross-section at each `(day, τ)`.
- **Factorized Storage (`engineering_v2` memmap layout):**
  - Per-row arrays (`float16` features, `float32` targets, `int32/int8` indices): `F_own` (12 trailing 5m returns + 12 missing masks, same-`τ` 20d volume z + mask, factor-adjusted open gap + mask, return since open + mask, minutes since last trade, illiquidity flag = 32 dims), `D_desc` (14 dims), `F_lat` (12 dims: causal 20d 5m OLS betas to market & own `sw_l1` at lags 1–3 + predicted latency responses), `F_cl` (16 dims: own corr-cluster leader/rest `{1,3,6,12} × {pos, neg}`).
  - Group table `G_(day,τ)` stored once and kept resident on GPU: `G_mkt` (`8`), `G_sw` (`28 × 16`: leader/rest `{1,3,6,12} × {pos, neg}`), `G_liqq` (`5 × 8`), `G_placebo` (`28 × 16`, liquidity-matched random leaders).
  - Cross-stock compression (Amendment v0.2a #1): all-group vector compressed to **`<= 20` dims via PCA fitted strictly on each fold's training `(day, τ)` rows only**; bilinear interaction `d_i^T (U V^T) g_τ` constrained to **low rank `r = 4`**; cross-stock pathway parameter count explicitly reported.
  - Training subsample: deterministic stratified subsampling by `(day × liquidity quintile)` to `<= 8M` training rows per fold.

## 3. Control Ladder (Matched within `±10%` Total Parameters by Width)
| Rung | Inputs |
|---|---|
| `MF-own` | `F_own` + `D_desc` + `G_mkt` |
| `MF-lat` | `MF-own` + `F_lat` (stock's own lagged response to market & own group; zero other-group inputs; Amendment v0.2a #2) |
| `MF-owngroup` | `MF-lat` + own `sw_l1` leader/rest (`G_sw[sw_idx]`) + own corr-cluster leader/rest (`F_cl`) |
| `MF-full` | `MF-owngroup` + all-group train-PCA `g_τ` (`20` dims) + rank-4 bilinear `d_i^T (U V^T) g_τ` |
| `Placebo` | `MF-full` with leaders replaced by liquidity-matched random group members (`G_placebo`) |

- **LightGBM baseline:** Trained at `MF-own` and `MF-owngroup` rungs only, on the exact same subsampled rows (~60 features, `n_jobs = 10`).
- **Training protocol:** 3 deterministic seeds per rung per fold; epochs selected on inner validation set (last training year, 1-day purge).

## 4. Blocking Pre-Fold Gates (Stop & Report if Any Fails)
1. **Profile & GPU Precision Gate (`engineering_v2`):** Phase timings (`data_wait, h2d, fwd, bwd, opt`), `bf16` vs `fp32` IC diff `< 1e-3`, finite loss assertion, VRAM/RSS headroom.
2. **PC-1 (4 strengths MDE curve):** Plant synthetic group-leader lag 1–3 signal in **labels only**, orthogonalised to `F_own` and market, applied to follower subset (`is_sw_leader == 0` & `liq_q <= 2`). **Pass rule:** `MF-owngroup − MF-own` reaches `HAC6 t > 3` at the two strongest levels.
3. **PC-2 (descriptive only):** Single-leader pair lead–lag (marks `1/K` dilution limit).
4. **NegCtrl-shuffle:** Independent within-`τ` label shuffle per seed. **Required:** `|Δ| < 2·SE` AND `|IC| < 2·SE` for every model.
5. **NegCtrl-swap (Amendment v0.2a #4):** Replace `g_τ` with group vector from a random other day at the same `τ`. **Required:** `|MF-full − MF-lat| < 2·SE`.

## 5. Primary Test, Breakdowns & Descriptive Daily Translation
- **Primary Test (paired daily mean of per-`τ` RankIC on tradeable rows, HAC6, Holm `m = 2`):**
  1. `MF-owngroup − MF-own`
  2. `MF-full − MF-lat` (Amendment v0.2a #2)
  - **Equivalence bound (TOST):** `max(0.002, 0.1 × IC_own)`.
- **Required Breakdowns:** By liquidity quintile (pass requires positive increment in Q3–Q5 to rule out stale prices), by `τ`, by leader-down vs leader-up, Placebo, and Full / ex-BSE / ex-2024-09..11 + per year (`2022, 2023, 2024`).
- **Daily Translation (descriptive):** 14:30 prediction + day-mean prediction blended via fixed-weight `0.75 · rank(C1_POS) + 0.25 · rank(MF_daily)` → V4 net ledger three-lens + per-year returns table (CAGR, Log-Growth ×242, Arith bp/d, σ²/2 Drag, MDD, Calmar, Sharpe, Ann. Turnover).
