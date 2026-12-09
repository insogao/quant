# Pre-Registration: L7 INTRAT (I069 / E058) — Intraday T on Held Module B Positions

- **Status:** FROZEN before any cloud discovery/replication run (`2026-12-08`)
- **Experiment ID:** `E058` (Idea `I069`)
- **Authoritative Spec:** `research_reframe/l7_design/L7_INTRAT_SYNTHESIS_v0.2.md` (supersedes `L7_INTRAT_DESIGN_v0.1.md`, incorporating both `reviews/L7_INTRAT_STALE_REVIEW_opus.md` and `reviews/L7_INTRAT_STALE_REVIEW_gemini.md`)
- **Code:** `research_reframe/l7/intrat/{rules.py, build_cache.py, study_intrat.py, test_intrat.py}`

---

## 0. Protocol, Spans, & Hard Guards

1. **Spans:**
   - **Discovery:** `2013-01-04 .. 2021-12-31` (`2011–2012` training-only for Model M; Module B warm-up starts `2012-10-01`). Hard cap `<= 2021-12-31` asserted on all Discovery frames.
   - **Replication:** `2022-01-04 .. 2024-12-31` (IND1 §0 contamination sentence applies: `2022–2024` has been viewed in prior L1/Module B work, so it serves as a **no-reversal gate**, not an uncontaminated OOS test). Hard cap `<= 2024-12-31` asserted everywhere.
   - **2025 one-shot test:** strictly excluded (`never opened`; no globs in minute directories — explicit 2011–2024 allow-list only).
2. **Execution & Bar Convention:**
   - UTC epoch-ms timestamps converted to CST (`UTC+8`), end-labeled (`09:30` = opening auction; `10:00` = `[09:59, 10:00)`; `15:00` = closing auction).
   - **Drop the `09:30` auction bar uniformly in every year** from all features, VWAPs, and path stats. Official daily open (`panel_2011_2021` QDC / `panel_trunc_2024-12-31`) anchors the opening gap and 30-minute return.
   - **Primary windows:** Features through bar `10:00` (`<= 10:00:00`); morning sell fill = VWAP of bars `10:02–10:06` (1-minute latency gap); afternoon forced restore fill = VWAP of bars `14:51–14:55` (continuous trading only, avoiding the `14:57–15:00` call auction and the `2018-08-20` SH break).
   - Zero-volume bars excluded from all VWAPs and limit/path calculations.
3. **Blinding:** Zero performance numbers (IC, PnL, returns, hit rates, placebos) viewed before the cloud CPU run.

---

## 1. Trade Unit, Accounting, & Actual Account Cost Basis

- **Held set at 10:00 on day `d`:** Positions carried from close of `d-1` in canonical `EXEC_v2` Module B StdB (`N=100, h=5, buffer=2N, lots=True`), minus positions Module B exited at `open(d)`, minus QDC-suspended / non-tradable rows (`amount == 0` or `suspect_action`). Positions bought at `open(d)` are strictly excluded (T+1). Never condition on Module B's `d+1` actions.
- **Size & Legal Lot Rounding:**
  - Primary fraction **`f = 1.0`** (secondary `f = 0.5`).
  - Main / ChiNext / BSE: `floor(f * qty_base / 100) * 100` (`0` if `< 100` -> skipped).
  - STAR (`688/689`): `floor(f * qty_base)` if `>= 200` (1-share increments above 200), else `0` (skipped).
- **Sell-side blocks (正T):**
  - Pre-declared exclusion: names already at `statutory_limit_price` up at `10:00` are excluded.
  - Blocked if `10:02–10:06` has zero volume, window amount `< 20 × notional` (`> 5%` participation guard), or any bar in `10:02–10:06` closes at `statutory_limit_price` down (plus `NearLimit50` lens).
- **Restore (buyback) blocks & Consecutive Limit-Up (`连板`) Carry:**
  - Blocked if `14:51–14:55` has zero volume (including intraday halts / 2016 circuit breakers) or any bar closes at or above `statutory_limit_price` up (plus `NearLimit50` lens).
  - If blocked, carry to `open(d+1)` via `is_buy_blocked_exec_v2`, repeating across consecutive limit-up opens (`连板`) or suspensions until tradable, adjusting prices by `factor(d+k) / factor(d)` and charging the full overnight move in a coupled daily mark-to-market NAV ledger. If Module B causally scheduled an exit at `open(d+k)`, the carried short nets against the base exit without a redundant buyback.
- **Cost Basis (User's Actual Account Terms, 2026-12-08):**
  - **Primary (`primary_0p85bp_nomin`):** Commission **`0.85‱` (`0.000085`) per side with NO 5-RMB minimum (`免五`)**; stamp duty `0.1%` on sell before `2023-08-28` and `0.05%` on sell from `2023-08-28` onward (`0` on buy); transfer fee `0.001%` (`0.00001`) per side; `decision_v3` tick half-spread `max(5 bp, 0.5 * 0.01 / price)` and impact `min(0.10, sigma * sqrt(notional / amount))` per side.
  - **Secondary cost lenses:** (a) `sec_min5_2p5bp`: 5-RMB minimum commission at `2.5‱` per side; (b) `sec_stamp_5bp`: counterfactual constant `0.05%` stamp duty across all years; (c) `arrival_px`: `open_1002` / `open_1451` fills; (d) `nearlimit50`: 50% fill within 1% of statutory limit (CRN).

---

## 2. Frozen Primary Signals (`m = 2` Holm) & Controls

1. **`R_fade` (Primary 1 of Holm `m = 2`, pre-registered heuristic overshoot-fade baseline — not literature-derived):**
   - At `10:00`, rank `ret_30m / vol20(d-1)` across all stocks with `eligible(d-1) == True` and `vol_0931_1000 > 0`.
   - Trigger 正T if `pct_rank >= 0.90` (top decile) **AND** `close_1000 > vwap_0931_1000`.
2. **`M_primary` (Primary 2 of Holm `m = 2`, yearly expanding LightGBM):**
   - Target: `y = log(vwap_1451_1455 / vwap_1002_1006)` across all `eligible(d-1) & is_tradable` stock-days.
   - Features (`91` strictly causal columns `<= 10:00` or `d-1`): `mr_01..mr_30`, `vs_01..vs_30` (denom = `vol_0931_1000`, `09:30` dropped), `ret_30m`, `range_30m`, `vwap_dev_30m`, `rel_amt_30m`, `mkt_ret_30m_ew`, `mkt_breadth_30m`, split-adjusted `open_gap`, `18` prior-day `rv_{ema,diff,z}{2,4,8,16,32,64}` filters, `l1_rank_prev`, `vol20_prev`, `log_size_proxy_prev`, `log_close_prev`, `board_id`, `st_proxy_prev`.
   - Model: frozen L1 LightGBM (`n_estimators=100, num_leaves=63, min_child_samples=max(200, round(0.001*n)), lr=0.05, colsample=0.7, reg_lambda=20.0, seed=20261128, deterministic=True, force_col_wise=True`), refit yearly on expanding window from `2011` with strict purge `label_end_intrat < t_k` (and poisoned-future bit-identity verified).
   - Trigger 正T if `ŷ < -(c_rt_est(d, s) + 5 bp)` where `c_rt_est(d, s)` is the stock-day's exact causal round-trip cost rate under `primary_0p85bp_nomin`.
3. **Controls (outside primary Holm):** `R_mom` (bottom decile `pct_rank <= 0.10`, Gao et al. 2018 direction) and `Always_T` (every tradable held stock-day).

---

## 3. Primary Inference, Placebo, MDE80, & Pass Rules

- **Test unit:** One scalar per trading day `d` — coupled book daily log-return increment `Δg_d = log(NAV_{base+T,d}/NAV_{base+T,d-1}) - log(NAV_{base,d}/NAV_{base,d-1})` (`N ≈ 2,188` discovery days; zero stock-day stacking).
- **Statistic:** One-sided `p_joint = max(HAC(10) p, StationaryBlockBootstrap(block=20, B=5,000) p)`, Holm-adjusted over `m = 2` (`R_fade`, `M_primary`). Calendar seams (`ex-2015`, `ex-2024-09..11`) reset HAC lags and bootstrap blocks.
- **Placebo (`500` draws) & Pre-Unblinding MDE80:** Per day, draw the exact attempted trade count matched on `(vol20(d-1) tercile × board)` among held names and run through the identical coupled NAV ledger. Compute treatment-blind `MDE80` (pp/yr) from placebo dispersion; if `MDE80 > 2.0 pp/yr`, declare the test `DESCRIPTIVE_ONLY_UNDERPOWERED`. Secondary diagnostic placebo for `M` matches on `ret_30m` tercile.
- **Pass Rules (ALL 5 must hold for `PASS_CANDIDATE`):**
  1. Holm-adjusted `p_joint < 0.05`.
  2. Positive with `HAC t > 1.5` in `ex-2015` AND in `2019–2021`.
  3. Full Discovery `Δlog-growth > 0` AND `ΔMDD <= +1.0 pp`.
  4. Beats the 500-draw matched placebo at one-sided `p < 0.10`.
  5. **No-reversal on Replication (`2022–2024`):** in each of `Full`, `ex-BSE`, and `ex-2024-09..11`, estimate `>= 0` and `HAC t > -1.0`.
- **Era & Exchange reporting:** `SZ-only`, `SH pre-2018-08-20`, and `SH post-2018-08-20` reported separately.

---

## 4. Enumerated Secondary Family (`K = 22`, Romano–Wolf Stepdown, Descriptive)

Joint one-sided Romano–Wolf stepdown (`B = 2,000` stationary block bootstrap) over the exact `K = 22` pre-declared secondary arms on Discovery:
- For each of `{R, M}` (`10 × 2 = 20`): `fan_t` (`反T` with 20% permanent cash sleeve charging full cash drag vs 100% base book), `t0945` (`09:45` decision / `09:47–09:51` fill), `t1030` (`10:30` decision / `10:32–10:36` fill), `f05` (`f = 0.5`), `lim_0p5` (strict-through limit buyback `θ = 0.5%`), `lim_1p0` (`θ = 1.0%`), `cost_min5_2p5bp`, `cost_stamp_5bp`, `arrival_px`, `nearlimit50`.
- Plus `R_mom` (`1`) and `M_rank10` (`1`, bottom-10% `ŷ < 0` rank trigger sensitivity) -> **`K = 22` total**.
- **Diagnostics (outside RW):** Daily RankIC & calibration `E[y - ŷ]` of `M` on all eligible vs held stocks (table 1); AUC of `high_before_low_after_1000` for `-ŷ` and `R`.
