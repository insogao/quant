# L7 S5 Module O (I027; queued as E027) Pre-Registration — Opening Confirmation & R-Dip Pull-Back (`l7/o`)

- **Date:** 2026-12-04
- **Design Source:** [`L7_MIN_SYNTHESIS_v0.2.md`](file:///D:/quant/research_reframe/l7_design/L7_MIN_SYNTHESIS_v0.2.md) + Amendment v0.2a (exact implementation).
- **Idea ID:** `I027` · **Trial Family:** `l7_o` · **Queued Exp ID:** `E027` (logged to next collision-free ID in `experiments.csv`).
- **Status:** **Descriptive / Candidate-Only** (2022–2024 is exhausted by earlier studies).
- **Hard Data Cutoff:** Strictly `<= 2024-12-31` on every load (asserted on load; never reads `>= 2025-01-01` or `>= 2026-10-01`).

## 1. Shared Minute-Data & Universe Rules (Blocking)
- **Bars:** 241 right-labelled, unadjusted 1-minute bars/day (`09:30` auction bar = input only, never inside a target; `09:31..11:30` + `13:01..15:00`; `14:57..15:00` closing-auction bars = input only).
- **Adjustment:** Cross-day quantities (`MA5`, `MA10`, `VWAP` levels from day `t`, and `entry -> t+6 open` returns) are factor-adjusted using PIT backward `factor`. Within-day returns (`bar_close / open - 1`) are unadjusted.
- **Universe:** Exclude B-shares (`2xxxxx.XSHE`, `9xxxxx.XSHG`). Keep BSE in primary and report **ex-BSE** alongside.
- **Candidates:** Top `K = 100` by frozen `C1_POS` (`fold2023/2024/2025_POS.parquet`) at close `t`. On `t+1`, buy up to `N = 50` names via 5-cohort overlapping sleeves (`H = 5`), exiting at **`t+6` open** for every variant (Amendment v0.2a #7).
- **Unfillable handling (identical for every rule):**
  - At `w = 0`: unfillable if `day_amount <= 0`, `suspect_action == 1`, or opening limit-up (`decision_v2.at_limit`).
  - At `w > 0`: fill at VWAP (`amount / volume`) of the first bar strictly after `w` (`09:32, 09:34, 09:36, 09:46, 10:01` for `w ∈ {1, 3, 5, 15, 30}`); unfillable if fill bar is missing, `volume == 0`, `suspect_action == 1`, or limit-locked (`high == low` at upper or lower price-band limit).
  - An unfillable candidate's slot passes to the rule's next-ranked eligible candidate in `K = 100`; if none remain, the slot stays in cash (`0%`). Unfillable counts are reported by rule.
- **Costs:** Canonical P0-1 tick-spread + commission (with 5 RMB min fee per order) + stamp duty + Almgren–Chriss impact (`decision_v3.compute_fees`) on every entry and exit.

## 2. Step 0 — Module O Ceiling Audit (Run First, Amendment v0.2a #6)
- Measure the share of `t+1 open → t+6 open` candidate excess (`Top-50 C1_POS − EW_univ(0)`) already realised between `t+1 open` and each window `w ∈ {1, 3, 5, 15, 30}` fill VWAP.
- If `>= 80%` is realised before `w = 30`, explicitly record that O's maximum possible gain is bounded, and still execute all pre-registered rules.

## 3. Benchmarks & Controls
- **Matched-timing universe benchmark (`EW_univ(w)`):** Equal-weight return of all tradable stocks (ex B-shares) from the exact same entry minute's fill VWAP to `t+6` open (Opus B7).
- **`R0(0)` (Economic Gate):** Top `N = 50` by `C1_POS` bought at `w = 0` (`t+1` open).
- **`R0(w)` (Delay Control):** Top `N = 50` by `C1_POS` bought at `w ∈ {1, 3, 5, 15, 30}` fill VWAP.
- **`Random(w)` (Selection Control):** Randomly select 50 from `K = 100` at the same `w` (`B = 200` replicates per `w`, identical unfillable slot-passing & costs).

## 4. Frozen Signal Combination Rules (`30` cells)
- For `w ∈ {1, 3, 5, 15, 30}`, score within the `K = 100` candidates:
  `z = rank(C1_POS_score) + λ · rank(signal)` with **frozen `λ = 1.0`** (`λ ∈ {0.5, 2.0}` descriptive at `w = 30`).
- Signals (each in both `+` and `−` directions):
  1. `R-own±`: own return since open (`close[09:30+w] / open - 1`)
  2. `R-sec±`: PIT `sw_l1` equal-weight return since open (strictly `<= 09:30+w`)
  3. `R-rel±`: own minus PIT `sw_l1` equal-weight return since open

## 5. R-Dip Pull-Back Rules (`6` cells, Amendment v0.2a #7)
- Placed on the top `N = 50` `C1_POS` names at `1/50` sleeve weight each, ending at **`t+6` open**.
- Levels `L ∈ {MA5, MA10, VWAP}` from day `t`, factor-adjusted into day `t+1` unadjusted price units (`L_raw = L_adj(t) / factor[t+1]`).
- **Gap-below:** if `open[t+1] <= L`, tagged `gap_below` and bought at `open[t+1]` (reported separately).
- **Trade-through fill:** if `open[t+1] > L`, filled at price `L` on the first minute bar in `09:31..10:30` with `low <= L - 0.01` (`1 tick` trade-through), `volume > 0`, and not limit-locked.
- **Unfilled treatment:** (i) `cash` (unfilled slot stays in cash), or (ii) `buy_1030` (bought at `10:31` VWAP if fillable, else cash).
- **Required 4-part decomposition:** (1) gap-below share & return, (2) trade-through filled share & price improvement vs open, (3) unfilled share & missed return, (4) matched unconditional open control on the exact filled subset + cash exposure drift.

## 6. Primary Test, MDE80 & Family-Wise Surface
- **Primary cells (labelled theory-weak; Gao et al. 2018 is market-level motivation only):**
  - `R-rel+` at `w = 30` vs `R0(0)` and `R-rel-` at `w = 30` vs `R0(0)`.
  - **Holm `m = 2`**, paired Politis–Romano stationary bootstrap (`mean_block = 20, B = 10,000`), **`ex-2024-09..11`** lens (`662` days).
  - **Economic + Delay + Random Gates:** Every passing rule must beat **both** `R0(w)` (delay control) AND `R0(0)` (economic gate) AND `Random(w)` (`B = 200`, `p_perm < 0.05`).
- **Pre-declared MDE80 (power = 80%, α = 0.025 Holm-adjusted):**
  - For daily sleeve return differences across `T = 662` ex-episode days (`~2.7` yrs) with typical daily paired tracking-error SE `~2.0–3.5 bp/d` (autocorrelation-adjusted `block = 20`), `MDE_80 ≈ (2.24 + 0.84) × SE ≈ 6.2–10.8 bp/d` (`~1.5–2.6%/yr` annualized); exact realised `MDE_80` from bootstrap SE is reported alongside every primary test.
- **Full Surface (`36` cells = 30 signal + 6 R-dip):** Studentized Romano–Wolf (`B = 10,000, mean_block = 20`) vs `R0(0)` and vs `R0(w)` on `ex-2024-09..11` for arithmetic `bp/d`, daily log-growth, and Sharpe.
- **Standing Returns Table:** Opens `REPORT.md` with CAGR, Log-Growth (`×242`), Arith (`bp/d`), `σ²/2` Drag (`bp/d`), MDD, Calmar, Sharpe, and Ann. Turnover across Full, ex-BSE, ex-2024-09..11, and per year (`2022, 2023, 2024`).
