# L7 Module B (I023 / E021) — Pre-Registration

- **Date frozen:** 2026-12-04 (written BEFORE running any Module B result)
- **Authoritative spec:** `D:\quant\research_reframe\l7_design\L7_AB_MA_SYNTHESIS_v0.2.md`
- **IDs:** Idea `I023`, Experiment `E021`, `trial_family = "l7_B"`.
- **Governance & Candidate Framing:**
  - `2022–2024` is spent. Passing this gate produces a **candidate**, NOT a finding.
  - At most one stock design proceeds to the one-shot test, in fixed order: (1) Module A (`I025`) if A passes; (2) otherwise Module B (`I023`) if B passes; (3) otherwise none.
  - Six selection channels acknowledged up front: (1) `C1_POS` was selected on 2022–2024; (2) `V4` was selected on 2022–2024; (3) `E019` motivated both A and B; (4) B's top-N context; (5) lens choices; (6) reviewer edits in `v0.2`.

## 1. Data & Ledger Wrapper
- **Hard boundary:** Strictly `<= 2024-12-31` (`assert_max_date_le_2024`). Zero access to `>= 2025-01-01` or `>= 2026-10-01`. Explicit frozen `C1_POS` predictions (`fold{2023,2024,2025}_POS.parquet`).
- **Ledger wrapper:** `common.ledger.run_loser_exit_ledger` (does NOT modify `decision_v3.py`), reusing exact `decision_v3` P0-1 tick-spread fees, 100/200-share lots, opening/one-price limit blocks, daily `pending_exit` retry, and exact daily open-cash / NAV / terminal asset-PnL closure assertions.
- **Equivalence guarantee:** Configured to V0 rules (`M=50, H=5, exit_mode="buffer", buffer_mult=2.0, backfill_past_m=False, sizing_mode="cash_div_slots"`), reproduces unmodified `decision_v3` V0 bit-for-bit (verified in `common/tests/test_common.py`).

## 2. Frictions Rationale & Primary Cell (Frozen)
- **Why frictions dictate `M = 100` at `1M RMB`:** At `1M RMB`, the `5 RMB` minimum commission and `100/200-share` A-share lots make target slot sizes below `~10,000 RMB` punitive:
  - stocks priced `> 50 RMB` on Main/ChiNext (100-share lot `> 5,000 RMB`) or `> 25 RMB` on STAR (200-share lot `> 5,000 RMB`) frequently cannot fill a lot once `M >= 200`;
  - any ticket `< 20,000 RMB` hits the `5 RMB` minimum commission, costing `>= 10 bp/side` when ticket size drops to `<= 5,000 RMB`.
- **Primary cell:** `M = 100`, `q = 30%` (on 5-day review, sell held position only if missing a score or ranked in the bottom `30%` of the day's scored universe: `rank > 0.70 * N_scored_today`), `H = 5` trading-day review, `1M RMB` initial capital, equal-weight target sizing on entry (`NAV_open / M`, no daily rebalancing of existing holdings), backfill from highest-ranked unheld names scanning past rank `M` subject to `is_buy_blocked` and lot feasibility.
- **Expected steady-state gain (pre-registered):** **low single-digit bp/d** over `EW_univ` (and modest increment over `V4`), because `C1_POS` bottom-tail avoidance captures modest per-day edge net of turnover and `34%` of `C1_POS` IC lies between liquidity groups (`sg0/sg1/sg2`).

## 3. Primary Test & Gate
- **Primary statistic:** Paired daily net excess return difference `(B − V4)` over `EW_univ` (using exact open-to-open ledger returns `ledger_o2o_returns`, cross-checked with close-to-close `return_`), evaluated on the **`ex-2024-09..11`** lens.
- **Inference:** Two-sided paired Politis–Romano (1994) stationary bootstrap (`mean_block = 20`, `B = 10,000`) at `α = 0.05`.
- **Gate (BOTH required):**
  1. `mean(B − V4) > 0` on `ex-2024-09..11` with two-sided stationary bootstrap `p < 0.05`; **AND**
  2. Primary `B` beats the **Random-exit control** (`B = 200` replicates) on `ex-2024-09..11` net excess at `p_perm = (1 + #{null >= obs}) / (B + 1) < 0.05`.

## 4. Surface & Friction Breakdown
- **Grid (32 cells):** `M ∈ {50, 100, 200, 400} × q ∈ {10%, 20%, 30%, 50%} × capital ∈ {1M, 3M}` (`H = 5`).
- **Friction breakdown per cell:** lot-skip count (`small_lot_buy_orders`), cash drag (`mean(cash/nav)`), minimum-fee share (`min_fee_cost_share` and `min_fee_order_share`), annual turnover, weighted RT cost (bps), and weight drift (`mean_effective_n`, `mean_max_weight`, `max_max_weight`, `mean_weight_cv`).

## 5. Controls (`B = 200` Replicates Each, `p = (1 + count) / (B + 1)`)
1. **Random exit (`B = 200`):** Exact same entry rule and exact same number of exits per review day as primary `B`, with exited holdings drawn uniformly at random from eligible current holdings. Isolates the value of the bottom-`q` loser exit itself.
2. **Random entry + loser exit (`B = 200`):** Uniformly random entry order from the day's scored universe, paired with `C1_POS` bottom-`q` loser exit.
3. **No-exit arm:** Buy initial top-`M` (`100`) and hold, refreshing only names delisted or halted `>= 60` trading days.
4. **Null B-wide (`B = 200`):** Persistence-preserving fold-level symbol permutation within `(board × size_group × price_bucket)` strata including `price >= 50` (`close < 5`, `5 <= close < 50`, `close >= 50`); verify turnover and weighted RT cost match primary `B` within `±15%`.
5. **EW-minus-bottom-q index:** Cost-free theoretical ceiling (equal-weight daily return of all scored names outside the bottom `q = 30%`, i.e., top `70%` of the scored universe).

## 6. Mechanism Checks
- **Exit-event study:** For every review day of primary `B`, measure forward `H ∈ {5, 10, 20}` trading-day excess return (over `EW_univ`, `adj_open[t] -> adj_open[t+H]`) of exited holdings vs retained holdings, with HAC Newey–West SEs.
- **Liquidity-group share per review:** Report mean share of `sg0 / sg1 / sg2` across primary `B` holdings, entries, and exits per review (vs `V4` and universe), contextualizing the `34%` between-liquidity-group IC share from `E019`.
