# L7 Module X v1.2 (architect, 2026-12-03; supersedes Amendment v1.1; written before any real-fold result for X)

Sources: `reviews/L7_X_AMEND_REVIEW_opus.md`, `reviews/L7_X_AMEND_REVIEW_gemini.md` (both rated v1.1 "Major revision"), and the user's points (2026-12-03): (a) theme linkages change, so a static graph is wrong; (b) full attention can learn coincidental links.

## Rulings
1. **Single frozen primary (no branching):** Stage 1 LightGBM test `(C1_POS + GRAPH_CS) − C1_POS` on `ex_open_limit`. It is the one X member of the L7 Holm family (m = 3; T and P are already null, so X needs p_raw < 0.0167). If Stage 1 can't run, p = 1. All neural results are secondary.
2. **Dynamic, de-confounded graph (user point a + reviews):**
   - Neighbours are recomputed every day from **market-demeaned** adjusted returns over `[t−W, t−1]`, at three speeds W ∈ {5, 20, 60}, using top-k neighbours by correlation.
   - For W = 5, correlation is too noisy, so the speed uses an absolute co-move score over the same window instead (state the formula in code).
   - A pair needs at least 0.67·W common valid days. Halts are not zero-filled. Only day-t quality stocks count as nodes. Early 2020 is warmed up from `daily_ext_2011_2019.parquet`.
   - `same_sw_l1` is an edge attribute, not all-pairs industry edges.
3. **GRAPH_CS features (compact, centred, residualised):** for each speed W:
   - (i) the neighbour-mean 1-day and 5-day market-demeaned return, residualised per day on the stock's own ret1/ret5 and its SW-L1 mean;
   - (ii) the neighbour-mean POS_250 residualised the same way.

   Every feature is cross-sectionally ranked per day. That gives 3 speeds × 3 = 9 features.
   - Nested control: `C1_POS + IND_CS` (the SW-L1 analogues).
   - **Placebo graph:** random neighbours drawn within the same SW-L1 × size tercile, with the same k.
4. **Parameter surface (project rule):** k ∈ {10, 20, 40} × the 3 speeds, reported in full. The frozen primary cell is k = 20 with all 3 speeds. The verdict needs consistency across neighbouring cells, and the placebo must be ≈ 0.
5. **Robustness lens (2026-12-03 finding):** every IC and backtest result is also reported **ex-BSE** and **ex-2024-09..11**.
6. **Stage 2 (neural, secondary; only after Stage 1 reports):** G1-graph (correlation-weighted pooling over the same dynamic graph) vs G2-graph (sparse attention over the neighbour list, with speed as an edge attribute); decomposition (G1-graph − G1) and (G2-graph − G1-graph).
   - Architecture-matched gates: noiseless val_IC ≥ 0.70 at real size; a noisy tier with oracle IC 0.10, requiring t > 3 vs G1-graph; an off-graph placebo rule G2-graph must fail; 5 shuffled-label negative controls with a pass rule of |mean IC| < 2·SE.
   - Full attention (user point b): kept descriptive only, with the efficient kernel and no MATH fallback. Coincidence risk is handled by the placebo graph, the shuffled labels and out-of-sample evaluation.
7. This is the third attempt at I012; it is logged as such in attempts.jsonl.
