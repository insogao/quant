# L7 Module X Amendment v1.1 (architect, 2026-12-03; written after the positive-control failure, before any real-fold result)

## What happened
- The pre-registered G2 (2×ISAB, m=128) failed positive control (b), the pair-specific lead–lag effect. It scored val_corr 0.007 even on **noiseless** synthetic data. PC-(b) was also confounded by each stock's own features.
- Only one within-day shuffle was used, and the negative control showed t = −3.2.
- No real fold was run, so nothing on the validation years has been seen for Module X.

## Diagnosis
- ISAB compresses the cross-section into 128 inducing summaries. Pair identity ("stock j leads stock i") is lost.
- The inputs also carry no information about *which* stocks are related.
- The user's idea (I012) is about stocks moving **together**, so the relation itself has to be an input.

## Amendment
1. **Architecture gate first (synthetic only, no real labels):** a noiseless planted pair rule with no own-feature confound. A candidate passes only if val_corr ≥ 0.5 on it, and only passing candidates go further. Candidates:
   - **G2-full:** full multi-head self-attention over the day's cross-section (N≈4,500, one day per batch; memory is checked by profiling).
   - **G2-graph:** attention restricted to and biased by a **causal co-movement graph**, which is the direct form of I012. The graph is each stock's top-k (k = 20) neighbours by trailing 60-day return correlation, computed from data ≤ t−1. The attention bias is a learned function of that correlation. Industry edges are added as a second relation type.
2. **PC-(b) redesigned** so that the pair signal is not predictable from the stock's own features: leaders are assigned at random, independent of all features, and this is verified by G0 scoring IC ≈ 0.
3. **NegCtrl:** 5 independent within-day shuffles; report the distribution.
4. **Real folds (only for candidates that pass gates 1–3):**
   - **Primary (replacing G2 − G1 in the combined family):** G2-graph − G1.
   - **Descriptive:** G2-full − G1, and a **graph-feature baseline**: LightGBM C1_POS + neighbour-mean features (the mean of the top-20 co-movement neighbours' 1/5/20-day returns and POS). This checks whether a simple tabular encoding of the same relation does as well.
5. **No further amendment.** If no candidate passes the synthetic gate, Module X closes with "not learnable at this data size", and the graph-feature LightGBM baseline is run as the last test of I012.
