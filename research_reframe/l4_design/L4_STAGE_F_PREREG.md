# Stage F preregistration (before any F2/F3 or 1M blend results)
Authority: L4_STAGE_F_PLAN.md. Only training/validation; no test years, sealed data, or 50M.

Seven two-sided primary tests, daily paired HAC6, normal-approximation p, one Holm family alpha=.05: (1)10M pretrained F2 minus 1M pretrained F2; (2)10M pretrained F2 minus 10M F0; (3)10M pretrained F2 minus L3; (4)10M fixed blend minus L3; (5)10M orthogonal IC minus zero; (6)1M fixed blend minus L3; (7)1M orthogonal IC minus zero. The two complementarity items each contain blend and orthogonal tests, explicitly split here. ex_open_limit is auxiliary.

Seed ensemble: align symbol/date keys. Within each all-date cross section transform each seed prediction to average percentile rank (r-.5)/N; average these ranks equally; rank the ensemble again. 10M uses 20261128/20261129, 1M uses 20261128/20261129/20261130. No seed selection. Also report arithmetic means of per-seed daily IC as a sensitivity, clearly separate from prediction-ensemble IC.

Blend: fixed .5*rank(L4 ensemble)+.5*rank(L3), Spearman IC against H5 truth. No fitted weight. Orthogonal: daily intercept OLS rank(L4)=a+b*rank(L3)+e; Spearman IC of e against truth. Truth never enters regression. If L3 rank variance is zero use b=0 and demeaned L4. Build both on all rows; apply ex mask only for auxiliary scoring. No cross-date regression or test access. These 1M blend/orthogonal results have not been calculated before registration.

Use best all-IC epoch and report fixed epochs3/8 (NA if early stopped). Use archived best 1M checkpoints without reselection. F1 negative control uses daily shuffled training targets, seed20261128, normal early stopping; require abs(best validation IC)<2*HAC6 SE. Failure stops the complete queue. F2 reports direction of pretrainedF2-F0 and pretrainedF1-randomFrozen, no significance gate.

Decision material: scale positive and L3 gap no worse supports scale; nonpositive scale stops before50M; Holm-significant 10M blend supports complementarity/testing discussion; nonpositive scale and nonsignificant blend supports stopping the deep route. Architect decides; this run never starts50M or independent tests.

Clarification before Stage F execution: tests (1)-(3) use the arithmetic average of seed-specific DAILY IC series (2 seeds for10M,3 for1M), then paired HAC6. Prediction-rank ensembles are used only for complementarity tests (4)-(7). Both conventions are reported and are not interchangeable. This clarification precedes any Stage F model result.
