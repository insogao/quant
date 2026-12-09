# Literature scan: an adaptive, layered multi-head NN (I042 / I073 / I076)

**Author:** architect, 2026-12-08. Web scan before any design. Each claim cites its source; anything inferred is marked as inference.

## 1. Prior work, mapped to our four-head design

| Our component | Closest prior work | What it shows | Pitfall or limit |
|---|---|---|---|
| Macro head plus market-state gating | **MASTER** (Li et al., AAAI 2024) | Gates stock features with a market-status vector built from 63 index features; adds intra-stock and inter-stock attention; tested on CSI300/800 for 2008–2022 | The original code ran in a confidential business codebase. The public release uses different data and says beta and the stopping epoch need re-tuning. We found no independent replication. |
| Market-state routing to specialised predictors (the "multiple patterns" idea) | **TRA** (Lin et al., KDD 2021, Microsoft/Qlib) | A router sends each sample to one of several predictors, using the latent state plus recent prediction errors, with an optimal-transport assignment. IC 0.053→0.059 (ALSTM), 0.051→0.056 (Transformer) | A modest gain on top of NN baselines that are themselves near or below LightGBM |
| Separate daily and minute input heads plus a fusion gate | **CMLF** (Hou et al., CIKM 2021) | Coarse daily data plus fine minute data. Contrastive pretraining aligns the two granularities, and a gate built on market-aware indicators fuses them at each step | Code is public. Gains are reported against their own baselines only. |
| Learned compression of the whole market into K latent factors | **FactorVAE** (Duan et al., AAAI 2022); RVRAE (2024) | A dynamic factor model inside a VAE. A prior–posterior scheme uses future returns at train time only, and it also outputs a variance for risk. | The authors stress the low signal-to-noise ratio |
| Fast adaptation to style drift | **DoubleAdapt** (Zhao et al., KDD 2023) | A meta-learning data adapter plus a model adapter, retrained incrementally each period; SOTA on CSI300/500 | Per arXiv 2401.03865, it adapts only to the latest data, so it misses *predictable* drift |
| Soft probabilistic loss / confidence | Heteroscedastic loss; FactorVAE variance | Standard technique | Our E043 C1 (LightGBM quantile width) failed. Confidence must be tested on its own, not assumed. |
| Planted-answer architecture tests | ProteuS (2025), FinStressTS (2026), FinRegimeBench (2026) | Synthetic regime-switch generators with known ground truth, used to diagnose whether a forecaster failed to adapt | FinRegimeBench: seeds that share one generated series are not independent replications. Generate independent series. |

## 2. Known pitfalls (most important first)

1. **NN vs GBDT parity on engineered features.**
   - Qlib's public benchmarks are mixed. On Alpha158 (engineered) LightGBM usually leads. On Alpha360 (raw price/volume over 60 days), some NNs (ALSTM 0.0497 vs LGBM 0.0400 in one README version) are ahead. Numbers vary across README versions and seeds, and NN standard deviations are wide.
   - Takeaway, consistent with our NNOPT experience: an NN fed engineered features ≈ trees. Any NN edge shows up with **raw inputs**.
2. **Paper results rarely survive outside the authors' pipelines.** MASTER says so itself. Treat every published architecture as a candidate component to test under our walk-forward/EXEC_v2 protocol, not as a proven gain.
3. **Modality imbalance / greedy learning.** Multi-input nets lean on the easiest input and under-train the others. This is a general multimodal-learning result (Wang, Tran & Feiszli, CVPR 2020; OGM-GE, CVPR 2022). For us: one head group (e.g. daily) can starve the others (minute, macro).
   - Mitigations: input-group dropout, per-group auxiliary losses, gradient modulation, and per-group contribution reporting.
4. **Routing / expert collapse** in mixture-of-experts. A few experts take all the samples. Load-balancing losses help but can fight genuine regime specialisation (MoE surveys 2024–26; MIGA 2024 notes the balancing does not map cleanly to stocks).
5. **"Virtue of complexity" is contested.** Kelly–Malamud–Zhou (JF 2024) argue bigger models predict better. Nagel (BFI WP 2025-104) shows the ridgeless high-complexity forecasts mechanically impose momentum-like structure, even on simulated returns that reverse.
   - For us: a scaling ladder must include a planted *reversal* world, and gains must hold there too. A-shares are reversal-dominated.
6. **Low signal-to-noise and seed variance** (FactorVAE motivation; our E049): seed ensembles and fold-block inference are mandatory.
7. **China-specific evidence** (Leippold, Wang & Zhou, JFE 2022): liquidity and fundamentals are the strongest predictors, and retail presence makes small stocks more predictable at short horizons. This supports keeping liquidity and fundamental raw inputs, and our microcap universe.

## 3. Gaps none of these papers covers, where our design is novel or untested

- Input-isolated head groups (macro / stock / short-term / fusion) **combined** with market-state compression **and** an adaptation metric. The components exist separately; we found no combined study (inference, from one standard + one extended search per topic).
- Evaluation by **post-switch recovery time** rather than average IC.
- Planted-answer tests that include "plug in an arbitrary new series" (noise → ignore; switch-on → detect, with a latency score).

## 4. Implications for the design (to discuss before writing v0.1)

1. Inputs are raw sequences (Alpha360-style plus minute aggregates plus market series), not the 89 engineered features.
2. The baseline ladder must include published components as arms:
   - MASTER-style gating;
   - TRA-style routing;
   - CMLF-style daily/minute fusion;
   - DoubleAdapt-style incremental adaptation (plus a fix for predictable drift).
   - Our four-head net must beat these arms, not just LightGBM.
3. Anti-imbalance machinery is built in from the start: group dropout, per-group aux loss, and a contribution audit.
4. The synthetic gate uses independently generated series. It must include a momentum world, a reversal world, a regime-switch world, a noise-series world and a switch-on-series world.
5. The confidence/variance output is a separately tested secondary, given the E043 failure.
6. The scaling ladder is reported as a curve, with the Nagel check (gains must not come from an imposed momentum prior).

## Sources
- MASTER: https://arxiv.org/pdf/2312.15235 ; https://github.com/SJTU-DMTai/MASTER
- TRA: https://arxiv.org/abs/2106.12950 ; https://github.com/microsoft/qlib/tree/main/examples/benchmarks/TRA
- CMLF: https://dm.ustc.edu.cn/paper_pdf/2021/Min-Hou-CIKM.pdf ; https://github.com/CMLF-git-dev/CMLF
- FactorVAE: https://ojs.aaai.org/index.php/AAAI/article/view/20369 ; RVRAE https://arxiv.org/pdf/2403.02500
- DoubleAdapt: https://arxiv.org/abs/2306.09862 ; limitation in https://arxiv.org/pdf/2401.03865
- Qlib benchmarks: https://github.com/microsoft/qlib/blob/main/examples/benchmarks
- Kelly–Malamud–Zhou: https://econpapers.repec.org/RePEc:bla:jfinan:v:79:y:2024:i:1:p:459-503 ; Nagel critique https://bfi.uchicago.edu/wp-content/uploads/2025/08/BFI_WP_2025-104.pdf
- Leippold–Wang–Zhou: https://econpapers.repec.org/RePEc:eee:jfinec:v:145:y:2022:i:2:p:64-82
- MoE collapse: https://arxiv.org/pdf/2410.02241 ; https://arxiv.org/pdf/2408.15664
- Synthetic regime benchmarks: https://arxiv.org/pdf/2509.11844 ; https://arxiv.org/pdf/2606.03184 ; https://arxiv.org/pdf/2611.39172
