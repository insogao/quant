# L7 CONF v0.1 独立评审（Opus）

- **评审对象：** `L7_CONF_DESIGN_v0.1.md`（I042）
- **背景依据：** `common/README.md`、`l7/A`、`l7/B`、`l7/t`、`l7/bdyn`、`l7/dr/DR7`、`l7/dr/DR11` 的 REPORT。未读取任何 ≥ 2025-01-01 的数据，只看了 A0 预测文件的 parquet schema。
- **总评级：Major。** 没有致命泄漏。但按现在的设计，C1 即使"通过"也无法解释；C2 的经济换算在功效上注定得不出结论，本质上是 bdyn/T 的重跑。下列 B1–B6 修好之前不应开跑。

## 1. 泄漏

**C2 purge：正确，但不完整。**
- 标签是 `hold_exec5 = adj_open[t+6]/adj_open[t+1] − 1`，所以 IC_t 在 t+6 收盘后才可知。"t 时只用 s ≤ t−6 的 IC_s"与自身 IC 滞后特征（IC_{t−25..t−6}）都没有越界。
- 漏了一处：ridge 的 α 在训练窗内选取，这一步也必须用 purged/blocked 的时间序列 CV（gap ≥ 6），否则重叠标签会通过 CV 泄漏，α 会被选得过小。请写明。

**Stage-1 proxy：方向对，但有两个口子。**
- (a) 特征清单本身不是在新数据上发现的。EW vol20、limit-down share、breadth 正是 bdyn 的 I1–I3 和 T 的特征，而它们已在 2016–2024（含 2022–2024）上看过。请把这一点列为第 7 条 selection channel。
- (b) "low-liquidity-weighted universe"没有定义。请冻结为 T 报告里的 sg0 构造（每周按 amt20 取底部三分位）。还要说明 2011–2019 段没有 PIT ST，且早年不含 BSE，所以两段的 universe 不同。

**残差宽度：没有时间泄漏。** ŵ 是当日截面 OLS，所用变量都在 t 之前。有两个次要问题：
- 训练标签按日做 1/99 winsorise 是可以的，但 calibration coverage 必须用**未 winsorise** 的标签算，否则覆盖率会虚高。
- 3 seeds 与 A0 的 5 seeds 不一致，需要注明。

## 2. C1：ŵ 能否把"不确定性"与已知效应分开？

**不能。** 现在的残差化只是对 3 个 rank 做线性回归，至少还漏了四类混杂：

1. **分数构成混杂（最严重）。**
   - DR7 显示：bin 50 的截面波动 5.30%，bins 46–49 约 4.6%；而 bin 50 的 g 远高于其余各档。
   - 因此在 top decile 内，宽的那一组会系统性地多含 bin 50。narrow − wide 可以纯粹由分数位置驱动，结果为负。
   - A0 本身 `corr(pred, vol20) = −0.57`，进一步说明 ŵ 与分数纠缠在一起。
2. **涨跌停幅度制度。** 主板 10%、创业板/科创板 20%、BSE 30%、ST 5% 会机械地截断 5 日分布的宽度。不控制 board，ŵ 的很大一部分就只是"板块"。
3. **已知风险异象。** 需要控制特质波动 IVOL（Ang et al. 2006）、MAX 效应（Bali et al. 2011）、低价股和 IPO age。A 模块已经证明：选高波动股就是亏钱（A1/A2）。所以"窄带更好"极可能只是 IVOL/MAX 异象换了个名字。
4. **非线性残留。** top decile 内 vol 的取值区间很窄，对全截面做线性 rank 回归后留下的非线性 vol 残差会被当成 ŵ。

**Quantile LightGBM 本身能否给出有意义的宽度：存疑。**
- A0 的目标是 `cross_rank(hold_resid5)` 上的 L2，而 C1 改成了 winsorise 后原始 `hold_resid5` 上的 pinball loss。所以 C1 改的不只是 objective，还有 target。冻结的超参（num_leaves 15/63，min_child_samples 200/2000）是为 rank-L2 选的。
- pinball loss 的梯度只有符号，叶子数少时，q10/q90 大多退化成"按 vol 分桶的经验分位数"。
- 必须处理分位数交叉：用 rearrangement（Chernozhukov et al. 2010），并报告 w < 0 的比例。
- early stopping 要按各 α 的 pinball loss 做。
- 宽度的机制检验应看**增量**：在控制 HAR 型 IVOL 预测之后，ŵ 是否仍能预测未来的特质波动和 −9% 日。单看相关只会复现 vol 的持续性。

另外要分清概念：q90 − q10 度量的是**偶然（aleatoric）离散度**，不是模型对自己的**认知（epistemic）不确定性**。用户提的"置信度"更接近后者。

## 3. 功效 / MDE

**T1：**
- top decile 每天约 500 只，每个三分位约 170 只。参照 A 模块，单臂 NW SE 约 3.1 bp/d；同日两腿高度相关，配对 SE 粗估 2–3 bp/d，所以 ex-ep 镜头（662 天）下 MDE80 约 6–8 bp/d。
- DR7 中 top decile 内相邻 bin 之间的差距只有约 1–4 bp/d，合理的效应量很可能低于 MDE。
- 设计只写了"State MDE80"，却没有要求**事前**算出来。

**C2：**
- 重叠 5 日标签加上 IC 本身的持续性，有效样本大约是 n/5。
- Stage 1（2014–2021，约 1,940 天）：n_eff ≈ 390，SE(ρ) ≈ 0.05，MDE80 ≈ 0.14。
- Stage 2（720 天）：n_eff ≈ 144，SE ≈ 0.083，MDE80 ≈ 0.23。门槛"ρ > 0"在零假设下也有约 50% 的通过率，**实际上是一次掷硬币，不构成确认**。
- HAC6 不够用。预测序列按月 refit，呈分段平台；realised IC 又高度持续。两条持续序列做相关存在伪相关风险（Granger–Newbold）。需要 block ≥ 20 的 stationary bootstrap，或者对预测序列做 circular-shift null。

## 4. C2 经济换算：不公平，并且是重复劳动

- e_t ∈ {0.6, 1.0} 缩放的是**整本 long-only 账户**，收益 = e·(β·mkt + α)。这样测的是 beta 择时，不是 IC 择时。
- 而特征里有 EW vol、EW 5/20 日收益、limit-down share，预测出来的 IC 很可能与市场状态高度共线。e_t 因此会退化成 bdyn I1/I2 或 T 的 Learned-T。这两项已经失败（bdyn 圆移 p ≈ 0.37，T 的 ΔSR ≈ 0）。
- 功效估算：相对常数 ē 的增益 ≈ 0.4·p(1−p)·Δ ≈ 0.09·Δ。按 bdyn 的配对 SE 约 1.7 bp/d，要检出这个增益，低 IC 三分位与其余日子的账户收益差 Δ 需要大约 50 bp/d。这不现实。
- CB top-10 的 IC 不是 C1_POS 的 IC。把 C1_POS 的 IC 预测直接套到 CB 上，没有理论依据。
- 有效序列只有约 600 个，"≥ 1,000 次"随机 circular shift 应改为精确枚举全部合法平移（bdyn 的做法是 607 个）。

## 5. 缺失项与更便宜的替代方案

**缺失：**
- 关键对照：vol20、IVOL、MAX 惩罚书，即 `z = rank(score) − λ·rank(vol)`。random-skip 只能排除"随便剔除也有效"，排除不了"已知风险因子"。
- ex-BSE 镜头（基线脆弱性要求）。
- C1-T1 与 C2 主检验之间的 Holm 校正。
- log-growth、MDD、Calmar 开篇三镜头表。
- `ideas/*.csv` 登记。

**替代方案（建议先做的零成本或低成本试验）：**
- **模型分歧（epistemic）：**
  - A0 只存了 5 个 seed 的平均（schema 只有 `prediction` 一列），要拿到逐 seed 预测需重跑 A0。整个 A 模块约 265 秒，代价很小。
  - 但确定性 GBDT 的 seed 差异只来自子采样，分歧很小。
  - 更有信息量的是**相邻 vintage 模型分歧**：fold2024 与 fold2025 两个模型都在 2024 年样本外打分，二者的预测差可以直接作为 epistemic 代理，几乎零成本。
  - 建议先用它跑一遍 T1（带 vol 惩罚对照）。只有它通过，才值得训练 quantile 模型。
- **conformal / CQR（Romano et al. 2019）：** 只能保证边际覆盖率，不会产生新的排序信号。可以作为 calibration 工具，不能作为 C1 的替代。
- **NGBoost / LightGBMLSS，或直接对 log|残差| 做回归：** 一个模型、不会交叉，比三个 quantile 模型更便宜。但同样会主要学到 vol，残差化要求不变。
- **最便宜的零模型：** 如果 ŵ 相对 HAR-IVOL 没有增量，就直接停。

## 阻塞项与具体修复

| # | 问题 | 修复 |
|---|---|---|
| **B1** | 分数构成混杂 | 残差化加入 rank(score) 与 board（涨跌停幅度）哑变量；或者在 top decile 内先按 5 个 2% 分数子档分层，再在每档内按 ŵ 分三组。 |
| **B2** | 已知异象伪装成不确定性 | 残差化加入 IVOL20/60、MAX5、log price、ipo_age，用 rank spline 处理非线性；新增 vol/IVOL/MAX 惩罚书作为 T1/T2 的主要对照；ŵ 必须在这些对照之上有增量。机制检验改为控制 HAR-IVOL 后的增量回归。 |
| **B3** | C2 主检验 | 主检验改为 Campbell–Thompson OOS R² 加 Clark–West：完整模型对照"仅自身滞后 IC / 滚动均值"的基准模型。推断用 block ≥ 20 的 bootstrap 加 circular-shift。α 用 purged CV 选。自身 IC 特征改为 trailing-250d z-score 后才能跨信号迁移，否则 reversal IC 与 C1_POS IC 的水平差会让"冻结系数"失去意义。Stage 2 写明 MDE ≈ 0.23，降为一致性描述。 |
| **B4** | 经济换算混入 beta | 改为 active-only 混合：r = r_EW + e_t·(r_book − r_EW)。同时把 e_t 单独作用于 EW_univ，分解出 beta 择时部分。若预测 IC 与 bdyn I1 的相关 > 0.5，就直接标注为"重复 bdyn"。CB 镜头删除，或者改用 CB 自身信号的 IC。精确枚举 circular shift。 |
| **B5** | 事前功效 | 开跑前用随机三分位 placebo 划分（不看结果方向）算出 T1 的配对 SE 与 MDE80。若 MDE80 > 4 bp/d，把 T1 降为描述性，或者把检验范围扩到 top 20%。 |
| **B6** | Quantile 技术细节 | 明确 target 已变更，并说明超参适配方式；分位数交叉做 rearrangement 并报告比例；early stopping 用 pinball loss；coverage 用原始标签，并按 board × vol 分组报告。 |

**非阻塞：** 第 7 条 selection channel 的声明；sg0 universe 的定义；C1 与 C2 两个主检验之间的 Holm 校正；ex-BSE 镜头；ideas 登记。

**结论：** 建议执行顺序是 vintage 分歧 → vol 对照 → 再决定是否训练 quantile 模型。C2 保留 stage-1 的统计可预测性检验（科学上有新意）；经济换算按 B4 改为 active-only，否则不跑。
