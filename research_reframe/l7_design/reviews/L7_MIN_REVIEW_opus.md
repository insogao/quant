# L7 MIN v0.1 独立评审（Opus）

- 评审对象：`l7_design/L7_MIN_DESIGN_v0.1.md`
- 日期：2026-12-04。只读，未训练；只检查了 ≤2024 的 parquet schema 和计数。
- **总评：Major。** 方向合理：显式 group 输入绕开了 X 的 ISAB saddle。但有 4 处必须在 PREREG 前修复，否则结果不可解释：PC-2 结构上不可通过；nonsynchronous trading 伪 lead-lag；τ 网格错误；LGBM 内存不可行。

## 0. 数据事实（核查自 `2022.parquet` / `2024.parquet`）
- 列为 `ts(ms, UTC)`、symbol、OHLCV、amount。每日 **241 根 bar**：`09:30` 是集合竞价成交，`09:31…11:30`、`13:01…15:00` 是连续竞价。**bar 以结束时刻标记**，没有 `13:00`。`14:57–15:00` 是收盘集合竞价，大多零成交，15:00 一次撮合。
- symbol 中含 **B 股**：`2xxxxx.XSHE`、`9xxxxx.XSHG`，共约 4.3M 行。另有 BSE（`.XBSE`，约 14.6M 行/年）。设计文档没有写 B 股排除。
- D: 盘剩余 **72 GB**。

## 1. Look-ahead 与泄漏
1. **bar 标签约定（阻断级，要写单测）。** 5 分钟聚合必须用 `bucket = ceil((minute − 09:30)/5)`，按结束时刻计。τ=10:00 的信息集是 label ≤ 10:00 的 bar，入场价是 10:00 那根 bar 的 close；或者更稳妥，用 τ+1 bar 的 VWAP（见 §2.3）。如果按 floor 分桶，`10:00` 这根 bar 会被同时算进特征和 target，造成一分钟泄漏。要加两个单测：一是把 τ 之后的数据打乱，特征必须逐位不变；二是 target 的起点不早于特征的终点。
2. **τ 网格算错。** "每 30 分钟，10:00…14:30，共 10 个"把午休的 12:00 和 12:30 也算进去了。实际只有 7 个：10:00、10:30、11:00、11:30、13:30、14:00、14:30（11:30 和 13:00 的信息集相同）。h 必须用**交易分钟**定义。这样 τ=11:30 的 h=30 是 13:00–13:30。τ=14:30 的 h=30 会落进收盘集合竞价，需要单独标记。行数估算要相应修正。
3. **lag 跨日。** τ=10:00 时当天只有 6 根 5 分钟 bar，12-bar 回看会跨到前一天下午，还会把 overnight gap 混进去。应规定 lag 截断在当日（不足部分用 mask），overnight 和 09:30 竞价作为独立输入。
4. **cluster 重建。** (a) 第 m 月的 cluster 只能用 ≤ m−1 月最后一个交易日的数据，要加断言。(b) **cluster ID 跨月没有语义稳定性**：每月重聚类后编号重新排列，cluster one-hot 和对应的 536 维向量槽位每月都会变义，模型学不到稳定映射。修复：做 Hungarian 最大重叠对齐，或者把 one-hot 换成连续的 correlation-PC loadings。(c) 日线 panel 从 2020 年开始，250 日窗口要到 2021 年初才可用，fold 1 的有效训练期只有约 1 年。这一点要写明，或者改成 120 日窗口。
5. **leader 定义。** 20 日 amount 必须截止到 t−1，不能含当日成交额，否则盘中成交放大会反向定义 leader。top-10% 在小行业中只有 1–3 只，需要设最小数量，比如 ≥5 只。
6. **同时刻 EW 减法。** 对 primary 统计量没有影响：per-τ RankIC 对截面常数平移不变。它只影响 MSE 训练。所以它不会"藏掉"跨股效应，但也说明 market-level timing 原本就不在检验范围内，这一点应在 PREREG 中写明。EW 的成分由 τ+h 时刻的有效性决定，只用于 label，可以接受。
7. **fold purge。** 1 日 purge 对 next-open 足够。z-score 等归一化统计量要在训练期冻结。内部选 epoch 的 time-split 也需要 ≥1 日 purge。
8. **B 股**要在 loader 中断言排除。

## 2. MF 架构与对照
1. **PC-2 结构上无法通过（阻断级）。** MF 的输入只有 group 层面的 leader EW。单只 leader 股的收益最多以约 1/n_leader 的权重出现在某个 group 的 leader EW 中，模型看不到它本身。所以 PC-2 不是检验学习能力，而是检验架构边界。按"任一 control 失败即停止"的规则，整个模块会被这一项必然拖死。修复：把 PC-2 改为描述性的 capability-boundary 诊断，报告检出率随 1/n_leader 的衰减；同时在 PREREG 中明确，pair-specific 效应不在 MF 的检验范围内。
2. **吸取 X 的教训（阻断级）。** PC-1 必须：(a) 只把信号植入 **label**，不植入输入 returns，否则 own lag 会泄漏部分信号；(b) 先对 own 特征正交化，使 MF-own 的 oracle 增量约为 0。X 的 PC-(b) 正是因为 own-feature confound 才让 G0 拿到 IC 0.168。(c) 做 **dose-response**：oracle IC 取 {0.005, 0.01, 0.02, 0.05} 四档，由此得到经验 MDE。X 用的 oracle 0.554 远高于真实信噪比，没有参考意义。NegCtrl 要求每个 seed 用**独立的 permutation**（X 的失败来自单一 permutation 与 scale-invariant rank IC 叠加），并且在 shuffled 和 real 两种 val label 上都报告 Δ。
3. **表达能力。** 用户关心的"AI 链 leader 暴跌对 follower 冲击更大"是**符号非对称**的。`dᵀWg` 对 g 是线性的，表达不了。修复：在 bilinear 项中用 `[g⁺, g⁻]`（ReLU 拆分）。另外，MLP 要用 one-hot 从 536 维中"挑出"自己所属的组，这需要乘性门控，学习效率低。应直接加入 **own-group gathered 特征**：本行业、本 cluster、本流动性分位的 leader/rest 收益。
4. **MF-own 必要但不充分。** MF-full − MF-own 把三类东西混在一起：(i) 行业/因子的 intraday momentum 或 reversal，这是已知的平凡效应；(ii) 跨组信息；(iii) leader→follower lead-lag，也就是用户的假设。建议做成预声明的阶梯：own → +own-group aggregate → +all groups → +leader/rest split。再加一个 **leader placebo**：用同组随机抽取的 10% 替代 leader，看增量是否消失。primary 仍只检验 full − own，阶梯其余部分作描述。参数匹配 ±10% 要说明是加宽 MF-own，还是保留未用的输入维度。
5. **nonsynchronous trading 伪 lead-lag（阻断级）。** Lo–MacKinlay (1990)、Chordia–Sarkar–Subrahmanyam (2011) 指出，在 5 分钟分辨率下，小盘、低流动性股票价格陈旧，会机械地"跟随"大盘龙头。MF-full 的正 Δ 可能全部来自 stale price，而这种收益按陈旧价格无法交易。修复：(a) target 的起点改为 τ 后**跳过 1 根 bar**，用 VWAP 到 VWAP 计算；(b) 加入 "minutes since last trade" 特征；(c) 按流动性五分位分别报告 Δ。只有当 Δ 在 skip-1 设定下且在前两个流动性分位中仍然存在时，才算候选。文献依据：Hou (2007) 研究的正是行业内大公司领先小公司，这为 leader/rest 设计提供了正面支撑，应该引用；同时也说明 stale-price 必须正面处理。

## 3. 统计设计
- primary（daily mean per-τ RankIC、paired、HAC6、Holm m=2、TOST ±0.004）沿用了 a0_vol 的模板，可以接受。需要补充三点：3 个 seed 是 **prediction ensemble 后再算 IC**，而不是对 IC 求平均；IC 同时报告 all 和 ex_limit 两个口径；按 MF 惯例分别报告 ex-BSE 和 ex-2024-09..11。
- **MDE 没有给出。** 用 PC dose-response 和 a0_vol 量级（daily Δ 的 SE 约 0.001）粗估，MDE 约 0.003，接近 TOST 边界 0.004。PREREG 要写入基于 PC 的 MDE。如果 MDE > 0.004，TOST 结论会失效。
- Holm m=2 把"网络是否优于树"和"跨股信息是否有用"并成一个族。可以接受，但要在 PREREG 中写明判定规则：只有 MF 显著才算候选，只有 LGBM 显著时怎么解读。
- O 的 Romano–Wolf：cell 数约为 5 个 w × 8 条规则 + 6 个 R-dip，约 46 个，再乘以 cost/cost-free。stationary bootstrap 的平均 block 长度要 ≥ 10，因为 H5 sleeve 之间有重叠。

## 4. Module O
1. **成交规则。** 买方只需处理**涨停一字**（high=low=涨停价）。跌停锁死时买入可以成交。涨跌停价要按板块计算：主板 10%，创业板/科创板 20%，BSE 30%，ST 5%；用未复权 prev_close 并按 tick 取整。"下一分钟 VWAP"遇到零成交 bar 应顺延到首个有成交的 bar，窗口截止仍未成交则记为不可成交。**不可成交的槽位必须在所有规则下同样处理**（统一现金，或统一用次序替补）。原因是 R-own+/R-rel+ 偏向强势股，更接近涨停，替补规则不同会机械地制造差异。出场（t+6 open）的跌停顺延沿用 `decision_v3`。
2. **基准时点错配。** 入场在 w 时刻，但 EW_univ 从 t+1 open 起算。在与 R0@w 配对时这一偏差会抵消，但和开盘基线比较时不会。修复：EW_univ 从同一时刻的 VWAP 起算。
3. **R-dip 的选择偏差。** (a) C1_POS 偏向 reversal，候选多为跌破 MA5/MA10 的弱势股，限价 L 常常**高于开盘价**，订单实际上可立即成交，于是规则退化为开盘买入。要报告可立即成交的比例，并规定此时成交价为 open（竞价规则下按 ≤L 的竞价价格成交）。(b) touch 不等于 fill：要求 low < L 至少一个 tick 才算成交，另报告 touch 口径作为敏感性分析。(c) MA5、MA10 和昨日 VWAP 在除权日要用 `factor` 调整到当日价格基准。(d) "matched control"的定义不清楚。建议用 **ITT 分解**：在同一批 top-50 名单上，规则 (ii) 的总效应 = 成交名单在 L 与 open 之间的价格改善 + 未成交名单在 10:30 与 open 之间的机会成本，两者都与 R0@open 配对比较。规则 (i) 改变了 N，只作描述。
4. **primary cell 的依据站不住。** Gao, Han, Li & Zhou (2018) 研究的是**市场层面的时序**：首个半小时收益预测最后半小时收益。它没有涉及截面选股，也没有涉及 5 日持有期，15 分钟这个参数更没有出处。A 股的开盘强势更常见的是日内或隔夜反转，而 C1_POS 本身也偏 reversal，这样 R-rel+ 与模型方向相反。修复二选一：(a) 把 primary 改为 {R-rel+, R-rel−}，两侧做 Holm m=2，w 改用文献中的 30 分钟；(b) 保留 w=15，但明确标为 ad hoc 并降级为描述。另外要预先**冻结组合公式**（例如 rank-sum，权重 1:1），否则"combine"本身就是一个 forking path。
5. **delay control。** R0@w 用来隔离"选择"的价值，这是对的。但候选资格还需要第二个条件：R-x@w 必须优于 **open 基线**。D1b 显示 open30 入场要多付 +9.8 bp/RT，2024 年为 +28 bp。只赢 R0 而输给开盘基线的规则没有用处。

## 5. 可行性（RTX 4060 8 GB，31 GB RAM）
- **LGBM 会 OOM（阻断级）。** fold 3 的训练行数约为 5000 × 7 × 242 × 4 年 ≈ 34M，每行约 650 个特征，uint8 bins 就要约 22 GB，再加上 histogram 和原始矩阵，超出 31 GB。修复：按日哈希下采样到约 5M 行，**4 个模型用同一份训练行**。
- **memmap 体积被低估。** 536 维 group 向量逐行存储，每 fold 约 30–60 GB，超出 D: 的 72 GB 余量。修复：group 向量按 (day, τ) 单独存一张表（约 1.7k × 536 / 年，可以忽略），在 GPU 端 gather，逐行只存约 100 维。这样总量约 10 GB，也更容易通过 GPU ≥ 70% gate。MLP 很小，要用大 batch（≥8192），并按日连续读取。
- 特征构建：5 年约 1.5B 分钟行，要用 `common.data` 的按月分块 loader，不要整年加载（单年约 283–316M 行）。

## 6. 其他会让结果不可解释的缺口
- **translation (a) 的 stacking 泄漏。** MF 在 2020–2021 没有 OOS 预测，而 C1_POS 的训练期需要这些预测。直接拼接相当于用 in-sample 特征，必须 cross-fit。
- R-MF 只能和 w=30（10:00）对齐比较，而 MF 的 h=30 与 5 日持有期不匹配。这一点应声明为纯描述。
- 2022–2024 的数据已经用过。按 baseline fragility 的惯例，O 的所有 cell 必须报告 ex-BSE 和 ex-2024-09..11，否则任何正结果都可能只是 BSE 2024 年 10–11 月的效应。

## 阻断项清单（必须在 PREREG 前修复）
1. bar 结束时刻约定 + 5 分钟分桶 + τ 后打乱的单测；τ 网格改为 7 个交易时点，h 按交易分钟定义。
2. PC-2 降级为描述；PC-1 只植入 label、对 own 正交化、做 4 档 dose-response；NegCtrl 每个 seed 独立 permutation。
3. 对 nonsynchronous trading 做 skip-1-bar 的 VWAP target，加 staleness 特征，按流动性分层报告 Δ。
4. cluster ID 跨月对齐（Hungarian 或连续 loadings）；cluster 与 leader 数据截止到 t−1 并断言。
5. LGBM 和 MF 用同一份下采样训练行；group 向量按 (day, τ) 存表、GPU 端 gather；在 loader 中断言排除 B 股。
6. O：不可成交槽位在各规则下统一处理；涨停价按板块计算；EW 基准与入场同时点；R-dip 用 ITT 分解、trade-through 成交、复权 L、报告可立即成交比例。
7. O primary：改为 R-rel± 两侧 Holm 并冻结组合公式，或降级为描述；候选还须优于 open 基线。
8. translation (a) 必须 cross-fit。

建议补充（非阻断）：bilinear 项加 `[g⁺, g⁻]`；加入 own-group gathered 特征；做 own → group → leader 阶梯和 leader placebo；PREREG 写入基于 PC 的 MDE。
