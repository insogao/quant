# 架构师研究笔记（灵感 / 文献 / 外部参照）

## 外部参照（量级核对用）
- Wind 双低指数 2024 年收益 15.53%，最大回撤 8.73%；按价格+转股溢价率排序，每月第三个周五调仓；2018 年以来累计 124%。来源：申万宏源《转债双低指数的优异表现之源》，新浪财经转载，2025-01-09：https://finance.sina.cn/bond/zsyj/2025-01-09/detail-ineekuyn9306337.d.html
  - 用法：对照我们 dl50/dl20 月度 2024 自然年结果，注意调仓日不同（月末 vs 第三个周五）、指数可能含票息。
- 2023 年转债基金：仅约 1/5 取得正收益，中位数 -3.18%，中位最大回撤 -14.12%（东方金诚统计，财联社整理）。S2 双低为负并不离谱。
- 2024 年低价债调整创历史新高，8 月末 <100 元转债 152 只；回撤主因信用事件（岭南违约等）。来源：财联社 https://www.cls.cn/detail/1872967 、上海证券报 https://paper.cnstock.com/html/2024-06/24/content_1934263.htm
- 中信证券 2021-03《风险角度构建转债组合及灵活对冲方法》：2017-01—2021-02 双低等权 10 只年化 11.68%，最低 10% 组合 12.40%，最大回撤 21.87%（第 1 阶段报告已引用）。

## 文献线索
- "Beyond rocket science: A factor model for convertible bond returns", Economics Letters 233 (2023)：转债收益因子模型，可用于第 2 阶段归因框架对照。https://ideas.repec.org/a/eee/ecolet/v233y2023ics0165176523003877.html
- 绝对平价溢价（parity premium）因子：2019–2022 全部中国转债十分组，|溢价| 接近 0 的组合有超额。https://www.atlantis-press.com/article/125986714.pdf （工作论文，结论暂定）
- UVic 硕士论文：LSMC 定价中国转债，价格偏离模型 >10% 的情形有一致模式，可构造超额收益策略。https://dspace.library.uvic.ca/items/1d0b68fc-276f-4630-9395-f3dac66eaa46 （与因子 A 的"相对价值"思路一致，但我们用截面残差而非绝对定价，见交接文档第 8 节）
- 转债与对冲基金套利文献（Delta 中性）：UCC 工作论文 https://www.ucc.ie/en/media/research/centreforinvestmentresearch/wp/wp0701convertible-arbitrage-risk-and-return.pdf

## 灵感 / 待验证想法
1. **"新式双低" = 低纯债溢价率 + 低转股溢价率。** 业内已在从"价格+转股溢价率"转向"债底保护+股性"的组合。本地东方财富估值有 PUREBONDOR（纯债溢价率），可直接构造。与因子 C（信用过滤）天然互补：纯债价值本身含信用利差假设，但口径待核实（P1-08）。
2. **溢价变化再分解**（已派给第 3 阶段任务 1）：双低的"溢价贡献"里区分凸性/债底保护、市场整体估值、相对重估。只有相对重估才算错误定价修复。
3. **搜特类信用尾部**：S2 亏损 45–62% 来自单券。因子 C 应以"提前多少天识别 + 误杀率"为核心指标，而不是收益。
4. 待查：2022-08 新规后（涨跌幅 20%、临停）对短期反转/动量的影响，因子 D 前先查文献。

## 日内信号文献
见 cb_intraday/LIT_REVIEW_SIGNAL_DESIGN.md（流动性供给 Nagel 2012、极端下跌后反转 Rif & Utz 2021、OFI Cont-Kukanov-Stoikov 2014、技术形态检验 Lo-Mamaysky-Wang 2000、止损条件 Kaminski-Lo 2014、三重障碍 López de Prado、T+1 隔夜折价 Qiao & Dam 2020、A 股高频反转研报）。
