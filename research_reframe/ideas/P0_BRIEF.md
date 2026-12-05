# 第 0 层体检任务书：P0-1 / P0-3 / P0-4（2026-11-30）

依据：`D:\quant\research_reframe\ideas\IDEAS_SYNTHESIS.md` 第 2 节第 0 层。本次只做 P0-1、P0-3、P0-4，这三项只用日频面板和少量日线数据。**P0-2（需要扫描分钟数据）这次不做**，等 GPU 空闲后另行安排。

## 背景必读
- `D:\quant\quant_sync_20261130\HANDOFF_20261130.md`
- `D:\quant\research_reframe\DATA_AUDIT.md`
- `D:\quant\research_reframe\README.md`
- `research_reframe\reports\PHASE1_BASELINES_V2.md`、`PHASE1_V2_ADDENDUM.md`
- 原始思路：
  - `ideas\IDEAS_A_ml_video.md` 的 A3（价差成本）；
  - `ideas\IDEAS_W3_A.md`（创业板天然实验）；
  - `ideas\IDEAS_W1_A.md` 的作弊上界、`ideas\IDEAS_W1_C.md` 的 E2 信息价值、`ideas\IDEAS_C_physics_neuro.md` 的 E1 S-map。

## 可用资源
- **面板：** `research_reframe\data\panel.parquet`（807 万行，含 open/high/low/close/amount/prev_close/factor/hold_resid1/5 等）。
- **可复用代码（只读导入）：** `research_reframe\decision_v2.py`（成本模型、at_limit、prepare_market）、`portfolio_v2.py`、`addendum.py`（风格因子、HAC 回归）、`benchmark.py`（hac、split_masks）、`ranking_v2.py`（daily_ic）。
- **L3Rank 的预测：** 迁移包里没有预测文件。需要时用 `models_v2` 的 booster 重新预测，方法见 `D:\quant\research_reframe\tools\repro_l3.py`，它已经验证能精确复现 IC。把重建的测试期预测存到 `research_reframe\data\p0\l3_predictions\`。
- **注意：** 这是对 Phase 1 已经公开的测试期（2022–2026-09）做诊断。预测是冻结的，不重训、不调参，不算新的模型选择。但每个分析都要先预登记，再计入 attempts.jsonl（trial_family='p0_diagnostics'）。

## P0-1：按最小价位重算价差成本
- 价差成本改为：单边半价差 = max(5bp, 0.5 × 0.01 元 / 成交价)。主板、创业板、科创板、北交所的最小价位都是 0.01 元，执行前核对一遍。
- 其余成本（佣金、最低 5 元、印花税、冲击）不变。用 V2 的同一引擎、同一策略（L3Rank、H5 缓冲、N50、宽口径、100 万元、净收益），给出新旧成本下的结果。
- 按买入价格档（<3、3–5、5–10、10–20、>20 元）分组报告：L3Rank 的 IC、组合净收益贡献、成交笔数。
- 预登记的判断：如果新成本下净年化下降超过一半，或者收益主要集中在 <5 元的价格档，就判定"Phase 1 的部分收益是买卖价反弹或低价股成本被低估"，写进结论。

## P0-3：创业板 2020-08-24 涨跌幅 ±20% 天然实验
- **设计：** 三重差分。
  - 板块：创业板（300/301）vs 深市主板；
  - 时间：改制前（2019-08-24 至 2020-08-21，面板从 2020-01 开始，以实际为准）vs 改制后；
  - 当日涨幅档：收盘约 +10%（改制前在主板就是涨停）vs +7% 至 +9%。
  - 因变量：T+1 开盘到 T+2/T+6 开盘的可成交收益（复用 hold_resid1/5 的定义），以及 T+1 开盘是否在候选涨停价。
- **要回答：** "买不进的涨停股"随后的收益，是规则造成的机械截断，还是信息？如果改制后创业板 +10% 档的后续收益依然存在且可以买到，就是信息，并且说明 20% 板块上 +10%~+20% 这一段是可交易的版本。
- **注意：**
  - 2020-08-24 起的前 5 个交易日，存量创业板股票的规则有特殊安排，需要核实，必要时剔除；
  - 新股前 5 日不设涨跌幅限制；
  - 没有 ST 数据，可能有少量 ST 股混入，要说明影响方向；
  - 按交易日聚类，事件同股 5 日内去聚类；
  - 安慰剂：用 2019 年或 2021 年的同一个日历日做伪改制日，并做"深主板 vs 沪主板"的安慰剂对照。

## P0-4：择时与门控的信息价值上界
- **作弊上界：** 构造几个风格篮子（微盘 / 反转 / 等权 / 中证 1000，复用 addendum 的因子构造）。一个允许看到**下一期**真实风格收益的作弊择时规则，最多能比买入持有多赚多少？这是任何择时方法的上界。
- **可实现部分：** 用 T 日已知的状态变量预测下一期的风格赢家，计算两者的互信息（离散化方式要预登记），以及简单滚动规则能实现上界的百分之多少。状态变量包括：市场波动、成交额、涨停家数、跌停家数、微盘相对强弱、反转腿收益的离散度。
- **S-map 状态依赖检验：** 对微盘多空、反转多空的日收益序列，检验非线性预测技巧是否随 θ（局部加权参数）增大而提高。参考 Sugihara 1994。
- **判断：** 如果可实现部分接近 0（预登记：互信息的置换检验 p > 0.1，且滚动规则实现的上界比例 < 10%），就判定"择时类方案（S2 风险闸门、S3 择日）整体降级"。

## 输出
- 中文报告：`D:\quant\research_reframe\ideas\P0_RESULTS.md`。**开头先放收益表**（ALL/S2/S3 的年化、最大回撤、夏普、累计收益），然后是每项的结论、证据和图表路径。
- 中间产物放在 `D:\quant\research_reframe\data\p0\`；代码放在 `D:\quant\research_reframe\p0\`，新目录。
- 每项分析先在报告的"预登记"一节写明假设、指标、判断阈值和对照，再运行。

## 约束
- 只用 CPU：polars/numpy 的线程数 ≤ 6，**进程内存 ≤ 4GB**。另有一个 GPU 训练代理在同时运行，系统内存比较紧张。用 lazy/streaming 方式读取，按需选列。
- 不读取任何 2026-10-01 及以后的数据（`research_reframe\holdout\HOLDOUT_POLICY.md`）；面板本身截至 2026-09-30。
- 不修改现有文件，只追加 attempts.jsonl；不删除任何文件。
- 环境：`D:\quant\.venv\Scripts\python.exe -X utf8`。
