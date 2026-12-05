# 多源历史数据缺口修复专项（来源：用户的另一位 AI 的建议；架构师补充，2026-12-01）

## 背景与已知缺口
- 项目概况：`D:\quant\quant_sync_20261130\HANDOFF_20261130.md`。
- 缺口清单：
  - `D:\quant\research_reframe\DATA_AUDIT.md`（全 A 股 P0/P1）；
  - `D:\quant\cb_research\DATA_REQUESTS.md`、`D:\quant\cb_intraday\DATA_REQUESTS.md`（转债）；
  - `D:\quant\qmt\docs\DATA_INVENTORY.md`、`D:\quant\qmt\docs\WINDOW_DIAGNOSTIC_20261201.md`（QMT 已经能拿到和拿不到的部分）。
- QMT 已确认的情况：
  - 普通版能补近期分钟线；
  - 拿不到较早的分钟线；
  - 历史 ST 为空，状态未知；
  - `stoppricedata` 在普通 QMT 桥中不支持。
  - 迅投官方权限文档写明：普通券商版 1m/5m 历史约 1 年，Tick 约 1 个月；VIP 版分钟约 3 年，Tick 约 1 年。动笔前请先核实这份文档的出处并给出链接。
- 现有数据：
  - 全 A 股 1 分钟原始数据 2020-01 至 2026-09（QDC），日频面板 `research_reframe\data\panel.parquet`；
  - 转债日线含退市债（`cb_quant_db`）；
  - 退市债候选名录 `D:\quant\cb_quant_db\data\exit_sources\jisilu_delisted_snapshot.parquet`，746 条。

## P0：免费历史数据补充（历史 ST、停牌、退市证券、涨跌停价、历史市值、行业分类）
调研并用小样本验证以下来源：
- https://github.com/noblechang/a-share-data ：优先验证它的 DuckDB 公开快照。快照据称截止 2026-09-24，与我们的研究分界线吻合。
- https://github.com/rootSunc/CNEquity ：审查其覆盖台账、缺口规划器、历史股票池和多源适配机制，评估哪些源码可以复用。
- https://github.com/2131614483/free-data
- BaoStock：免费接口，日线自带 isST、tradestatus、复权因子等字段。逐项核实历史行业、退市股覆盖范围，以及是否提供涨跌停价。

**验收方法：** 抽 30 只股票做分层样本，覆盖主板、创业板、科创板、北交所、已退市股、曾经 ST 过的股票、长期停牌股，以及 2020 年至 2026-09 的各个年份。把各来源的数据和我们已有的数据逐项对照：
- 不复权 OHLC、成交量与成交额，对照面板和 QDC 分钟线聚合出的日线；
- 停牌：面板里缺失的交易日，在各来源中是否被标为停牌；
- ST 与涨跌停价：在多个来源之间相互对照。

对每个字段、每个来源，给出一致率和全部不一致样本的明细。**不得未经审计就覆盖现有研究数据库**，新数据单独存放。

## P1：退市可转债的历史分钟数据与盘口
逐一调研：
- https://docs.zhundata.cn/hist-data-cloud.html
- https://rqopen.ricequant.com/doc/rqdata/python/convertible-mod
- https://bigquant.com/data/datasources/cn_cbond_bar1m
- https://tushare.indevs.in/quant/trading-data/ （**注意：这个域名不是 Tushare 官网 tushare.pro，先核实它是否为官方站点或授权镜像，可疑就直接标注出来，不要注册**）
- https://quant.10jqka.com.cn/view/dataplatform/detail/209

每个来源确认以下几点：
1. 2020–2025 年的历史覆盖情况；
2. 已退市转债的覆盖比例；
3. 能否同时拿到对应正股的分钟线；
4. 历史 Tick 是否包含五档盘口；
5. 数据量、实际报价、授权范围、下载方式；
6. 能否一次性买断历史归档；
7. 有没有免费样本，试用条件是什么。

**验收样本：** 从 746 条退市债名录中分层抽 40 只，覆盖不同年份、交易所，以及正常强赎、到期、异常退市（违约、转退）、低流动性这几种情况。**所有供应商都用这同一套样本来比较，不能只测仍在交易的证券。** 如果需要注册才能拿到免费样本，**先停下来汇报**，由用户决定是否注册，**不要使用用户的任何个人信息去注册**。

## P2：QMT 批量补库（**不归你负责**）
这一项由专职的 QMT agent 负责。你**不要调用、不要修改** `D:\quant\qmt` 或 QMT 桥。如果调研中看到与 QMT 补库相关的资料（客户端原生定时下载、多日期范围下载），记进报告的附录，由架构师转交。

## P3：统一数据治理
- 设计一个"证券 × 交易日 × 周期"的覆盖矩阵（schema 加上用现有数据生成的初版）。每个格子的状态分为：完整、部分缺失、未测试、权限不足、超出历史范围、停牌、尚未上市、已退市、未知。
- 区分三类字段：真实原始行情、按规则重建的字段（比如用前收盘乘涨跌幅比例推出的涨跌停价）、第三方推导的字段。
- **禁止用日线或 5 分钟线插值伪造 1 分钟行情。**
- 封存规则不变：2026-10-01 及以后的数据不得进入研究和调参（`research_reframe\holdout\HOLDOUT_POLICY.md`）。下载样本时显式过滤掉这个日期之后的行；如果来源只能整包下载，那么 ≥2026-10-01 的部分只做完整性检查，并登记哈希。

## 交付（放在 `D:\quant\research_reframe\data_gap\`）
- `DATA_GAP_RESOLUTION.md`：每个缺口的解决方案、证据、尚未验证的事项，以及预计能解决哪些研究缺口（对应 DATA_AUDIT 中的条目）。
- `PROVIDER_COMPARISON.md`：各供应商对比表，以及**成本最低的采购方案**（列出不同预算档位分别能解决什么）。
- `COVERAGE_MATRIX/`：schema、生成脚本，以及初版矩阵（parquet）。

## 约束
- 只做免费样本验证和价格调研。**不自动购买，不提交付款信息，不擅自启动大规模下载。** 单个来源的样本 ≤ 200MB，合计 ≤ 2GB。
- 遵守各站点的使用条款和 robots 规则；遇到 403、验证码、登录墙就停，不绕过。不分享凭据。不把用户的个人信息（邮箱、账号、姓名）放进任何外部请求。
- 第三方代码克隆到 `D:\quant\research_reframe\data_gap\third_party\`，按不可信代码处理：只读源码，在**独立的临时 venv** 里运行，不要装进 `D:\quant\.venv`，也不要运行任何自动启动或写入现有数据库的功能。
- 本机有 GPU 训练在跑，内存紧张：进程树 ≤ 3GB，CPU 线程 ≤ 4。
- 不修改、不删除任何现有文件。
- 凡是没在本机实际验证过的能力，一律标注 **unverified**。引用的文献、文档链接必须真实存在。
