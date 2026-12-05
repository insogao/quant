# 多源历史数据缺口修复调研与验证报告（DATA_GAP_RESOLUTION）

- **日期**：2026-12-01
- **研究窗口**：`2020-01-02` 至 `2026-09-30`（严格执行 `HOLDOUT_POLICY.md`，`>= 2026-10-01` 封存数据未用于任何研究统计与样本验证）
- **约束遵守**：未购买任何服务、未注册任何账号、未发送用户个人信息、未调用或修改 `D:\quant\qmt`、未修改或删除任何现有文件、所有第三方代码隔离于 `D:\quant\research_reframe\data_gap\third_party\` 并在独立临时 venv 运行（样本目录 6.67 MB，远低于 200 MB/源与 2 GB 总额上限；进程树内存 ≤ 1.5 GB、CPU 线程 ≤ 2）。
- **标注约定**：凡未在本机实测的能力，均明确标注 **unverified**。

---

## 一、总览：各数据缺口能否解决及对应 `DATA_AUDIT` / `DATA_REQUESTS` 映射

| 缺口编号 / 来源 | 缺口内容 | 能否解决 | 最低成本解法 | 验证状态与证据 | 解决后解锁的研究事项 |
|---|---|---|---|---|---|
| **DATA_AUDIT P0-1** | 沪深历史每日停牌（`tradestatus`） | **可免费解决（沪深 100%，北交 0%）** | **BaoStock** `query_history_k_data_plus`（`tradestatus`） | **已实测**：30 股分层样本中，沪深 `panel` 区间缺失日 **1,086/1,086（100%）** 与零量填充日 **268/268（100%）** 在 BaoStock 中全部标为停牌（`tradestatus=0`）；北交所 0/3 覆盖。 | 清理 QDC 零量填充伪行情、区分真实停牌与数据缺口。 |
| **DATA_AUDIT P0-2** | 沪深历史每日 ST（`isST`） | **可免费解决（沪深 100%，仅二值 ST，不区分 ST/*ST，北交 0%）** | **BaoStock** `query_history_k_data_plus`（`isST`） | **已实测**：覆盖全部 8 只含历史 ST 样本（含退市与摘帽，如 `600518` 康美、`000792` 盐湖、`000004` 国华退等），35,912 交易日中 0 例误标（3 条主板 `|pctChg|>5.5%` 经逐行核对全为低价股 1 分钱舍入效应）。**注意**：禁止用 `query_all_stock.code_name` 回填历史名称（实测为最新名称）。 | 重跑 Phase 1 无前视 ST 过滤、支持 `cb_research` P1-10 正股历史 ST（仅需补公告可知日与 ST/*ST 细分）。 |
| **DATA_AUDIT P0-3** | 历史股票名录与上市/退市日 | **部分免费解决（沪深可，北交缺）** | **BaoStock** `query_stock_basic`（`ipoDate`/`outDate`/`status`）+ `query_all_stock(day)`；北交需 Tushare `stock_basic` 或交易所名录 | **已实测**：BaoStock 返回全部 5 只退市样本与 2 只 ST 退市样本的完整日线及 `outDate`，但 `bj.*` 返回错码 `10004011`（0/3）。 | 消除沪深 A 股幸存者偏差分母；全市场含北交需补北交所历史名录。 |
| **DATA_AUDIT P0-4** | 历史涨跌停价 | **常规日可规则重建（99.97%），官方精确限价需付费** | 免费：**Decimal 精度交易所规则引擎**（基于 BaoStock `preclose + isST` + 板块/日期规则）；精确官方值：**Tushare `stk_limit`**（2,000 积分，约 ¥200/年，**unverified**） | **已实测**：35,912 沪深交易日中 **35,903/35,912（99.975%）** 落在 `Decimal` 四舍五入规则限价内；其余 **9 天**全为无涨跌幅限制特殊日（科创/创业板 IPO 前 5 日 5 天、退市整理期首日 2 天、重组/长停复牌首日 2 天）。 | Phase 1 常规日涨停过滤可直接上线；新股/复牌/退市整理期精确限价需 Tushare `stk_limit`。 |
| **DATA_AUDIT P0-5** | 复权因子独立抽查 | **可免费交叉核验（沪深）** | **BaoStock** `query_adjust_factor` + `CNEquity` 新浪/通达信 `corporate_actions` | **已实测**：2020–2026-09 本地 `all.parquet` 131 条沪深除权日 **131/131（100%）** 命中 BaoStock，113 个可比步进比值 **100%** 在 `1e-3` 内一致；同时发现 BaoStock 存在 8 条独有记录（含 `000002` 2020-11 异常来回跳变 glitch 及 `600518` 2021-12-15 重整转增）。 | 定位两源差异事件，逐事件查公告核实，不盲从单一来源。 |
| **DATA_AUDIT P1-1** | 历史每日股本与市值（含 `cb_research` P1-07） | **可免费获取（个人研究口径）** | 1) **东财 `RPT_F10_EH_EQUITY`**（借 `CNEquity` 适配器，含 `END_DATE` 与 `NOTICE_DATE`、总股本/流通 A 股 `LISTED_A_SHARES`）；2) **BaoStock** `close*volume/(turn/100)` 反推流通市值 + `query_profit_data` 季末总股本；合规商业/高频首选 **Tushare `daily_basic`**（2,000–5,000 积分，**unverified**） | **已实测**：东财 `RPT_F10_EH_EQUITY` 覆盖 **30/30（100%，含 5 只退市股与 3 只北交 920xxx）**，1,825 条变动事件中 `NOTICE_DATE` 非空率 **100%**；用 `LISTED_A_SHARES` 对照 BaoStock `turn` 反推流通股本，35,912 日中 **96.28%** 误差 ≤1%（中位相对误差 `0.0029%`）。注意东财用户协议限制商业再分发。 | 解锁规模中性化、微盘因子控制、转债正股真实市值（替代发行规模代理）。 |
| **DATA_AUDIT P1-2** | 按时点变化的申万一级行业（含 `cb_research` P1-14） | **可免费解决（100% 覆盖）** | **申万宏源研究官方公开文件 `StockClassifyUse_stock.xls`**（由 `CNEquity` 发现，仅 1.17 MB，含 `计入日期`/`更新日期`/6 位 SwClass2021 代码） | **已实测**：实测下载成功（1,167,872 字节），共 12,940 条区间记录、5,942 代码，30 股样本覆盖 **30/30（100%）**，含 **5/5 退市股** 与 **3/3 北交 `920xxx`**。对比 BaoStock `query_stock_industry` 仅为证监会分类、最新快照且 7 只退市股全为空。注意：SwClass2021 对 2021 前区间做过新标准映射，若需纯历史 2014 版编码需另核实。 | 解锁行业中性化、板块启动事件研究与退市正股历史行业归属。 |
| **cb P0-03** | 转债日线缺失成交额（459,984 债券日） | **需付费 API/历史包** | **Tushare `cb_daily`**（2,000 积分起，约 ¥200/年，**unverified**）或 **准数据 `bond_date`** / **米筐 RQData**（**unverified**） | 本次覆盖矩阵复核确认本地 `cb 1d partial = 459,983` 债券日（648 券）；东财免费日线对退市券已证失效。 | 补齐真实日成交额、10% 资金容量约束与放量过滤。 |
| **cb P1-03 / P1-18 / intraday #1** | 已退市可转债 2020–2025 历史 1 分钟线（含开盘 15m VWAP） | **无法免费解决，必须付费采购** | 详见 `PROVIDER_COMPARISON.md`：需先在 **40 只退市债统一验收样本** 上向候选商（**准数据网盘历史包 / 米筐 RQData / Tushare 分钟权限 / BigQuant Pro**）验明退市覆盖率后再采购（当前均 **unverified**）。 | 实测 40 只退市债样本本地覆盖为：**日线 40/40，1m 0/40，5m 0/40**；QMT 普通券商版 1m 仅保留约 1 年，VIP 仅保留约 3 年，均无法覆盖 2020–2023。 | 消除 `cb_intraday` 与 `cb_research` 2024-07 后开盘 15m 执行研究的幸存者偏差。 |
| **cb P1-06 / intraday #2** | 历史可转债五档盘口 Tick（2020–2025） | **无法免费解决，需高档付费买断/订阅** | 候选：**准数据 `bond_tick`**（文档标称 2019 至今、3s 五档快照，**unverified**）或 **米筐 RQData 商业版**（含 `a1~a5/b1~b5`，**unverified**）。 | QMT 券商版 Tick 仅保留 1 个月、VIP 仅 1 年；本地研究窗 `<2026-10-01` 转债 Tick 覆盖为 **0%**（684,629 存续债日全部 `out_of_history_range`）。 | 标定 2020–2023 妖债期与低流动性档真实盘口价差与冲击成本。 |
| **cb P0-01/02, P1-02/04/05/11/12/13** | 退市兑付公告/三板 404xxx/转债余额与强赎公告可知日/付息/财报 PIT | **部分可补，部分仍需专项源** | `CNEquity` 的东财/巨潮适配器可辅助补 A 股 PIT 财报（**unverified** 本机全量）；Tushare `cb_basic/cb_call/cb_price_chg/cb_share` 或米筐 `convertible` 模块可补转债条款与余额变动（**unverified**）；三板 `404xxx` 行情与真实违约回收仍需交易所/全国股转公告专项核验。 | 本地 `DATA_REQUESTS.md` 已记录部分公告事实；本次未触发外部公告抓取。 | 完善信用尾部损失核算与精确条款触发状态。 |

---

## 二、迅投 QMT 官方权限文档核实

动笔前已直接访问并核验迅投官方知识库页面：

1. **权限对比总表**：[VIP 行情用户优势对比 - 迅投知识库](https://dict.thinktrader.net/dictionary/)（页面锚点 `#vip-行情用户优势对比` → `通用功能对比`）：
   - **券商版权限 / 基础版权限**：下载数据-历史范围明确写明为 **`5m-1年`、`1m-1年`、`tick-1个月`**；下载数据-流速：**限制**；可转债专项数据：**不支持**。
   - **投研版（VIP 行情）权限**：下载数据-历史范围明确写明为 **`5m-3年`、`1m-3年`、`tick-1年`**；下载数据-流速：**无限制**；可转债专项数据：**支持**。
2. **历史 ST 接口权限**：[股票数据字典 - 迅投知识库](https://dict.thinktrader.net/dictionary/stock.html)（`ContextInfo.get_his_st_data`）：
   - 官方原文提示：`本函数需要下载历史ST数据(过期合约K线),可通过 界面端数据管理 - 过期合约数据 下载`；`该数据是 VIP权限数据`。
3. **对本项目实测现象的解释**：
   - 本机当前日期为 `2026-12-01`，普通券商版 1 分钟线 1 年窗口的边界约为 `2025-12-01`。这直接解释了 `D:\quant\qmt\docs\WINDOW_DIAGNOSTIC_20261201.md` 中 `2026-11-02`（1 个月前）1m 冷下载成功返回 241 行，而 `2025-09-26`（14 个月前）无论正股 `000001.SZ` 还是转债 `110081.SH` 均返回 0 行的现象。
   - **关键结论**：即便升级 QMT VIP（投研版），其 1m 历史也仅到约 3 年前（`~2023-12`），Tick 仅约 1 年（`~2025-12`），**无法独立解决 2020–2023 年已退市可转债 1m 与五档 Tick 缺口**。

---

## 三、P0 免费 A 股数据源调研与 30 股分层实测验证

### 3.1 四个候选免费源的定性评估与源码审查

| 来源 | 本质与数据覆盖 | 优点 | 缺陷与约束 | 是否推荐复用 |
|---|---|---|---|---|
| **BaoStock** (`baostock==0.9.x`) | 免费匿名 TCP API；沪深 A 股不复权日线、前收盘、`tradestatus`、`isST`、`turn`、估值、复权因子、季报股本、证监会行业，**含退市股**。 | 免注册、无 Token、沪深退市股完整、ST/停牌准确度极高（本机 30 股实测确认）。 | **0% 北交所覆盖**（`bj.*` 报错 `10004011`）；`query_stock_industry` 为证监会分类且退市股为空；`query_all_stock(day).code_name` 为**最新简称而非历史简称**；不提供官方涨跌停价；长会话多年度查询易挂起，需按年切片并断线重登。 | **强烈推荐（沪深 P0 主免费源）** |
| **`rootSunc/CNEquity`** (Apache-2.0, v0.26.0, 1,112 Stars) | 开源 A 股本地数据湖引擎（`equitylake_core` + `cnequity`），支持 86 个数据集、DuckLake 目录、覆盖台账与缺口规划器、版本化历史股票池、多源适配。 | 架构极其严谨、Apache-2.0 可直接复用源码；发现并封装了**申万官方 `StockClassifyUse_stock.xls`（含退市+北交！）**与**东财 `RPT_F10_EH_EQUITY`（含公告日！）**；有完善的 BaoStock 断线重登、代码错配校验、限速熔断与三层质量门禁。 | 仓库本身不附带数据；其 `limit_prices`（涨跌停）、`name_history`（曾用名）与 `convertible_bond_*` 仍依赖可选的 Tushare Token；东财接口受东财用户协议商业限制（已在 `SOURCES.yml` 诚实标注 `restricted`）。 | **强烈推荐复用部分核心模块**（明细见 3.2 节） |
| **`noblechang/a-share-data`** (`FREE_DATA_v0`, 2026-09-25) | GitHub Release 公开快照，时间截止 `2026-09-24`（与本研究封存线高度吻合）：`ashare_pit.duckdb`（955 MiB / 1,001.4 MB）+ `a-share-raw-v0.tar`（884 MiB / 927.55 MB）。据其 `README.md` 与 `DATA_SOURCE_DECISION.md`，完全由 **BaoStock 主源 + 本地涨跌停规则引擎 + 腾讯 ETF + AKShare 审计**构建，覆盖沪深 5,559 股，月度行业为证监会分类。 | 拿来即查、省去数小时 BaoStock 全量抓取时间、截止日期天然避开 `>=2026-10-01` 封存区、附 `SHA256SUMS.txt`。 | **整包 955 MiB 超出本任务 200 MB 单源样本上限**，故未下载；尝试 DuckDB `httpfs` 远程只读挂载时因 GitHub Azure SAS 对 `.wal` 探针返回 403 已按规范中止。因此该 DuckDB 文件本体的内容与完整性标注为 **unverified**。另：其配套工具仓库 `noblechang/a-share-chan-platform` 返回 404；不含北交所、不含申万行业、涨跌停为规则推算。 | **待用户批准放宽单源下载上限（1 GB）后可下载复核**，作为全市场快速冷启动缓存，但不可替代北交/申万/官方限价。 |
| **`2131614483/free-data`** (MIT, 2026-08) | 个人量化工具集 + 100 个聚宽社区策略 SKILL + 4 份数据源调研笔记。 | 记录了 Windows 本地代理干扰东财 requests 的排障经验（`no_proxy='*'`）。 | **仓库不含任何市场数据**（其依赖的本地 `csmar.db` 为上海对外经贸大学学术授权，未上传且禁再分发）；代码多处硬编码个人绝对路径。 | **无直接数据价值，不建议复用代码**。 |

### 3.2 `rootSunc/CNEquity` 可复用源码清单（Apache-2.0 审计）

经只读审查 `D:\quant\research_reframe\data_gap\third_party\CNEquity\src\`，以下模块工程质量高、无侵入性，最适合复用或移植到本项目：

1. **覆盖台账与缺口规划器**：
   - `src/equitylake_core/coverage.py`：定义 `Coverage` / `Cell` 与追加式 `_attempts` 台账（显式区分 `empty`、`partial`、`complete` 与确认期 `settle`），避免用“行不存在”盲猜“无数据”。
   - `src/equitylake_core/plan.py`：`owed()` + `plan_dataset()` 严格把每个格子划分为 `covered / empty / gap / blocked / not_due`，只读规划、不发网络请求，天然支持中断续跑。
2. **无幸存者偏差历史股票池**：
   - `src/cnequity/query/universe.py`：清晰分离 `all_a`（含北交）与 `all_a_sh_sz`、排除 B 股/CDR（`689xxx`）/ETF，并要求严格查询具备完整 ST/停牌证据，证据不足直接 fail-closed 报错。
3. **可直接独立移植的免费数据适配器**：
   - `src/cnequity/datasets/industry_members/sw.py` + `geotrust_g2_tls_cn_rsa4096.pem`：通过补齐申万官网缺失的 GeoTrust 中间证书（不做不安全的 `verify=False`），直接拉取官方 `StockClassifyUse_stock.xls` 并展开时点申万一/二/三级行业区间。
   - `src/cnequity/datasets/trading_status/baostock_st.py` & `src/cnequity/datasets/daily_bars/baostock_delisted.py`：封装了 BaoStock 按年切片、响应代码身份校验（防止串码）、断线重登退避与 `601313 -> 601360` 更名别名处理。
   - `src/cnequity/datasets/share_structure/source.py`：按时间窗分页拉取东财 `RPT_F10_EH_EQUITY`，完整保留变动生效日（`END_DATE`）与公告日（`NOTICE_DATE`）。
   - `src/cnequity/datasets/valuation_metrics/baostock.py`：标明 `float_mv_basis` / `total_mv_basis` 字段口径，防止把 `turn` 反推市值与官方股本市值混为一谈。

### 3.3 30 只分层样本实测验收结果

样本清单保存在 [`p0_sample30_roster.csv`](samples/p0_sample30_roster.csv)（严格 `< 2026-10-01`，覆盖 2020–2026-09 全部年份）：
- **主板沪市（5）**：`600519`、`600036`、`601318`、`600900`、`601988`
- **主板深市（4）**：`000001`、`000002`、`000858`、`002594`
- **创业板（4）**：`300750`、`300059`、`300015`、`301269`（2022 IPO）
- **科创板（4）**：`688981`（2020 IPO）、`688111`、`688008`、`688256`（2020 IPO）
- **北交所（3）**：`920000.XBSE`（2020）、`920001.XBSE`（2022）、`920002.XBSE`（2024）
- **已退市股（5）**：`300104` 乐视退（2020）、`002450` 康得退（2021）、`000585` 东电退（2022）、`002503` 搜于特（2023）、`600297` 广汇汽车（2024）
- **曾 ST 股（3）**：`600518` 康美药业（摘帽）、`000004` 国华退（2026 退市）、`002002` 鸿达兴业（2024 退市）
- **长期停牌股（2）**：`000670` 盈方微（缺 578 日）、`000792` 盐湖股份（缺 298 日且曾 `*ST`）

原始机器汇总见 [`summary_metrics.json`](samples/p0_validation_results/summary_metrics.json)，全量不一致明细均独立存放在 [`samples/p0_validation_results/`](samples/p0_validation_results/)。

#### (1) 不复权 OHLC、成交量与成交额一致率

| 对照组合 | 可比样本量 | `open` | `high` | `low` | `close` | `volume` | `amount` | 全部不一致明细文件 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`panel.parquet` vs QDC 1m 直接聚合**（全 30 股） | 39,062 股日 | **100.000%**（≤1e-3） | **100.000%**（≤1e-3） | **100.000%**（≤1e-3） | **100.000%**（≤1e-3） | **100.000%**（≤0.01%） | **100.000%**（≤0.01%） | [`mismatches_panel_vs_qdc.csv`](samples/p0_validation_results/mismatches_panel_vs_qdc.csv)（0 行） |
| **BaoStock vs `panel.parquet`**（27 只沪深交易日；北交 0/3） | 35,912 股日 | **99.9443%**（≤0.01 元，20 处） | **99.9777%**（≤0.01 元，8 处） | **99.9276%**（≤0.01 元，26 处） | **99.9916%**（≤0.01 元，仅 3 处） | **99.8162%**（≤1%，66 处；≤0.1% 为 91.87%） | **99.9527%**（≤1%，17 处；≤0.1% 为 99.87%） | [`mismatches_baostock_vs_panel.csv`](samples/p0_validation_results/mismatches_baostock_vs_panel.csv)（109 行） |
| **东财 `push2his` vs `panel.parquet`**（3 只北交 + `600297`/`600519`） | 5,618 股日 | **98.6828%**（74 处） | **94.0726%**（333 处） | **95.7814%**（237 处） | **99.9644%**（仅 2 处） | **99.7508%**（≤1%，14 处） | **99.7330%**（≤1%，15 处） | [`mismatches_eastmoney_vs_panel.csv`](samples/p0_validation_results/mismatches_eastmoney_vs_panel.csv) |

**不一致根因核查**：
- **BaoStock vs Panel 的 3 处收盘价差异（>0.01 元）**：全部发生在 2020 年 7 月深市股票（`000585` 2020-07-14、`002503` 2020-07-09 与 2020-07-14），对应 `panel` 成交量均较 BaoStock 少约 17%–23%，指向 QDC 原始 1m 源在 2020 年 7 月个别深市交易日存在尾盘截断。
- **BaoStock vs Panel 成交量 0.1% 级微小差异（中位相对差 `0.00148%`）**：主要源于集合竞价/零股/盘后定价交易口径与 1 分钟切片聚合的微小差异（成交额中位相对差仅 `2e-8`）。
- **东财 vs Panel 北交所 `high`/`low` 差异**：集中在 `920000` 2021 年精选层早期，两源 `close` 与 `volume` 一致（收盘一致率 99.96%），但 QDC 1 分钟线未完整捕捉盘中极值影线。

#### (2) 停牌核验（100% 确认）

| 检查项（27 只沪深股；北交 BaoStock 不可用） | 样本数 | BaoStock `tradestatus=0`（确认停牌） | BaoStock `tradestatus=1`（正常交易） | BaoStock 缺失 | 确认率 | 明细文件 |
|---|---:|---:|---:|---:|---:|---|
| `panel` 首末观测日之间的**缺失交易日** | 1,086 | **1,086** | 0 | 0 | **100.00%** | [`suspension_panel_missing_days.csv`](samples/p0_validation_results/suspension_panel_missing_days.csv) |
| `panel` 中存在记录但**全日零成交量**的交易日 | 268 | **268** | 0 | 0 | **100.00%** | [`suspension_panel_zero_vol_days.csv`](samples/p0_validation_results/suspension_panel_zero_vol_days.csv) |
| BaoStock 独有交易日（含末次成交后停牌至摘牌日） | 1,313 | **1,313** | 0 | — | **100.00%** | [`baostock_only_days.csv`](samples/p0_validation_results/baostock_only_days.csv) |

**关键结论**：在 27 只沪深样本上，QDC/panel **没有漏掉任何正常交易日**，且全部 268 个零量填充 bar 经独立源证实 100% 为停牌日（验证了 `DATA_AUDIT.md` 禁止将零量填充视为可成交的论断）。

#### (3) ST、涨跌停价、复权因子、历史市值与行业跨源对照

| 维度 | 核心一致率 / 覆盖率 | 发现的关键异常与工程警示 | 明细文件 |
|---|---|---|---|
| **ST 状态**（BaoStock `isST`） | 沪深 27/27 完整；8 只曾 ST 样本区间全部精确命中（如 `600518` 2020-01-02~2024-07-03 共 1,090 日、`000792` 停牌摘帽前 389 日、`000004` 至退市整理前一日 555 日）；**0 例误标**。 | 1) 主板 ST 仅 3 日 `|pctChg|>5.5%`（`002503` 2 日、`002002` 1 日），逐行复核全系 0.5–0.7 元低价股 1 分钱最小报价单位舍入导致（如 `0.72×0.95=0.684→0.68` 即 `-5.56%`）；2) `query_all_stock(day).code_name` 返回**当前最新名称**（2020-06-01 显示 `000004` 为 `国华退`），绝不可用作历史名称；3) 不区分 `ST` 与 `*ST`，且北交覆盖 0%。 | [`st_summary_by_symbol.csv`](samples/p0_validation_results/st_summary_by_symbol.csv) |
| **涨跌停价**（规则引擎 vs 实测高低价） | 35,912 沪深交易日中 **35,903/35,912（99.975%）** 严格落在规则区间内（采用 `Decimal` 四舍五入）。 | 全部 **9 条真实越界日** 均为交易所法定无涨跌幅限制日：科创/创业板新股前 5 日（5 日：`688981`/`688256`/`301269`）、退市整理期首日（2 日：`000004` 2026-06-23、 `000585` 2022-04-28）、重组/长停复牌首日（2 日：`000792` 2021-08-10、`000670` 2022-08-22）。另暴露 1 个经典实现坑：`600518` 2024-03-12 前收 `1.90`、5% 涨停，二进制浮点 `1.90*1.05=1.9949999...` 会误舍入为 `1.99`，必须用 `Decimal` 得 `2.00`。 | [`price_limit_rule_exceptions.csv`](samples/p0_validation_results/price_limit_rule_exceptions.csv) |
| **复权因子**（BaoStock vs 本地 `all.parquet`） | 2020–2026-09 本地 131 条沪深事件 **131/131（100%）** 日期命中，113 个可比单次步进比值 **100%** 一致（≤1e-3）。 | BaoStock 多出 8 条独有事件：其中 `000002` 在 2020-11-16/19/20 出现 `115.094→112.153→115.094` 的明显源端异常跳变；`600518` 2021-12-15 为重整转增除权日，本地 `all.parquet` 无当日记录，建议后续逐事件核对公告。 | [`adj_factor_reconciliation.csv`](samples/p0_validation_results/adj_factor_reconciliation.csv) |
| **历史股本与流通市值**（东财 `RPT_F10_EH_EQUITY` vs BaoStock `turn` 反推） | 东财覆盖 **30/30（含退市与北交）**、`NOTICE_DATE` 100% 非空；用 `LISTED_A_SHARES` 对照 BaoStock 反推流通股本，**96.28%** 误差 ≤1%（中位差 `0.0029%`）。 | **发现 A+H 陷阱**：若误用 `UNLIMITED_SHARES`（含 H 股），与 BaoStock 一致率骤降至 66.46%，必须使用 `LISTED_A_SHARES`（流通 A 股）；剩余 >5% 差异主要集中在 `300015` 爱尔眼科（1,027 日），系两源对送转/限售解禁流通股本更新口径差异所致。 | [`mismatches_mcap_bs_vs_em.csv`](samples/p0_validation_results/mismatches_mcap_bs_vs_em.csv) |
| **历史行业分类**（申万官方 XLS vs BaoStock） | **申万 `StockClassifyUse_stock.xls`**：**30/30（100%）**，含 5/5 退市与 3/3 北交 `920xxx`，带精确 `计入日期`。 | BaoStock `query_stock_industry` 仅返回证监会分类、更新日为最新快照（2026-11-30），且 **7 只已退市股行业全部为空**（覆盖率 20/30），不能用于无偏行业研究。 | [`sw_industry30.csv`](samples/sw_industry30.csv) / [`baostock_industry30.csv`](samples/baostock_industry30.csv) |

---

## 四、P1 已退市可转债历史分钟与盘口缺口摘要

完整 6 家供应商 7 维度横向对比及分预算最低成本采购方案见 **[`PROVIDER_COMPARISON.md`](PROVIDER_COMPARISON.md)**。核心结论：

1. **统一验收样本已建立**：从 746 条集思录退市名录中按年份（2020–2026-09）、交易所（沪 15 / 深 25）及退出类型（异常/违约/转退 10、强赎 14、到期 8、小规模低流动性 8）分层抽取 **40 只纯可转债**（剔除 `132xxx` 可交换债），保存于 [`p1_delisted_cb_sample40.csv`](samples/p1_delisted_cb_sample40.csv)。本地实测覆盖：**日线 40/40，1m 0/40，5m 0/40**。
2. **域名安全预警**：任务书列出的 `https://tushare.indevs.in/quant/trading-data/` 经核实**绝非 Tushare 官方或授权镜像**，而是挂载于免费公开二级域名服务（`indevs.in`）的个人灰色二道贩子/中转代理导航站（微信 `dreamsjtuai`，售卖未授权打包历史包、RQDataC/Tushare API 中转甚至跨境开户指导）。**严禁在该站注册、付款或输入任何 Token。**
3. **注册墙停机汇报**：其余 4 家正规平台（准数据网盘样例在百度网盘提取码 `25rv`、米筐 RQData 需试用 License、BigQuant Pro 与同花顺 SuperMind 需账号登录）以及 Tushare Pro 官方均需要用户决策是否注册/联系客服获取 40 只退市债样本后再验货；本轮严格遵守约束，未注册账号，其退市覆盖率与真实数据质量统一标为 **unverified**。

---

## 五、P3 统一数据治理与覆盖矩阵初版（v0）

交付目录：[`COVERAGE_MATRIX/`](COVERAGE_MATRIX/)
- 规范文档：[`SCHEMA.md`](COVERAGE_MATRIX/SCHEMA.md)（9 类格子状态枚举、3 类字段溯源分类、禁插值伪造高频红线、`date < 2026-10-01` 封存硬断言）
- 字段溯源登记表：[`field_provenance.yaml`](COVERAGE_MATRIX/field_provenance.yaml)
- 生成脚本：[`build_coverage_matrix.py`](COVERAGE_MATRIX/build_coverage_matrix.py)
- 初版矩阵与汇总：[`coverage_matrix_v0.parquet`](COVERAGE_MATRIX/coverage_matrix_v0.parquet)（**16,502,332 格，1.24 MiB ZSTD，`max_trade_date=2026-09-30`**）、[`coverage_summary_v0.csv`](COVERAGE_MATRIX/coverage_summary_v0.csv)、[`coverage_summary_by_year_v0.csv`](COVERAGE_MATRIX/coverage_summary_by_year_v0.csv)

**本地现有数据覆盖矩阵汇总（2020-01-02 至 2026-09-30，1,636 个交易日）**：

| 资产类型 | 周期 | `complete`（完整） | `partial`（部分缺失） | `unknown`（未知/待外部核验） | `out_of_history_range`（超历史窗） | `untested`（未测试） | `not_listed` / `delisted` |
|---|---|---:|---:|---:|---:|---:|---:|
| **A 股（5,799 标的）** | `1m` | 8,056,202 | 0 | 1,430,962（含零量填充与未核验上市/退市/停牌） | 0 | 0 | 待接全市场主数据与 BaoStock 后拆分 |
| **可转债（1,072 标的）** | `1d` | 215,399 | **459,983**（新浪缺成交额） | 9,247 | 0 | 0 | 495,165 / 573,998 |
| **可转债（1,072 标的）** | `5m` | 110,230（仅 301 存续券） | 0 | 0 | **565,055** | 9,344 | 495,165 / 573,998 |
| **可转债（1,072 标的）** | `1m` | 16,885（仅 301 存续券） | 0 | 0 | **614,182** | 53,562 | 495,165 / 573,998 |
| **可转债（1,072 标的）** | `tick` | **0** | 0 | 0 | **684,629**（存续债日 100% 缺口） | 0 | 495,165 / 573,998 |

---

## 附录 A：P2 QMT 批量补库参考资料（仅公开文档，交由架构师转 QMT 专职 Agent）

> 本轮**未调用、未修改**任何本地 QMT 文件或桥接进程。以下为调研迅投官方文档时整理的批量补库参考机制，均属官方文档描述，本机实效需由 QMT Agent 独立验证（**unverified**）：

1. **客户端界面原生补充与定时下载**（出处：[迅投知识库 - 快速开始](https://dict.thinktrader.net/innerApi/start_now.html)）：
   - **手动多日期范围补充**：客户端左上角 `操作 -> 数据管理 -> 补充行情`，支持按周期、板块、起止日期批量下载历史行情（历史 ST 则需在 `数据管理 -> 过期合约数据` 下载且需 VIP 权限，见 [stock.html](https://dict.thinktrader.net/dictionary/stock.html)）。
   - **每日定时自动下载**：客户端右下角点击 `行情 -> 批量下载`，勾选 `定时下载` 后可在设定时间自动更新本地缓存，避免依赖逐代码轮询脚本。
2. **多标的批量下载接口 `download_history_data2`**（出处：[迅投知识库 - xtdata 原生接口](https://dict.thinktrader.net/nativeApi/xtdata.html)）：
   - 原型：`xtdata.download_history_data2(stock_list, period, start_time='', end_time='', callback=None, incrementally=None)`
   - 支持直接传入 `stock_list` 列表与 `start_time`/`end_time`（8 位 `YYYYMMDD` 或 14 位 `YYYYMMDDHHMMSS`），并支持 `incrementally=True` 从本地末尾增量续下（注意：当前 v3 桥仅白名单了单日 8 位单标的，且普通券商版仍受 1m 1 年 / Tick 1 个月服务端历史范围硬限制）。
3. **封存隔离提醒**：若 QMT Agent 启用客户端定时下载或批量补库，所有 `>= 2026-10-01` 落盘数据必须先隔离至 `holdout/data/` 并登记 SHA-256，严禁混入研究目录。
