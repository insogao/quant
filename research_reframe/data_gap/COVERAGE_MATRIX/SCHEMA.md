# 统一数据覆盖矩阵 Schema 规范（v0，2026-12-01）

本规范服务于 P3 统一数据治理，设计借鉴 `rootSunc/CNEquity`（Apache-2.0）的 `equitylake_core.coverage` 覆盖台账思想（区分"应有 / 已有 / 问过为空 / 权限或范围受限"），并严格满足本项目 `HOLDOUT_POLICY.md` 封存红线。

## 1. 矩阵粒度与主键

- **主键**：`(symbol, asset_type, trade_date, period)`
- **研究窗口（v0）**：`2020-01-02` 至 `2026-09-30`（共 1,636 个参考交易日，严格满足 `trade_date < 2026-10-01`）。
- **封存红线**：`trade_date >= 2026-10-01` 的行**严禁进入**研究覆盖矩阵的数值分析；若外部数据仅支持整包下载，导入前必须剥离并移交 `holdout/data/` 登记 SHA-256。

| 字段名 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `symbol` | `VARCHAR` | 是 | 标准化证券代码：A 股 `600519.XSHG` / `000001.XSHE` / `920000.XBSE`；可转债 `110072.SH` / `128085.SZ` |
| `asset_type` | `VARCHAR` | 是 | `stock` / `cb`（未来可扩展 `index` / `etf`） |
| `trade_date` | `DATE` | 是 | 北京时间交易日（严格 `< 2026-10-01`） |
| `period` | `VARCHAR` | 是 | `1d` / `5m` / `1m` / `tick` |
| `status` | `VARCHAR` | 是 | 9 类标准状态枚举（见第 2 节） |
| `bar_count` | `INTEGER` | 否 | 实际观测到的 bar/快照条数（未知或无记录时为 `0` 或 `NULL`） |
| `expected_bars` | `INTEGER` | 否 | 该周期正常全日预期 bar 数（`1d=1`, `5m=48`, `1m=241` 含 09:30 竞价或 `240`） |
| `volume_gt0` | `BOOLEAN` | 否 | 当日观测成交量是否严格大于 0（防止把零量填充 bar 误判为可成交） |
| `amount_present` | `BOOLEAN` | 否 | 当日真实成交额是否非空且有限（针对新浪转债日线缺成交额问题） |
| `source` | `VARCHAR` | 否 | 贡献该格观测数据的来源标签（如 `qdc_1m`, `cb_bond_daily_sina`, `tdx_sup_5m`, `none`） |
| `provenance_class` | `VARCHAR` | 是 | 字段溯源三分类：`raw_market` / `rule_reconstructed` / `third_party_derived` / `none` |
| `reason_code` | `VARCHAR` | 否 | 细化诊断标签（如 `zero_volume_filled_bar`, `missing_amount`, `qmt_broker_1m_1y_cap`, `qmt_broker_tick_1m_cap`, `pre_first_obs_unverified`, `in_span_gap_unverified_suspension`） |
| `updated_at` | `VARCHAR` | 是 | 矩阵生成 UTC 时间戳（ISO-8601） |

## 2. 九类标准格子状态（`status` 枚举）

| 枚举值 | 中文名 | 严格判定语义 |
|---|---|---|
| `complete` | 完整 | 已有真实原始行情，且 bar 数达标（`1m=241` 或 `>=240`，`5m>=48`，`1d=1`）、成交量 `>0` 且真实成交额非空。 |
| `partial` | 部分缺失 | 存在部分记录，但 bar 数不足、或关键字段缺失（例如转债日线 `amount IS NULL`，或分钟线少于预期 bar 数）。 |
| `untested` | 未测试 | 尚未向权威外部源查询/验证的格子（例如未向付费源查询的已退市转债 1m）。 |
| `no_permission` | 权限不足 | 已查询或根据官方文档确认当前账号/版本无权限获取（例如 QMT 普通券商版不支持历史 ST `get_his_st_data`、无转债专项数据权限）。 |
| `out_of_history_range` | 超出历史范围 | 超出数据源服务端历史保留窗口（例如 QMT 券商版 1m/5m 仅保留约 1 年、Tick 仅保留约 1 个月；TDX 补采 1m 仅覆盖近期）。 |
| `suspended` | 停牌 | 经独立权威状态源（如 BaoStock `tradestatus=0` / Tushare `suspend_d` / 交易所公告）核实为全天停牌。**禁止仅凭无记录或零量填充自行认定为停牌。** |
| `not_listed` | 尚未上市 | 经证券主数据（上市日 `list_date`）核实，该交易日早于上市日。 |
| `delisted` | 已退市 | 经证券主数据/公告核实，该交易日晚于实际最后交易日/摘牌日。 |
| `unknown` | 未知 | 当前本地数据缺失或全日零量，且尚无独立外部状态源完成核验（例如无全市场停牌表时的跨日缺口、全日零量填充 bar）。 |

## 3. 字段溯源三分类（`provenance_class`）

详细逐字段登记见同目录 [`field_provenance.yaml`](field_provenance.yaml)：

1. **`raw_market`（真实原始行情）**：交易所撮合或官方披露的原始不复权 OHLCV、成交额、真实五档盘口快照、官方涨跌停价（如 Tushare `stk_limit`）、交易所原始停复牌与 ST 标识、官方公告日期。
2. **`rule_reconstructed`（按规则重建字段）**：基于交易所公开规则与前收盘/状态推导出的字段（如用 `pre_close × 涨跌幅比例` 按板块/日期/ST 规则重建的涨跌停价、用 `high=low & open=limit` 构造的一字板代理）。此类字段必须标明规则版本，且不能替代特殊日（新股前 5 日、退市整理期、重组复牌首日）的官方限价。
3. **`third_party_derived`（第三方推导字段）**：由数据商事后加工或统计推导的字段（如东方财富 `PUREBONDVALUE` / `PUREBONDOR`、BaoStock `close * volume / (turn/100)` 反推流通市值、事后下载的复权因子快照 `all.parquet`）。不得未经 PIT 核验即视为历史盘前可知事实。

## 4. 硬性禁止规则

- **禁止插值伪造高频行情**：严禁使用日线（`1d`）或 5 分钟线（`5m`）通过插值、拆分或随机游走伪造 1 分钟（`1m`）行情或 Tick 盘口。
- **禁止将零量填充 bar 视为可成交**：QDC 1 分钟源在部分停牌日存在 241 条 `volume=0` 填充 bar，在未接入独立停牌表前一律标为 `unknown`（`reason_code=zero_volume_filled_bar`），不得标为 `complete`。
- **禁止事后名称/快照倒填历史**：BaoStock `query_all_stock(day).code_name` 经实测为最新简称（如 2020-06-01 将 `000004` 显示为 `国华退`），严禁用于回填历史 ST 或简称。
- **封存边界硬断言**：生成脚本每次运行必须断言 `max(trade_date) < 2026-10-01`。
