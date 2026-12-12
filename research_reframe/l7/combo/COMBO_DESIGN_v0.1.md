# COMBO 组合搜索框架：设计说明 v0.1（待架构师审）

**作者：** L8，2026-12-11。

**依据：** `l7_design/RESEARCH_PLAN_v2.md` §3。

**原则：** 发现期（2013-04..2021-12）可以自由探索；验证期（2022..2024）用于筛选；考试期不碰。台账只作记录。

## 1. 复用的函数（不另写回测引擎）

| 用途 | 复用 |
|---|---|
| 数据跨度、热身、L1_orig 信号、size group、aux 数组（含 `vwap_5m`、`is_st_pit`、`amt20_causal`） | `l7/histx/data_histx.load_histx_span(span, resolve_histx_paths())`，与 S0b 一致 |
| 账本 | `common/exec_v2.run_exec_v2_ledger`，参数为 `LoserExitPolicy(m, h, exit_mode="percentile", exit_q=q, capital=CAPITAL_CNY, lots=True)` |
| 账本口径 | S0b 的 `CFG_LOT_USER`（用户费率、STAR 1 股步进、单手 ≤ 1.5 倍目标金额、PIT ST、stale 60 天）。镜头用 `make_v1_lens_configs()`：canonical / vwap5 / nearlimit50 |
| −3% 卖出限价离场 | `ExecV2Config.sell_limit_below_prev_close=0.03`（已有，Action 6） |
| 分批建仓 N5 | 5 个子账本，`phase_offset` 取 0..4（已有，Action 7），各占 1/5 资金，NAV 相加 |
| 外部预测转信号 | `study_s0b._signals_from_pred_parquet`；B_V1 和融合权重用 `blend.blend_b_v1` 的秩平均口径，权重 w 可调 |
| ex-BSE | `study_concn._filter_signals_ex_bse` |
| 指标 | `study_s0b.summarize_returns` / `compute_logg_pct`（S0b 的 LogG 口径）、`common.stats`（cdar_95、ulcer） |
| 随机对照 | `common/matched_null`：`build_pit_float_mcap_array`、`precompute_strata_plan`、`make_matched_random_signals`，与 S0b 相同（K=50、ρ=0.9） |

**基线复现（开跑前的硬检查）：** 新入口先复现 S0b 锚点 L1_orig、M=30、发现期 ALL，LogG = +38.61%/年，MDD = −43.62%。
- 实测：直接调用 `run_exec_v2_ledger` 1.2 s，LogG 按 log 均值 × 242 计为 38.35%（差别来自年化口径）。
- 换成 S0b 的 `summarize_returns` 后必须逐位对上，否则不开跑。

## 2. 需要改动 `common/exec_v2.py` 的两处（执行引擎，须你批准）

这两处都是**可选参数，默认 None**，不传时与现状逐位一致，用单测锁定。

1. **`m_by_date: dict[Timestamp, int] | None`（仓位缩放）**
   - 每个调仓日有效持股数 `M_eff = round(M × e_t)`，`e_t` 是当日仓位系数；单名目标金额仍是 `NAV / M`，因此 e_t 等于实际仓位比例。
   - 当 `len(pos) > M_eff` 时，在当日开盘按排名从差到好卖出多余的持仓，并照常执行跌停卖出封锁。
   - `ledger.run_loser_exit_ledger` 已有同名参数，接口保持一致。
2. **`group_by_date` + `group_cap: int | None`（申万一级行业持仓上限）**
   - 把现有 `tercile_caps` 分支推广为任意分组：同一行业持仓数达到 `floor(cap × M)` 后，跳过该行业的候选股。
   - 只限制新买入，不强制卖出已有持仓。
   - 行业用 V1 meta 的 `sw_l1`，与 Block D 一致。

## 3. 网格

**市场状态**（t−1 收盘计算，t 日收盘后生成信号，t+1 开盘执行。按你的要求比常规多滞后一天）。指数用中证 1000（`load_index_daily("sh000852")`），宽度用全市场：

| 状态变量 | 阈值（触发即降仓） | 个数 |
|---|---|---|
| 宽度：收盘价在 MA20 之上的股票占比 | < 0.30 / 0.40 / 0.50 | 3 |
| 指数相对 20 日最高的回撤 | < −5% / −8% / −12% | 3 |
| 指数 20 日年化波动 | > 25% / 35% / 45% | 3 |
| 指数相对 MA60 | 收盘 < MA60 / < MA60 × 0.98 | 2 |

- 触发后的仓位 `e ∈ {0.5, 0}`，所以共 11 × 2 = 22 个状态臂，加上"无"共 23 个。
- 行业上限 ∈ {无, 30%, 20%}。**风险覆盖合计 23 × 3 = 69 种。**

**信号与账本：**
- 信号：现在有 L1_orig、L_V1。N_V1 到齐后加 N_V1，以及 L_V1/N_V1 秩融合 w ∈ {.25, .5, .75}（w = .5 即 B_V1），共 6 个。
- 账本：M ∈ {10, 20, 30, 50} × H ∈ {1, 3, 5, 10} × q ∈ {0.2, 0.3, 0.5}（q 的取值方案里没给，这是我的提议）× N5 ∈ {否, 是} = 96 种。
- 离场：到期 / −3% 限价，共 2 种。

**全交叉约 8 万个组合**，不可取。因此分阶段收缩，每一阶段的成绩表都完整保留：

| 阶段 | 内容 | 账本运行次数（2 个信号时） | 单进程耗时（1.2–2 s/次，N5 计 5 次） |
|---|---|---|---|
| A | 信号 × 账本 × 离场 = 384 个组合 × 2 个时段，canonical 镜头 | 约 2,300 | 约 1 h |
| B | 每个信号取 A 中前 10 名账本配置 × 69 种风险覆盖 × 2 个时段 | 约 4,100 | 约 1.8 h |
| C | 总榜前 100：VWAP5 / NearLimit50 × 2 个时段 + 验证期 ex-BSE | 约 500 | 约 15 min |
| D | 总榜前 20：matched-random-30 随机对照，B = 250 × 2 个时段，风险覆盖同样施加在随机账本上 | 约 10,000 | 约 4 h |

- N_V1 到齐后，每加一个信号，A + B 大约增加 1.4 h。
- ex-2024-09..11 只是剔除对应日期后重算指标，不必重跑账本。

**排序：** 发现期和验证期各自按 Calmar 排名，取两者中较差的名次作为主排序。表中同时列出 LogG、MDD、Calmar、换手、Sharpe。

## 4. 并行：需要你拍板

- 账本是纯 Python 逐日循环。当前 venv 是 Python 3.13 标准构建（GIL 开启，`Py_GIL_DISABLED=0`），**多线程对账本没有加速**。
- 合计约 7 h 单进程（2 个信号，A–D）。可选两种做法：
  - **(a) 推荐：单个父进程加 10 个 worker 进程，共享 mmap 只读数组。**
    - 先把 span 的 prepared/aux 数组和各信号落成 `.npy`；worker 用 `np.load(mmap_mode="r")` 共享页缓存，每个只占几百 MB 私有内存。
    - 总 RSS 约 6 GB，墙钟约 45 min。
    - 符合"进程池仅限共享 mmap 数据"的既有约定，但字面上不是"单进程"。
  - **(b) 严格单进程**：A–C 约 3 h；D 先用 B = 100 粗筛（约 1.6 h），前 5 名再补到 B = 250。

## 5. 输出

**文件：** `l7/combo/results/` 下的 `combo_{stageA,B,C,D}.parquet` 和 `COMBO_SCOREBOARD.md`。

**每行**是一个组合的全部参数，加上：
- 发现期 ALL / S1 / S2 / S3 与验证期 ALL / 2022 / 2023 / 2024 的 LogG、MDD、Calmar、换手、Sharpe；
- ex-BSE、ex-2024-09..11；
- 镜头列（C 阶段起）与随机对照的百分位（D 阶段）。

**md 中**展示：发现期和验证期都排进前列的组合，以及按状态变量、行业上限分组的边际表（看哪类覆盖真正降低回撤）。

**台账：** 每个阶段一行，`kind="look"`，记录网格哈希和代码 sha。

## 6. 请确认

1. `exec_v2` 的两处可选扩展（§2）。
2. 并行方式选 (a) 还是 (b)。
3. q 的取值 {0.2, 0.3, 0.5}；状态阈值与降仓档 {0.5, 0}。
4. "t−1 数据、t+1 开盘执行"按字面理解，即比常规多滞后 1 天。若你的本意是常规口径，就改为 t 收盘计算。
