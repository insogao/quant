# 代码审计 2026-12-11（只读排查，起因：A4 标签事故）

**审计人：** 独立评审（Opus 5.5），只读。没有修改任何代码或数据，没有训练、回测，也没有读取或计算 ≥ 2025-01-01 的数据。
**方法：**
- 阅读代码、冻结规格（V1 v0.2 及 A1–A4、ROTATION v0.2、HOP v0.2）和报告；
- 在 ≤ 2024 的数据上做小探针（读 schema、统计行数、做交叉表）；
- 运行现有单测。

**单测结果（本地，2026-12-11）：**
- `test_s0c.py` + `test_exam_and_shadow.py`：全部通过；
- `test_rotation.py` + `test_mirror_tiers.py`：全部通过；
- `research_reframe/tests/test_reference_loader.py`：**1 个失败**（见 F14）；
- `common/tests/test_common.py`：**3 个失败**（见 F04），其中包括"复现已知 V0–V4 CAGR"这一基线复现测试。

严重度：
- **P0**：盲考失效；
- **P1**：扭曲结果；
- **P2**：稳健性；
- **P3**：卫生问题。

"疑似"表示只有证据链、没有直接复现。

---

## 一、发现汇总表

| ID | 严重度 | 位置 | 问题 | 证据 | 影响 | 负责 session | 负责人需回答（解释或修复） |
|---|---|---|---|---|---|---|---|
| F01 | **P0** | `holdout/exam_runner.py:713-722`；`common/exec_v2.py:648-652`；`common/config.py:132-145` | **盲考路径并不存在。**<br>• `--exam` 分支在授权检查之后直接 `raise NotImplementedError`。<br>• `run_exec_v2_ledger` 硬性 `assert max_allowed_date <= MAX_ALLOWED_DATE(2024-12-31)`，`dates.max() <= max_ts`。<br>• 1m VWAP5 的唯一入口 `filter_minute_files_le_2024` 断言年份 ≤ 2024。<br>因此盲考期的账本、VWAP5 镜头、ST 10% 规则（2026-07-06）**都跑不起来**。要跑盲考，必须改 exec_v2、data、exam_runner 等核心代码。<br>规格 §5 要求"dry-run on 2022–24 **with identical code**，hash 记录于 PREREG"。现在的 dry-run 验证的不是将来要跑的代码。 | 代码摘录见左。<br>`exam_dry_run_2022_2024_a3.json` 记录的 runner hash 对应一个没有盲考分支的文件。 | 盲考（一次性）。PREREG_V1 的 runner hash。 | 研究实施 L7 | 1）盲考分支（2025–26 数据加载、exec_v2 日期上限参数化、1m 新布局加载器、21 次月度 L 重训 + 季度 N 重训、B_V1 混合）何时实现？<br>2）实现后能否在 2022–24 上用**完全相同的代码**（只改日期参数）重跑 dry-run，再把 hash 写进 PREREG？<br>3）exec_v2 的 2024 上限改为参数后，研究路径靠什么继续保证 ≤ 2024？ |
| F02 | **P0**（流程） | `exam_runner.py:529-560`（dry-run Part A/B） | **dry-run 没有测 V1 栈。**<br>• Part A 只拿一个玩具 LGBM（30 棵树、31 叶、89 特征、`fc_start=2020-04-10`）跑 3 折，不是 L_V1（107 特征、2011 起、100 棵树、5 种子），也没有 N_V1。<br>• Part B 的信号来自 `histx preds_22_24`（L1），不是 B_V1。<br>• 规格 §5 要求的"每条腿 21 次重训"和"季度 N"都没有被演练。 | 代码第 529–560 行。<br>全仓 grep `B_V1` 和 `blend`：`v1_converge/` 和 `holdout/` 下 **0 处命中**。 | 同 F01 | 研究实施 L7 | dry-run 改为端到端：2022–24 上按盲考节奏月度重训 L_V1、季度重训 N_V1、50/50 日内秩混合，再进入 A3 判定。这项能否作为 PREREG 的前置条件？ |
| F03 | **P1** | 缺失：B_V1 混合（规格 §3、A1 第 1 条） | **50/50 日内秩混合没有代码。** `run_preds.py` 只做单腿内的种子平均（`_daily_rank_average`），没有 L+N 混合。规格里"latest available N_V1 与 L_V1 的预测"如何对齐、NaN 怎么处理，都没有实现，也没有测试。 | grep 无命中 | Discovery 运行（Step 3）、盲考 | 研究实施 L7 | 在发现期之前补 `blend_b_v1()` 和单测。需要定下：秩的定义（[0,1] 还是减 0.5）、单腿缺失时丢弃还是只用单腿、universe 取交集还是并集。 |
| F04 | **P1** | `common/data.py:55-58`（未提交改动） | **影子守卫包装器把共享加载器改坏了。**<br>• 新的 `load_explicit_predictions(path, ...)` 强制要求 `path` 参数，然后把 `Path(path)` 作为**第一个位置参数**传给原函数。原函数签名是 `load_explicit_predictions(max_date=...)`，于是 Path 被当成了 `max_date`。<br>• 无参调用直接 `TypeError`。<br>• `common/tests/test_common.py` 有 3 个测试失败，其中包括 V0–V4 CAGR 的基线复现测试。<br>• 影子测试只检查"传影子路径会抛 PermissionError"，所以通过了，掩盖了问题。 | pytest 输出：`TypeError: load_explicit_predictions() missing 1 required positional argument: 'path'`（test_common.py:93/113/314）。<br>另有 ≥ 15 个研究脚本无参调用（多数从 `l7.diag` 导入，未受影响；`bench_cpu.py:322` 等从 common 导入的会坏）。 | 所有经 `common.data` 加载 C1_POS 的路径；**基线复现安全网目前失效** | 研究实施 L7 | 修成 `load_explicit_predictions(max_date=..., *, path=None)`，并在 `l7/diag` 原函数内部加 forbid 守卫。另外问：为什么提交前没有跑 `common/tests`？ |
| F05 | **P1**（疑似） | `l7/diag/data_loader.py:150-176`（`st_proxy`）；`exec_v2.py`（以 `st_proxy` 作为 `is_st`） | **exec_v2 的涨跌停判定用价格启发式 `st_proxy`，没有用官方 ST 表。** 在 2021–24 主板上与 `datahub/reference/st_history` 交叉：<br>• 官方 ST 且 st_proxy=True：115,591 行；<br>• **非 ST 却被标成 ST：194,222 行**（2,755 只股票）；<br>• **官方 ST 却 st_proxy=False：8,570 行**。<br>这类行里，ST 股开盘在 +5% 涨停仍可买入的有 184 行，开盘在 −5% 跌停仍可卖出的有 **1,483 行**（乐观）；非 ST 股开盘在 +10% 涨停却没被拦买的有 186 行（乐观）。<br>L1 的 Top-30 里约一半是 ST（见 LV1 诊断），所以偏差会集中落在这些持仓上。 | 本审计的探针（`panel_trunc_…2f47f427f8ef`，用 `st_history` 做区间 asof 连接，≤ 2024）。 | 所有 exec_v2 账本：E056–E065、S0b、A3 null、盲考 | 研究实施 L7（用法）+ 数据架构师（`st_history` 的 PIT 口径） | 1）改用 `st_history`（按 `ann_date`/`start_date` 做 PIT）作为 `is_st`，在 2022–24 和发现期重跑 M=30 书，报告 ΔLogG 和 ΔMDD。<br>2）在冻结 PREREG 之前决定盲考用哪种 ST 口径。2026-07-06 之后 `st_proxy` 天然会失效（ST 股的涨跌幅放到 10%），恰好落在盲考窗口内。 |
| F06 | **P1** | `l7/rotation/sectors.py:213-219`；`run_rotation.py:41-48` | **ROTATION Step 0 读取的原始 1d 文件，schema 与代码假设不符。**<br>• `datahub/stock/1d/{yr}.parquet` 的列是 `ts, symbol, open, high, low, close, volume, amount`，**没有 `date`，也没有 `factor`**。<br>• `sel` 会丢掉 `date`，紧接着 `pl.col("date")` 就会崩（这一点是响的）。<br>• 风险在修补时：只把 `ts` 转成 date、不接复权，代码会**静默把 `factor` 设为 1.0**（`sectors.py`："defaults to 1.0"），于是板块收益用的是**未复权**的 close 比值。除权日会出现 −50% 这类假跌，直接污染 40 日超额、A 回撤、L 启动和 C。<br>• 单测只用带 `factor` 的合成数据，覆盖不到。 | 本审计探针：`read_parquet_schema(2011..2013.parquet)`。<br>复权因子在 `datahub/stock/adj_factor/`。 | E067 Step 0 和发现期（尚未运行，无结果文件） | 研究实施 L7（ROTATION） | 1）改用 `common.data` 的已复权面板，或显式连接 `adj_factor`。<br>2）没有 factor 时**报错**，不要默认 1.0。<br>3）加一个读真实 1d 文件的 schema 测试。 |
| F07 | **P1**（流程/污染） | `l7/v1_converge/diag_lv1.py:304`；`REPORT_LV1_DIAG.md` §4；`common/reference.py:80-90` | **研究报告用到了盲考期的结果信息。**<br>• `load_securities_master()` 不做日期过滤。<br>• LV1 诊断表列出了 Top-30 股票的退市日期，例如 2025-07-21、2025-04-30、2025-11-11、2026-06-10、2025-10-14。<br>• "哪些高分股会在 2025–26 退市"本身就是盲考期的 outcome，架构师已经看到。 | 报告 §4 的表格 | 盲考的"未见"属性（轻度） | 研究实施 L7 + 研究架构师（裁决） | 1）`load_securities_master(max_date=...)` 增加 PIT 视图：`delist_date`、`last_bar_date` 超过 bound 的一律置空。<br>2）架构师需要在 PREREG 中披露这次暴露。 |
| F08 | **P2** | `common/reference.py:21-54`（`HOLDOUT_CUTOFF=2026-10-01`） | **研究侧参考表的默认上限是 2026-10-01，不是 2025-01-01。**<br>• `load_trade_calendar()`、`load_st_history()`、`load_share_capital()`、`load_price_limits()` 不传 `max_date` 时都会读到 2025–2026-09。<br>• `config.assert_max_date_le_2024` 的守卫是 < 2025，两者不对称。<br>• 现在的调用方大多显式传了 `2025-01-01`，但默认值本身是失守状态。 | 代码第 45–54、102–120 行 | 任何漏传 `max_date` 的新代码 | 研究实施 L7（`common`）+ 数据架构师 | 研究默认值改为 2025-01-01。exam_runner 和 shadow 通过显式参数放宽，并在单测中锁定。 |
| F09 | **P2** | `l7/noise/study_noise.py:103-107`（`resolve_study_paths`） | **缓存文件的 glob 回退会挑到过期文件。** 固定文件 `panel_trunc_…2f47f427f8ef` 不存在时，取 `sorted(glob)[-1]`，也就是字典序最大的那个。目录里现在有 3 个：`fc154d0180c0` 是 **schema v1（含 pre-BSE NEEQ 行）**，字典序正好排在最后。在云端或镜像缺文件时，会静默用上旧面板。 | 3 个 `.meta.json`：`fc154d0180c0` 的 `schema_version=common_trunc_panel_v1` | histx、dry-run、S0b 等使用 `panel_20_24` 的路径 | 研究实施 L7 | 固定文件缺失时**报错**，或按 meta 的 `schema_version` 和 hash 选择，不要 glob 取最后一个。 |
| F10 | **P2** | `run_preds.py:163-167, 271-275, 129-139, 356-405` | **断点续跑与汇总的来源校验不完整。**<br>• 种子级 parquet 只要"存在就跳过"，并且**不检查标签**（A4 的 label 守卫只覆盖 `.npz`）。现在的旧文件已改名为 `_INVALID_`，但守卫本身缺失。<br>• `aggregate_and_build_manifest` 直接读种子 parquet，没有 label、amp、micro_days、代码 hash 等来源信息。<br>• `.npz` 只校验 `label`。不同 `amp_dtype`、`micro_days`、`epochs`、`n_features`、代码版本的折可以静默混在同一种子里。s20261206 由两个 VM 分段运行，正是这种风险。 | 代码摘录 | J003 的 N_V1、N_V1_zMSE、L_V1 汇总和 PRED_MANIFEST | 研究实施 L7 | parquet 写入 metadata（label、amp、micro_days、epochs、code_sha）。续跑和汇总时逐项比对，不一致就报错。manifest 记录每一折的来源。 |
| F11 | **P2** | `common/matched_null.py:303-309` | **null 抽样吞掉 `AssertionError`。**<br>• exec 恒等式失败的抽样被跳过，再换一个种子，形成对 null 分布的条件选择。<br>• 备用种子只有 `n_draws+30` 个，超过就 `IndexError`。<br>• `n_skipped` 有输出，但 GO 判定不检查它。 | 代码摘录 | A3 主判据（盲考） | 研究实施 L7 | `n_skipped > 0` 时应该报错还是在报告中披露？建议设一个硬阈值（例如 0），并写入 PREREG。 |
| F12 | **P2** | `exam_runner.py:375-395`（`run_exam_protocol`） | **一次性锁可以绕过。**<br>• 只按 `protocol_id` 防重复：换一个 protocol_id，再在 attempts.jsonl 追加一条 `architect_signed:true`，就能跑第二次。<br>• exam 模式还接受 `ledger_dir` 覆盖，换个目录就是全新账本。<br>• "签名"只是 JSON 布尔值。 | 代码摘录 | 盲考的一次性 | 研究实施 L7 | exam 模式下：固定 `ledger_dir`；只要账本里已有任何 `mode=exam` 的记录就拒绝；签名改为架构师手工写入的哈希（例如对 PREREG 和 runner hash 的人工确认行），不再是布尔值。 |
| F13 | **P2** | `l7/v1_converge/shadow_job.py:62-86, 232-247, 112-185` | **影子作业三处问题：**<br>1）用户签字之后，允许读**任意** ≥ 2025-01-01 的日期，包括盲考窗口 2025-01..2026-09。修订条文只放行 ≥ 2026-10。<br>2）`write_parquet` 在链的 `unique` 校验**之前**执行。同一天重跑会先覆盖文件、再被链拒绝，文件与链中的 sha 从此不一致。<br>3）目标是"每天 Top-30 直接买满"，没有 q=30% 缓冲和 H=5 分批，与 P_A 书不一致。 | 代码摘录 | 影子台账的完整性和盲考隔离 | 研究实施 L7 | 把下限改为 `>= 2026-10-01`；先检查链，再写临时文件，最后原子改名；说明 target 文件的语义（只是信号，还是可执行持仓）。 |
| F14 | **P2** | `research_reframe/tests/test_reference_loader.py:78-90` 与 `datahub/reference/securities_master`、`bse_code_map` | **参考表语义已变，测试没跟上。**<br>• `bse_code_map` 现在 337 行（测试断言 310）。<br>• `pre_bse_cutoff_date` 从统一的 `hard_floor 2021-11-15` 改成了逐股 `exact` 上市日。<br>• 测试失败没有人发现，说明 reference 发布没有回归门禁。 | pytest：`assert 337 == 310` | 依赖 `is_pre_bse_listing` 的过滤（S0a、N001） | 数据架构师（opendata）+ 研究实施 | 这次变更有没有发布说明？下游缓存（`panel_trunc`、meta）要不要重建？测试按新语义更新，并纳入发布 QA。 |
| F15 | **P2** | `l7/nnopt/cache/meta_2020_2024.parquet`（V1 2022–24 的训练和预测行） | **V1 universe 没有剔除 pre-BSE-listing 行（N001）。** 2022–24 有 **1,298 行 eligible**（36 只），日期早于各自的 `pre_bse_cutoff_date`，进入了 L_V1 和 N_V1 的训练与预测。meta_2020_2024 在 2020–21 还有 14,193 行 eligible 的 BSE 开市前行，dry-run 的 refit 从 2020-04 开始会用到。<br>Step0 报告显示这些行对 L1 M=30 的账本影响为 0，但规格 S0a 要求排除。 | 本审计探针；`REPORT_STEP0_REST` Action 3 一致 | L_V1、N_V1 预测（轻微） | 研究实施 L7 | 在 `load_2011_2024_107_matrix` 里用 `pre_bse_cutoff_date` 把 `eligible` 置为 False，或在 PREREG 中写明不排除及理由。 |
| F16 | **P2** | `tools/jobs/E065_zmse_2t4.json`；`tools/kaggle/launch.py:229` | **J003 第 3 步注定在启动时失败，失败后的常见修法会架空守卫。**<br>• job 的 `prereg_sha256=d713…`，现在 SYNTHESIS v0.2 的 sha 是 `21085ff…`（A2–A4 修订改了文件），launch 会断言失败。<br>• 运维如果"顺手改 hash"，守卫就形同虚设。<br>• `gate_tests.expect_passed=9` 已过期（test_s0c 现在约 17 个），而且 launch.py **根本不读** `gate_tests`。 | sha256sum；grep `gate_tests` 无命中 | J003 Kaggle zMSE | 研究实施 L7（job spec）+ 研究运维 | 由研究实施更新 job spec，并写明更新原因。运维不得改 hash。launch.py 要真正执行 gate_tests，或者删掉这个字段。 |
| F17 | **P2** | `tools/colab/v1_n_v1_launch.sh:123` | **watchdog 在 11 小时（39,600 s）时会强制 `runtime.unassign()`，不管作业是否完成。** J003 估计单种子 47 折约 20.5 小时，所以每个种子至少被杀一次，正在跑的那一折（约 52 分钟）作废，必须靠人工重启续跑。日志和 status 也不会显示"被 watchdog 杀死"。 | 代码第 123 行 | J003 算力和进度 | 研究运维 | 这是刻意设计吗？建议到 11 小时时只在折与折之间退出，或写出 `KILLED_BY_WATCHDOG` 状态，并由 keepalive 自动续跑。 |
| F18 | **P2** | `tools/colab/mirror_bootstrap.sh:14-20`；`v1_n_v1_launch.sh:17` | **引导失败被静默吞掉。**<br>• `drive_attach … || true`；<br>• `colabx exec` 中 `!` 命令的失败不会传回本地 `set -e`；<br>• 输出只留 `tail -6`。<br>如果复用旧 session，pull 失败后会拿 VM 上的旧代码继续跑。checkpoint 里也没有记录代码版本。 | 代码摘录 | 所有 Colab 作业的代码一致性 | 研究运维 | 在 VM 上写一个 `MIRROR_OK` 标记文件（含 manifest git 和 hotfix 列表），启动前检查。每折的 `.npz` 记录代码 sha。 |
| F19 | **P2** | `exam_runner.py:607-611` | A3 风险门用的 `EW_MicroCap_Q1_Net` MDD 由 `reindex(...).fillna(0.0)` 计算。基准缺失的天按 0 收益处理，会低估 Q1 的回撤，使"book MDD ≤ Q1 MDD"更难通过（方向保守，但属于静默口径）。`build_ew_size_matched_net` 对缺失日同样写 0 再扣费。 | 代码摘录 | A3 风险门 | 研究实施 L7 | 缺失天数应报告；有缺失时用 NaN 并在两边同步剔除。 |
| F20 | **P3** | `n_v1.py:279-283`（2021/2022 接缝） | `meta_2011_2021` 中 2021-12-24..31 的 6 个交易日 `hold_resid5` 为空（标签窗口越过 2021 年末），`label_end` 为 9999。拼接后这 6 天**永远不会进入训练**，而 meta_2020_2024 里这几天其实有标签。 | 本审计探针：nlab=0，label_end=9999 | 2022 年以后各折，少 6 天训练数据（轻微） | 研究实施 L7 | 是否用 m2 覆盖接缝前 6 天的标签？至少在 PREREG 中说明。 |
| F21 | **P3** | `n_v1.py:57-72`（`assert_rank_target`） | **A4 守卫只检查 `|y| ≤ 0.5001`。** `y_rank1`、`y_rank10`（错误的期限），或任何在 [−0.5, 0.5] 内的收益标签都能通过。缺少逐日均匀性（min≈−0.5、max≈0.5、mean≈0）和列名来源校验。 | 代码摘录 | 未来再出现类似 A4 的错误 | 研究实施 L7 | 增加逐日分布检查，并把标签列名作为参数一路传到 `.npz` 和 parquet。 |
| F22 | **P3** | `run_preds.py:183-201` 与 `study_noise._fit_one_lgbm` | L_V1 相对 L1 多了 `subsample=0.8, subsample_freq=1`，矩阵是 float16。这两项都不在 v0.2 规格内。诊断显示影响良性（S2→S3），但它们是未声明的超参偏离。 | 代码对比 | Discovery 的"L1 基线 vs P_A"可比性 | 研究实施 L7 | 写进 PREREG，或者回到 L1 的原配置。 |
| F23 | **P3** | `study_s0b.py:128-365` 与 `common/matched_null.py` | null 构造代码有两份。目前逐行比较语义一致（只差注释和格式），但 A3 要求"与 S0b 相同且冻结 hash"。今后任何一侧改动都会悄悄分叉。 | AST diff | A3 的功效校准 | 研究实施 L7 | 让 study_s0b 改为 import matched_null。 |
| F24 | **P3** | `matched_null.compute_a3_power_statement` | MDE 的 null SD（0.02577 / 0.03736）是硬编码常数，没有从 S0b 结果文件读取并校验。 | 代码摘录 | PREREG 功效声明 | 研究实施 L7 | 改为从 `s0b_summary.json` 读取并记录 hash。 |
| F25 | **P3** | `l7/rotation/events.py:216, 291-299, 128-131` | L 条件的"20 日成交中位数"、A 条件的"20 日成交占比峰值"、M 的 60 日中位数都**包含 t 日自身**。这不是前视，但会让放量判定偏保守，规格也没有写明是 t−1 窗口还是 t 窗口。 | 代码摘录 | E067 的事件计数 | 研究实施 L7 | 在 PREREG 中写明口径（建议用 t−1 窗口）。 |
| F26 | **P3** | 1d 与 1m 的 `ts` 约定 | 1d 的 `ts` 等于"日期 00:00 **UTC**"的毫秒值，直接 cast 就是正确日期；1m 的 `ts` 是真实的 UTC 时刻，需要 +8 小时（`load_minute_vwap_for_keys` 已经处理）。N003 的新 `load_1m` 或 1d 加载器一旦套错约定，会**整日错位**。 | 本审计探针：2015 1d 首行 = 2015-01-05 00:00 UTC | N003 加载器迁移 | 研究实施 + opendata | 在新加载器中固定这两种约定，并用单测锁定（各取一个已知交易日核对）。 |
| F27 | **P3** | 镜像代码漂移 | Drive 镜像中的 `common/stats.py`、`fund_data.py`、`__init__.py` 与本地工作区不同（只热同步了部分文件）。`MIRROR_MANIFEST` 的 git head 是 `ac73c39`，加上 11 次 hotfix，云端实际运行的代码组合没有单一版本号。 | 本审计对比 manifest sha | 云端结果的可复现性 | 研究运维 + 研究实施 | 每次 hotfix 记录完整工作区 diff hash。作业日志打印"代码组合指纹"。 |
| F28 | **P3** | `exec_v2.compute_user_fees` | 过户费固定为 0.001%/边，但 2022-04-29 之前是 0.002%（发现期是这一档）。影响很小，属于口径问题。 | 代码第 95–125 行 | 发现期费用（极小） | 研究实施 L7 | 确认这是"用户当前费率全期回放"的有意选择，并写入 PREREG。 |

---

## 二、流程观察（漏洞是怎么溜过去的）

1. **规格条款没有映射到测试。** A4 事故的本质是"规格写的是 y_rank5，代码用的是 hold_resid5"，而 v0.2 的每一条（标签、特征数、purge、节奏、混合、书参数、镜头、null、GO 逻辑）都没有对应的断言。本次又发现 B_V1 混合根本不存在（F03），盲考分支未实现（F01）。
   **建议：** 每份 SYNTHESIS 末尾附一张"条款 → 测试名"对照表。研究实施交付时逐条打勾，缺一条就不算完成。评审时直接核对这张表。

2. **"复现已知结果"还没有成为每条新流水线的硬门槛。** L_V1 的第一个结果没有先对齐 L1_orig 的 2022–24 数字（+18.5%）就上了云；现在 `test_common.py` 的基线复现测试也因为 F04 失效，而且没有人发现。
   **建议：**
   - 任何新流水线上云之前，在一个折或一年上复现已验证结果，并写明容差；
   - `common/tests` 和 `v1_converge/test_*` 设为提交前钩子（pre-commit 或 OPS_QUEUE 的验收字段）。测试红了就不能开作业单。

3. **作业单的验收项只看完整性，不看语义。** J001 和 J002 的验收是"折数齐、sha、parity"，没有一项能发现标签错误。
   **建议：** 每张作业单加两项"语义抽检"：
   - 训练目标的分布摘要（min、max、逐日均匀性）；
   - 第一折结果对一个已知基准的 IC 和秩相关。只做相关性，不看收益，不违反零 outcome 规则。

4. **数据发布没有下游回归门禁。** reference 表语义变了（F14），研究侧测试红了却没人察觉。
   **建议：** 数据侧每次发布 reference，都要跑 `research_reframe/tests/test_reference_loader.py`，并在 DATA_REQUESTS 写一条变更通告（N00x）。

5. **默认值偏向"放行"。** 例如 reference 的默认上限是 2026-10（F08），缺 factor 时默认 1.0（F06），缓存 glob 取最后一个（F09），null 失败就跳过（F11）。
   **建议：** 统一采用 fail-closed 原则：缺失即报错，放宽必须显式传参，并有单测。

6. **云端结果的来源信息不足。** checkpoint 只有 label 标记，没有代码版本和配置（F10、F18、F27）。
   **建议：** 每个 `.npz` 和 parquet 写入 `{code_fingerprint, label, n_features, amp, micro_days, epochs, data_sha}`。汇总时逐项比对。

7. **诊断报告越过 ≤ 2024 的边界。** 用参考表"补充信息"时，没有意识到退市日期本身就是盲考期的结果（F07）。
   **建议：** reference 的所有"元数据"表都提供 PIT 视图。报告模板加一行自检："本报告是否引用了任何 ≥ 2025 的事实？"

8. **运维权限与守卫哈希冲突。** 规格文件改动后，job 的 prereg hash 就会失效（F16），运维很容易顺手改 hash 让作业跑起来。
   **建议：** 由研究实施刷新 hash，并写明原因。运维遇到这类断言一律升级，不自行处理。

---

## 三、已核查、未发现问题（verified OK）

- **A4 修复本身**：
  - `load_2011_2024_107_matrix` 返回 `y_rank5`，并要求 `hold_resid5` 同时有限；
  - `run_l_v1`、`run_n_v1`、`fit_and_predict_n_v1_fold` 都调用 `assert_rank_target`；
  - `.npz` 写入 `label` 标记，续跑时拒绝无标记或错误标记的文件；
  - 本地旧产物已改名为 `_INVALID_hold_resid5`。
- **`y_rank5` 的定义**：只在 eligible 且标签有限的行上做逐日 `(rank−1)/(n−1)−0.5`，取值在 [−0.5, 0.5]；标签为空的行是 NaN，不是 0（两份 meta 都已探测）。
- **Purge**：
  - `label_end_h5 = calendar[idx+6]`（t+1 开盘 → t+6 开盘），探测样例 2024-12-20 → 12-30 正确；
  - 训练行严格满足 `label_end < t_k`，并有断言；
  - 尾部行的 `label_end` 为 9999，永不进入训练；
  - 预测行不以标签是否有限为条件。
- **重训节奏**：L 按月（每月第一个交易日），N 按季度（1/4/7/10 月第一个交易日），与 A1 一致；预测区间为 `[t_k, t_next)`。
- **特征**：89 + 18 列 Block D，没有 MKT_STATE（`x_mkt=None`，`n_num = n_nan = 107`）；float16 没有溢出（诊断已证）；标准化只用训练行拟合，截断到 ±5σ。
- **种子**：
  - L 为 20261128..32；
  - N 为 20261205..07，每折种子 = `sd + fi·1009`，不会碰撞；
  - 多种子按逐日秩平均，要求所有种子都有限。
- **Loss**：逐日 Pearson-IC 和 z-MSE 的掩码与日权重都正确；micro-batch 梯度累积在各日都有效时与整批等价（有单测）。
- **exec_v2**：
  - 板块和 ST 的涨跌幅（ST 规则 2026-07-06 起为 10%，有单测）；
  - STAR 最少 200 股、之后 1 股递增；`max_one_lot_target_mult=1.5`；
  - 用户费率（佣金 0.85‱、印花税 2023-08-28 起 0.05%）；
  - `reference_close` 与 `prev_close` 分开处理除权（9,501 行不同）；
  - `amount` 单位是元，`volume` 单位是股（600519 样例中 `amount/(volume·close)` = 1.001）。
- **A3 GO 逻辑**（`evaluate_a3_go_decision`）：两个镜头都要满足 LogG > null 中位数、分位 ≥ 80，且 MDD 不深于 null 中位数和 Q1；RankIC t 只作健全性检查；null 抽样 ≥ 250 次。与 §11 一致。
- **镜像分层**：
  - 默认层排除 `*year=2025*`、`*year=2026*`、`*/holdout/*`、`*/sealed*`；
  - recent 层和 sealed 层需要显式 flag 加 gatekeeper；
  - pull 时逐文件做 sha256 校验；
  - hotfix 同步时同时更新 manifest 并做凭证扫描。
- **J003 输入数据**：三个 meta 和 npy 的 sha 与 job spec 一致。
- **影子存储**：被 gitignore；镜像中被硬排除；`forbid_shadow_path` 能拒绝绝对路径和字符串形式的路径。
- **ROTATION 事件的因果性**：
  - P 只用 t−1 的 250 日窗口；
  - C 的结果窗口在 t−1 前结束后才释放（purge 正确）；
  - Beta 先验只用已释放的事件估计；
  - 板块权重用 t−1 的流通市值；
  - SW 只用单一版本，并做 PIT 的 in/out 掩码。
- **秘密卫生**：审计范围内的脚本没有打印 token 或 rclone 配置；keepalive 只 tail 日志。

**未深入审计：** HOP（合成世界，Phase 0/1）、`ledger.py` 和 `decision_v3` 的内部实现、datahub 构建脚本本身（只核对了它们的输出表）。
