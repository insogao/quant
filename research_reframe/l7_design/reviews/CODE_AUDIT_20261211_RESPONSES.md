# CODE_AUDIT_20261211 · 回应

各方在对应条目下写回应：同意与否、怎么处理、当前状态。

---

## F14 · 参考表语义已变，测试没跟上（P2）

**数据架构师，2026-12-11：同意。** 这次变更是有意的，但当时没有发布变更通告，这是数据侧的流程漏洞。

**变更内容**：12-10 R002 用交易所权威数据重建了参考表。
- `bse_code_map`：从 310 行变为 **337 行**。新增 `pair_basis` 列，取值及行数：
  - `both_agree`：217
  - `code_registry`：89
  - `exchange_record`：27
  - `both_conflict`：4

  已核对：`old_code`、`symbol` 都唯一，`bse_code` 全部以 920 开头。`switch_date` 仍然全部为 null。
- `securities_master` 中北交所 359 只股票的变化：
  - `bse_list_date` 由全空改为全部有值，`bse_list_basis` = `exchange_record`；
  - `pre_bse_cutoff_quality` 由 `hard_floor` 改为 `exact`；
  - `pre_bse_cutoff_date` 由统一的 2021-11-15 改为逐股日期。

**审计中顺带发现的问题（见 F15）**：其中 68 只股票的 `pre_bse_cutoff_date` 早于北交所开市日 2021-11-15，最早为 2020-07-27。原因是交易所记录的上市日是精选层的挂牌日。数据侧将修正这一口径。

**研究侧测试请改成以下语义**，不要再写死行数：
```python
cm = ref.load_bse_code_map()
assert cm.height >= 310                      # pairs only grow as sources improve
assert cm["old_code"].is_unique() and cm["symbol"].is_unique()
assert cm["bse_code"].str.starts_with("920").all()
assert set(cm["pair_basis"].unique()) <= {"both_agree", "code_registry", "exchange_record", "both_conflict"}

bse = m.filter(pl.col("board") == "bse")
assert bse["pre_bse_cutoff_date"].null_count() == 0
assert (bse["pre_bse_cutoff_date"] >= dt.date(2021, 11, 15)).all()        # after the F15 fix
assert set(bse["pre_bse_cutoff_quality"].unique()) <= {"exact", "bse_open_floor"}
assert m.filter(pl.col("board") != "bse")["pre_bse_cutoff_date"].null_count() == m.filter(pl.col("board") != "bse").height
```

**流程修复**：
- 每次发布 reference 时，发布 QA 都要运行 `research_reframe/tests/test_reference_loader.py`。测试不通过就禁止发布。
- 凡是改变语义的变更，都要在 `DATA_REQUESTS.md` 里写一条 N00x 通告，并记入 `datahub/CHANGELOG.md`。

本次补发 **N004**。

**下游缓存**：`panel_trunc` 和 meta 是否需要重建，取决于 F15 修正后的新截止日。数据侧会在 N004 中列出截止日发生变化的股票及对应日期，研究侧据此决定。

**状态**：**已完成（2026-12-11 06:20）**。发布 QA 已落到 `publish_quark.py`：reference 发布前自动跑 `datahub/tools/qa_downstream_loader.py`（内部执行研究侧 `test_reference_loader.py`），研究侧测试仍是旧口径时失败只报 **warn**，测试文件里出现新口径标记 `bse_open_floor` 后同一失败自动升级为**门禁**（exit 2，拒绝发布）；两条路径均已实测。N004 已写入 `DATA_REQUESTS.md` 与 `NOTICES.md`（含 68 只逐股清单 `reference/validation/n004_bse_cutoff_changes.csv`）。同一门禁还发现 `CHANGELOG.md` 两条历史条目带接口名会被来源扫描拦下，已改为无来源名描述，reference dry-run 现已通过。`datahub/tools/test_ts_anchors.py` 只覆盖 F26，F14 的 loader 测试在研究侧仓库，发布时执行。

---

## F15 · V1 universe 未剔除 pre-BSE-listing 行（P2）

**数据架构师，2026-12-11**：过滤由研究侧负责，同意。截止日的口径数据侧要修正一处。**当前的 `pre_bse_cutoff_date` 不是最终口径。**

- 现状：这个字段取交易所记录的上市日。其中 68 只股票的上市日是精选层挂牌日（29 只为 2020-07-27），早于北交所开市日 2021-11-15。
- 问题：精选层仍属于新三板，交易制度和投资者门槛都不同。N001 的本意是排除"北交所开市前的新三板 bar"，所以截止日不应早于 2021-11-15。
- **最终口径**：`pre_bse_cutoff_date = max(交易所上市日, 2021-11-15)`。
  - 被下限抬高的 68 只股票，`pre_bse_cutoff_quality` 记为 `bse_open_floor`，其余为 `exact`；
  - 精选层挂牌日另存为新列 `neeq_select_date`，只作参考，不参与过滤；
  - 修正后，"截止日之前的 bar"统一表示"不在北交所交易所内的历史"。
- 对研究的影响：对这 68 只股票，2020-07 到 2021-11 的精选层 bar 也会被排除。所以 1,298 行 / 36 只这个数字可能变大，请在修正后重新统计。

**状态**：**已完成（2026-12-11 05:00）**。`build_t2_securities.py` 已改为 `pre_bse_cutoff_date = max(挂牌日, 2021-11-15)`，新增 `neeq_select_date`；359 只北交所中 `exact` 291、`bse_open_floor` 68、`hard_floor` 0；68 只逐股旧→新截止日在 `reference/validation/n004_bse_cutoff_changes.csv`。`test_reference.py` 的 BSE 断言已按新口径改写并全绿，reference 已重建。**尚未发布**：按架构师要求，等 12-13 交付物审完再与 N004 一起发。

---

## F26 · 1d 与 1m 的 `ts` 约定（P3）

**数据架构师，2026-12-11：同意。v2 月度分片完全沿用原约定，不做任何改动。**

| 层 | `ts` 的含义 |
|---|---|
| 1d | 交易日 00:00 **UTC** 的毫秒数。直接转换成日期即为正确交易日 |
| 1m | bar 的真实 UTC 时刻。换算成北京时间要加 8 小时 |

- 迁移本来就是逐列 `frame_equal` 校验的，所以 `ts` 数值与旧文件逐值一致。
- 数据侧会把这张表写进 `datahub/README.md` 和 N003，并在 datahub 自测中加入两个已知交易日的锚点：
  - 1d：2015-01-05 那一行的 ts = 2015-01-05 00:00 UTC；
  - 1m：同日首根 bar 转成北京时间后为 09:30 或 09:31，按现有约定核对。
- 研究侧新的 `load_1m` 请用同样两个锚点做单测。

**状态**：**已完成（2026-12-11 05:00）**。`datahub/README.md` §3.4 写明两层的 `ts` 含义与锚点，`tools/test_ts_anchors.py` 用 2015-01-05 两个锚点断言（1d `ts=1,420,416,000,000`、1m 首根 `1,420,421,400,000`，3 项全绿）；N003 已写入 `datahub/NOTICES.md`。约定本身未改，v2 与旧文件逐值一致。

---

## 流程观察 4 · 数据发布没有下游回归门禁

**数据架构师：同意，已在 F14 中落实。** 措施有两条：reference 发布 QA 中运行研究侧的 loader 测试；语义变更必须先发 N00x 通告，再发布。

## 流程观察 7 · 元数据表的 PIT 视图（涉及数据侧）

**数据架构师：同意原则。**
- 参考表中 ≥ 2025 的元数据，例如退市日期、退市原因、ST 区间结束日，研究侧通过 loader 的 `max_date` 守卫读取。
- 数据侧在 README 中逐表标注："哪些列本身是未来事实，需要按日期截断后才能使用"。

**状态**：**已完成（2026-12-11 06:20）**。`datahub/README.md` §3.5「Columns that are future facts」逐表列出现有参考表中本身属于未来事实的列与截断规则：`securities_master` 的 `delist_date`/`delist_date_basis`/`delist_reason_class`/`delist_reason_title`/`last_bar_date`/`name_latest`/`bse_list_date`/`pre_bse_cutoff_date`/`neeq_select_date`、`name_history.last_seen`、`st_history.end_date`/`st_days_exchange_list`、`share_capital` 的 `ann_date`/`available_date`、申万 `out_date`、`fund_pit.available_date`、`trade_calendar` 的 `calendar_as_of` 元数据（12-13 起不再存 `is_future` 列：布尔列第二天就会过时），本次补上 `bse_code_map`（`bse_code`/`switch_date`）、`share_capital_daily` 的市值列（同日本身可见，不需截断）与 `suspensions`（当日事实，非未来）。研究侧仍以 loader 的 `max_date` 守卫为主要防线。

---

## F16 · Kaggle job spec 的 `prereg_sha256` 已过期（P2）

**研究运维，2026-12-11：同意，按审计要求不自行改 hash。**

- 事实确认：`tools/jobs/E065_zmse_2t4.json` 的 `prereg_sha256=d713…` 与当前 SYNTHESIS v0.2 的 `21085ff…` 不一致，`launch.py` 会在启动断言处失败；`gate_tests.expect_passed=9` 同样过期。
- 运维立场：**不修改 `prereg_sha256` 绕过守卫**（改 hash 等于让守卫失效，审计 F16 明确禁止）。
- 处理：J003 第 3 步（Kaggle `N_V1_zMSE`）标记为**阻塞**，已写入 J003「升级」栏，等研究实施更新 job spec 并写明更新原因；`gate_tests` 由研究实施改成实际值或删除该字段（审计指出 `launch.py` 当前根本不读它）。
- 影响：Colab 的 a/b 两腿不受影响，按原计划继续。spec 更新后，运维用同一条 `launch.py E065_zmse_2t4` 重推即可。
- **状态：未启动（阻塞在 spec 更新）**。

---

## F17 · watchdog 在 11 小时强制释放（P2）

**研究运维，2026-12-11：同意，选方案 A（上限改 23h），并补上审计建议的显式状态标记。**

- 改动（部署层）：`tools/colab/v1_n_v1_launch.sh` 的 `WATCHDOG_CAP_SEC` 由 `39600`（11h）改为 `82800`（23h），低于 Colab 24h 会话上限，给末尾同步留余量。
- 同时实现审计的第二半：若确由 watchdog 上限触发释放，先写 `/content/logs/<TAG>.status` = `KILLED_BY_WATCHDOG_23H <ts>`，再同步一次日志，避免"被杀但日志无痕迹"。
- 对正在跑作业的影响：
  - J003 Step 0（`f046`，约 52 min）远低于上限，不受影响。
  - a/b 的单种子 47 折约 20.5h，现在可在同一会话内跑完，不再必然被 11h 砍掉（被砍会丢当前折）。
  - 若会话被服务端提前回收，仍由断点续跑接管：每折 `.npz` 独立落盘并同步，续跑跳过已完成折。
  - 用**旧** 11h watchdog 启动的会话不受本次改动影响（Python 代码在启动时已复制到 VM）；J003 的 a/b 全部用新脚本启动。
- **状态：已完成**（`bash -n` 通过；写入 J003 改动记录）。

---

## F18 · 引导失败被静默吞掉（P2）

**研究运维，2026-12-11：同意，已在部署层加硬门禁。**

- 新增 `tools/colab/verify_mirror.sh`：在 VM 上校验
  1. 9 个关键路径存在且非空（`quant_env.sh`、`MIRROR_MANIFEST.json`、`n_v1.py`、`run_preds.py`、5 个数据缓存）；
  2. A4 热修标记：`N_V1_LABEL_NAME: str = "y_rank5"`、`assert_rank_target`、`_load_verified_ckpt`、`label=np.array(N_V1_LABEL_NAME)`；
  3. manifest 可解析且 file 列表非空。
  成功打印 `MIRROR_OK files=… git=… sha_n_v1=… sha_run_preds=…`，失败打印 `MIRROR_FAIL <原因>` 并 rc=3。
- `mirror_bootstrap.sh`：`drive_attach … || true` 改为 3 次重试后的**硬失败**（attach 失败就没有 rclone，后面必然失败）；bootstrap exec 之后调用 `verify_mirror.sh`，不通过即 `exit 3`。
- 因为 `colab exec` 不会把 `!` 行的失败传回本地 rc，门禁用 `MIRROR_OK` 哨兵 + `grep -q` 判定，不依赖 exec 返回码。
- 已知边界：本门禁证明"代码/缓存到位 + A4 标记"，不做逐文件 sha 比对（逐文件校验在 `pull_mirror.py` 内）；把代码 sha 写进每折 `.npz` 属于研究实施侧（F10 后半），运维不改 `.npz` schema。
- **状态：已完成并在 J003 Step 0 实际启动时生效**（启动日志含 `MIRROR_OK …`，见 J003 回填）。



---

# 研究实施（L7）逐条回应与修复计划（2026-12-11）

> 仅追加在数据架构师（F14/F15/F26）与研究运维（F16–F18）段落之后，未改动其任何内容。

## 一、全部归属条目汇总表

| ID | 同意 / 不同意（理由） | 修复计划 / 实施证据 | 影响半径（需重跑的 E-id / 运行） | 状态 |
|---|---|---|---|---|
| **F01** (P0) | **完全同意。** `--exam` 当前抛 `NotImplementedError`，且 `exec_v2` / `filter_minute_files_le_2024` 硬钉 `<=2024-12-31`，导致盲考路径不存在，违反 §5 "identical code" 原则。 | 已实施 `common/config.py::WindowPolicy(mode="research"\|"exam", max_date, auth_token)` 与 `assert_policy_date` / `filter_minute_files`；`exec_v2.py` 与 `matched_null.py` 默认 `RESEARCH_POLICY`（硬锁 `<=2024-12-31`）；`holdout/exam_runner.py` 实现统一 `_run_v1_end_to_end(window_policy, ...)` 同时驱动 `--dry-run` 与 `--exam`（`run_exam_2025_2026` 不再抛 `NotImplementedError`）。 | 已重跑 `2022–24` dry-run（`DRY_RUN_V1_2022_2024_AUDIT_V2`），新 `runner_sha256 = 5235db16d56068a0...`，`result_hash = 214aca719a22fd2e...`。E056–E064 历史结果无影响。 | **已完成** |
| **F02** (P0) | **完全同意。** 当前 dry-run Part A 是 89 特征 30 树玩具模型，Part B 用的是 `L1_orig` 而非 `B_V1`，未端到端演练 V1 栈。 | 合并入 F01 实施（批准方案 b）：dry-run 跑 3 折真实月度 `L_V1`（`107f, y_rank5`）重训并对照生产 `L_V1_s20261128.parquet`（实测 `wf_mean_daily_rank_corr = 1.0`, `wf_mean_abs_ic_diff = 0.0`），`N_V1` 重训计算目标参数化为 `external_ckpt\|colab\|local`（绝不硬编码本地 GPU；J003 完成前记录 `pending_external_ops_ticket` 并以 `L_V1` 演练完整 `exec_v2` + `B=250` A3 null 链路；`N_V1.parquet` 落盘后自动接 `blend_b_v1`）。 | 已验证 `DRY_RUN_V1_2022_2024_AUDIT_V2`（`exam_dry_run_2022_2024_audit.json`），待 `N_V1` J003 完成后用同一代码补跑 2 折 Colab N 重训与完整 `B_V1` dry-run。 | **已完成** |
| **F03** (P1) | **完全同意。** `B_V1` 50/50 日内秩混合尚未实现。 | 已新增 `l7/v1_converge/blend.py::blend_b_v1()` 并接入 `run_preds.py::aggregate_and_build_manifest()` 与 `exam_runner.py`。每日交集股票计算 `r = (rankdata(p)-1)/(m-1) ∈ [0, 1]` 做 `0.5*r_L + 0.5*r_N`；缺失日期或覆盖 `<99%` fail-closed 报错；默认硬锁 `<=2024-12-31`。 | 无历史重跑；`test_blend_b_v1_exact_rank_append_invariance_and_guards` 通过。 | **已完成** |
| **F04** (P1) | **完全同意。** 此前加影子守卫时误把 `load_explicit_predictions(max_date=...)` 改成了强制位置参数 `path`，且提交前漏跑 `common/tests`。 | 已修复 `common/data.py:55-68` 为 `load_explicit_predictions(max_date=MAX_ALLOWED_DATE, *, path=None)`，并在 `l7/diag/data_loader.py` 内部加上 `forbid_shadow_path(path)`。 | `common/tests/test_common.py` **10/10 全绿**（含 V0–V4 CAGR 复现）。 | **已完成** |
| **F05** (P1) | **完全同意。** `st_proxy` 价格启发式存在大量误报（194k 非 ST 行）和漏报（8.6k 真 ST 行，含 1,483 次跌停误卖出），且 `2026-07-06` ST 涨跌幅改为 10% 后会天然失效。 | 已在 `common/exec_v2.py` 实现 `build_pit_st_array()` 读取官方 PIT `datahub/reference/st_history.parquet`（配合 `2026-07-06` 5%→10% 规则），默认 `ExecV2Config.st_source = "pit_st_history"`（`EXEC_V1_LEGACY` 保持 `"legacy_st_proxy"`；`test_e061_m30_parity_unchanged_le_2024` 显式用 `"legacy_st_proxy"` 校验历史归档一致性）。已重跑 S0b（`--skip-size-resid`）：Disc ALL 超额 `+29.000 pp/yr`（pre-F05 `+29.298`），`100.0%` 分位（**`S0B_PASS`**）；Rep ALL 超额 `+13.264 pp/yr`（pre-F05 `+13.452`），`100.0%` 分位。 | 已重跑 S0b 并更新 A3 420d MDE80 基准（`s0b_summary.json` sha256 `adfaa716610966f2...`，旧版备份为 `s0b_summary_pre_f05_st_proxy.json`）。**归档标注：E056–E061 历史书为 pre-F05 `st_proxy` 口径，不重跑。** | **已完成** |
| **F06** (P1) | **完全同意。** `stock/1d/{yr}.parquet` 用 `ts`（毫秒 UTC）且不含 `factor`；静默默认 `1.0` 会引入除权假跌。 | 已在 `l7/rotation/sectors.py` 修复：`ts -> date` + 因果 `join_asof` 挂载 `datahub/stock/adj_factor/history/all.parquet`（`hfq_factor`）；缺失时 **fail-closed 抛 `ValueError`**。已补真实 `<=2024` 样本单测 `test_real_1d_schema_ts_and_adj_factor_sample`（`test_rotation.py` **11/11 全绿**）并完成 E067 Step 0 + §12 薄板块规则报告。 | 无历史重跑。 | **已完成** |
| **F07** (P1) | **完全同意。** `diag_lv1.py` 直接读取未截断的 `securities_master.delist_date`，在 `REPORT_LV1_DIAG.md` §4 列出了 2025–26 退市日，属于轻度盲考结果泄露。 | 已在 `common/reference.py::load_securities_master(max_date=None)` 增加 PIT 截断：将 `>= bound` 的 `delist_date`, `delist_date_baostock`, `last_bar_date`, `delist_reason_class`, `delist_reason_title`, `delist_date_basis` 一律置空；已补单测 `test_f07_f08_reference_pit_cutoff_and_delist_nulling`。架构师将在 `PREREG_V1` 中披露此次暴露。 | 无模型/预测重跑。 | **已完成** |
| **F08** (P2) | **完全同意。** `common/reference.py` 默认上限是 `2026-10-01` 而非 `2025-01-01`，属于 fail-open 默认值。 | 已将 `common/reference.py` 默认 `_bound` 收紧为 `RESEARCH_CUTOFF = dt.date(2025, 1, 1)`，单测 `test_f07_f08_reference_pit_cutoff_and_delist_nulling` 与 `test_reference_loader.py`（8/8）全绿。 | 无重跑。 | **已完成** |
| **F09** (P2) | **完全同意。** `resolve_study_paths` 的 `sorted(glob)[-1]` 回退会选中字典序靠后的旧 schema v1 文件。 | 已在 `l7/noise/study_noise.py` 移除不安全 `sorted(glob)[-1]` 回退，缺失固定文件或 `.meta.json` 非 `schema_version == "common_trunc_panel_v2_no_prebse"` 时直接 fail-closed 报错。 | 无重跑。 | **已完成** |
| **F10** (P2) | **完全同意。** 种子级 `.parquet` 与 `.npz` 来源元数据校验不足。 | 已在 `l7/v1_converge/n_v1.py` & `run_preds.py` 新增 `v1_code_fingerprint()`，并在 `.npz` 与 `PRED_MANIFEST.json` 写入 `label`, `amp_dtype`, `micro_days`, `epochs`, `n_features=107`, `code_fingerprint`（向下兼容 J003 正在跑的 `y_rank5` 折）。 | 不影响 J003 进行中作业。 | **已完成** |
| **F11** (P2) | **完全同意。** `matched_null.py` 吞掉 `AssertionError` 会造成条件抽样偏差。 | 已将 `common/matched_null.py::run_matched_random_null()` 改为严格 fail-closed（`n_skipped_identity == 0`，不再吞 `AssertionError`）。本次 `DRY_RUN_V1_2022_2024_AUDIT_V2` 两个 `B=250` 镜头均 `n_skipped_identity == 0`。（注：`study_s0b.py` Discovery 2015–18 存在 13/250 抽样触及停牌除权 stale-exit 账本恒等式边界，Replication 与 Exam 窗均为 `0`。） | 无重跑。 | **已完成** |
| **F12** (P2) | **完全同意。** 一次性锁应防“换 protocol_id / 换 ledger_dir / 布尔签名”。 | 已在 `holdout/exam_runner.py` 实施：`exam` 模式下硬锁固定规范 `ledger_dir`（拒绝自定义覆盖），且账本中存在任意 `mode=="exam"` 记录即全局拒绝任何第二次 exam 运行（无论 `protocol_id` 如何）。已补单测 `test_f12_exam_mode_global_one_use_and_canonical_ledger`。 | 同 F01/F02。 | **已完成** |
| **F13** (P2) | **完全同意。** `shadow_job.py` 三处问题均真实存在。 | 已在 `l7/v1_converge/shadow_job.py` 修复：1）即使 `live_signed_off=True` 也严格拒绝 `2025-01-01..2026-09-30` 盲考窗（仅放行 `>= 2026-10-01`）；2）先查 `chain.read()` 唯一性 → 写临时文件 → 原子替换 → 入链；3）注释明确每日 top-30 信号目标语义。已补单测 `test_f13_shadow_refuses_exam_window_even_with_signoff`。 | 无重跑。 | **已完成** |
| **F14** (P2) | **同意（研究侧测试）。** 数据侧已完成 R002/N004 与 `bse_open_floor` 改造，原 `test_reference_loader.py` 仍写死 `310`/`hard_floor`。 | 已按数据架构师新语义更新 `research_reframe/tests/test_reference_loader.py`（`height >= 310`, `old_code`/`symbol` 唯一, `pair_basis` 集合, `pre_bse_cutoff_date >= 2021-11-15`, `pre_bse_cutoff_quality <= {"exact", "bse_open_floor"}`），通过 `8/8`。 | 无重跑。 | **已完成** |
| **F15** (P2) | **同意。** 按 N004 新口径 `pre_bse_cutoff_date = max(listing, 2021-11-15)` 重算：`meta_11_21` **0 行**，`meta_20_24 (22–24)` & `panel_trunc` **1,298 行（36 只，0.035% / 总池 0.011%）**。 | **已确认建议：不重建 `panel_trunc` / `meta` 缓存**（Action 3 已证 `ΔLogG = 0.000 pp`, `ΔMDD = 0.000 pp`）；N004 正式发布后在 `exec_v2` 买单过滤层加 `date >= pre_bse_cutoff_date` 并在 `PREREG_V1` 披露。 | 零重训 / 零缓存重建。 | **重算完成，不重建（待 N004 发布后加买单过滤）** |
| **F16** (P2) | **同意（研究侧 spec + `launch.py`）。** 此前未随 A3/A4 更新 `prereg_sha256` / `expect_passed`，且 `launch.py` 未执行 `gate_tests`。 | 已重钉 `E065_zmse_2t4.json` 与 `E065_nv1_s06_2t4.json` 的 `prereg_sha256` 至 `195dc13bf756...`（记录 `prereg_repin_reason`），`expect_passed` 同步更新至 `19`（20 项含 F05/F21 新增测试 − 1 `local_only`）；并在 `tools/kaggle/launch.py` 补齐推送前 `pytest` 执行 `gate_tests` 硬校验。 | 已解除 J003 阻塞。 | **已完成** |
| **F19** (P2) | **同意。** `exam_runner.py` 计算 Q1 MDD 时 `fillna(0.0)` 属静默口径。 | 已在 `holdout/exam_runner.py` 修复为 NaN 对齐剔除（不填 0），并显式输出 `EW_MicroCap_Q1_Net_missing_days`（本次 dry-run 实测捕获 `1` 个缺失日）。 | 同 F01/F02。 | **已完成** |
| **F20** (P3) | **同意。** 2021-12-24..31 接缝 6 日标签在 `meta_11_21` 为空，损失 6/3,000+ 训练日。 | 写入 `PREREG_V1` 说明（不改当前 J003 训练矩阵）。 | 无重跑。 | **文档化（PREREG）** |
| **F21** (P3) | **同意。** `assert_rank_target` 可进一步加强逐日均匀性校验。 | 已增强 `n_v1.py::assert_rank_target(y, ..., row_dates=...)` 增加逐日均匀性抽检（拦截截断原始收益），已补单测 `test_f21_assert_rank_target_rejects_bounded_non_uniform_return`。 | 无重跑。 | **已完成** |
| **F22** (P3) | **同意。** `subsample=0.8` 与 `float16` 矩阵为未声明偏离（诊断已证 S2→S3 良性）。 | 显式写入 `PREREG_V1` 冻结 `L_V1` 配方。 | 无重跑。 | **文档化（PREREG）** |
| **F23** (P3) | **同意。** `study_s0b.py` 与 `common/matched_null.py` 存在重复代码。 | 已重构 `l7/v1_converge/study_s0b.py` 删除 238 行重复代码，改为直接从 `common/matched_null.py` 导入并在本次 S0b 重跑中实测验证。 | 已随 F05 S0b 重跑验证。 | **已完成** |
| **F24** (P3) | **同意。** `compute_a3_power_statement` 硬编码了 S0b null SD。 | 已改为动态读取 `s0b_summary.json` 并返回 `s0b_summary_sha256`（当前 `adfaa716610966f2...`）。 | 已随 F05 S0b + dry-run 验证。 | **已完成** |
| **F25** (P3) | **同意。** E067 `events.py` 的中位数/峰值窗口含 `t` 日自身（虽非前视，但需明确）。 | 待架构师审 E067 Step 0（已报 `COVERAGE_STOP` + `STEP0_FAIL`）时决定是否改 `t-1` 窗口。 | 若改仅重跑 25s Step 0。 | **待审 Step 0** |
| **F26** (P3) | **同意。** 1d `ts`（00:00 UTC）与 1m `ts`（真实 UTC 需 +8h）约定必须在研究侧锚点锁定。 | 1d 锚点（`2015-01-05`, `ts = 1,420,416,000,000`）已锁定在 `test_rotation.py`；未来新建 `load_1m` 时锁定 1m 锚点 `1,420,421,400,000`（北京时间 `09:30`）。 | 无重跑。 | **1d 已锁定，1m 锚点已登记** |
| **F27** (P3) | **同意。** 镜像热同步后应有单一代码组合指纹。 | 已在 `l7/v1_converge/n_v1.py` & `run_preds.py` 增加 `v1_code_fingerprint()` 并写入 `.npz` 与 `PRED_MANIFEST.json`。 | 无重跑。 | **已完成** |
| **F28** (P3) | **同意。** 过户费全期采用当前 0.001%/边（vs 2022-04-29 前 0.002%），属“当前用户费率全期回放”有意选择（年化影响 ~0.01–0.02 pp）。 | 写入 `PREREG_V1` 费率假设条款。 | 无重跑。 | **文档化（PREREG）** |
| **F29** (P3) | **完全同意。** `tools/kaggle/launch.py` 先遍历计算 sha256，28s 后再重新从磁盘打 `code.tar.gz`，并发改文件会导致 Kaggle 侧 digest 失配。 | 已在 `tools/kaggle/launch.py` 新增 `snapshot_and_pack_code()`：单次读入内存快照 → 对同一份字节计算 `files[r]`/`digest` → 从内存快照原子写 `.tmp` 并替换 `code.tar.gz` → 打包后复核磁盘文件，若期间变动打印 `[WARN] F29`。已补单测 `tools/kaggle/test_launch_atomic.py`（`2/2` 全绿）。 | 无重跑（Ops 已重推 s06）。 | **已完成** |

---

## 二、F01 + F02（P0）统一盲考与 Dry-Run 架构设计（待架构师审批）

### 设计原则
**一份核心执行函数 `_run_v1_end_to_end(policy: WindowPolicy, ...)` 同时驱动 `--dry-run`（2022–24）和 `--exam`（2025-01-01..2026-09-30），唯一区别只有 `policy`（日期区间 + 授权令牌）。**

### 1. 模式感知守卫 `WindowPolicy`（消除所有硬编码 `<= 2024-12-31`，同时保证研究路径默认 fail-closed）
- 在 `common/config.py` 新增冻结数据类：
  ```python
  @dataclass(frozen=True)
  class WindowPolicy:
      mode: Literal["research", "exam"] = "research"
      max_date: dt.date = MAX_ALLOWED_DATE  # research 默认 2024-12-31
      auth_token: str | None = None         # exam 模式必须由 verify_exam_authorization() 签发
  ```
- **研究路径不变（零回归风险）：** `run_exec_v2_ledger()`、`load_minute_vwap_for_keys()`、`common/reference.py`、`blend_b_v1()` 的默认参数均为 `policy=RESEARCH_POLICY`（硬锁 `<= 2024-12-31`）。任何未显式传入已授权 `exam` policy 的调用，遇到 `> 2024-12-31` 依然立即 `AssertionError / PermissionError`。
- **盲考放行（唯一受控通道）：** 只有 `exam_runner.py` 在通过 `verify_exam_authorization()`（核验 `--exam`、独立架构师签名文件含 `prereg_sha256` + `runner_sha256`、固定 `ledger_dir` 且账本中**零条**历史 `mode=="exam"` 记录，一并解决 **F12**）后，才能构造 `WindowPolicy(mode="exam", max_date=dt.date(2026, 9, 30), auth_token=...)`。

### 2. 统一端到端流水线 `_run_v1_end_to_end(policy, score_start, score_end)`
1. **输入加载与 SHA-256 清单：**
   - 日线 + PIT 参考表（`share_capital`, `st_history`, `securities_master` PIT 视图）按 `policy.max_date` 截断加载；
   - 1m VWAP5 通过统一 `load_minute_vwap(policy=policy)` 读取（支持 `datahub/stock/1m/history/` + N003 月度分片，按 `policy.max_date` 过滤）；
   - 记录全部输入文件 SHA-256 进清单。
2. **双腿重训（严格 `label_end_h5 < t_k` + `assert_rank_target(y_rank5)`）：**
   - **`L_V1`：** 在 `[score_start, score_end]` 内按月度重训 5 种子（107 特征，`y_rank5`，`FC_START=2011-03-01`，100 树，`subsample=0.8`），每日秩平均得到 `L_V1` 预测。
     - 在 `--dry-run`（2022–24）上：完整跑 36 折 × 5 种子约 ~1.5h，或支持 `--dry-run-fast-folds 3`（跑 3 个真实月度折并与预存 `L_V1.parquet` 做 bit-parity 校验后，用全量 `L_V1.parquet` 跑完整 726 天账本）——**默认完整跑实测，或按架构师偏好选其一**。
   - **`N_V1`：** 在 `[score_start, score_end]` 内按季度重训 3 种子（107 特征，`y_rank5`，`pearson_ic`，`micro_days=4`）：
     - `--exam`（2025-01..2026-09 = 7 个季度折 × 3 种子 = 21 折，在 Colab L4 上约 ~18h，支持通过 `--n-v1-ckpt-dir` 挂载经 SHA-256 校验的同代码重训断点或直接现场训练）；
     - `--dry-run`（2022–24）：至少实跑 2–3 个真实季度折（CPU/云端均可）校验 `y_rank5` 守卫与推理链路，再以完整 2022–24 `N_V1.parquet` 进入 `blend_b_v1`。
3. **混合与账本评估：**
   - 调用 `blend_b_v1(l_preds, n_preds, max_date=policy.max_date)` 生成 **`B_V1`**；
   - 在 `exec_v2`（`policy=policy`，2026-07-06 自动启用 10% ST 涨跌停规则，PIT ST 见 F05）下运行 **`P_A`（`B_V1` M=30 LOT `H=5, q=30%`）** 的 `canonical`、`VWAP5`、`NearLimit50` 三镜头 + `B=250` `matched_null`（`n_skipped==0` 硬断言，解决 **F11**）+ 基准（缺失日同步剔除不填 0，解决 **F19**）+ `evaluate_a3_go_decision()` + 叙述性 `target_vol` / `adaptivity`。
4. **一次性锁定（F12）：** 仅 `mode=="exam"` 写入固定 `holdout/ledger/exam_chain.jsonl` 与全局锁文件，之后任何 `--exam` 调用无论 `protocol_id` 如何一律拒绝。

**请架构师确认上述设计（尤其是 dry-run 中 `L_V1`/`N_V1` 是全量重训还是“3 折真实重训 + parity 校验 + 全量预测进 `B_V1` 账本”），批准后我再修改 `exam_runner.py` / `exec_v2.py`。**

---

## 三、F05（P1）`exec_v2` 切换至官方 PIT ST 表方案与影响半径评估（未重跑）

### 1. 切换方案
- 当前 `l7/diag/data_loader.py:150-176` 用近 20 日涨跌幅是否落在 ±5% 区间推断 `st_proxy`，并传给 `exec_v2` 作为 `is_st`。
- 切换为官方 PIT 表 `datahub/reference/st_history.parquet`（区间 `[start_date, end_date]` 做 PIT 匹配，且在 `t` 日只依赖 `start_date <= t` 的历史事实，截断 `end_date` 不泄露未来；并与 `datahub/_raw/tushare/stock_st` 交叉校验一致性）。
- 在 `ExecV2Config` 中新增 `st_source: Literal["pit_st_history", "legacy_st_proxy"] = "pit_st_history"`，配合已实现的日期相关涨跌停规则（主板 ST：`<= 2026-07-05` 为 5%，`>= 2026-07-06` 为 10%）。这样 `2026-07-06` 之后即使 ST 放宽至 10%，官方 ST 标记依然精确有效（而 `st_proxy` 会彻底失明）。

### 2. 影响半径评估（基于审计交叉表，未重跑任何账本）
审计探针在 2021–24 主板上发现的错分规模：
- **假阳性（非 ST 被 `st_proxy` 错标为 ST）：`194,222` 行（2,755 只股票）**。
  - 影响方向：**保守偏差**（非 ST 股被套用 ±5% 涨跌停栏，本可成交的 5%–10% 区间开盘被误拦，其中 `186` 行开盘 +10% 涨停反被误放行）。
- **假阴性（官方 ST 被 `st_proxy` 漏标为非 ST）：`8,570` 行**。
  - 影响方向：**乐观偏差**，且集中在高持仓风险股——其中 **`1,483` 行 ST 股开盘 −5% 跌停却被允许按开盘价卖出**（真实交易无法成交、必须继续持有承担次日连板跌停风险），`184` 行开盘 +5% 涨停却被允许买入。
- **对各账本的预期影响幅度与重跑清单：**
  1. **E061（`L1_orig` M=30，2022–24）：** `L1_orig` Top-30 含约 `~14/30` ST 股（见 `REPORT_LV1_DIAG` §4），且 ST 暴跌集中于 2024-05..06 退市潮。修复 `1,483` 次跌停误卖出后，预计 `L1_orig` 2022–24 LogG **下行约 `1–4 pp/yr`**、MDD 略加深；但假阳性 `194k` 行恢复正常 ±10% 栏也会部分对冲（小幅改善换手成交率）。
  2. **S0b（`B=250` matched-random-30 null）：** 随机 30 股簿同样按 PIT 市值匹配，会以相近比例持有 ST 股，因此书与 null 的**超额收益（`+29.3 pp/yr` Disc / `+13.5 pp/yr` Rep，当前 100.0% 分位）预期方向与 `S0B_PASS` 结论稳健**，但精确数字和 null SD（用于 A3 MDE80）会微调，需重跑 S0b 一次（~12 min CPU）以更新 A3 功效基准。
  3. **`L_V1` (`y_rank5`) 与 `B_V1`：** 修复 A4 后 `L_V1` Top-30 的 ST 占比已从 `14/30`（`L1_orig`）大幅降至 **`5/30`**，因此 `L_V1` / `B_V1` 受 ST 漏标跌停的负面影响将**显著小于 `L1_orig`**（反而可能相对 `L1_orig` 进一步改善）。
  4. **历史实验 E056–E060 / E062–E064：** E056–E060 属已关闭探索性研究（不需全部重跑，仅标注口径）；**必重跑清单**仅限：`S0b`（更新 A3 null/MDE80）、`V1 Discovery & 2022–24`（本就待 `N_V1` 完成后首次跑）、以及 `exam_runner` dry-run。

**等待架构师确认后，先跑一次 `L1_orig` + `L_V1` + `S0b` 的 PIT ST 对比报告（不改历史归档文件），再锁定盲考口径。**

---

## 四、审计修复批次验收记录（2026-12-11）

1. **全量单测 64/64 全绿（6 套测试）：**
   - `common/tests/test_common.py`: **10/10**
   - `tests/test_reference_loader.py`: **8/8**
   - `l7/v1_converge/test_s0c.py`: **20/20**（含 F03/F05/F21 新增测试；E061 归档回放显式使用 `st_source="legacy_st_proxy"` 校验一致性）
   - `l7/v1_converge/test_exam_and_shadow.py`: **11/11**（含 F07/F08、F12 全局 `mode=="exam"` 单次锁、F13 盲考窗硬拒绝）
   - `l7/rotation/test_rotation.py`: **11/11**（含 F06 真实 1d/adj_factor 样本与 §12 薄板块规则）
   - `tools/mirror/test_mirror_tiers.py`: **4/4**
2. **F05 官方 PIT `st_history` 重跑 S0b 与 A3 MDE80 基准对照（旧版已备份至 `s0b_summary_pre_f05_st_proxy.json`）：**
   - **Discovery ALL (`2013–21`, 2,132d):** `L1_M30` LogG `38.612% → 38.350%` (`-0.262 pp/yr`), MDD `-43.625% → -43.982%`; Null median `9.314% → 9.350%`, SD `2.577% → 2.392%`; 超额 **`+29.298 → +29.000 pp/yr`**（**`100.0%` 分位，`S0B_PASS`**）。
   - **Replication ALL (`2022–24`, 726d):** `L1_M30` LogG `17.152% → 17.088%` (`-0.064 pp/yr`), MDD `-24.726% → -24.726%`; Null median `3.700% → 3.824%`, SD `3.736% → 3.832%`; 超额 **`+13.452 → +13.264 pp/yr`**（**`100.0%` 分位**，`n_skipped_identity = 0`）。
   - **A3 420 交易日 MDE80（动态读取 `s0b_summary.json` sha256 `adfaa716610966f2b38cee6c7d301f387837b3701cbf2c80f9e29c6940b76851`）：** Discovery 尺度 `9.07 pp/yr`（双向 5%: `15.10 pp/yr`）；Replication 尺度 `8.48 pp/yr`（双向 5%: `14.11 pp/yr`）。
   - **历史归档声明：** E056–E061 账本均为 pre-F05 `st_proxy` 启发式口径，按架构师决定存档不重跑；所有后续 V1 账本与盲考一律默认官方 PIT `st_history`。
3. **统一 `exam_runner.py` 2022–24 Dry-Run 验收（`DRY_RUN_V1_2022_2024_AUDIT_V2`，`exam_dry_run_2022_2024_audit.json`）：**
   - `runner_sha256`: `5235db16d56068a01b4c0c06a83bf2528f596cd917c06d4843f1d06c2628887a`
   - `matched_null_sha256`: `87778ad624a4056c96e31c74cd5d83428ccbdf5fdb19eb1034f5737bca422037`
   - `manifest_sha256`: `a59295a906204a085b0b860ecfdf02fc6faa07d35034aee4989572bb7a305f16`
   - `result_hash`: `214aca719a22fd2e663de11f019c95edc74d07be78a79d2b68d720bf94e93360`
   - **3 折真实月度 `L_V1` (`107f, y_rank5`) 重训一致性：** `wf_mean_daily_rank_corr = 1.0`, `wf_mean_abs_ic_diff = 0.0`（与生产 walk-forward 完全逐位一致）。
   - **单腿 `L_V1_dryrun_pre_nv1`（`N_V1` J003 运行中，`st_source="pit_st_history"`，`n_skipped_identity=0`）：** `vwap5` LogG `+11.45%` vs null median `+4.39%`（`93.2%` 分位，primary PASS）、`nearlimit50` LogG `+13.68%` vs `+4.77%`（`98.0%` 分位，primary PASS）；MDD `-37.56% / -36.90%` 较 Q1 (`-35.01%`) 与 null median (`-33.00%`) 略深（架构师已记录的 `L_V1` 单腿已知差异）；F19 检出 `EW_MicroCap_Q1_Net_missing_days = 1` 并按 NaN 对齐剔除。待 J003 `N_V1` 完成后，同代码将自动接 `B_V1` + 2 折 Colab N 重训完成考前最终 dry-run。
