# 规格：COMBO V1 报告生成器 `l7/combo/report_v1.py`

**版本：** v1，L8，2026-12-12。
**执行：** L9。L8 审查，抄送研究架构师。
**背景：** COMBO V1 的全网格结果和阶段 D 的结果由作业单 J008 生成，目前还没跑。本脚本**只读**这两份结果，生成一份报告。不跑账本，不读行情数据，不写研究台账。

## 1. 输入（schema 已固定，见 `runner.py` 中的 `to_cell_table` 和 `d_summary`）

### 1.1 `results/combo_stageV1_cells.parquet`

每行是一个格子：(source, M, H, q, n5, exit, overlay_id)。

- **source** 共 9 个：
  - `L1_orig`、`L_V1`、`N_V1`、`B_V1`；
  - `BL_L1B_w025`、`BL_L1B_w050`、`BL_L1B_w075`：L1_orig 与 B_V1 的秩融合，w 是 B_V1 的权重；
  - `BL_L1B_w000`、`BL_L1B_w100`：恒等检验，只在 M30/H5/q.3/无覆盖这一个格子上跑。**报告里不进入排名。**
- **overlay_id** 共 6 个：
  - `none`、`none|cap0.3`；
  - `breadth_ma20<>{0.4,0.5}|e0.5|cap{None,0.3}`。
- **canonical 指标列**，口径为 S0b 的 `summarize_returns`：
  - 列名为 `{disc|repl}_{SEG}_{log_growth_pct|mdd_pct|calmar|sharpe|annual_turnover}`；
  - SEG：发现期为 `ALL`、`S1`、`S2`、`S3`、`Y2013`…`Y2021`；验证期为 `ALL`、`Y2022`、`Y2023`、`Y2024`；
  - 另有 `repl_exEP_log_growth_pct`、`repl_exEP_mdd_pct`、`repl_exEP_calmar`，即 2022–24 年剔除 2024-09..11。
- **排名列：** `rank_disc`、`rank_repl`、`rank_repl_exEP`、`rank_worst`（取三者中最差的名次，主排序用它）。
- **镜头和 ex-BSE 列：** 在列名后加后缀 `__vwap5`、`__nl50`、`__exbse`。覆盖的指标有：
  - `*_ALL_{log_growth_pct,mdd_pct,calmar}`；
  - `repl_exEP_*`；
  - 全部 `*_Y????_mdd_pct`。

### 1.2 `results/combo_stageD.parquet`

每行是一个 (格子, span)。

- 列：`source, M, H, q, n5, exit, overlay_id, span, role, B_ok, B_fail`，再加上以下各指标：`logg`、`calmar`、`mdd`、`exEP_logg`、`exEP_calmar`。
- 每个指标有四列：`real_*`、`null_*_med`、`null_*_p95`、`p_*`。
- `p_*` 是单侧 p 值，计算方式为 (1 + 随机组中不差于真实值的次数) / (B + 1)。
- `role` 取值：`top` 表示前 20 名；`twin` 表示同一账本配置、`overlay_id=none` 的对照组。

## 2. 接口

```python
def build_report(cells: pd.DataFrame, d: pd.DataFrame | None) -> str          # 返回 markdown 文本
def main(argv=None) -> None   # --results-dir（默认 l7/combo/results）、--out（默认 <results>/REPORT_COMBO_V1.md）
```

- `d` 为 `None` 时（阶段 D 还没跑完），跳过 §3.7，并在报告里写明"阶段 D 待补"。
- 数字一律保留 2 位小数。p 值保留 3 位小数。
- 只用 pandas 和 numpy，表格用 `to_markdown`。

## 3. 报告内容（按顺序）

所有表都排除 `BL_L1B_w000` 和 `BL_L1B_w100`，§3.8 除外。

1. **开头的成绩表**（每个 source 取 `rank_worst` 最好的那个格子），列为：
   - 发现期 ALL 的 LogG / MDD / Calmar；
   - 验证期 ALL 的 LogG / MDD / Calmar；
   - exEP 的 LogG / MDD；
   - 验证期 ALL LogG 的三个变体：`__exbse`、`__vwap5`、`__nl50`；
   - `repl_Y2024_mdd_pct`；
   - 格子参数。
2. **融合曲线**：取 w = 0（即 `L1_orig`）、0.25、0.5、0.75、1（即 `B_V1`）这 5 个 source。
   - (a) 只看 overlay=none 的全部 168 个账本格子，每个 w 给出以下指标在格子间的**中位数**和**四分位距**：`repl_ALL_log_growth_pct`、`repl_ALL_mdd_pct`、`repl_exEP_log_growth_pct`、`repl_Y2024_mdd_pct`、`disc_ALL_log_growth_pct`、`disc_ALL_mdd_pct`；
   - (b) 每个 w 下 `rank_worst` 最好的格子，列出同样的指标。
3. **2024 年回撤与 breadth 半仓**：对每个 source、每个账本格子，把 4 个 breadth 覆盖分别与相同 cap 的无覆盖格子配对：`breadth…|capNone` 对 `none`，`breadth…|cap0.3` 对 `none|cap0.3`。计算 Δ = 有覆盖 − 无覆盖。
   - 对每个 (source, breadth 阈值, cap) 报告：
     - ΔY2024 MDD 的中位数，以及改善的格子占比（ΔMDD > 0 即回撤变浅）；
     - Δ验证期 ALL LogG 的中位数、Δ发现期 ALL LogG 的中位数、Δ发现期 ALL MDD 的中位数。
   - 另起一张表：只看 `B_V1` 和 `L1_orig`，对 `rank_worst` 前 10 的账本配置（按 overlay=none 排序），把 6 种覆盖下的 `repl_Y2024_mdd_pct` 并排列出。
4. **逐年 MDD**：`rank_worst` 前 15 个格子，列出 Y2013…Y2021 与 Y2022…Y2024 的 MDD（canonical）。
5. **镜头稳健性**：`rank_worst` 前 20 个格子。
   - 列出验证期 ALL 的 LogG 和 MDD，口径依次为 canonical、`__vwap5`、`__nl50`、`__exbse`；发现期 ALL 的 LogG 同样列出这四个口径。
   - 再加一列：前 20 个格子在 canonical 和 `__nl50` 下排名的 Spearman 相关系数，用验证期 ALL 的 Calmar 排名。
6. **参数曲面**（不能只报一个最优点）：
   - 对每个 source，在 overlay=none、exit=expiry、n5=False 的条件下，给出 M（行）× H（列）的 `repl_ALL_calmar` 表，表中每格取三个 q 的中位数；
   - 同样做一张 `disc_ALL_calmar` 的表。
7. **阶段 D**：
   - 对每个 role=top 的格子，列出两个时段的 `real_logg`、`null_logg_med`、`null_logg_p95`、`p_logg`、`p_calmar`、`p_mdd`；验证期另加 `p_exEP_logg`；
   - 在旁边并列它的 twin（同一账本配置、无覆盖）的 `p_calmar` 和 `p_mdd`；
   - 表尾注明 B_ok 和 B_fail 的合计。
8. **恒等检验**：
   - `BL_L1B_w000` 对比 `L1_orig`，`BL_L1B_w100` 对比 `B_V1`，都在 M30/H5/q.3/expiry/none 这个格子上；
   - 列出两个时段 ALL 的 LogG 和 MDD 及其差值；
   - 差值的绝对值 > 0.01 时，在表下写一行 ⚑ 提示。

## 4. 单测：`l7/combo/test_report_v1.py`，只用合成数据，≥ 6 项

1. 用一个小的合成 cells 表跑 `build_report`：要有 9 个 source、2 个账本格子、6 种覆盖，所有列都按 §1.1 的命名，数值随机。检查：输出里每个 §3 小节的标题都在；`BL_L1B_w000` 不出现在 §3.1 的表里。
2. §3.3 的配对：构造数据，让 breadth 覆盖的 Y2024 MDD 恰好比无覆盖浅 5 个点，断言报告里的中位数 Δ = +5.00、改善占比 = 100%。
3. §3.2 的中位数和四分位距：用已知数值断言。
4. `d=None` 时报告里有"阶段 D 待补"，且不报错。
5. §3.7：合成 d 表，有 top 和 twin 两行；断言 twin 的 p 值并列在 top 那一行。
6. §3.8：差值 > 0.01 时出现 ⚑；差值为 0 时不出现。

## 5. 验收

- `pytest -q research_reframe/l7/combo/test_report_v1.py` 全部通过，`test_combo.py` 的 9 项不受影响。
- 只新增两个文件：`report_v1.py` 和 `test_report_v1.py`。**不改 `runner.py` 和 `pack.py`**：它们的 sha 列在 J008 里。
- 资源：单进程，内存小于 1 GB。
- J008 的结果出来之前，只用合成数据测试。拿到真实结果后，由 L8 来运行并解读。
