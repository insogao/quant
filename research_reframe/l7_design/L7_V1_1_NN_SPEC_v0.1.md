# L7 V1.1：在 N_V1 输入上加入 Block G 与 B6 特征（规格 v0.1）

**作者：** L8，2026-12-12。
**状态：** 架构师已确认 ⚑1 和 ⚑3；⚑2 的 GPU 租用待用户答复（见 §6）。§3 由 L9 实现。

**训练口径（架构师 12-12 决定）：** 4 个分支的训练一律使用 `exclude_pre_bse=False`，与 N_V1 相同，因此口径完全一致；base 分支直接用 N_V1 的 3 个种子，不重跑。评估和账本仍然剔除 N005 的 1,298 行。G 块只用 82 个 rank 列。

**启动顺序（GPU 租用待定）：** 先在 Colab a/b 和 Kaggle 上按折分片开跑。第一步过 f046 复现门，然后从 +G 分支开始，再跑 +G+B6，最后跑 +B6。作业单和启动脚本的结果与在哪台机器上跑无关；用户同意租用后，直接加机器认领剩余的折，不用改代码。

## 1. 目标

N_V1 的输入是 107 维：89 个基础特征，加 18 个 Block D 特征。V1.1 在这个输入上加两个特征块：

| 特征块 | 列 | 来源 | 维数 |
|---|---|---|---|
| G | Block G 的全部 82 个 rank 列：`blockg_{YYYY}.parquet` 中除 symbol 和 date 以外的所有列，即日值、`_m20` 和 G38–G42。列清单由代码从 schema 读出并固定写入 manifest | J004 产物 `l7/daytoken/blockg_opus/out/blockg_{YYYY}.parquet`，2011–2024 | 82 |
| B6 | `V0`：上一个非零 EOD 砖值，只用 t−1 及以前的信息；`TOPRED`：t 日 EOD 首根红砖，并且处于 B4 的高位放量状态（`top_high_vol`） | 由 B 族流水线导出，见 §3.1 | 2 |

**并行分支**（2×2 析因，不设门禁）：

| 分支 | 特征 | 维数 |
|---|---|---|
| base | 107 | 107 |
| +G | 107 + G | 189 |
| +B6 | 107 + B6 | 109 |
| +G+B6 | 107 + G + B6 | 191 |

- NN 用 N_V1 的冻结配置，即 `make_n_v1_config(n_features=…)`，只改输入维数。
- 47 折 expanding，3 个种子：20261205、20261206、20261207，与 N_V1 相同。
- **对照：** LGBM 版的 L_V1.1，用同样 4 个分支、同样的种子，L_V1 的配置。在 Colab 的 CPU 运行时上跑。

## 2. 因果和对齐

- **对齐：** 所有特征按 (symbol, date) 对齐到 `load_2011_2024_107_matrix` 返回的 meta 行顺序。meta 里有、特征块里没有的行，填 NaN，由 NN 的 NaN 掩码通道处理。
- **时点：**
  - 第 t 行的特征只用 t 日收盘及以前的信息。
  - Block G 是 t 日的分钟数据统计，`_m20` 用的窗口截至 t 日。
  - `V0[t]` 只用 t−1 日及以前的 EOD 砖值，沿用 B6 的定义，比收盘时可用的信息更保守。
  - `TOPRED[t]` 用 t 日的 EOD 砖值和 B4 状态，B4 状态用到 t 日的高、低、收和成交额。
- **标签：** 不变，仍是 `y_rank5`（`hold_resid5` 的日内截面秩），从 t+1 日开盘开始计算。
- **标准化：** 特征原样输入，不另做截面 rank。`prepare_nn_inputs` 只用训练折的数据计算均值和标准差，与 N_V1 相同。Block G 本来就是 [−0.5, 0.5] 的 rank 值。

## 3. 交给 L9 的部分（规格清楚，可以先做）

### 3.1 `l7/patterns/export_b6_features.py`

- 复用 B 族的函数：`_load_daily_matrices`、`compute_1455_brick_and_states`（只取 `brick_eod` 和 `eod_first_red`）、`compute_b4_states_2d`（`top_high_vol`）、`compute_b6_level_matrices`（`V0`）。
- **输出：** `results/b6_features_2012_2024.parquet`，列为 (symbol, date, V0 float32, TOPRED int8)。
  - 只输出 `elig_base` 为真的行，加上 `pre_bse` 列。
  - 日期 ≤ 2024-12-31，用断言保证。
- **单测：**
  - 合成矩阵上的时点检验：把 t 日的砖值改掉之后，`V0[t]` 不变，`V0[t+1]` 改变；
  - `TOPRED` 等于逐元素的 AND；
  - 用真实数据抽一个月，`V0` 与 B6 研究里用的 `lvl["V0"]` 在事件格子上逐值相等。
- **算力：** 和 B7 导出同等规模，约 6.5 GB。在 J007 的同一台 CPU 机上、J007 之后跑，数据已经在机器上。

### 3.2 `l7/v1_converge/features_v11.py`

```python
BLOCKS = ("G", "B6")
def load_block(name: str, meta: pl.DataFrame, data_root: Path | None = None) -> tuple[np.ndarray, list[str]]
    # 返回与 meta 行顺序完全一致的 float16 矩阵 (n_rows, k) 和列名；缺失填 NaN。
    # G 读 blockg_{YYYY}.parquet，按 §1 选 82 列，按年流式 join，峰值 ≤ 6 GB；B6 读 §3.1 的 parquet。
def load_v11_matrix(blocks: tuple[str, ...], data_root=None, *, exclude_pre_bse: bool = False)
    # 在 load_2011_2024_107_matrix 的基础上横向拼接，返回值签名与原函数相同，x 变为 (n, 107 + k)；
    # 另返回 feature_names。
```

- **单测：**
  1. 合成 meta 打乱行顺序后，对齐结果正确；
  2. 缺失的 (symbol, date) 填 NaN；
  3. 日期 > 2024-12-31 的行会触发断言；
  4. 用真实数据抽一年：G 列在 meta 有效行上的覆盖率 ≥ 95%（报告实际覆盖率）。如果 `blockg_2024` 不在本地就跳过；
  5. `blocks=()` 时，与 `load_2011_2024_107_matrix` 的结果逐位相等。
- **内存：** 191 列 float16，约 11.8M × 191 × 2 B ≈ 4.5 GB，加上拼接时的峰值，合计 ≤ 12 GB。本地只能跑合成数据的测试。

## 4. L8 自己做的部分

- `run_preds.py` 新增 `--arm {base,G,B6,GB6}` 和 `--model {nn,lgbm}`，调用 `features_v11`。
  - 检查点和预测文件按分支命名，例如 `N_V11_GB6_s20261205.parquet`，存在单独的目录里。
  - 继续支持按折分片：`--fold-start` / `--fold-end`，方便 a、b、Kaggle 分头跑。
- **基线复现门：**
  - 先在 VM 上用 `--arm base` 重跑 N_V1 的 f046（种子 20261205），预测与已有的检查点比较。
  - 判据沿用 J003：按 Pearson parity，而不是逐位相等（dtype 和 micro-batch 都不算变量）。
- **Block G 的 IC 和单特征评估**（轻量）：
  - 对每个 G 列，计算与 `y_rank5` 的日度 rank IC，分发现期 2013-04..2021-12 和验证期 2022–24；报告均值、t 值，以及 ex-BSE 和 ex-2024-09..11 两个镜头；
  - 再做一张单特征 LGBM 增量表：107 维加 1 列，在发现期的 3 折上看 IC 的变化。
  - 放进 CPU 运行时的同一个作业里跑。
- **评估**（V1.1 全部跑完后）：
  - 每个分支、每个种子算 IC；
  - 再跑 S0b 口径的账本：M30、H5、q.3；
  - 最后放进 COMBO 的 V1 网格作为新的信号源。

## 5. 算力估计

| 项目 | 次数 | 单次 | 合计 |
|---|---|---|---|
| NN 新分支：+G、+B6、+G+B6，各 3 个种子 | 9 次 × 47 折 | 每次约 20–24 GPU 小时（L4；后期折约 50 分钟/折） | **约 200 GPU 小时** |
| NN base 分支 | 0 | 复用 N_V1 的 3 个种子（见 ⚑1） | — |
| f046 复现门 | 1 折 | 约 1 小时 | 1 GPU 小时 |
| LGBM L_V1.1：4 个分支 × 3 个种子 | 12 次 | 每次约 2 小时（8 vCPU） | 约 24 CPU 小时，约 6 CU |
| B6 导出、G 的 IC 评估 | — | — | 约 2 CPU 小时 |

**现有额度：**
- Colab a 和 b 共 113.6 CU，按每小时 2.73 CU 算，约 **42 个 L4 小时**；
- Kaggle 每周约 30 小时，2×T4 比 L4 慢。

**缺口：** 约 130 GPU 小时。

## 6. ⚑ 需要架构师决定

1. **base 分支要不要重跑。**
   - N_V1 当时是用 `exclude_pre_bse=False` 训练的。N005 只影响 meta 中的 1,298 行，在 11.8M 行里占比可以忽略。
   - **建议：** V1.1 全部分支沿用 `False`。这样 N_V1 的 3 个种子可以直接当作 base 分支，省下 3 次、约 66 GPU 小时。等下一代模型再统一翻转。
   - 如果要改成 `True`，base 分支也要重跑，合计 12 次，约 264 GPU 小时。
2. **约 130 GPU 小时的缺口怎么补。**
   - (a) **推荐：** 租用 GPU。4090 每小时 1.98 元，速度约为 L4 的 1.3–1.5 倍，合计约 90–100 小时、180–200 元。Colab 和 Kaggle 跑一部分折，租用的机器跑另一部分。按折分片，结果汇总后与在哪台机器上跑无关。
   - (b) 只用 Colab 加 Kaggle，墙钟约 1–1.5 周。
   - (c) 先跑 +G 和 +G+B6 两个分支的 3 个种子，+B6 单独只在 LGBM 里看。但这样就不是完整的 2×2，违反"每个特征块都做加入和不加入"的要求，**不推荐**。
3. **G 块的口径。** 本规格用 82 列 rank 值，即日值加 `_m20`。如果要加入 `blockg_raw` 的原始值，维数会再多 82 维，请明确说明。默认不加。
