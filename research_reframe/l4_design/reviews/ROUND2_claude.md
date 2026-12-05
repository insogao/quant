阻断：有两项阻断级问题，1M 网格应保持暂停，修复后从头运行。截至 02:10，网格在 pre_25 运行约 25 秒后已由架构师暂停。问题 B1：D4 的目标 patch 条件只是一个加性常数，跨日预测对历史的依赖与目标 patch 无关（数值验证见 §3.1）。问题 B2：按 256 日股票块排序后，每次预训练更新平均只含约 6 只股票，每次微调更新约 41 只；v1 是随机排列，约 920 只。这一抽样变化没有登记，也没有评估（§3.2）。两项都影响全部 17 个任务，事后无法修正。修复成本低，网格增加约 20–50% 的时间。

# 第 2 轮独立评审：L4 engineering_v2 加固结果（Claude，2026-12-01）

## 0. 审阅范围与快照

- 审阅的源码快照：按 `trials.source_sha256` 的口径（`l4/**/*.py` 共 92 个文件）重算，得到 `7999b7acefd79537b07a1c87e7267c9e9e64ae75548794947d21f2a51a127aa4`，与 `APPROVED.json` 里的 `source_sha256` 相同。`data.py / identity.py / runtime.py / resources.py / grid.py / trials.py / ledger.py` 在 HARDENING_REPORT（01:59）之后又改过（02:03–02:06），本报告按改动后的版本审阅。
- 网格状态：`runs/grid_E_engineering_v2/queue_stdout_*.log` 记录了 02:09:07 启动 pre_25、随后 `QUEUE_PAUSED pre_25`；`PAUSE.request` 的时间是 02:09:32，理由为"Architect pause: ROUND2 R2-1"。任务书写的是"已经在运行"，实际只跑了约 25 秒，已有 `pre_25/last.pt`。
- 只读。我只运行了 4 个 CPU 检查脚本（都少于 1 分钟、内存少于 1GB），放在 scratchpad 里：D4 的雅可比检查、批内股票数统计、块长成本统计、日期边界检查。没有读取测试集的标签、预测或指标；没有读取 2026-10-01 及以后的数据；没有查看任何网格任务的验证 IC。

## 1. 摘要

1. **D1、D2、D3、D5、D8、D10、D13 真正落实。** 全库只有 `engine.py:87` 一处 `backward`、`engine.py:92` 一处 `optimizer.step`。L3 重训逐行、逐树一致，这是本轮最扎实的成果。
2. **D4 只在表面上落实（阻断 B1）。** `decode_patch = reconstruct(h + target_patch(p) + session(p))`，而 `reconstruct` 是线性层，所以预测等于 `W·h + c_p`。实测：16 个目标 patch 下，输出对历史的梯度完全相同（最大差 0.0）。跨日目标仍然退化为"预测各 patch 的共同部分，外加每个 patch 一个均值"。验收测试只检查了"换 patch 输出不同"，所以通过了。
3. **抽样的批内构成变了（阻断 B2）。** `plan.block_order` 按股票×256 日分块后打乱，再按顺序切成 1024 一批。实测每个逻辑批：预训练约 6 只股票，微调约 41 只；v1（`baseline_source/pilot.py:105,187`）随机排列，约 920 只。F1 本来不需要共享编码，却也用了同样的分块顺序（`cache.py:63`）。
4. 随机目标日 d、严格只用过去的历史、未来信息屏蔽，**都正确**。我逐项核对了 `model.py:93-119`、`engineering_v2/model.py:21-27`、`engine.py:41-50`，测试覆盖了 19 个 d。没有发现新的泄漏路径。
5. **共享编码的梯度累加与逐窗口计算等价**，有 CPU 和 BF16 两种测试；dropout 共享已获授权。注意：这只证明"同一批的数值等价"，不能证明与 v1 统计等价，原因见第 3 条。
6. **manifest 基本完整，但缺标签来源。** `identity.build` 没有对 `panel.parquet` 取摘要，而 `hold_resid5`、`cross_rank`、`split_masks`、ex 口径的 T+1 开盘价都来自这个文件。L3 基准文件、GPU/驱动/cuDNN 也不在 manifest 里。
7. **逐日指标和 L3 配对 HAC 已落实。** 但 L4 各配置之间的配对检验没有实现，决策树第 1、2 条恰恰需要这些检验。ex_open_limit 只排除 T+1 开盘涨停（`decision_v2.py:53`，`up=True`），与"V2 宽涨停"一致。
8. **噪声地板没有测量。** 17 个任务都用同一个种子 20261128，GPU 原子加的反向不保证逐位复现。在没有种子重复的情况下，决策树第 1、2 条的结论不可信。这一项不需要暂停网格，但必须在做判定之前补上。
9. **F16 的"小值变零 71%"不构成信息损失。** 变成零的值绝对值小于 2⁻²⁵≈3e-8，约为价格通道标准差（0.0263）的 1e-6 倍。即便是 2,000 元的股票，一个最小价位变动也有 5e-6，比这个阈值大约 170 倍，所以这些值只是 float32 计算残差。1M 档 GPU 利用率偏低只影响耗时，不影响结论；它唯一的间接影响是促成了大块长，也就是 B2。
10. 小问题：`grid.py:37` 导入的 `.grid_report` 在 `engineering_v2/` 里不存在，17 个任务跑完后会报 ImportError，`all_done.json` 写不出来（结果文件不受影响）。

## 2. D1–D13 逐项核对

| 项 | 判定 | 证据（文件:行） | 说明 |
|---|---|---|---|
| D1 统一循环 | **真正落实** | `engine.py:54-105` 是唯一的优化循环；全库 grep `.backward(`/`.step()`，生产代码只有 `engine.py:87,92`；`runtime.py` 的 `EpochRunner.run` 调用 `train` | 旧入口 `grid_E.py:42-49` 已改为 raise。逻辑批 1024，记录 microsteps 和 optimizer_steps |
| D2 AdamW | 真正落实 | `model.py:74-80`：fused 失败时退回 foreach | 测试输出中，固定 3 步内 fused 与 foreach 的损失差约 5e-4，fused 与旧单张量实现的最大差 2.3e-4（`tests_release.stdout.txt`），都在 BF16 容差内 |
| D3 主机同步 | 真正落实 | `engine.py:57,86,88,95`：设备上累计、`_assert_async`；`data.py:188` non_blocking；`model.py:30` session buffer；共享路径用 `index_select` | 只有重复参考路径 `cross_loss` 还在用布尔索引（`model.py:112-115`），不在生产路径上 |
| D4 目标 patch 条件 | **表面落实（阻断 B1）** | `engineering_v2/model.py:9-10`、`ssl_validation.py:49`；测试 `test_shared_daily.py:45-46` 只断言 `not torch.equal(a,b)` | 见 §3.1 |
| 随机 d 与屏蔽 | 真正落实 | `engine.py:41` 取 d∈[1,19]；`model.py:93-101` 右对齐取 d 之前的 19 个位置，查询位置用 day_mask；`test_random_target_protocol.py:12-29` 覆盖 19 个 d，未来位置梯度为 0，扰动后输出逐位不变 | 目标日本身的 meta/ADV 也不进入预测。日编码器只在日内做注意力，没有 BatchNorm，所以不存在跨样本泄漏 |
| 共享编码梯度 | 落实（数值层面） | `engine.py:43-50`；`test_shared_daily.py:52-90`（BF16）、`test_random_target_protocol.py:31-55`（CPU，梯度差 ≤5e-7） | 等价只针对"同一批"。批的构成本身改变了，见 B2 |
| D5 学习率 | 真正落实 | `model.py:78,80` 统一 3e-4；`trials.py` 中的 `CosineAnnealingLR(opt,total)`，按逻辑批步进 | 没有分层学习率 |
| D6 消融/对照 | 落实 | `job_specs.py:48-66` 共 17 项；patch5 逻辑批 1024；random_frozen_F1；K60 只用于 F1 | `config.py:40-41` 有约束 |
| D7 身份/恢复 | **基本落实，有缺口** | `identity.py:38-54`、`checkpoint.py:82-105`、`runtime.py`（相位状态机修复了早停后多训一轮的问题）、`data.py:111` 断言 lookup≥0；`test_identity_runtime.py:32` 覆盖中断点 | 缺口：①`panel.parquet`（标签、切分、执行价）没有摘要；②`results/l3_audit/*` 基准没有摘要；③GPU 型号、驱动、cuDNN 没记录；④token 文件只记了大小和 mtime，没有内容哈希（可以接受） |
| D8 验证缓存 | 真正落实 | `full_equivalence.py`，结果见 HARDENING 表：IC 差 2.4e-7 / 4.3e-8 | — |
| D9 组件 | 落实 | `data.py:37-182` 用 map Dataset 和 batch_sampler；worker 不抽随机数；psutil 统计进程树 | job 默认 4 workers、prefetch 2（`job_specs.py:51`），预算按 2/1 测得，两者不一致；内存紧张时会自动降并行，结果不受影响 |
| D10 L3 一致性 | **真正落实（优秀）** | `l3_audit.py`；`results/l3_audit/summary.json` | 键逐行相同，树文本规范化后相同，H5 为 0.105598 |
| D11 逐日指标 | 落实，有缺口 | `metrics.py:36-61` 每轮原子写 all/ex 的逐日 IC，并做与 L3 的配对 HAC(6) | 没有 L4 配置之间的配对检验（逐日文件齐全，可以事后计算，但需要预先登记）。`hac(delta,6)` 遇到 NaN 日的行为未测 |
| ex_open_limit | 落实 | `grid_metrics.py:85-109`；`decision_v2.py:47-54` 中 `up=True`，主板取 5%/10% 的并集；参考价 = close×factor_T/factor_{T+1} | 只用于评估，不进入输入。L3 用同一个掩码，可以配对 |
| D12 按折 | 落实 | `grid_E.py:24-27`、`store.py:110-149`、`grid_metrics.py:101-108` 都传 fold；`config.py:37` 研究入口锁定 2025/H5 | — |
| D13 F16 | 真正落实 | `convert.py:32`（numpy astype，保留次正规数）；`storage_errors.json`；`storage_gate.json` 中 IC 差 1.1e-5 | 解读见 §4.3 |

## 3. 阻断级问题

### 3.1 B1：D4 的条件信息只是加性偏置

- **代码：** `engineering_v2/model.py:9-10`
  `decode_patch(h,p) = reconstruct(h + target_patch(p) + session(sid[p]))`，其中 `reconstruct = nn.Linear(d, patch_minutes*8)`（`model.py:35`）。因此预测等于 `W·h + W·(e_p+s_p) + b`。`h` 是跨日编码器在查询位置的输出，它不知道 p（`strict_past_context` 的查询 token 就是 `day_mask`，`model.py:100`）。
- **数值验证：** 我在 CPU 上随机初始化 1M 模型，取 64 个窗口、d=19，比较 p=1..16。结果：
  - "f(h_i,p)−f(h_i,1)"在各样本之间的最大差异是 3.6e-6（浮点误差），而这个差本身的平均大小是 0.78。也就是说，换 patch 只平移了一个常数；
  - 输出对历史 z 的梯度，在 p=1、8、16 之间的最大差是 **0.0**。
- **后果：** 在均方误差下，模型能学到的只是"各 patch 条件期望的平均"再加上"每个 patch 一个固定均值"。最可预测的跨日结构却是交互项，例如：
  - 波动率聚集 × 日内 U 形：高低价幅度和成交量在开盘、收盘时段放大的倍数，取决于前几日的状态；
  - 累计价格相对值的期望漂移，随日内时间线性增长。

  这些项在当前结构下都表达不了。v1 完全没有条件信息，D4 想解决的正是这个问题；现在只解决了均值部分。MAE（He et al., 2022）的做法是把位置信息放在非线性解码器**之前**，与此不同。
- **为什么阻断：** 决策树第 1 条问的是"预训练是否优于 F0/随机冻结"。跨日目标被削弱后，如果结果是阴性，就无法区分"预训练没用"和"这个弱目标没用"，阴性结论无效。5 个预训练任务和 10 个依赖它们的任务都受影响。
- **修复（任选其一，都不引入泄漏，因为 p 是任务编号，不是数据）：**
  - (a) 查询 token 改为 `day_mask + target_patch(p) + session(p)`，再进入双向跨日编码器，`reconstruct` 保持不变。这最接近"作 query 解码"。
  - (b) 输出 `Linear(d, P·minutes·8)`，按 p 取出对应位置。
  
  训练路径（`engine.py:44`、`model.py:117`）、`ssl_validation.py:43-49`、`evaluate_ssl` 要同步修改。新增验收：输出对历史的雅可比在不同 p 之间必须不同。原有的 19 个 d 的屏蔽测试保留。工作量约 0.5 天，含测试。

### 3.2 B2：股票块排序使每次更新只覆盖极少数股票

- **代码：** `plan.py:110-116`（`block_order`，键为 `sid*1e5 + day//block_days`），`config.py:12`（`block_days=256`），`plan.py:140`（打乱后按顺序切成 1024 一批）；F1 用 `cache.py:63`。
- **实测**（按 2025 折的训练键和预训练 fit 近似，种子 20261128）：

| 路径 | 块长 | 每逻辑批股票数（中位数） | 每个核心行需要编码的唯一日数 |
|---|---:|---:|---:|
| 预训练 | 256（当前） | **6** | 1.09 |
| 预训练 | 64 | 18 | 1.32 |
| 预训练 | 32 | 33 | 1.59 |
| 预训练 | 16 | 66 | 2.19 |
| 微调 F0/F2 | 256（当前） | **41** | 8.35 |
| 微调 | 32 | 276 | 10.02 |
| 微调 | 16 | 472 | 11.92 |
| 两者 | v1 随机排列 | 约 920 | 19.7 |

  这些数与 HARDENING 表里"1M shared intra 40 个微步 / 20 次优化更新"吻合：1024 个核心日加上约 6 段 19 日预热，超过 day_micro=1024，所以每批拆成 2 个微步。
- **后果：**
  - 每次更新的梯度主要来自几只股票的个体特征。Adam 的二阶矩会跟着这几只股票波动。余弦退火最后若干步只看到少数股票，权重会偏向最后见到的样本。
  - 微调的目标是截面排名，41 只股票的批几乎不含同日截面信息，梯度被个股均值差主导。
  - 文献中，同样的数据只改变顺序就能让微调结果出现大的方差（Dodge et al., 2020），非独立同分布的小批会降低 SGD 的效果（Zhao et al., 2018；Hsieh et al., 2020）。这些研究的场景与本项目不完全相同，只能说明风险是真实的，不能说明影响有多大。
  - 等价性测试（D8 和共享梯度）都是"同一批内"的数值等价，没有检验与 v1 随机批的统计等价。第 1 轮综合 §5 只授权"块长和重叠按显存选择"，没有授权改变每次更新的股票构成。
- **为什么阻断：** 17 个任务全部受影响，偏差方向未知，可能对预训练和 F0 的影响不同；跑完以后无法补救。
- **修复：**
  - 预训练 `block_days` 取 16–32：跨日分支的编码量是现在的 1.5–2 倍，仍然远低于 v1 重复编码每核心日约 4 次的量。
  - 微调取 16：只多编码约 43%，每批约 470 只股票。
  - F1 缓存路径直接用 v1 的随机排列，因为它没有共享编码的需求。
  - `block_days` 已经在 Config 和 manifest 里，修改会自动拒绝旧断点续跑。
  - 建议另跑一组便宜的 A/B（F0，块长 256 对 16，同一种子，约 20 分钟），记录影响有多大。即使不跑 A/B，也应该先修复。

## 4. 泄漏与协议风险

### 4.1 未发现新的泄漏路径（逐项核对）

- **共享编码：** `model.daily` 是逐股票日独立计算的（日内注意力加 LayerNorm），块内其他日期不会影响某一日的向量。窗口只 gather T−19..T（`plan.py:121`、`data.py:69-72`）。`test_shared_daily.py:32-50` 覆盖了"未来扰动不改变输出"和块边界。
- **随机 d：** 目标日及其之后的日向量没有任何路径进入预测（梯度为 0，扰动后输出逐位不变）。预热天会得到梯度，但不计损失。
- **F16 store：** 由 F32 逐行转换（`convert.py`），行数 8,071,541，与公开索引一致。`Store.__init__`（`store.py:80-81`）在 public_scan 之后发现行数不符就拒绝。索引日期是 2020-01-02 到 2026-09-30，在封存期之前。
- **按折：**
  - 预训练 fit 取 `day < boundary−6`，boundary 是训练期 90% 分位；SSL 验证取 boundary+6 到训练期末（`store.py:110-116`），不触及 2024。
  - 归一化只用到 last_day 855。
  - 训练键截止 2023-12-12，验证键为 2024-01-10 至 2024-12-13，两边都有清洗间隔。
- **标签：** `store.py:142` 先下推 `year < fold` 过滤，再投影标签列；`supervised` 拒绝 test。
- **ex 口径：** T+1 开盘价只用于评估掩码。

### 4.2 协议层面的小风险（不阻断）

- **manifest 缺标签来源：** 见 D7。如果下载/ETL 在网格运行期间重建了 `panel.parquet`，标签或切分可能悄悄改变，而续跑和复用都检测不到。建议加入 `panel.parquet` 的摘要（或者只对 `symbol,date,hold_resid5,bars,amount` 这几列取摘要），以及 l3_audit 基准的摘要。
- **dropout 共享：** 已经授权。它改变了同一日向量在不同窗口间的噪声相关性。修复 B2、改用短块以后，这种共享会少很多。
- **每次更新的股票构成：** 即 B2。它属于协议语义，建议在 manifest 的 `sampling` 里明确写出"每逻辑批的股票构成规则"。

### 4.3 F16 的小值变零

- numpy 转换保留次正规数（`convert.py:32`）。F16 最小的次正规数是 2⁻²⁴，所以变零意味着 |x|<2⁻²⁵≈3.0e-8。
- 价格通道的 scale 是 0.0263（`normalization_2025.json`），变零的误差不超过 1.1e-6σ。
- A 股最小价位是 0.01 元；股价不超过约 2,000 元时，一个价位对应的对数变化至少 5e-6，约为阈值的 170 倍。所以变成零的是 float32 计算残差，没有市场信息。
- 典型幅度 |x|≈0.03 时，F16 的间距是 2⁻¹⁶≈1.5e-5，约 0.0006σ。只有股价超过约 100 元、日内偏离很大（|x|>0.125）时，才会略低于一个价位的分辨率，可以忽略。
- 报告里"相对误差 100%"是这个指标的伪影。
- 门槛测试用的是 F32 训练的检查点，所以检验的是推理稳健性；考虑到量化幅度远小于信号，可以接受。**结论：不是问题，不需要改。**

### 4.4 1M 档 GPU 利用率偏低

利用率只影响墙钟时间，不改变数学结果。它的间接影响是：为了提速选了 256 日的大块，带来了 B2。修复 B2 以后 1M 会更慢一些（估计 +20–50%），预算仍然在 7 小时以内，可以接受。不要为了利用率重新加大块长。

## 5. 结论可信度：1M 网格能否支撑决策树第 1、2 条

即使修复了 B1 和 B2，当前设计也只够做"筛选"，不够做"判定"。原因如下：

1. **噪声地板没有测量（最重要）。**
   - 全部任务都用种子 20261128（`config.py:9`，`trials.py:54-57`）。数据顺序、初始化、mask 抽样完全相同，所以不同配置之间的差没有任何对照尺度。
   - CUDA 上 `index_select` 的反向（index_add 原子加）和 memory-efficient SDPA 的反向默认不保证逐位一致，同种子重跑也会有差异；目前没有 GPU 同种子重跑的证据。
   - 前 3 步内 fused 与 foreach 的损失已经差约 5e-4，几千步以后路径会分叉。
   - 逐日配对 HAC 把模型当作固定的，**不包含训练随机性**。
   - 文献表明种子带来的方差常与配置差同量级（Bouthillier et al., 2021；Dodge et al., 2020）。
   - **要求：** 网格跑完后、做判定之前，{F0、pre_100、pre_100_F1、pre_100_F2、random_frozen_F1} 各再跑 2 个种子。种子要同时改变预训练、微调和数据顺序。1M 档约 2–3 小时。判定时，差值必须超过同配置种子间的离散度；也可以用多种子平均的预测做配对检验。
2. **选择偏差。**
   - 17 个任务、每个最多 8 轮，都在同一组 224 个验证日上选轮次和比较。`best_score` 是 8 轮中的最大值，存在赢家诅咒，而且运行轮数越多、越嘈杂的配置偏差越大。
   - **要求预先登记主比较：**
     - (a) pre_100_F1 对 random_frozen_F1：这是检验"预训练的日编码器是否有用"最干净的对照，两边下游容量相同；
     - (b) pre_100_F2 对 F0；
     - (c) 覆盖面趋势：F1 和 F2 各自检验 25→50→100 是否单调。
   - 其余消融标为探索性结果。如果要从 6 个预训练格中挑最优的去和 F0 比，需要做多重比较校正（White, 2000；Hansen, 2005），或者对 (a)、(b) 用 Holm 校正。
   - 同时报告"固定轮次"或"最后两轮平均"的 IC，用来估计赢家诅咒有多大。
3. **单一验证年。** 2024 年 A 股有 2 月小盘股急跌和 9 月底政策行情，逐日 IC 可能被少数极端日主导。建议补充：逐日差的中位数、去掉 |Δ| 最大的 5 天后的结果、平稳自助法置信区间（Politis & Romano, 1994）、上下半年的方向是否一致。进入 10M 之前，至少在第二个折（例如 2024 折：训练到 2022，验证 2023）上复现主比较 (a)、(b)。D12 已经支持这样做，1M 档约 1–2 小时。
4. **覆盖面与计算量混在一起。** 预训练固定 3 轮（`job_specs.py:55`），所以 25% 覆盖面的优化步数只有 100% 的四分之一，余弦退火也更短。"覆盖面上升趋势"可能反映的是计算量而不是数据多样性（数据量与计算量的分离参见 Kaplan et al., 2020；Hoffmann et al., 2022）。这不需要现在改，但结论里要写明；如果趋势成为进入 10M 的依据，补一个步数对齐的 25%×12 轮对照。
5. **L4 之间的配对检验没有实现。** 逐日文件已经保存，可以事后计算。但计算口径（HAC 滞后 6、all 和 ex 两个口径、主比较清单）应在看到结果之前写进协议。

## 6. 网格是否暂停

**必须保持暂停并修复（阻断级）：**
- B1（D4 加性条件）；
- B2（块长与批内股票构成）。

修复后：
- 删除或归档 `runs/grid_E_engineering_v2/pre_25/last.pt`。manifest 会改变，旧断点本来也会被拒绝；
- 重新生成 APPROVED，新的 source_sha256 由架构师登记；
- 新增两条测试：雅可比在不同 p 之间不同；每逻辑批的股票数不低于设定的下限。

**可以等网格跑完再处理：**
- 种子重复和噪声地板（§5.1）。可以直接追加到队列末尾；
- 预先登记主比较和 L4 之间配对检验的口径（§5.2、§5.5）。必须在看结果之前写好，但不影响运行；
- manifest 补上 `panel.parquet` 和 l3_audit 的摘要。前提是网格运行期间不重建 panel；如果有下载或 ETL 任务可能改写 panel，就应该在启动前补上；
- `grid.py:37` 缺少 `grid_report` 模块；
- job 默认 4 workers/prefetch 2 与预算测量用的 2/1 不一致。

## 7. 其他改进建议

**进入 10M 之前必须做：**
1. 测噪声地板：主比较各 3 个种子（§5.1）。
2. 在第二个折上复现主比较 (a)、(b)（§5.3）。
3. 预先登记决策树第 1、2 条的检验口径：主比较、多重比较处理、固定轮次 IC、稳健性检查（§5.2）。
4. 10M 档再确认一次块长和批内构成：10M 微批更小，块长的影响可能不同。
5. manifest 补齐标签来源和硬件、软件信息。

**以后做：**
1. 覆盖面×步数对齐的对照（§5.4）。
2. 按严格的编码器和数据身份共享 K60 与 rank 的缓存（HARDENING 已列出）。
3. 在 GPU 上做一次同种子重跑，量化非确定性；需要逐位复现时，打开 `torch.use_deterministic_algorithms` 测一下代价。
4. `hac` 遇到 NaN 日时的行为要有测试。
5. 研究潜空间的跨日目标（CPC/JEPA 类，第 1 轮已提出），作为 10M 之后的候选。

**不建议做：**
1. 为了提高 1M 的 GPU 利用率而加大块长或批量，这会直接加重 B2。
2. 因为"小值变零 71%"回退到 F32 存储（§4.3）。
3. 把跨日编码器改成因果结构，或因为本轮问题再改动 v1 的双向 20 日窗口。B1 和 B2 都可以在现有结构内修复。
4. 迁移到 Lightning/Hydra 等框架。现有的事务恢复已经有真实循环测试。

## 8. 引用文献（均为确认存在的出版物）

- He, K. et al. (2022). Masked Autoencoders Are Scalable Vision Learners. CVPR. arXiv:2111.06377.
- Dodge, J. et al. (2020). Fine-Tuning Pretrained Language Models: Weight Initializations, Data Orders, and Early Stopping. arXiv:2002.06305.
- Zhao, Y. et al. (2018). Federated Learning with Non-IID Data. arXiv:1806.00582.
- Hsieh, K. et al. (2020). The Non-IID Data Quagmire of Decentralized Machine Learning. ICML.
- Bouthillier, X. et al. (2021). Accounting for Variance in Machine Learning Benchmarks. MLSys.
- White, H. (2000). A Reality Check for Data Snooping. Econometrica 68(5).
- Hansen, P. R. (2005). A Test for Superior Predictive Ability. Journal of Business & Economic Statistics 23(4).
- Politis, D. N. & Romano, J. P. (1994). The Stationary Bootstrap. Journal of the American Statistical Association 89(428).
- Kaplan, J. et al. (2020). Scaling Laws for Neural Language Models. arXiv:2001.08361.
- Hoffmann, J. et al. (2022). Training Compute-Optimal Large Language Models. arXiv:2203.15556.

## 附：检查脚本（scratchpad，只用 CPU）

- `d4check.py`：比较 D4 输出对历史的雅可比在不同 p 之间是否相同（结果相同，最大差 0.0）。
- `batch_mix.py`、`block_cost.py`：统计不同块长下每个逻辑批的股票数和唯一编码日数。
- `keys.py`：检查训练、验证键和 store 索引的日期边界。
- `srchash.py`：重算 source_sha256。
