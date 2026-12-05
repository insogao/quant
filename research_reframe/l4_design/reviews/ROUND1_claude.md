# 第 1 轮独立评审：L4 代码与框架（Claude，2026-11-30）

评审方式：只读。没有修改项目文件，没有使用 GPU，没有读取测试集预测或指标。我做的检查只有两项：读 torch 源码 `torch/optim/adam.py`，以及在 venv 里打印库版本（polars 2.2.0、torch 2.11.0+cu128、numpy 2.5.5）。`reviews\` 目录里，除任务书外我没有打开其他文件。

## 0. 审阅的文件与修改时间

另一个代理正在修改代码。下表是我读取时的版本。`model.py` 和 `grid_E.py` 在 17:52 又改过一次，我复核过：本文引用的行号在 17:52 版里仍然对应同样的代码。

| 文件 | 修改时间 | 备注 |
|---|---|---|
| `l4_design/L4_DESIGN_REVIEW.md` | 14:28 | 定稿 v1 协议 |
| `l4_design/L4_DESIGN_codex.md` / `L4_DESIGN_claude.md` | 14:26 / 14:21 | 只看了跨日目标的相关段落 |
| `l4/IMPLEMENTATION_REPORT.md`、`GRID_E_PROTOCOL.md`、`README.md` | 16:15 / 16:48 / 15:02 | |
| `l4/etl.py`、`stream_etl.py`、`store.py`、`common.py`、`freeze.py` | 14:49 / 15:02 / 15:08 / 16:59 / 14:41 | |
| `l4/model.py` | 17:34（复核 17:52） | |
| `l4/pilot.py`、`fast_inference.py` | 17:21 | |
| `l4/loading.py`、`checkpoint.py` | 17:16 / 14:43 | |
| `l4/grid_E.py`、`grid_metrics.py`、`grid_report.py`、`process_lock.py` | 17:22（复核 17:52） / 16:35 / 17:22 / 16:40 | |
| `l4/engineering_v2/{profile,data,inference,model,convert,ssl_validation,timing}.py` | 17:30–17:52 | 正在改，只评架构 |
| `l4/colab/{worker,queue_tool}.py` | 15:00 / 15:32 | |
| `research_reframe/{benchmark,ranking_v2,dataset}.py` 的相关函数 | — | `split_masks`、`sample_rows`、`cross_rank`、标签定义 |
| 实测数据：`engineering_v2/results/before/{1M,10M}/*/result.json`、`operators.txt` | 17:36–17:42 | |
| 实测数据：`runs/grid_E/{pre_25,pre_25_F1,pre_25_F2,benchmark_10M}`、`budget.json` | 16:39–17:21 | 只读了验证集日志 |

---

## 1. 一页结论

1. **"optimizer 占 42%"主要是 profiler 测法造成的，但背后有一个真问题。**
   - 测法问题：`profile.py:101-104` 每个 microbatch 都调用一次 `opt.step()`，而真实训练循环 `pilot.py:199-200` 每 1024 个样本才 step 一次。按真实循环折算，10M F2 里 optimizer 只占约 2%。
   - 真问题：`model.py:74,79` 默认把 `fused=False` 显式传给 AdamW。torch 2.11 的 `adam.py:938-948` 只有在 fused 和 foreach **都为 None** 时才自动选 foreach，所以这里退化成逐参数张量的 Python 循环。
   - 证据：`10M/F2_train/operators.txt` 里，`aten::lerp_`、`addcdiv_`、`sqrt` 每步各调用 159 次（636/4），正好每个参数张量一次。每次 step 的 CPU 时间约 34ms，GPU 只用 2ms。
2. **真实训练循环里，每个 microbatch 会和 GPU 强制同步 3–5 次。** 对 1M 这种 kernel 启动受限的小模型，这比 optimizer 更伤。来源有：
   - `assert torch.isfinite(loss)`；
   - `float(loss)`；
   - 从可分页内存做 `.cuda()`（`pilot.py:197`）；
   - 每次 forward 都执行 `torch.tensor([...],device=cuda)`（`model.py:49`）；
   - 布尔索引（`model.py:100,102`）。

   实测：真实 F2 1M 每轮 490,496 个样本用 271.9s，约 1,804 样本/秒。profiler 的 F2_train 是 2,349 样本/秒，而且它每个 microbatch 都 step 一次。按理真实循环应该更快，实际反而慢 23%。
3. **验证重复读 194GB 的问题，代码已经修好，但还没有实测。** `pilot.py:205-207` 在 F0/F2 验证中已改用 `fast_inference.predict`（DailyCache 按唯一股票日编码一次）。现有 `pre_25_F2` 日志里的 452s 来自修改前的代码，新路径需要在 2024 全量验证上测墙钟时间，并核对 IC 一致。
4. **跨日自监督目标有设计缺陷，必须在重跑前修正。** `cross_loss` 随机抽一个目标 patch（`model.py:97`），但从不告诉模型抽的是哪一个（`model.py:104` 的输入里没有 patch 信息）。最优解因此退化成"预测下一日 16 个 patch 的平均"，目标本身带有不可学的噪声。`fast_inference.py:46,57` 和 `engineering_v2/ssl_validation.py` 有同样的问题。
5. **预训练的主要算力花在跨日分支上，违背了设计里"每个股票日编码一次"的本意。**
   - 每步有 1,024 个日内样本，加上约 202 个窗口 × 19 天 ≈ 3,840 次带梯度的日编码（`pre_25`：每轮 195,376 个窗口 / 966 步）。
   - 也就是说约 79% 的编码器算力在跨日分支，每个股票日每轮实际被编码约 4.8 次。
   - 这正是协议第 2 节第 6 条想消除的重复编码。10M 预训练实测投影为每轮 3.19h，设计估计是 45 分钟。
6. **F2 的日内学习率是 3e-5，和协议的 3e-4 不一致，也没有登记**（`model.py:79`）。这会让 F0 和 F2 的比较同时混入"预训练"和"学习率"两个变量。
7. **抽样哈希可能不可复现。** `pl.struct('date','symbol').hash(seed=SEED)`（`freeze.py:17`，`ranking_v2.py:66`）不保证跨 polars 版本稳定，项目又刚从 Mac 迁到 Windows。`freeze.py:28` 的行数断言识别不了这种差异，因为行数等于 Σmin(1024, 当日合格数)，与选中哪几只无关。建议在本机用冻结的键重训 L3Rank（CPU、便宜）。这样既消除了疑问，也补上了缺失的 L3 逐日验证 IC 序列，可以做配对检验。
8. **成熟组件的判断：**
   - 数据层（memmap，加上 v2 的 DataLoader、batch 级 `__getitems__`）、断点、试验登记都应保留自写，它们和研究协议强相关。
   - 应删除重复实现：两套 ETL、两套加载器、两套 DailyCache，以及至少 5 处训练循环（`pilot.pretrain/finetune/throughput`、`grid_E.benchmark`、`profile.one`）。42% 这个假象就是循环分叉造成的。
   - 不建议迁移到 Lightning、Hydra 或 MLflow。
9. **按数据类型，float32 存储是浪费。** 模型第一层在 BF16 autocast 下运行，输入会被截成 8 位尾数。改成 fp16 存储，误差小于 BF16 本身的截断。再去掉两个可以由 mask 推出的标志通道，存储能从 66GB 降到约 25GB（见 §3.6）。这项可以排在后面。
10. **验证结果的背景：** 1M 的验证 IC 在 0.068–0.076（F1/F2，覆盖 25%），L3Rank 是 0.1056，差距约 0.03。建议重跑前做两件事：
    - 把"进入 10M 的数值门槛"和"配对 HAC 差异检验"写进协议；
    - 加一个"冻结随机初始化日内编码器"的 F1 对照，否则 F1 的 IC 说明不了预训练有用。

---

## 2. 重复造轮子与成熟组件

原则：单机单卡、Windows 原生、只能 pip 安装。研究协议特有的部分（防泄漏、试验登记、逐位一致的续跑）必须自写，也应该自写。通用部分只用 torch 或 numpy 本身已有的功能，不引入框架。

| 环节 | 现状 | 成熟替代（Windows + pip） | 收益 | 风险 | 迁移成本 | 结论 |
|---|---|---|---|---|---|---|
| ETL | DuckDB + polars。`etl.py`（按月）和 `stream_etl.py`（单次扫描）两套实现 | 现方案已经是成熟组件（duckdb、polars、pyarrow） | — | 两套实现会漂移 | 删一套：0.5h | **保留 stream_etl，etl.py 只留小样本模式，或者冻结后归档** |
| 存储 | `np.memmap`，[N,17,15,8] f32 按股票优先，外加 masks.u8 和 index.parquet | Zarr 3.x（分块压缩）、h5py、WebDataset、LitData | Zarr/HDF5 可压缩。WebDataset/LitData 面向顺序流 | 本任务是 20 日窗口的随机访问，压缩分块会增加解码 CPU。h5py 多进程读在 Windows 上有坑。WebDataset 不适合随机窗口 | 1–2 天 | **保留 memmap**。它最适合定长随机访问。只改 dtype 和通道数（§3.6） |
| 加载 | `loading.py` 是自写 ThreadPool 预取 + pinned 内存 + 拷贝 stream。v2 `data.py` 改用 `torch.utils.data.DataLoader`（spawn、persistent_workers、batch 级 `__getitems__`） | `torch.utils.data.DataLoader`（v2 已在用）。中途续跑可用 `torchdata.stateful_dataloader.StatefulDataLoader`（torchdata ≥0.10，纯 Python） | 标准化、可维护。DataLoader 的 pin_memory 线程本身就有 | 现在的游标续跑靠"请求列表 + 起点"，本来就不依赖 DataLoader 内部状态，所以不需要 StatefulDataLoader | 删除 `loading.prefetch`：0.5 天，加测试 | **用 v2 的 DataLoader 方案，删除 `loading.prefetch` 的线程池**。保留"采样请求只在主线程生成"这一设计 |
| 训练循环 | `pilot.pretrain`、`pilot.finetune`、`pilot.throughput`、`grid_E.benchmark`、`profile.one` 共 5 份，各写一套 | Lightning Fabric（lightning 2.x）、HF Accelerate（accelerate 1.x） | 统一精度、梯度累积和日志 | 逐位续跑、采样游标、F1 缓存这些协议细节仍要自写；框架的回调顺序会改变 RNG 消耗；单卡收益小 | 3–5 天 | **不迁移框架。** 但必须抽出**唯一**一个 `train_step(model, batch, accum)`，供 pilot、benchmark、profile 共用（§6 M3） |
| 断点 | `checkpoint.py`：torch.save 写临时文件 → fsync → os.replace，保存 RNG、优化器、调度器和游标 | `torch.distributed.checkpoint`（单卡没必要）；权重部分可用 safetensors | 很小 | — | — | **保留。** 再加一条：续跑时如果 code_sha256 变了，就拒绝续跑或另开新试验（§4.9） |
| 性能分析 | torch.profiler，加上每 0.25s 起一次 `nvidia-smi` 子进程（`profile.py:19-26`） | NVML（`nvidia-ml-py`，pip）。Nsight Systems 是系统级安装，受约束 | Windows 上每次 spawn 约几十毫秒，会干扰 CPU 受限的测量；NVML 调用是微秒级 | `utilization.gpu` 的含义是"采样期内有任何 kernel 在跑的时间比例"，不代表 SM 利用率 | 0.5h | **改用 NVML**，同时报告实测 TFLOPS 占本机 bf16 GEMM 实测峰值的比例（MFU 口径） |
| 试验登记 | `common.attempt` 追加写 `attempts.jsonl`，`grid_E.journal` 去重 | MLflow 2.x/3.x（本地 file/sqlite 后端）、TensorBoard | MLflow 有 UI；TensorBoard 有曲线 | MLflow 作为真源会和 DSR/PBO 的"全部试验计数"规则分裂 | — | **保留 attempts.jsonl 作为真源（协议特有）。** 可选：同时写 TensorBoard 标量画曲线 |
| 配置 | CLI 参数，加上 `jobs()` 里的 dict，再加分散在各处的硬编码（microbatch 128/32、lr 3e-5、批 1024/512/128/64） | Hydra 1.3 / OmegaConf 2.3；pydantic 2 | 配置可哈希、不会遗漏 | Hydra 改变工作目录和日志结构，对单人研究偏重 | Hydra 1–2 天；dataclass 0.5 天 | **用一个冻结的 dataclass（或 pydantic 模型）汇总所有超参，序列化后的哈希写进 config.json 和 attempts。** 不引入 Hydra |
| 任务队列 | 本地由 `grid_E.run` 串行起子进程，加 msvcrt 文件锁（`process_lock.py`）。Colab 用 Drive 文件 rename 做队列 | 本地现状已足够。Colab 用单个 notebook 单元直接跑命令 | — | Google Drive 同步盘的 rename 不是跨客户端原子操作；多 worker 时可能重复认领 | — | **本地保留。** Colab 只为 50M 一格服务，**不要再投入**，固定单 worker |
| 统计 | `benchmark.hac` 自写 Newey-West | statsmodels 0.14（`cov_type='HAC'`） | 交叉校验 | — | 0.5h | **保留自写**，用 statsmodels 做一次一致性测试 |

**必须自写的部分（研究协议特有）：** 键冻结与哈希（freeze）；split、purge、embargo；只在训练期拟合的归一化；预训练语料边界；涨停口径的执行掩码；attempts 登记和"续跑不增加试验数"的规则；逐位一致的续跑测试；随机标签阴性对照。

---

## 3. 效率：瓶颈与根因

### 3.1 optimizer 占 42%：测法假象，加上 foreach 被意外关闭

- **根因 1（真问题）：** `model.py:79` 写的是 `torch.optim.AdamW(..., fused=fused)`，默认值 `fused=False`（`model.py:74`）。torch 2.11 源码 `optim/adam.py:938-948` 的逻辑是：只有 `fused is None and foreach is None` 时才调用 `_default_to_fused_or_foreach`，否则 `foreach=False`。结果是走单张量路径。
  - 证据：`results/before/10M/F2_train/operators.txt` 中，`aten::lerp_` 被调用 636 次，`aten::addcdiv_` 636 次，`aten::sqrt` 636 次，`aten::mul_` 1272 次，对应 4 个 step，即每步 159 个参数张量各一次。
  - 自定义的 "optimizer" 区段在 GPU 上每次约 2.0ms（8.034ms/4），同步计时却是 3.38s/99 ≈ 34ms。也就是说，约 94% 是 CPU 侧逐个 kernel 启动的开销。
- **根因 2（测法）：** `profile.py:98-104` 每个 microbatch 都做一次 zero_grad、forward、backward、clip 和 step。真实的 `pilot.finetune` 只在攒够 1024 个样本后 step（`pilot.py:199-200`）。
  - 真实 10M F2：每步 32 个 microbatch × 约 45ms（(1.36+3.13)/99 s）≈ 1.45s，optimizer 34ms，约占 2.3%。
  - 1M F2：8 个 microbatch，约占 5%。
  - 预训练每个 batch 都 step（`pilot.py:126`），但批是 1024 个日加约 200 个窗口，一步约 0.2s，optimizer 约 7–13ms，约占 5%。
- **修复：** `fused=True`（v2 的 `engineering_v2/model.py:9` 已经这么做；fused AdamW 是 CUDA 原生 kernel，不依赖 triton，Windows 可用），或者 `foreach=True`。同时让 profiler 用真实的累积循环来测。
- **预期：** optimizer 从约 34ms 降到 1–2ms。对端到端的影响是：10M F2 约 2%，1M 约 5%，预训练约 5%。**这不是主瓶颈**，但必须改，否则 GPU 利用率门槛的判断会建立在错误的数字上。

### 3.2 真实循环里每个 microbatch 多次同步（1M 的主要损失）

| 位置 | 同步原因 |
|---|---|
| `pilot.py:197` `torch.from_numpy(target[sub]).cuda()` | 可分页内存到设备的拷贝。CUDA Runtime 文档写明，对 pageable→device 的传输，拷贝开始前会先做一次 stream 同步 |
| `pilot.py:198` `assert torch.isfinite(loss)` 与 `float(loss.detach())` | 张量转 bool 或 float 需要设备到主机的拷贝。因为 backward 已经入队，这次拷贝要等 backward 全部算完 |
| `pilot.py:126-127`（预训练） | 同上 |
| `model.py:49` `torch.tensor([...],device=x.device)` | 每次调用 `daily()` 都从 Python 列表做一次 pageable H2D。v2 已改成 buffer（`engineering_v2/model.py`） |
| `model.py:100,102` `batch[past]`、`z[:,:-1][past]=...` | 布尔索引需要 nonzero，结果尺寸必须同步回主机 |

- **证据：** 真实 F2 1M 为 1,804 样本/秒（`pre_25_F2` 第 0 轮：490,496 / 271.92s）。profiler 的 F2_train 是 2,349 样本/秒，即使每个 microbatch 都多做一次 34ms 级别的 step，也比真实循环快。另外 1M 各环节 GPU 利用率只有 37–70%。
- **修复：**
  - 把 target 放进加载器返回的 pinned batch；
  - loss 在 GPU 上累加，每 N 步或每步末尾才做一次 `isfinite` 检查（检查放在 `opt.step` 之前保证语义不变；N 取 1 也只同步一次）；
  - 布尔索引改成定长 gather：用 `clamp_min(0)` 加 mask，`fast_inference.cached_cross_loss` 已经是这种写法。
- **预期（估算）：** 1M 的 F0/F2 训练吞吐提升 1.2–1.6 倍。10M 本身受算力限制（benchmark_10M 中 64 和 128 两档吞吐相同，都是 748 样本/秒），提升约 1.05–1.1 倍。

### 3.3 验证重复读取（194GB）

- **根因：** 修改前每个验证样本都要读 20 天并重新编码。1,196,923 行 × 20 天 × 8,160B ≈ 195GB；验证期内唯一的股票日只有约 1.3M 个（约 10.6GB）。
- **现状：** `pilot.py:205-207` 在 F0/F2 验证中已改用 `fast_predict`（`fast_inference.py:33-42`）：每个唯一股票日编码一次，日向量放在 GPU 上，再按窗口 gather 后做跨日前向。在 eval 模式（关闭 dropout）且权重固定时，这和原做法在数学上等价。`tests/test_fast_inference.py:24` 有同检查点 IC 等价测试。
- **还需要做：** 在 2024 全量验证上实测墙钟时间，并和旧路径在同一检查点上比较 IC 差，记录在案。BF16 在不同批形状下可能选到不同的 GEMM kernel，不保证逐位一致，所以要写明容差。我的估计是从 452s 降到 20–60s（10–20 倍）。F1 验证现在是 11s，可以作参照。

### 3.4 预训练：跨日分支的重复编码（最大的算法级浪费）

- **证据：**
  - `pilot.py:118-125` 每步把 1024 个日送进 `intra_loss`，把 `len(ends)/per_epoch`（约 202）个窗口送进 `cross_loss`。
  - `cross_loss`（`model.py:98-101`）对每个窗口的 19 个历史日做带梯度的日编码。所以每步约有 3,840 次跨日编码，而日内只有 1,024 次。
  - `pre_25`：3 轮共 2,898 步，用时 667s，每轮 195,376 个窗口。按 100% 覆盖，1M 预训练 3 轮约 45 分钟；10M 投影为每轮 3.19h（`benchmark_10M`），而设计（§4）估计是每轮 45 分钟。
- **建议（因果分块，跨日目标的高效写法）：**
  - 每只股票取连续 L 天（例如 L=40–60）作为一块，块内每天只做一次日编码；
  - 跨日编码器使用因果注意力，在每个位置 t 预测 t+1 日的目标（见 §5.3）；
  - 这仍然满足"只用之前的日向量预测被整日遮挡的那一天"，因为位置 t 只能看到 ≤t 的日子，目标日的编码进不了预测路径。
  - 收益：每个股票日每轮只编码一次，跨日的监督目标从每窗口 1 个增加到每块约 L 个。估计预训练快 2–3 倍，跨日信号密度高约 1 个数量级。
  - 代价：微调时跨日编码器也要改成因果（或者接受预训练和微调的注意力掩码不一致）。这需要协议修订和重新做等价性测试，工作量 1.5–2 天。
  - 我把它放在"10M 之前做"（§6 L1）。只为 1M 重跑而做，性价比一般；但 10M 预训练约 17h，这一项能省 8–11h。

### 3.5 小模型的 kernel 开销与算子构成

- **1M：** microbatch 128 时，峰值显存只有 0.82GB，GPU 利用率 68–70%。可以把 F0/F2 的 microbatch 提到 512 甚至 1024，等效批仍是 1024，梯度语义不变，只有 BF16 数值存在微小差异，需要登记。估计 1M 吞吐提升 1.2–1.5 倍。10M 已受算力限制（64 和 128 吞吐相同），不必调。
- **算子构成（10M F2_train，CUDA 时间占比）：**
  - mm 20%、addmm 10.6%；
  - efficient attention backward 15.4%，用的是带 dropout 的 cutlass kernel（`fmha_cutlassB_bf16_aligned_64x64_k32_dropout`），而序列长度只有 17 或 20；
  - copy_ 6.7%；LN 反向 4.7%、GELU 反向 4.6%、dropout 正反向 8.2%。

  可以看出，逐元素和归一化类的算子约占 25–30%，注意力 dropout 让小序列也用上了较重的 kernel。
- **低风险选项：**
  - 注意力 dropout 设为 0，保留残差 dropout。这改变了模型，需要登记；
  - 对 T=17/20 微基准比较 SDPA 的 math 后端和 efficient 后端；
  - 布尔 attn_mask 会排除 Flash，这在短序列上影响不大。
- **torch.compile / Triton 在 Windows 上：**
  - 官方 Triton 没有 Windows wheel，Inductor 后端依赖 Triton。社区的 `triton-windows`（PyPI）不是官方包，版本必须和 torch 严格匹配，可能还需要 MSVC 工具链，属于系统级安装，受约束。**不作为前置条件。**
  - 不需要 Triton 的选项有 `torch.cuda.make_graphed_callables`、`torch.cuda.CUDAGraph`，或 `torch.compile(backend="cudagraphs")`。前提是输入形状固定：要先把 `cross_loss` 的布尔索引改成定长（§3.2）。对 1M 的收益估计为 1.3–2 倍，但不确定，放在"以后做"。

### 3.6 float32 存储与主机到设备的传输

- **精度：** `model.inp` 在 autocast 下运行，输入被截成 BF16（相对误差约 2^-9）。fp16 存储的相对误差约 2^-11，归一化后的误差也小于 BF16 截断（价格通道原值约 0.02，scale 约 0.02，fp16 的绝对误差约 1e-5，归一化后约 5e-4；BF16 截断约 4e-3）。所以 fp32 存储没有带来模型能利用的精度。
- **冗余：**
  - 通道 6（record_valid）等于 mask 6 个位全为 1（`etl.py:47`）；
  - 通道 7（positive_volume）可以由 relative_volume>0 且有效推出；
  - 竞价 token 的 15 个槽位里 14 个是空的（约占 5.5%）。

  存 6 通道 fp16 后，大小是 8.07M×17×15×6×2B ≈ 24.7GB（现在是 65.9GB）。
- **收益范围：** 只影响 I/O 受限的阶段：日内预训练、日缓存构建，以及 profiler 中 data_wait 占 30% 的 1M intra/ssl_val/F0_val。训练 F2 的 data_wait 接近 0。32GB 内存已用约 80%，即使压到 25GB 也进不了页缓存，所以收益主要来自读取字节数减半到减到三分之一左右。估计这些阶段提速 1.3–1.8 倍。
- **H2D：** 已经用 pinned 内存、non_blocking 和拷贝 stream（`loading.py:58-70`）。profiler 中 host_to_device 只占 1–7%，**不是瓶颈**。
- **v2 的 `convert.py`：** 有误差统计和"IC 差 <1e-3"的门槛，方向正确，但只转 dtype，没有删冗余通道。建议改格式时一次把两件事做完，避免以后再转一次 66GB 的数据。

### 3.7 其他

- `grid_metrics.py:32` 用 `iter_rows` 对 119 万行逐行调用 `at_limit`，每个网格任务是一个新进程，都会重算一遍，可以向量化。分钟级的成本，排在后面。
- **预训练真实步长和分项不一致：** 按 profiler 分项估算，日内 1024 约 14ms、跨日 202 个窗口约 40ms、optimizer 约 10ms，合计约 65ms/步；`pre_25` 实际约 0.2s/步（含 3 次完整 SSL 验证）。差额主要应来自数据等待（profile 中 ssl_val 的 data_wait 是 2.6s/8s）和同步。**需要用统一的训练循环重新测**，不能把分项相加当成真实耗时。

---

## 4. 正确性与泄漏风险抽查

| # | 环节 | 结论 | 证据 | 问题与建议 |
|---|---|---|---|---|
| 4.1 | 切分、purge、embargo | ✅ 与协议一致 | `benchmark.py:13-20`：train 要求 `end<v.min()-6`，valid 要求 `day>=v.min()+6` 且 `end<t.min()-6`；`dataset.py:120` 中 `label_end=day_id+6`，对 H5 的 T+6 开盘是足够的；`freeze.py:15,24-26` | **风险：** 2025 被硬编码在 `store.py:40,67-69`、`pilot.py:150`（`year<2025`）和 `normalization_2025.json`。做最终 5 折测试前必须按折参数化，否则早期折会用到后续年份的归一化统计和预训练 |
| 4.2 | 归一化只拟合训练期 | ✅ | `store.py:54-64` 只在 `fit` 行、且只在有效位上累计；`pilot.py:252-255`；`fit` 在 `store.py:44` 中满足 `<boundary-6` | 小问题：25% 和 50% 覆盖的预训练也用 100% 覆盖拟合的 6 维均值和尺度。影响极小，但应登记 |
| 4.3 | ADV20 不含 T 日 | ✅ | `etl.py:22-23` `shift(1).rolling_mean(20,min_samples=20).over('symbol')`，polars 的 `.over` 作用于整条表达式；`tests/test_contract.py:20` | 窗口按"观察到的 20 个交易日"而不是按市场日计，报告已说明 |
| 4.4 | 复权参考价 | ✅ 公式正确，⚠ 停牌复牌日丢失信息 | `etl.py:21` 用 `close_{t-1}·hfq_{t-1}/hfq_t`（后复权因子用 backward as-of，`etl.py:18`）；执行掩码 `grid_metrics.py:29` 用同样口径 | ① `etl.py:20,25`：前一市场日不连续时 reference 为空，复牌日 4 个价格通道全部被 mask，record_valid 也为 0。而复牌日恰恰是波动最大的日子。建议用"最近一次收盘 × 因子比"作为前收（交易所的口径），并加一个"间隔天数"标记。② 标签用面板里的 `factor`（`dataset.py:103`），输入用 `复权因子/all.parquet` 里的 `hfq_factor`，两个来源要做一次全量一致性比较（报告只抽查了 16 个变动日） |
| 4.5 | 抽样：偶数日、每日 1024 只、哈希 | ✅ 代码与 L3 相同，⚠ 跨版本不确定 | `freeze.py:17,24` 和 `ranking_v2.py:66-73` 都用 `pl.struct('date','symbol').hash(seed=SEED)`、`day%2==0`、`sample_rows`（`ranking_v2.py:39-42`，CAP=1024） | polars 官方文档说明 `hash` 只在同一版本内稳定。`freeze.py:28` 的计数断言**检测不出**选中集合不同。建议用冻结的 `2025_H5_train.parquet` 在本机重训 L3Rank（LightGBM，CPU），得到同键基线和逐日验证 IC 序列；长期改用 `hashlib`/xxhash 计算 `symbol|date` 的稳定哈希 |
| 4.6 | 标签对齐 | ✅ | `store.py:65-76`：(symbol,date)=T 对应 `hold_resid{h}`，T 日横截面 `cross_rank`（所有 quality 股票，先排名后抽样，`ranking_v2.py:33-36`）；输入窗口是 T-19..T（`store.py:25-28`），含 T 日 15:00 收盘 bar；`hold_exec5 = open_{T+6}/open_{T+1}-1`，要求交易日连续且无可疑公司行为（`dataset.py:114-116`） | 无 |
| 4.7 | mask 与缺失处理 | ✅ 基本正确，⚠ 单通道缺失与均值混淆 | `etl.py:36-49` 按通道 mask，不插值；`store.py:32-35`、`loading.py:88-89` 只在 mask 位归一化，其余位置填 0；缺失日用 `day_mask`（`model.py:54`，`fast_inference.py:31`）；全缺失日用 `safe[:,0]` 兜底（`model.py:46`）；跨日最后一个位置恒有效（`model.py:58`） | 归一化后的 0 等于该通道的均值。record_valid 是"6 个通道全有效"，所以"价格缺失但量有效"在模型看来和"价格等于均值、记录无效"无法区分。建议把 6 个 mask 位直接作为输入，替换掉两个标志通道，存储也不会增加 |
| 4.8 | 预训练语料边界 | ✅ | `store.py:40-45`：fit 是训练期前 90% 日减 6；SSL 验证在训练期末 10%，两侧各隔 6 日；SSL 验证窗口起点 ≥ valid.min()+19（`pilot.py:102-103`），不跨回 fit；`cache_daily` 只做推理（`pilot.py:150`）；覆盖率用 SHA-256 嵌套（`pilot.py:96-99`） | 没有用到 2024/2025 的分钟数据训练 |
| 4.9 | 断点续跑 | ✅ 机制正确，⚠ 跨代码版本续跑 | `checkpoint.py:8-23`：原子写、fsync，保存 RNG、优化器、调度器；`pilot.py:110-117,181-184` 恢复排列和游标；测试 `test_contract.py:49,101`、`test_loading.py:87` | `pre_25_F2` 在 16:54 开始，17:07 和 17:20 两次续跑，期间加载器换过两个版本（`loader_verified_18c04ccc23e6/e673fe89d7b9`），同一个逻辑试验跨了 3 个代码版本。建议续跑时比较 `code_sha256`：不同就拒绝，或者另开试验。v1 的网格结果反正要重跑，这条主要是给以后定规则 |
| 4.10 | 其他协议偏差 | ⚠ | `model.py:79` F2 的日内参数组 lr=3e-5，其余 3e-4；协议写的是"学习率 3e-4"，实现报告里没有提 | 有判别式学习率（ULMFiT）作依据，但必须登记；也可以改回 3e-4。否则 F0 和 F2 的差异有一部分来自学习率 |
| 4.11 | 验证选择偏差 | ⚠ | `pilot.py:217-221` 只保存当轮 IC 均值；`grid_report.py:17` 报告的是 8 轮里最大的点估计 | 各配置共用同样的 224 个验证日，配对差的噪声远小于单独的 SE（0.023）。建议保存逐日 IC 序列，配置之间用配对 HAC 检验，L3 也一样（见 4.5） |

---

## 5. 模型与框架设计评估

### 5.1 两级结构（日内 → 跨日）
- **合理。** 和层次化长序列 Transformer 的思路一致（Pappagari et al. 2019，https://arxiv.org/abs/1910.10781）；在股票领域，MASTER 也是先在股内做时间聚合（https://arxiv.org/abs/2312.15235）。注意力规模从 340² 降到 17²+20²，而且 F1 能缓存日向量，这一点工程价值很大。
- **其他做法：** 也可以直接对 340 个 token 做全注意力，在 1M 档完全跑得动，可以作为"层次化是否损失信息"的对照。日内的 masked mean 池化可以换成注意力池化或 [DAY] token，成本很低，可以作为以后的消融。

### 5.2 15 分钟 patch
- **合理。** PatchTST（Nie et al.，ICLR 2023，https://arxiv.org/abs/2211.14730）证明了 patch 化加线性嵌入在时间序列上有效，并在掩码预训练中使用约 40% 的遮挡率，和本设计一致。每个 patch 保留 15 根 bar × 8 通道的原值，信息没有丢失。5 分钟的消融已经登记，**不建议在出结果前更换主方案。**

### 5.3 预训练目标
- **日内掩码重建：**
  - 方向有文献支持（PatchTST；MAE，https://arxiv.org/abs/2111.06377）。
  - 但价格通道是 log(P/C_ref) 的**水平值**，被遮挡的 patch 可以用相邻 patch 的收盘和开盘线性插值得到大半，损失主要在学"平滑路径"。X 版风险表里也提到过这一点。
  - MAE 论文发现，用**每个 patch 内归一化后的像素**作为重建目标，能提升表征质量。对应到这里，可以把价格目标改成 patch 内相对 patch 首价的对数收益，并对 patch 内做标准化。
  - SimMTM（https://arxiv.org/abs/2302.00861）指出，随机遮挡会破坏时间序列的语义。
  - 建议把"patch 内归一化目标"作为一个登记消融，或者作为 v2 方案。
- **跨日整日遮挡：**
  - **存在缺陷（必须修）：** 没有告诉模型目标 patch 的编号（`model.py:97,104`）。
  - **最小修复：** 在 query 位置加入 `self.position[patch]`（或单独一个目标 patch 嵌入），或者一次预测全部 16 个 patch（重建头输出 16×120）。
  - **更有依据的替代（以后做）：**
    1. 预测下一日的日级汇总：开盘跳空、日内实现波动、相对成交额、日内区间。这些目标可预测，含义清楚，C 版 P2 就是这个思路；
    2. 在潜空间预测下一日的日向量：CPC（van den Oord et al. 2018，https://arxiv.org/abs/1807.03748）或 JEPA 类（I-JEPA，https://arxiv.org/abs/2301.08243）。这样不用去重建分钟级的不可预测噪声。
- **整体风险：** Zeng et al.（https://arxiv.org/abs/2205.13504）显示，简单线性模型在许多预测任务上不输 Transformer。预训练损失下降也不等于排序能力提升：`pre_25` 的 SSL 验证损失从 1.070 降到 1.033，提升很小。所以判断依据必须是 F1 和 F2 相对对照组的 IC。

### 5.4 F0 / F1 / F2
- 这是标准的"冻结探测与全量微调"比较（MAE 论文同样报告了 linear probe 和 fine-tune）。
- Kumar et al.（ICLR 2022，https://arxiv.org/abs/2202.10054）表明，直接全量微调会扭曲预训练特征，先训练探测头再微调（LP-FT）更稳。可以把"F2 从 F1 训好的跨日层和头开始"作为一个便宜的变体，以后做。
- F2 日内 lr=3e-5 属于判别式学习率（ULMFiT，Howard & Ruder 2018，https://arxiv.org/abs/1801.06146），有依据，**但要登记**（4.10）。
- **缺少的关键对照：** 冻结**随机初始化**日内编码器的 F1。随机特征在时间序列上可能相当强，例如 ROCKET（Dempster et al. 2020，https://arxiv.org/abs/1910.13051）。没有这个对照，F1 的 0.072 无法归因到预训练。成本只是几分钟（建一次缓存，加 8 轮 F1）。

### 5.5 4 个消融（patch5、rank_loss、no_scale、K60）
- `no_scale` 最关键，直接针对 Phase 1 的规模混杂。但价格通道在低价股上会出现离散跳价（最小变动价位效应），日内通道仍可能间接泄露价格水平和规模信息。可以在报告中加一项：L4 预测与 log 市值、log 价格的横截面相关。
- 4 个消融都只在 F1 1M 下做，便宜，适合初筛，结论不能外推到 F2。
- 消融结果只是对验证集的描述，要按协议登记进 attempts，计入 DSR/PBO 的试验数。

### 5.6 存储布局 [N,17,120] float32
- 按股票优先、日期升序排列，20 日窗口是一段连续读取，这是正确选择，应保留。
- dtype 和通道数可以优化（§3.6）：fp16，6 个数值通道，mask 位放在 `masks.u8`，并把 mask 位作为模型输入（4.7）。

---

## 6. 建议（按优先级）

### A. 重跑 1M 网格之前必须做

| # | 问题 | 证据 | 建议 | 预期收益 | 风险 | 工作量 |
|---|---|---|---|---|---|---|
| M1 | 跨日 SSL 目标没有告诉模型目标 patch | `model.py:97,104`；`fast_inference.py:46,57`；`engineering_v2/ssl_validation.py:17,43` | query 位置加目标 patch 位置嵌入，或一次预测 16 个 patch；登记为协议修订 | 跨日预训练目标从"预测当日 patch 均值加噪声"变成定义清楚的任务 | 改变预训练结果，v1 的 `pre_*` 作废（网格本来就要重跑） | 0.5 天，含测试 |
| M2 | 训练循环有 5 份，profiler 测的不是真实循环 | `profile.py:98-104` 与 `pilot.py:189-202` 不同；`grid_E.py:42-62`；`pilot.py:230-245` | 抽出唯一的 `train_step` 和 `accumulate`，pilot、benchmark、profile 共用；profiler 按真实累积测量，用 NVML 采样 | GPU 利用率门槛建立在真实数字上，消除 42% 这类假象 | 低 | 1 天 |
| M3 | AdamW 被意外关闭 foreach | `model.py:74,79`；`torch/optim/adam.py:938-948`；`operators.txt` 中 lerp_ 每步 159 次 | `fused=True`（或 `foreach=True`），v1 和 v2 统一 | optimizer 从约 34ms 降到 1–2ms；端到端快 2–5% | 极低。fused 与非 fused 结果不逐位一致，需要重建逐位测试基准 | 0.5h |
| M4 | 每个 microbatch 同步 3–5 次 | `pilot.py:126-127,197-198`；`model.py:49,100,102` | target 放进 pinned batch；loss 在设备上累加；`isfinite` 每步只查一次；session id 改成 buffer；`cross_loss` 改成定长 gather | 1M 训练 1.2–1.6 倍（估算） | 低。需要重新验证逐位续跑 | 0.5–1 天 |
| M5 | 验证缓存路径已接入，但没有全量实测 | `pilot.py:205-207`；旧日志 `pre_25_F2` 验证 452s | 2024 全量验证：测墙钟，同一检查点比较新旧 IC 差（写明容差） | 验证 10–20 倍；F2 每轮从约 12 分钟降到约 5 分钟 | 低 | 0.5h GPU |
| M6 | F2 日内学习率 3e-5 与协议不一致 | `model.py:79`；协议 §3"学习率 3e-4" | 由架构师二选一：登记为判别式学习率，或改回 3e-4。F0 和 F2 的比较要写明 | 消除 F0/F2 比较中的混杂 | 无 | 决策 + 0.5h |
| M7 | L3 同键基线与配对检验 | `freeze.py:17,28`（哈希跨版本不确定、计数断言无效）；`GRID_E_PROTOCOL.md`"没有 L3 逐日验证序列"；`pilot.py:217` 不保存逐日 IC | 用冻结的 2025_H5 训练键在本机重训 L3Rank，保存逐日验证 IC；L4 每轮保存逐日 IC；网格之间、L4 与 L3 之间都做配对 HAC 差异检验 | 比较能直接回答"是否显著优于 L3"；哈希疑问一并消除 | 低。若发现 L3 抽样不同，需要说明对历史结论的影响 | 0.5–1 天，CPU |
| M8 | 缺少"冻结随机日内编码器"的 F1 对照 | §5.4 | 增加一格 `F1_random`，登记 | 能把 F1 的 IC 归因到预训练 | 多一次试验计数 | 0.5h + 几分钟 GPU |
| M9 | 跨代码版本续跑 | `pre_25_F2` 跨 3 个加载器版本 | 续跑时 `code_sha256` 不一致就拒绝，或另开新试验 | 试验可审计 | 无 | 0.5h |
| M10 | 1M 的 microbatch 偏小 | 1M F2 显存 0.82GB、利用率 68–70% | 在统一循环下对 128、256、512、1024 做基准，选最快且 reserved<6.5GiB 的一档，在看结果前固定 | 1M 快 1.2–1.5 倍（估算） | BF16 数值有微小差异，需登记 | 0.5h |
| M11 | 写下 10M 的数值启动门槛 | 当前 1M 验证 IC 0.068–0.076，L3 为 0.1056 | 例如：最好的 1M 配置与 L3 的配对差、融合增量，以及正交分数 IC 满足预先写定的条件，才启动 10M | 避免约 26h 的无效 10M 网格 | 无 | 决策 |

### B. 可以以后做（一部分标为"10M 之前做"）

| # | 问题 | 证据 | 建议 | 预期收益 | 风险 | 工作量 |
|---|---|---|---|---|---|---|
| L1（10M 之前） | 跨日分支的重复编码 | §3.4；每步约 3,840 次跨日编码对 1,024 次日内；10M 每轮 3.19h | 因果分块：每块 L 天只编码一次，每个位置预测下一日；微调也用因果跨日编码 | 预训练 2–3 倍，跨日目标密度约 10 倍；10M 节省 8–11h | 协议修订，重做等价性和泄漏测试 | 1.5–2 天 |
| L2（10M 之前） | fp32 存储与冗余通道 | §3.6；`convert.py` 只转 dtype | 一次性转成 fp16、6 通道，mask 位作为输入；验收门槛沿用 v2 的"IC 差 <1e-3" | 66GB 降到约 25GB；I/O 受限阶段快 1.3–1.8 倍 | 需要重新做 B/C 阶段的部分审计 | 1 天 |
| L3 | 复牌日价格通道整天被 mask | `etl.py:20,25,47` | 用最近收盘 × 因子比作为前收，加间隔天数标记；同时全量核对两套复权因子 | 恢复信息量最大的那些日子 | 需要重跑 ETL（约数小时） | 1 天 |
| L4 | 注意力 dropout 与 SDPA 后端 | `operators.txt` 中 cutlassB_dropout 占 15% | 对 T=17/20 微基准 math 与 efficient 后端；注意力 dropout 设为 0 作为登记的变更 | 10–20%（估算） | 改变模型 | 0.5 天 |
| L5 | CUDA Graphs | §3.5 | 做完 M4 的定长化后，试 `make_graphed_callables` 或 `compile(backend="cudagraphs")`，不依赖 Triton | 1M 快 1.3–2 倍（不确定） | 调试成本高，有静态形状约束 | 1–2 天 |
| L6（最终测试之前） | 2025 被硬编码 | `store.py:40,67-69`；`pilot.py:150`；`normalization_2025.json` | 按折参数化：归一化、预训练、键、缓存全部按折，并加防误用断言 | 避免最终测试泄漏 | — | 1 天 |
| L7 | 日内重建目标的平滑捷径 | §5.3 | patch 内归一化目标作为登记消融 | 可能改善表征 | 多一次试验 | 0.5 天 |
| L8 | 执行掩码逐行 Python 循环 | `grid_metrics.py:32` | 向量化，或者缓存成 parquet | 每个任务节省几十秒到几分钟 | 低 | 0.5h |
| L9 | 重复实现 | etl/stream_etl；`loading.prefetch` 与 v2 DataLoader；`fast_inference.DailyCache` 与 `engineering_v2/inference.DailyCache` | v2 验收后删除 v1 的重复路径 | 降低维护和漂移风险 | 低 | 0.5 天 |
| L10 | 超参分散在各处 | 硬编码的 microbatch、lr、批大小 | 冻结的 dataclass 加哈希，写进 config.json 和 attempts | 可审计 | 低 | 0.5 天 |
| L11 | 优化器细节 | `model.py:79` 对 LN、偏置、嵌入也做了权重衰减；没有 warmup | 按惯例排除 LN、偏置、嵌入的衰减；加短 warmup。作为登记变更 | 小 | 改变训练 | 0.5h |
| L12 | 跨日目标的进一步改进 | §5.3 | 日级汇总目标，或 CPC/JEPA 式潜空间预测，作为 v2 设计候选 | 可能更有效的跨日信号 | 设计变更 | 2–3 天 |

### C. 不建议做

| # | 内容 | 理由 |
|---|---|---|
| N1 | 迁移到 Lightning、Accelerate | 单卡收益小；逐位续跑、游标、F1 缓存仍要自写；回调顺序会改变 RNG 消耗 |
| N2 | 引入 Hydra | 对单人研究偏重；冻结的 dataclass 加哈希就够了 |
| N3 | 用 MLflow 取代 attempts.jsonl 作为真源 | 会和 DSR/PBO 的试验计数口径分裂。可选：同时写 TensorBoard |
| N4 | 把 Inductor/Triton（triton-windows）作为前置条件 | 非官方、版本耦合，可能需要系统级工具链 |
| N5 | 把存储换成 Zarr、HDF5、WebDataset 或 LitData | 随机窗口访问正适合 memmap；压缩分块会增加 CPU 解码 |
| N6 | 按股票重组 F2 训练批来复用日编码 | 会改变批内样本分布，偏离 `sample_rows` 的 IID 打乱；收益只有约 2 倍 |
| N7 | 扩展 Colab 的 Drive 队列（多 worker 或自动重试） | Drive 同步盘的 rename 不是跨客户端原子操作；50M 只有一格，单个 notebook 就够 |
| N8 | 出结果前更换 15 分钟 patch 主方案 | 5 分钟消融已登记；没有证据支持更换 |

---

## 附：关键数字（来自 `results/before` 与 `runs/grid_E`）

| 环节 | microbatch | 样本/秒 | GPU 利用率 | 同步计时（秒，约 8s 窗口）data_wait / fwd / bwd / opt |
|---|---:|---:|---:|---|
| 1M intra_train | 1024 | 31,557 | 37% | 2.55 / 1.32 / 2.13 / 1.63 |
| 1M cross_train | 128 | 3,038 | 47% | 0.52 / 2.03 / 2.72 / 2.17 |
| 1M F2_train | 128 | 2,349 | 70% | 0.05 / 1.85 / 3.78 / 1.86 |
| 1M F0_val | 128 | 4,423 | 41% | 4.30 / 2.95 / – / – |
| 10M F2_train | 32 | 391 | 49% | 0.03 / 1.36 / 3.13 / 3.38 |
| 10M F1_val | 1024 | 51,343 | 92% | 0.12 / 7.09 / – / – |
| 真实 1M F2（pre_25_F2，第 0 轮） | 128 ×8 累积 | 1,804 | — | 训练 271.9s，验证 452.0s（旧路径） |
| 真实 1M 预训练（pre_25，3 轮） | 1024 日 + 约 202 窗口 | 约 0.2 s/步 | — | 2,898 步，667s |
| benchmark_10M | 64 / 128 | 748.5 / 748.9 | — | 受算力限制 |
