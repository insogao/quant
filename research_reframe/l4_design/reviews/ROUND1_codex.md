# L4 第 1 轮独立评审（Codex）

评审结论：建议在修正测量口径、明确跨日预训练目标、冻结恢复契约后重跑 1M。两级模型和股票优先存储值得保留；目前没有依据整体迁移训练框架，也不能根据 42% optimizer 占比承诺生产训练加速。本报告不评价测试集表现。

## 审阅快照与边界

日期 2026-11-30，以下修改时间为本机 Asia/Singapore 时间。实现仍在变化，本报告以实际读取的版本为准。

| 主要文件（相对 research_reframe） | 最后修改时间 |
|---|---|
| l4_design/L4_DESIGN_REVIEW.md | 14:28:29 |
| l4/common.py | 16:59:31 |
| l4/etl.py；l4/stream_etl.py | 14:49:53；15:02:02 |
| l4/store.py | 15:08:38 |
| l4/model.py | 17:34:52 |
| l4/pilot.py | 17:21:17 |
| l4/loading.py；l4/fast_inference.py | 17:16:50；17:21:17 |
| l4/checkpoint.py | 14:43:38 |
| l4/grid_E.py；l4/grid_report.py | 均为 17:22:29 |
| l4/engineering_v2/data.py；convert.py | 17:39:17；17:30:28 |
| l4/engineering_v2/profile.py；inference.py | 均为 17:48:31 |
| l4/engineering_v2/ssl_validation.py | 17:44:40 |

另审阅 freeze.py、grid_metrics.py、engineering_v2/model.py、timing.py、colab/queue_tool.py、worker.py、runner.ipynb、tests/test_contract.py、test_loading.py、test_fast_inference.py、IMPLEMENTATION_REPORT.md，以及上游 benchmark.py、ranking_v2.py、dataset.py 的相关函数。两份原设计稿仅作参考，协议裁决以 L4_DESIGN_REVIEW.md 为准。

读了 before/1M、before/10M 下全部 18 份 result.json，检查了 operators.txt 的相关算子，并抽查 grid_E/pre_25_F2/stdout.log 的验证与计时记录。没有打开测试预测或测试指标产物；没有训练、使用 GPU、安装软件或运行测试。没有读取 reviews 中任务书以外的文件。唯一写入是本次明确要求交付的报告。以下“通过”表示静态代码与协议相符，不代表独立重跑验收通过。

## 1. 主要发现

### P1-1：profiler 并未测量生产使用的等效批 1024 更新周期

证据：engineering_v2/profile.py:94–105 每次读取一个 microbatch，就 zero_grad、backward、clip、step。10M F2 microbatch=32，意味着每 32 个样本更新一次。生产 pilot.py:189–200 则在一个 ix 的最后子批才 clip/step；子批损失乘 len(sub)/len(ix)，实际实现了等效批 1024 的梯度累积。

before/10M/F2_train/result.json 的 optimizer=3.3836 秒、总时长=8.1050 秒是 **99 次 microbatch 更新合计**，不是一个 1024 样本更新的 3.38 秒。这个测量包含裁剪，阶段事件还包含主机提交造成的设备空洞，不能全部解释为 AdamW 纯 kernel 时间。

这不否认优化器实现低效，但否定“生产每个 microbatch 都 step”和“优化器必占生产 42%”两种推断。粗略地，仅将该测量的更新频率除以 32，optimizer 比例会从约 42% 变为约 2.2%；这是解释口径差异的算例，不能当生产测量。

建议把 profiler 训练路径改为直接复用生产 logical-batch 循环，记录 microsteps、optimizer_steps、scheduler_steps、样本数；单独输出无逐阶段 synchronize 的完整墙钟吞吐。当前同步分解保留为诊断模式。before/after 必须保持相同逻辑批、损失、样本、优化器更新数和验证集合。profile.py:73–84 只循环使用 32 组行，且 ssl_val 使用监督 train 行，不能代表完整冻结自监督验证；after 的验证缓存构建也在局部计时之外。应同时报告缓存建立和完整验证墙钟。

收益：恢复工程结论可信度，避免优先级判断错误。风险低；工作量约 0.5–1 人日。

### P1-2：跨日目标随机选 patch，但预测没有条件化到所选 patch

证据：model.py:97 随机选 patch；:104 使用同一个 across 输出重建一个 patch；:106 才用 patch 索引选择目标。patch 位置从未进入预测端。fast_inference.py:46–59、engineering_v2/ssl_validation.py:17、43–45 复制了该目标。

因此同一历史可能对应上午、下午不同 patch，模型只能拟合给定历史下随机 patch 的混合条件均值；即使历史足够预测明确时段的行为，目标也不给它所需的时段信息。这不是未来泄漏，但会削弱跨日预训练的可解释性。若协议本意就是预测“随机时段平均形态”，必须明确写出；否则建议给 decoder 加 target patch 的位置/时段嵌入，或输出全部 patch 后按抽中的位置取损失。同步修改训练、普通验证与缓存验证，并登记协议修订及全新试验身份，旧 checkpoint 不混入新网格。

验收：固定历史改变目标 patch，预测端应能表达不同位置的输出；目标日及以后输入扰动不得改变预测。收益为明确且更有信息的目标，不承诺 IC 提升；风险是研究目标变化；约 0.5–1 人日加重新预训练成本。

### P1-3：恢复与缓存缺少覆盖全部语义的身份校验

checkpoint.py:8–23 保存了权重、优化器、调度器及各类 RNG，原子替换做得合理。pilot.py:111–114、181–184 也保存/恢复采样顺序与独立 NumPy generator。但 checkpoint 本身没有模型/损失/数据/归一化/采样版本的身份；grid_E.py:68 的 descriptor 只校验 spec 和两个数据哈希。loader_verified 的身份只含 loading.py 与 fast_inference.py（:73–78），model.py/pilot.py 改动并不会使它失效。

cache_daily 在 daily_valid.npy 存在时直接使用 daily.f32（pilot.py:143–145），没有校验生成缓存的编码器 checkpoint。engineering_v2/data.py:11–16 的共享索引数组也仅凭“文件存在”复用；read_cache:61–64 把未缓存的有效日 lookup=-1 clip 成 0，错误缓存可能静默借用第一行。

建议 checkpoint、缓存、done.json 都绑定一份规范化 run manifest：模型结构/目标版本、预训练权重摘要、输入与索引摘要、normalization 摘要、种子、逻辑批、采样规则、软件版本。有效 ids 必须断言 cache lookup>=0。允许加载优化更换的代码需列显式兼容规则和等价证据，不能只凭文件名继续。当前代码修改后的旧运行应标注来源，不能当同一冻结试验。

另有具体恢复缺口：pilot.py:223 保存 patience>=2 后才在 :225 break；如果在写最终 JSON 前崩溃，重启 :185 会多训练一轮。应在进入 epoch 循环前检查终止状态。已有短步 RNG 测试不覆盖这个状态机。

收益：防止静默复用错误缓存及混合试验；风险低至中；约 1–2 人日。

### P1-4：F2 学习率与定稿不一致，消融还含优化预算混杂

协议 L4_DESIGN_REVIEW.md:89 写 AdamW lr=3e-4；model.py:79 对 F2 日内参数使用 3e-5、其余参数 3e-4。分层学习率本身合理，但会改变 F0/F2 比较，必须先恢复协议值或登记修订，不能称完全按定稿实现。

grid_E.py:87 将主预训练 batch 设 1024，5 分钟消融为 512，且均训练 3 轮。这样 patch5 同时增加约一倍优化器更新次数，grid_report.py 末尾虽然披露，仍不能把差异纯归因为 patch 粒度。应统一 logical batch，显存不足用梯度累积；或明确这是“patch+优化预算”联合消融并增加受控比较。收益为实验归因可靠；风险为预算变化；约 0.5 人日加重跑成本。

## 2. 效率诊断与建议

以下数值来自 before 结果，都是诊断数据，不能与生产一个 epoch 直接等同。加速区间是待验证假设，不是承诺。

| 场景 | 观测证据 | 判断与具体动作 | 预期收益与边界 |
|---|---|---|---|
| 1M F2 验证 | 8.027s 中 wait=3.093s、H2D=.736s、forward=3.943s；GPU 52.68% | CPU 解码/随机窗口读取和重复日内前向同时存在。每个评估 checkpoint 内，把所有必需股票日去重后编码一次，再 gather 窗口 | 缓存已实现于 fast_inference.py:7–42，pilot.py:205–207 已接入。估计完整验证可快 3–10 倍，须含建缓存实测 |
| 生产早期 F2 | stdout.log 第 1 轮 train=271.92s、validation=452.04s | 1,196,923×20×17×120×4≈195.34GB（十进制）的 token 逻辑访问，另有 mask；这是重复逻辑读取量，不能声称全部来自 SSD | 若验证快 3/5/10 倍，训练+验证合计约快 1.71/2.00/2.28 倍；即使验证完全免费也最多约 2.66 倍 |
| 10M F2 train | optimizer=3.384/8.105s；operators 有大量 add_/mul_/lerp_/sqrt/addcdiv_ | model.optimizer 默认显式 fused=False。已安装 torch/optim/adam.py:934–948 显示仅 fused 和 foreach 都为 None 才自动选择 foreach；这里会落到 foreach=False。operators 中少量 foreach 来自裁剪，不能据此断言 AdamW 已 foreach | 优先 fused=True，或显式 foreach=True 作对照；原生 torch CUDA wheel 内可用，无需 Triton。单次 optimizer 可能快 2–5 倍；真实累积 F2 的整轮提升可能仅数个百分点，需重测。F1/预训练值得单独量 |
| 1M intra train | wait=2.546/8.015s、GPU=37.36% | 与 F2 train 的 wait=.052s 很不同，不能一概称“GPU 算力不足”。日内小网络更容易被加载与启动开销限制 | 批量读取、有限预取、减少中间拷贝；整体估计 1.1–1.5 倍，理论仅消除该 wait 上限约 1.47 倍 |
| 10M F2 验证 | forward=7.284/8.008s；attention 已为 efficient_attention | 当前并非全部退回 math attention。去重日编码比强制换 attention backend 更值得优先做 | 普通 SDPA 已走融合后端；强制 backend 主要是失败显式化，不应重复计入“新加速” |
| F2 H2D | 1M .287/8.010s；10M .054/8.105s | 现有 pinned+copy stream 已在 loading.py:58–70 实现。每 microbatch 的 assert finite 和 float(loss)（pilot.py:198）仍触发主机同步 | 保留定期有限性检查，损失先设备累积再按逻辑批/日志间隔回传；先测 0–10% 增益。不要为了小收益改整个精度协议 |

缓存的正确使用条件是编码器权重固定且 eval。现有 per-call DailyCache 在每轮 F0/F2 验证重建是正确方向；训练时跨 optimizer 更新复用日向量会给出错误梯度或陈旧特征，不建议做。F1 可长期缓存冻结日内部分。

内存约束必须按进程树计。engineering_v2/data.py:76–100 的 6 个 spawn worker、prefetch_factor=2 在 Windows 各自加载解释器/PyTorch；单个 128×20 窗口，仅 float32 输入约 20.9MB，布尔 mask 约 3.9MB，还有排序、inverse、where、pinned、IPC 中间副本。32GB 已占用 80% 时不能只检查父进程 RSS<16GB。3GB 剩余阈值是固定阈值，没有按 batch 字节预测。建议从 workers=0/2/4 和 factor=1 小矩阵选择，统计父子 RSS、可用内存、page faults 与墙钟，动态降低请求深度。prepare_arrays 作为共享 memmap 的方向合理；无需把完整 Polars index 复制到 worker。

### float32 与 float16

[N,17,120] stock-major float32 对固定 20 日窗口合理。token 文件为 65,863,774,560 字节，约 65.86GB/61.34GiB；float16 约 32.93GB，节省 50% token 存储和源文件读取量。但 data.py:38 会立刻转回 float32，再 H2D，所以当前转换不减半 H2D；内存展开和 mask 成本也仍存在。全是 IO 限制时才接近 2 倍，不能承诺整体 2 倍。

convert.py:28–39 已记录逐通道绝对/相对误差、underflow 和哈希，这是必要但不充分的门槛。还需检查非有限/overflow、接近零的价格变化被量化掉的比例，保持同一 FP32 归一化，完成同 checkpoint 全验证逐日预测/IC 差和固定短训练梯度/损失对照。现有 gate“IC差<1e-3”不能替代输入误差验收；它只是工程容差，应预先冻结。原始 f32 保留为基准，f16 属于协议 :39、:63 的明确变更，先做敏感性再切默认。

### torch.compile / Triton 在 Windows

本次优化不依赖 compile。不能笼统说 Windows 完全不能用，也不能当标准 Linux 路径直接照搬。维护项目 [triton-windows](https://github.com/triton-lang/triton-windows) 提供 pip Windows wheels 和对应 Torch/Python/CUDA 兼容说明；它不是“任意 torch 版本安装 triton 都能工作”的保证。当前 Python3.13、torch2.11+cu128 必须按该项目版本矩阵核对，项目未有本机兼容实测，本报告不推荐一个未经验证的精确 Triton pin。

如以后尝试，只在独立 venv 中做匹配版本的可选实验，确认工具链无需系统级安装，否则放弃；记录冷编译、稳态、graph breaks、动态 shape、dropout/RNG、恢复等价性和总预算回本点。cross_loss 的随机 target_day 与动态布尔索引（model.py:97–102）会使编译优化更困难。优先原生 fused AdamW、SDPA 和缓存，均无需 WSL。

## 3. 正确性与泄漏审计

| 要点 | 代码证据与判断 | 尚需的证据/动作 |
|---|---|---|
| 切分/purge/embargo | freeze.py:15 调用 benchmark.split_masks；benchmark.py:17–19 对 train/valid 用 label_end<边界−6，valid/test 起点也加6。dataset.py:120 的 label_end=T+6 保守覆盖 H5 | 和 L3 一致，不能另换 sklearn TimeSeriesSplit。增加跨年边界的明确集合断言，并保留键哈希 |
| normalization 仅训练 | store.py:40–45 在监督训练允许日期中再取前90%并隔6日；pilot.py:252–255 用 fit 拟合；store.py:54–64 只累积传入行 | 静态未发现验证/测试拟合。检查 norm 的 last_day、训练日期集合及输入 manifest，不能只靠 normalization_2025 文件名。后续多折不能硬复用2025统计 |
| ADV20 不含 T | etl.py:22–23 shift(1) 后 rolling_mean(20)，方向正确 | 这里是过去20个有记录股票日，停牌可跨超过20个市场日；报告已披露。应明确缺失/停牌日是0还是未知，冻结该口径并做 gap fixture；不能说已是严格20个市场日 |
| 复权参考价 | etl.py:18 backward asof，:21 前收×前因子/当日因子；:25 非连续前日置空，正确避免跨停牌当成前收 | 历史因子快照没有发布时间/修订版本，只能证明计算 as-of，不能证明 PIT 修订免疫。test_contract.py:66–92 是有限的合成未来扰动测试，不证明供应商历史无回填 |
| 抽样 | freeze.py:17 Polars struct(date,symbol).hash(seed)，:24 偶数 day_id；ranking_v2.py:18、39–42 按日期/哈希取至多1024 | 与 L3 复用同一函数。SEED 固定不等于跨 Polars 版本哈希稳定；依赖已冻结键文件和环境版本。每日不足1024时函数是 up-to1024，rank loss 则明确要求整日1024（grid_metrics.py:12） |
| 标签对齐 | dataset.py:115–117 定义 T+1 开盘入、T+h+1 开盘出，连续性/公司行为筛选；store.py:69–75 以 symbol,date join 并断言 truth 有限；target 复用 cross_rank | 未见把收盘到收盘标签误用。应增加唯一键、join 行数/顺序及 H1/H5 T+2/T+6 的手算 fixture；test 年只做键审计，不读目标 |
| mask/缺失 | etl.py:36–49 每数字通道 mask，合法零成交保留；store.py:25–35 用市场日 lookup，不跨 gap；model.py:45–55 避免全缺失 softmax/除0，缺失日共享向量 | partial missing 的数值mask只用于置0、token有效性和损失，没有直接作为6维输入；当前8通道不单独区分每种缺失，属于表达能力限制，尚非泄漏。数据中缺失模式需审计；不得静默插值 |
| 预训练边界 | store.py:43–44 在监督训练期内切分SSL；pilot.py:95、102–103 保证训练端点>=19、SSL验证端点>=验证起点+19；model.py:98–103 只编码目标日之前 | 静态未见使用监督验证/测试无标签语料训练。fit 目前用 days<boundary−6 而非 allowed 集合相交，对当前连续扩展折可用；将来有非连续排除日必须改集合定义。缓存即使编码同一评估窗口的后续日，只要最终 gather 不用，且 eval/无跨样本归一化，并不等于未来泄漏 |
| 断点续跑 | checkpoint.py:10–22 保存/恢复 RNG、优化器、调度器；pilot 保存独立采样器 RNG、order、cursor；更新边界才存，避免半个累积批续跑 | 基础机制合理，但缺身份及 patience终态校验，见P1-3。需真实循环覆盖epoch尾、验证后、早停后、预取未消费时中断；不能用单步优化器恢复测试代替 |

工程 v2 的 read_cache 对错误 lookup 的处理必须 fail closed；其“mask文件固定取 DATA/store”与可传 root（data.py:19–28）也意味着不能用另一个索引排序的 root，manifest 应明确绑定，不能让dtype/root隐式决定兼容性。

## 4. 模型和实验框架

1. **两级结构合理但有日内压缩瓶颈。** model.py:41–65 的 masked mean + 跨日 Transformer 与协议一致，计算上比把20×241个分钟直接全注意力便宜。它舍弃“历史某个具体时段”的显式跨日对应；加深跨日层并不能恢复被日向量丢掉的信息。先按本方案验证，不建议立即改成全分钟大模型。[DeepLOB](https://arxiv.org/abs/1808.03668) 支持局部结构与时间建模结合的动机，任务与数据不同，不能据其宣称本架构最优；[TS2Vec](https://arxiv.org/abs/2106.10466) 可作为将来层次表征/对比学习的参考，不能直接替代金融收益验证。
2. **15分钟 patch 是合理预算选择。** etl.minute_slot 的映射把竞价独占一个token，午前/午后各8个patch，test_contract.py:9–18 检查了边界。[PatchTST](https://arxiv.org/abs/2211.14730) 支持 patch 化及自监督表征的思路，但没有证明 A 股15分钟最优。输入保留所有分钟数值不等于经过投影和池化后不丢信息。5分钟消融应控制更新预算，见P1-4。
3. **两个预训练目标有动机，不能照称MAE复现。** 日内40%掩码与重建能给日内编码器梯度；跨日遮挡能训练另一层。[MAE](https://arxiv.org/abs/2111.06377) 的经典实现只编码可见patch，再用decoder重建；这里17token很短、仍编码mask token，保留简单实现合理。跨日目标先解决随机patch未条件化，再考虑重建水平值是否过度偏向价格水平/流动性，而非可预测收益。补报两分支各自loss与有效目标数，防止总loss下降掩盖一支失败。
4. **F0/F1/F2有必要。** F1冻结日内、仍训练跨日，不是纯线性probe；报告须用准确名称。F0对F2更接近端到端预训练增量对照，但当前学习率不同；同时报告总训练计算量。[逐层解冻研究](https://arxiv.org/abs/2303.01429) 支持冻结深度需要实验检验，不能作为某种F模式必优的依据。不建议现在加更多解冻阶段。
5. **四个消融覆盖有价值但不足以证明最优。** patch5检验时间粒度；rank_loss检验监督目标；no_scale检验显式ADV量级输入；K60检验长历史。no_scale仅清零meta[0]（model.py:43–44），相对量额、板块、缺失与活跃模式仍可能透露规模，因此消融失败/成功都不能直接证明“规模暴露已清除”。K60的day_position前40位置未在K20预训练使用，F1微调会新学习这些位置；结论须限定为扩窗系统效果。rank loss在F1完整1024同日组上成立；若将来搬到F2 microbatch，不能分别对子批算pairwise rank后声称等价，必须保留完整日截面损失。
6. **布局保留。** 原生memmap+Parquet索引适合NVMe和固定窗口；随机读取排序后inverse还原顺序是正确优化，但sorted_indices并未去重，别把排序称作消除了重复读取。可先按批次 unique+inverse 减拷贝，须量耗时。无需为“成熟”迁移成复杂数据湖。

以上论文链接按本次联网核验的题名/摘要使用，只支持方法动机，不提供A股收益或提速承诺。

## 5. 成熟组件与自写边界

下面版本是候选固定版本，不是要求升级当前环境。2026-11-30核查PyPI：NumPy2.3.5、PyArrow22.0.0存在cp313-win_amd64 wheel；safetensors0.6.2存在cp38-abi3-win_amd64；Lightning2.5.5、TensorBoard2.20.0、OmegaConf2.3.0、DiskCache5.6.3提供py3-none-any；psutil7.1.3提供Windows wheel。它们可在Windows原生经pip获得，不要求WSL。顶层wheel可用不等于整个依赖图已在本venv测试；本次没有安装或验证与torch2.11的组合。

| 环节 | 建议与候选版本 | 收益 | 风险/迁移成本 | 必须保留的自写协议 |
|---|---|---|---|---|
| 数据存储与加载 | 保留memmap，复用已装torch2.11 DataLoader；可参考 [NumPy2.3.5](https://pypi.org/project/numpy/2.3.5/) + [PyArrow22.0.0](https://pypi.org/project/pyarrow/22.0.0/) 的标准文件/批次能力；用 [psutil7.1.3](https://pypi.org/project/psutil/7.1.3/) 替换手写跨平台进程树观测 | 减少线程/内存控制重复实现；v2已转DataLoader | spawn复制、IPC、页缓存争抢；0.5–2人日，先基准再换 | session映射、市场日窗口、mask、ADV、复权、采样与键对齐 |
| 训练循环 | 暂留短小PyTorch循环；[Lightning/Fabric2.5.5](https://pypi.org/project/lightning/2.5.5/)作为以后多卡/更多任务的候选 | 标准precision、accumulation与回调 | 双SSL数据流、同日rank loss、精确游标恢复仍需定制，重写会改变RNG路径；完整迁移约3–5人日 | 两流等权、窗口端点、协议模式、早停指标、验证隔离 |
| 断点 | 保留torch2.11 state_dict与原子提交；发布纯权重可选 [safetensors0.6.2](https://pypi.org/project/safetensors/0.6.2/) | 张量权重格式清楚；减少自造序列化 | safetensors不能自动保存Python RNG、sampler与全部训练状态；0.5–1人日身份补强，完整替换无收益 | cursor、样本顺序、逻辑批边界、run身份与终态 |
| 性能分析 | 保留torch2.11 torch.profiler + CUDA Events；psutil7.1.3补进程树；修profile而非另造计时框架 | 现有trace足够定位kernel、IO和主机空洞 | 同步扰动、warm-cache偏差；0.5–1人日 | 生产等效批、完整验证与预算定义 |
| 试验登记/日志 | JSONL保留为协议账本；[TensorBoard2.20.0](https://pypi.org/project/tensorboard/2.20.0/)仅作曲线视图；标准库sqlite3可存事务状态 | 易看分支loss、验证和资源；事务状态避免日志当数据库 | TensorBoard不能代替统计试验登记；多进程JSONL缺事务/唯一约束；0.5–1人日 | attempts身份、失败/恢复记录、全部搜索与统计家族 |
| 配置 | 先用Python3.13 dataclasses+规范化JSON；层级增加再用 [OmegaConf2.3.0](https://pypi.org/project/omegaconf/2.3.0/) | 消除散落硬编码，快照可哈希 | 依赖与隐式插值增加；0.5–1人日；简单网格无需Hydra全面迁移 | 冻结协议、默认值、兼容规则、数据/权重摘要 |
| 本地队列/Colab | 单本地worker可用标准库sqlite3或 [DiskCache5.6.3](https://pypi.org/project/diskcache/5.6.3/) 管理任务状态；Drive只传已封包任务与产物；当前单Colab runtime保留薄runner | 减少本地状态机维护，明确幂等 | 不能把SQLite/DiskCache放Drive当分布式锁。Drive/FUSE rename不保证跨独立worker全局互斥；单runtime可接受，多worker须有中央claim服务。当前范围0.5–1人日，多机另立任务 | 训练入口、数据校验、预算、人工开机与产物校验 |

队列证据：queue_tool.py:30–37 的重命名抢占只在单文件系统上有合理语义，worker.py:18–19 已明确崩溃后人工requeue；不必急着引入Celery/Redis、Docker或系统服务。runner.ipynb 还缺依赖锁、代码/数据摘要核验和数据搬到Colab本地盘的明确步骤；将66GB随机窗口直接放Drive上读，会重现并放大IO问题。Colab开机后先验证环境，再将必要分片与检查点同步到本地，按完整文件摘要回传；断点发布完成标记并保留前一份，不能只相信远程rename。

## 6. 执行优先级

每项收益均区分正确性收益和待测性能收益；人日不含重新训练等待。

### 重跑 1M 网格之前必须做

| 优先级 | 问题/证据 | 建议 | 收益 | 风险 | 工作量 |
|---|---|---|---|---|---|
| 1 | profiler逻辑批不一致，profile.py:94–105 vs pilot.py:189–200 | 用生产循环测真实累积、完整验证含缓存建立；before/after同条件 | 防止错误预算和虚假加速结论 | 低 | 0.5–1日 |
| 2 | 跨日随机patch无条件输入，model.py:97–106 | 明确随机混合目标或加入patch条件；同步三条loss路径；新试验身份 | 使跨日预训练目标可解释 | 改变协议，需要独立重跑 | 0.5–1日 |
| 3 | 缓存/恢复无完整身份，cache_daily:143–145、data.py:61–64 | manifest校验、lookup断言、修早停终态恢复；覆盖真实循环中断测试 | 防止静默用错特征和继续已停止试验 | 中，旧缓存可能需重建 | 1–2日 |
| 4 | F2 lr偏离协议；patch5更新次数翻倍 | 冻结lr修订；统一逻辑批或重命名联合消融 | 实验对照能归因 | 重跑成本 | 0.5日 |
| 5 | 验证452s、约195GB逻辑访问 | 保留并验收逐checkpoint去重缓存；完整验证、缺失日、两个patch规格比较 | 预计验证3–10倍，整体约1.7–2.3倍 | BF16批形变化、显存峰值 | 0.5–1日 |
| 6 | Windows内存仅余约20%；v2默认6进程 | 选择worker/factor，测父子总内存；f16未经门槛不切默认 | 避免换页、OOM及失真吞吐 | 调参或降低并发可能较慢 | 0.5日 |
| 7 | AdamW显式fused=False关闭自动foreach选择 | 先测fused/foreach，保留CPU可用配置和数值容差；冻结最终backend | 降低优化器启动开销，整轮收益待测 | 数值路径变化，不能逐位要求相同 | 0.5日 |

### 可以以后做

| 问题/证据 | 建议 | 预期收益 | 风险 | 工作量 |
|---|---|---|---|---|
| f32约65.86GB、v2已转换副本 | 做分通道精度与完整验证门槛后采用f16；H2D精度另议 | token空间和源读取减半；整体待测 | 微小价格变化量化 | 0.5–1日加转换/验证 |
| ctypes只看当前进程、JSONL作状态索引 | psutil进程树、规范run config、事务状态和TensorBoard视图 | 可维护、审计更稳定 | 多一层依赖 | 1–2日 |
| 多折/多GPU/任务增多 | 先抽稳定train/eval接口，再评估Fabric；不承诺立即整体替换 | 减少通用训练样板 | 恢复/采样语义迁移 | 3–5日 |
| 供应商因子事后快照；ADV按观察日滚动 | 索取带版本/发布时间因子，补停牌口径敏感性 | 更强PIT和数据定义证据 | 额外数据/协议工作 | 1–2日，不含数据获取 |
| compile尚无本机等价证据 | 隔离venv匹配triton-windows版本，先小模型静态段实验 | 可能降低launch开销 | 兼容/编译/RNG成本 | 1–2日探索，上限后停止 |

### 不建议做

| 方案 | 证据/原因 | 建议与预期收益 | 风险/避免的工作量 |
|---|---|---|---|
| 因42%占比而宣称生产fused整轮大幅提速 | 测量更新频率不同 | 先修口径，收益为正确决策 | 避免错误预算与无效优化 |
| 每次更新后继续用旧日向量训练F2 | 日内权重在变化 | 只在eval或F1缓存 | 防错误梯度；无需实现这种缓存 |
| 为提高GPU利用率扩大模型或直接跑50M | 各阶段瓶颈不同，1M验证wait显著 | 用完整任务墙钟/验证增量决定规模 | 50M可能仅增加成本 |
| 重跑前全面迁移Lightning、Zarr、分布式队列 | 当前核心问题是研究语义/IO重复，现成库不解决 | 保留轻量PyTorch+memmap，逐项接成熟基础组件 | 避免数日重构及等价性风险 |
| 必须安装Linux Triton、WSL或系统编译器才能运行 | 与本机约束冲突 | 原生fused/SDPA为默认，compile可选 | 避免不可复现环境依赖 |
| 用更好重建loss或GPU利用率宣布收益增量 | 代理指标不是下游可成交预测检验 | 验证选型，最终按冻结协议做独立测试阶段 | 防研究结论越界 |

交付判断：目前核心数据链路中未发现确定的T后信息进入T输入的代码路径；这不是无泄漏证明。必须先修复/裁决上述P1项并给出一致生产测量，再决定是否重跑。v2是合理的工程试验分支，尚不能仅凭局部before/after profiler替代研究协议验收。