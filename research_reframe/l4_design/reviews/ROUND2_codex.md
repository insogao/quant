阻断：预训练的自监督验证端点缺少原有19日边界过滤，随机目标d可落回拟合区间；该损失实际选择下游使用的best.pt。建议暂停受影响的预训练及其派生任务，修复并重选权重后再继续。

# L4 engineering_v2 第二轮独立评审

评审日期：2026-12-01，Asia/Singapore。评审人：Codex，独立审阅，未参与实现。

## 结论及适用范围

**不建议按当前快照无条件放行整套1M网格。** 主要工程加固真实有效，但自监督验证边界回退会影响预训练检查点选择；manifest尚未覆盖标签、执行过滤及L3基准的全部身份。前者属于实际选择逻辑问题，后者属于复用保护缺口，不能把二者都解释为已经发生的测试泄漏。

本机观察与任务书背景存在差异：02:06前后，`l4/runs/grid_E_engineering_v2`和`engineering_v2/APPROVED.json`不存在。没有读取任何运行中的研究预测或指标，无法证实“17任务已在运行”，也没有停止进程、创建暂停文件或批准文件。若架构师所指网格在另一环境，应先比对其源码和manifest，再应用本报告。旧`runs/grid_E`存在，不足以证明v2运行。

审阅期间源码仍在变化：`grid_report.py`在02:05新增，`trials.py`在02:05:59更新；已补读这两份最终可见文件。以下trials行号以该版本为准。没有打开reviews内其他ROUND2产物；只读取任务书与ROUND1两评审及综合。唯一写入是本报告。未运行训练、GPU、pytest或数据加工；独立执行两次不足1秒的隔离CPU标准库检查，未导入项目模块、未生成文件。现成“108 passed / 86.05s”是实现方日志证据，不冒充独立重跑。

## 一、阻断与重要发现

### R2-1 / P1：自监督验证的随机目标可以已经参与训练

证据链：

- [store.py:47](D:/quant/research_reframe/l4/store.py:47)按边界b定义fit为day<b−6、held为day≥b+6。
- [trials.py:64](D:/quant/research_reframe/l4/engineering_v2/trials.py:64)直接取全部held端点；第67行把它们交给验证计划，没有历史边界过滤。
- [plan.py:15](D:/quant/research_reframe/l4/engineering_v2/plan.py:15)取端点e的[e−19,e]窗口；[engine.py:41](D:/quant/research_reframe/l4/engineering_v2/engine.py:41)抽d∈[1,19]，第46行目标日期为e−19+d。
- [runtime.py:71](D:/quant/research_reframe/l4/engineering_v2/runtime.py:71)按验证损失选择best；[trials.py:45](D:/quant/research_reframe/l4/engineering_v2/trials.py:45)下游加载的正是best.pt。
- 原版明确要求验证端点≥held最早日+19，见[归档pilot.py:102](D:/quant/research_reframe/l4/engineering_v2/baseline_source/pilot.py:102)。这条保护在生产适配器中丢失。

可复核反例：b=100时fit最后日93、held首日106。合法端点e=108若抽d=1…4，目标日为90…93，已属于fit。独立标准库合成检查按现有SHA256五日端点规则，10个端点×19种目标选择中有4种落在fit、38种落在held之前。**这是合成反例，不是实盘污染比例估计。** 尚未扫描实际大表量化发生次数，不能据此宣称实际IC偏差大小。

这不表示主2024监督验证标签被用于训练；它表示内部SSL验证不再严格留出，并且这种混入可以影响预训练轮次选择，继而影响覆盖面比较。未来屏蔽测试全部通过也不能排除此问题，因为预测仍可只用目标之前的数据。

最小修复：恢复held端点的19日预热过滤，并断言所有有效上下文与可抽目标均处于约定SSL验证段；缺日仍mask。给真实生产计划增加跨边界fixture，遍历全部19个d。不要仅修改损失日志或主验证指标。

影响处置：暂停5个预训练任务及其10个派生微调任务的正式结论。若保留了全部候选epoch权重，可用修正后的SSL留出重新选best，再重跑受影响的下游；若没有，需确定性重放或重跑以恢复候选权重。仅重算现有best的损失不能证明它仍是最佳。F0和random_frozen_F1没有该预训练父依赖，其数值结果不因本条自动作废；是否继续计算由架构师结合源码冻结决定。

### R2-2 / P1：manifest实现完整的外观，但缺少实际标签和比较基准身份

[identity.py:38](D:/quant/research_reframe/l4/engineering_v2/identity.py:38)已经绑定全部l4 Python源码、四个复用模块、协议、配置、预训练权重、键、索引、归一化、软件与优化语义。checkpoint/cache/done拒绝错误manifest确实生效。

但实际监督truth/target来自[store.py:79](D:/quant/research_reframe/l4/store.py:79)的panel；执行掩码又读取[grid_metrics.py:45](D:/quant/research_reframe/l4/grid_metrics.py:45)的open/close/factor。这些值没有在run manifest中冻结。冻结键仅证明symbol/date集合，不能证明相同标签或复权执行过滤。

[metrics.py:24](D:/quant/research_reframe/l4/engineering_v2/metrics.py:24)读取L3逐日IC和预测，只检查join结果，不验证这些文件的内容摘要、折号、训练键和来源模型。修改这些文件后，同一run身份可以产生不同的ΔL3及配对统计；重新读取已提交指标又会直接复用旧统计。源码哈希并不能捕获这种数据变化。

输入token/mask只记录size/mtime（identity第46–48行）；虽然F16转换manifest有输出SHA，build没有核对当前token内容与其一致。普通修改会改变mtime而失效，但不能把元数据校验描述为内容校验。

修复要求：冻结允许使用的train/valid标签投影、执行参考投影、L3预测/逐日IC/模型摘要及各自键/折，进入manifest并在入口核对。token/mask使用已验证的内容摘要或分块摘要，不必每个微批重扫大文件。不要为此读取封存值或测试指标。

本条是**必须补齐的身份契约缺口，不是已发现数据被篡改**。已有结果若可追溯到同一冻结数据快照，可以补证后保留；来源无法证明时才重跑。源码修复后旧身份应明确迁移或标记替代，不应简单改JSON骗过校验。

### R2-3 / P2：微批划分可能改变SSL损失的有效权重

[model.py:82](D:/quant/research_reframe/l4/model.py:82)的masked_mse先除以该微批的有效元素数；[engine.py:87](D:/quant/research_reframe/l4/engineering_v2/engine.py:87)再按core样本数加权。cross另按窗口数调整。有效mask密度不同时，“各微批比值的加权平均”不等于“逻辑批全体有效元素的比值”。例如两个同样本数微批分别有1/9个有效元素、各自MSE为1/9，当前平均5，而统一有效元素归约为8.2。

现有共享梯度测试证明固定批次和固定归约下的autograd累加，未证明不同day_micro划分下的整个SSL目标不变。[test_pretrain_loop.py:14](D:/quant/research_reframe/l4/tests/test_pretrain_loop.py:14)也没有对照多种划分和不均匀mask。

建议在进入10M前明确归约语义，固定随机遮挡/目标抽样，增加不等mask、缺失目标及多种物理分块的逻辑批损失/梯度对照。若协议要按有效元素统一归约，应累计分子/分母；若接受逐微批归约，应承认它随工程分块改变，并固定设置。此条不单独要求正在运行且配置固定的1M全部作废；它影响1M/10M纯规模归因。

## 二、D1–D13逐项裁决

“真正落实”表示源码与所读证据支持该项，不表示我重新使用GPU验收；“表面落实”表示存在实质实现，但尚不足以满足该项完整契约。

|项|判断|具体证据及边界|
|---|---|---|
|D1|真正落实|[engine.py:54](D:/quant/research_reframe/l4/engineering_v2/engine.py:54)是活动生产路径唯一优化循环，逻辑批末更新；[runtime.py:67](D:/quant/research_reframe/l4/engineering_v2/runtime.py:67)及production_profile/speed_trial共用它。旧pilot/grid_E活动入口已抛异常；归档与测试仍有独立循环，不属于生产重复。|
|D2|真正落实|[model.py:74](D:/quant/research_reframe/l4/model.py:74)CUDA优先fused，构造失败退foreach；CPU foreach。发布日志中旧single-tensor对fused三步最大损失差0.000923574，按事先BF16容差通过。并非逐位相等，也未证明所有后端在首次step失败时都能动态降级。|
|D3|真正落实|[engine.py:74](D:/quant/research_reframe/l4/engineering_v2/engine.py:74)non_blocking，设备累计loss及_assert_async，日志间隔才取回；[data.py:168](D:/quant/research_reframe/l4/engineering_v2/data.py:168)DataLoader pin_memory，session索引为buffer。参考cross_loss仍有布尔索引，但主共享路径使用gather/index_select。checkpoint/诊断同步可保留。|
|D4|真正落实|[engineering_v2/model.py:9](D:/quant/research_reframe/l4/engineering_v2/model.py:9)加入patch/session条件；第21行和[model.py:93](D:/quant/research_reframe/l4/model.py:93)右对齐严格过去。普通cross_loss、cached_cross_loss及ssl_validation也带条件。生产抽d而非固定末日。R2-1属于验证集合边界，不能混淆为D4未来输入屏蔽失败。|
|D5|真正落实|[model.py:78](D:/quant/research_reframe/l4/model.py:78)所有模式统一3e-4，无分层参数组；余弦调度随engine逻辑更新。|
|D6|真正落实|[job_specs.py:14](D:/quant/research_reframe/l4/engineering_v2/job_specs.py:14)5预训练+12微调共17任务，随机冻结对照、四消融、patch5单独预训练齐备；[config.py:39](D:/quant/research_reframe/l4/engineering_v2/config.py:39)逻辑批必须1024。随机冻结编码器对照不能代替随机标签阴性对照。|
|D7|表面落实|身份机制、lookup≥0及恢复状态机都有真实实现，见[identity.py:25](D:/quant/research_reframe/l4/engineering_v2/identity.py:25)、[data.py:111](D:/quant/research_reframe/l4/engineering_v2/data.py:111)、[runtime.py:78](D:/quant/research_reframe/l4/engineering_v2/runtime.py:78)。[test_identity_runtime.py:31](D:/quant/research_reframe/l4/tests/test_identity_runtime.py:31)覆盖五处中断。R2-2仍缺数据/基准语义；v1逐条superseded账本声明本次未独立穷举核对，避免读取混有其他研究结果的账本载荷。|
|D8|真正落实|[full_equivalence.py:39](D:/quant/research_reframe/l4/engineering_v2/full_equivalence.py:39)及两份result覆盖完整2024、1,196,923行/224日，含建缓存计时。15分钟预测最大差0.001220703、IC差2.384e−7；5分钟0.001953125、4.331e−8。5分钟为固定随机初始化权重，15分钟为工程训练权重，不能声称两种都已在收敛模型验收。|
|D9|真正落实|[config.py:5](D:/quant/research_reframe/l4/engineering_v2/config.py:5)冻结dataclass+规范JSON/hash；[data.py:138](D:/quant/research_reframe/l4/engineering_v2/data.py:138)worker/队列估算及进程树保护，spawn/map Dataset/批量读取。已有8格sweep证据；job_specs默认4worker×prefetch2与最终诊断2×1不同，正式预算应按真实配置复核。|
|D10|真正落实|[l3_audit.py:44](D:/quant/research_reframe/l4/engineering_v2/l3_audit.py:44)对冻结键重训，CPU deterministic、n_jobs4，保存逐日验证IC。本机H1=0.073525158957、H5=0.105598457799。独立重算两对树SHA并仅正规化num_threads后全文相等，支持报告的线程文本差异解释。|
|D11|真正落实（统计用途有边界）|[metrics.py:36](D:/quant/research_reframe/l4/engineering_v2/metrics.py:36)落盘all/ex逐日IC、摘要、配对HAC6；新增[grid_report.py:28](D:/quant/research_reframe/l4/engineering_v2/grid_report.py:28)也比较F0、相邻覆盖面、随机冻结及消融。尚无选择校正/多seed证据；基准身份缺口归D7。|
|D12|表面落实|[store.py:12](D:/quant/research_reframe/l4/store.py:12)及split/supervised/get_store已传fold，2022/2024/2026 factory fixture存在。但[trials.py:75](D:/quant/research_reframe/l4/engineering_v2/trials.py:75)仍指向本次l3_audit，文件名仅H无fold，尚无完整多折baseline工厂及真实折对齐验收。当前1M只允许2025，故不阻断本次；最终多折前必须补。|
|D13|真正落实于既定门槛|[convert.py:31](D:/quant/research_reframe/l4/engineering_v2/convert.py:31)及precision_gate完整量化审计；storage_gate记录固定checkpoint完整验证F32/F16差1.09747e−5<1e−3，非有限/上溢0，八通道及F32保留。只证明该checkpoint推理敏感性小，不证明两种精度训练所得模型等价。|

## 三、共享编码、泄漏与执行口径

**共享日内编码及梯度。** daily只在单股票日的token维交互，没有跨样本BatchNorm；一个日向量通过index_select进入多个窗口，反向梯度确实求和。每个optimizer更新后重算，未发现跨更新复用带梯度旧向量。窗口由store.windows按市场日向后取，plan收齐所需19日历史；不同块边界不需要人为插值。

[test_shared_daily.py:52](D:/quant/research_reframe/l4/tests/test_shared_daily.py:52)覆盖1M/10M及15/5分钟的dropout关闭BF16预测/损失/梯度，发布日志最大梯度差可达0.03125，依据参数尺度容差通过，不能写绝对梯度差始终很小。[test_random_target_protocol.py:12](D:/quant/research_reframe/l4/tests/test_random_target_protocol.py:12)遍历全部d验证目标及未来梯度为0；第31行固定随机抽样对比参考损失/梯度，CPU最大差约5.05e−7。

启用dropout时，同一股票日的随机实现跨窗口共享，改变训练噪声相关性。报告/协议已有明确接受记录，因此不再次当作未授权设计变更；仍应准确称“无dropout代数等价，启用dropout采用已登记共享语义”。逐位恢复是在同一共享路径内成立。

**封存边界。** [access.py:7](D:/quant/research_reframe/l4/access.py:7)下推date<2026-10-01；Store核对索引摘要和过滤后行数；supervised拒绝test并限制date<fold。当前入口未发现测试值或封存值进入模型的路径。本评审未重新读取原始分钟或封存数据。public_scan测试只是合成边界检查，不证明所有历史加工和供应商因子修订都符合PIT。

**ex_open_limit。** [grid_metrics.py:27](D:/quant/research_reframe/l4/grid_metrics.py:27)使用T+1真实开盘、T收盘×factor_T/factor_T+1及相邻市场日条件，再调用V2 at_limit(..., up=True, price_band)。[decision_v2.py:47](D:/quant/research_reframe/decision_v2.py:47)主板采用5%/10%并集，科创/创业/北交所对应候选价带。L3和L4使用同一验证掩码，比较公平；未知参考直接报错，不会静默剔除。

这符合既定代理口径，但它是事后执行诊断：不是官方涨停/ST识别，也不包含停牌、买不到、成交量约束、退出限制等完整可成交性。它使用T+1结果决定评估子集，不得包装成T时即可筛选的投资策略。H5仍按HAC6是既定统计口径，建议20/60作敏感性。

## 四、1M结果能支撑什么决策

任务书/综合裁决所谓“两条”是“预训练优于F0”和“覆盖面有改善迹象”；原codex设计§9的编号并不对应同样措辞。本报告依综合裁决的两项实质问题判断。

1. **修复R2-1并证明数据身份后，网格足以提供探索性比较材料，不能单凭最大IC或一个显著t值认定假设成立。** 17任务中5个是预训练、12个是下游，并非17个独立下游样本；每个下游又最多从8轮中选择最大all IC。HAC校正日期自相关，不校正选轮、选配置和反复查看同一验证年的偏差。L3自身也经本验证年选择，差值应理解为两个选择流程在共用验证年的结果。
2. F2对F0较直接；F1对随机冻结F1才更接近隔离预训练日内特征收益。F1对F0同时改变可训练参数集合，不能单独作纯预训练因果证据。所有预训练权重还带着额外SSL优化预算，不能推出任意预算下预训练更优。
3. 三覆盖面为嵌套股票集，监督行固定是优点。但固定3epoch意味着覆盖面增加同时增加股票日、optimizer更新数及余弦调度步数；趋势应表述为“既定3epoch训练方案下扩充预训练覆盖面的效果”，不能宣称已经分离数据量与计算量。
4. [grid_report.py:37](D:/quant/research_reframe/l4/engineering_v2/grid_report.py:37)已提供F1/F2相邻覆盖面配对差，比只报三个均值可靠；还应报告全部轮次、差值区间和两种口径，避免只挑单一路径的有利阶梯。对应同一验证年的趋势仍是探索性的。
5. **噪声地板目前未测。** 所读配置只用seed=20261128，job_specs未建立同配置多seed重复；工程恢复一致性或新旧实现容差不能替代训练随机性估计。无法给出“换seed差多少”的可信数值。进入10M决策前，至少对F0、100% F1/F2及随机冻结对照用预先固定的附加seed重复；如趋势是主要理由，再对相邻覆盖面作匹配seed复核。报告各seed差与日历配对不确定性，不另拍固定IC阈值。
6. 随机冻结编码器与随机标签置换是不同阴性对照。当前17格只包含前者，未找到v2生产路径重做随机标签阴性对照的证据；旧版结果不能自动证明改造后的管线。应在扩大算力前补做并用既定|IC|<2SE判据审阅。

**F16的71%应如何理解。** 这是0<|x|<2^-14子集的零化率；四价格通道全部非零值零化率仅约2.46%–2.51%，不是71%的所有价格信息被清零。四通道max相对误差1；max绝对误差0.00144863发生在整个值域，不能混同为小值零化误差。现有[storage_gate.json](D:/quant/research_reframe/l4/engineering_v2/storage_gate.json)支持继续使用已批准F16，不支持“信息无损”。极小值可能含有效信号，也可能含数值残差，目前全量聚合证据无法区分。扩大前应按有效mask和价格变化分位数检查零化值的绝对量级，并以同初始权重/相同训练计划做短F32/F16训练敏感性；若观察到的IC差接近随机seed差，应先报证据不足。不要边看网格结果边切换精度。

**低GPU利用率。** 已读[final_profiler_evidence.json](D:/quant/research_reframe/l4/engineering_v2/results/final_profiler_evidence.json)包含实际efficient-attention算子及CPU派发/等待记录，支持小模型短kernel、启动和加载开销解释。低利用率本身不会使有效行IC有偏；真正有关的是丢批、OOM后的改变采样或按墙钟截断训练，当前计划计数/恢复设计未见这类路径。因此不因1M某阶段低于70%暂停。预算仍只能从实际生产配置、完整验证和进程树测量外推，20逻辑批短窗不是整轮速度证明；不可把SDPA未计FLOPs的下界当硬件有效峰值。

## 五、暂停、保留和后续优先级

### 现在必须处理

- 保持网格审查门关闭；若别处正在跑相同问题版本，通过现有安全暂停机制停受影响的预训练/派生任务，不由评审人操作进程。
- 修复R2-1，加入生产计划的边界反例测试，重新建立合法best及下游来源链。
- 补R2-2的标签、执行投影和L3基准身份并证明已运行数据快照。无实际变更证据时不要求全部模型盲目从零重训。
- 冻结本次实际执行源码；源码在评审期间变化，不能把旧批准摘要当当前批准，也不能把本报告当启动许可。

### 可以等1M完成再处理，进入10M之前必须做

- 多seed噪声地板、随机标签阴性对照、F0/随机冻结/预训练及覆盖面完整配对统计；HAC20/60敏感性，选择过程如实披露，不把探索性p值作确认性证据。
- 明确并验证R2-3的逻辑批归约；1M/10M保持相同研究目标，不能因显存改micro而悄悄改目标权重。
- F16有效mask/微小值诊断及训练敏感性；无需为已通过的推理门槛无条件切回F32。
- 重新核对真实运行加载器配置与全轮预算，保留启动、验证、缓存和失败会话成本。
- 多折测试前补D12完整baseline工厂、fold身份与真实键/归一化对齐；2025单折可先开展合规探索。

### 以后做

在独立encoder/data身份契约下共享K60/rank磁盘缓存；执行掩码向量化；验证双缓冲和常驻窗口索引；更长历史及替代重建目标只作为新登记实验；供应商复权修订和停牌/官方涨跌停数据继续独立审计。

### 不建议做

不整体迁移Lightning/Hydra/MLflow；不为凑70%占用率增加无效运算；不把Triton/torch.compile作为研究前提；不把跨日层改成会扩大依赖范围的多层连续因果网络；不跨optimizer更新复用有梯度旧日向量；不根据已看验证结果反复改阈值、精度或采样；不读取测试或封存数据解决当前选择不确定性。

## 六、证据记录与验收限制

读取的发布测试日志为[tests_release.stdout.txt](D:/quant/research_reframe/l4/engineering_v2/results/tests_release.stdout.txt)，108 passed。D8两份完整验证result及L3 summary/tree比较已交叉核对，未读取预测数组或测试产物。独立CPU检查验证了SSL边界反例、微批归约反例和L3树差异；没有执行其训练/评估脚本。

初次核查时关键源SHA256：identity.py `48ad29f2319cc5f3b7407c76afcfbb506faa6345a49e4fb2d28bea7db699a465`；engine.py `813922cd9e5dc48c2f5ca1acc3a02611ef16697b47598c93f32f94f65f0eda4e`；store.py `cf9cdcc4b3a8c429865b79191e4653ca60ed6eeb1ee481ff7e2f1b8ed2035491`。trials在审阅期间更新，以02:05:59版本、本文所列第64–70行作为R2-1证据。未新增或引用外部文献，不把既有参考文献的存在推定为本次已经独立核验。