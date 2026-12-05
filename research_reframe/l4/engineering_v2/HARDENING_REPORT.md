# L4 engineering_v2 加固验收报告

执行依据为 ROUND1_SYNTHESIS 第 3–4 节及用户后续裁决。当前为评审交付，研究网格仍停止；没有建立 APPROVED.json。所有标签与 IC 仅涉及 2025 折训练和 2024 验证。

最终完整测试：**108 passed，86.05 秒**。原有测试与新增测试均包含在同一次运行。

## 协议与安全边界

跨日编码器保持 v1 双向 20 日窗口。共享日内编码保留梯度，块前留 19 天历史。目标 d 均匀抽取零基索引 1–19，仅以 d 之前的日向量构建右对齐历史；d 及之后完全不参与预测。唯一目标修订是 D4 的 patch 位置/时段条件。生产、普通验证及缓存验证均同步恢复随机 d。S 末日目标的测速仅作等计算量参考，不能当作正式研究结果。

显式 public_scan 在投影前下推 date < 2026-10-01；索引若含封存行会拒绝该 store，监督接口拒绝 test。新任务只运行 train/valid。新增进程树保护为 12GiB，worker 预估在 11GiB 留出余量，新增 worker/队列预算 3.75GiB，系统可用内存不足 3GiB 时降至串行；已有文件全部保留。

内存偏差及修复：旧两逻辑批 profiler 在10M重复编码F0/F2导出时曾达到12.09/12.71GiB，且系统可用内存最低0.87GiB，违反新增约束。记录保留并排除验收。默认profiler已改为仅采集一个物理微批，训练仍保留原本的逻辑批优化器更新，未改变训练更新次数；补测峰值分别4.68/3.08GiB。正式无profiler测量峰值6.46GiB、冻结路径6.30GiB；两者最低可用内存均超过7GiB。补测证据为 results/bounded_probe/F0、F2 的result.json/trace_bounded.json/operators_bounded.json。最终FLOPs表两项已改用补测trace；其余有效trace仍保留。

## D1–D13 核对

|项|实现与验收证据|
|---|---|
|D1|唯一生产优化循环 engineering_v2/engine.py::train；EpochRunner、S 试跑、最终 profiler 全调用它。旧 pilot/grid_E/profile/loader_benchmark 优化循环退役并保留源码文本档案。记录 microsteps、optimizer_steps、逻辑批1024；同步分段计时仅诊断。|
|D2|model.L4.optimizer 默认 CUDA fused AdamW，异常退回 foreach；CPU foreach。固定三步 BF16 fused/foreach 损失与恢复测试通过，实际损失见完整测试 stdout。|
|D3|设备累计损失，异步设备有限性断言，每逻辑批一次更新，pinned + non_blocking，session索引注册buffer；前向不重复创建CPU常量。逐组件CPU派发计时不是互斥GPU占比。|
|D4|EngineeringL4.decode_patch/shared_cross；model.cross_loss、cached_cross_loss、ssl_validation.evaluate 同步。遍历所有19个d，未来/目标梯度为零，扰动预测逐位不变；随机d参考损失差0，CPU最大梯度差5.05e-7。|
|D5|F0/F1/F2 起始 lr 统一3e-4，decay0.01、梯度clip1、余弦调度随已提交optimizer step更新；无分层学习率。|
|D6|job_specs.jobs 注册17任务：5预训练、12微调，含random_frozen_F1；patch5 单独预训练，逻辑批1024；K60仅F1，缺历史mask；四消融完整注册。仅列任务，未执行。|
|D7|identity.RunManifest 包含全部l4源哈希、架构/目标、权重、数据/索引/归一化、软件、采样和批量。checkpoint/cache/done校验不符即拒绝；lookup有效行必须>=0；EpochRunner 实际循环测试覆盖epoch末、验证后、早停、预取未消费及best写入前崩溃，权重/RNG/优化器/调度器/游标一致。旧v1全部运行按job/attempt/code身份追加superseded_engineering_v1，未改旧记录。|
|D8|固定checkpoint、完整2024年1,196,923行/224日，15/5分钟两种patch重复编码与去重缓存预测、日均IC均通过；见下表与results/full_equivalence。|
|D9|标准map Dataset + BatchSampler、spawn worker_init自行开memmap、persistent_workers、pin_memory；batch排序读取再还原；worker不抽样。Config/TrialConfig规范JSON+SHA；psutil进程树统计。8格loader实测及自动降并行记录保留于S原始结果，最终测量保守用2 worker/prefetch1并动态下降。|
|D10|CPU deterministic LightGBM n_jobs4；冻结键重训H1/H5，本地哈希键逐行相等；IC与记录四舍五入一致。原始树哈希有差，唯一文本差num_threads6→4，规范化后整份相同。保存本机逐日IC与预测；比较使用本机完整精度基准。|
|D11|ValidationScorer 每轮原子保存all/ex_open_limit逐日IC、行数、HAC6及与L3配对HAC；执行口径沿用V2宽涨停。文件摘要和manifest验证，已提交轮不重复记账。测试覆盖落盘和重用。|
|D12|Store/get_store、切分、冻结键路径、归一化、指标执行过滤均传fold；2022/2024/2026 factory合成测试通过。研究入口仅授权2025/H5/1M；D10复核工具和工程证据有意固定本次2025折。|
|D13|全量F32→F16逐通道误差/上下溢审计及固定checkpoint完整验证IC差通过；保留8通道及原F32，job默认F16，计算BF16+FP32参数/状态。|

## 数值、测试及 L3 基准

首次恢复全套测试 100 passed / 74.28s，日志 results/tests_resume_all.stdout.txt。修改后中间全套102 passed /81.61s，新增按折等保护5项另通过。最终全套输出见 results/tests_release.stdout.txt、.stderr.txt；这两份文件为最终验收依据。

|patch分钟|行数|预测最大绝对差|日均IC绝对差|重复/去重完整验证秒|
|---|---:|---:|---:|---:|
|15|1,196,923|0.001220703|2.38e-07|503.58 / 34.24|
|5|1,196,923|0.001953125|4.33e-08|439.10 / 31.94|

以上为同一检查点、相同F16输入的完整验证；BF16 rtol0.016/atol0.004，IC门槛1e-4。FP32关闭TF32的五个完整验证日诊断最大预测差2.384e-7，见 fp32_diagnostic.json。共享训练与逐窗口梯度的数值等价测试关闭dropout；启用dropout后共享一个日向量会共享其dropout实现，改变跨窗口噪声相关性，这一共享方式已获用户明确授权。相同新路径的并行/串行及断点恢复测试保留dropout并要求逐位一致。

|期限|训练/验证行数|本机验证IC|记录值|
|---|---:|---:|---:|
|H1|490,496 / 1,197,138|0.073525158957|0.07353|
|H5|490,496 / 1,196,923|0.105598457799|0.10560|

L3 原始/本机树SHA及逐格结果见 results/l3_audit/summary.json，完整文本比较见 tree_text_comparison.json。本轮重核实际两份模型文件摘要和规范化树文本仍一致。之前通用账本将CPU试验默认标成BF16的元数据问题已追加 metadata_correction，实际训练始终为CPU。

## 最终生产循环诊断（静音模式）

每项20个已提交的1024逻辑批，包含启动，主对比关闭profiler；原始profiler另跑相同配置，不能直接作为完整epoch预算。repeat_reference与shared都用F16、相同DataLoader框架及fused优化器；参考路径重复日内计算，用于工程隔离比较，不能冒充历史v1全部实现。两者微批由显存约束确定，原始config/计数可复核。不计算跨电源模式的历史加速比。

|档位|路径|环节|秒|samples/s|GPU %|micro/optimizer steps|树RSS GiB|reserved GiB|
|---|---|---|---:|---:|---:|---:|---:|---:|
|1M|repeat_reference|intra|6.55|3127|8.9|180/20|6.46|0.12|
|1M|repeat_reference|cross|4.87|4207|24.9|180/20|4.63|0.22|
|1M|repeat_reference|F0|9.59|2136|72.3|259/20|4.84|1.06|
|1M|repeat_reference|F2|9.60|2134|60.6|259/20|4.82|1.06|
|1M|repeat_reference|F1|0.85|23971|21.5|20/20|4.83|0.38|
|1M|shared|intra|3.76|5452|8.3|40/20|4.72|0.57|
|1M|shared|cross|1.27|16063|27.0|40/20|4.75|0.48|
|1M|shared|F0|4.16|4929|49.7|139/20|4.94|0.55|
|1M|shared|F2|4.21|4870|37.5|139/20|4.99|0.55|
|1M|shared|F1|0.51|40118|92.0|20/20|5.11|0.38|
|10M|repeat_reference|intra|20.75|987|26.7|665/20|4.90|0.18|
|10M|repeat_reference|cross|29.42|696|24.5|665/20|4.90|0.35|
|10M|repeat_reference|F0|40.13|510|81.2|756/20|4.97|1.08|
|10M|repeat_reference|F2|40.45|506|82.6|756/20|4.97|1.08|
|10M|repeat_reference|F1|2.05|9970|82.0|20/20|5.20|1.60|
|10M|shared|intra|5.04|4060|36.8|60/20|5.04|0.90|
|10M|shared|cross|2.95|6938|84.4|60/20|5.05|1.00|
|10M|shared|F0|13.73|1492|83.1|260/20|5.11|1.02|
|10M|shared|F2|14.01|1461|79.0|260/20|5.12|1.02|
|10M|shared|F1|2.06|9962|76.3|20/20|5.58|1.60|

完整验证（含构建去重日向量）与F1磁盘缓存：

|档位|环节|秒|GPU %|树RSS GiB|reserved GiB|
|---|---|---:|---:|---:|---:|
|1M|F0/F2完整验证同一路径|28.92|36.2|5.94|1.65|
|1M|F1/ssl_validation|34.41|24.8|5.39|0.15|
|1M|F1/build|137.17|29.9|5.26|0.24|
|1M|F1/validation|19.25|24.2|5.46|0.61|
|10M|F0/F2完整验证同一路径|62.28|96.4|5.67|3.25|
|10M|F1/ssl_validation|46.79|45.8|5.40|0.18|
|10M|F1/build|181.90|58.0|5.30|0.27|
|10M|F1/validation|38.06|82.3|6.30|1.09|

完整冻结SSL验证恢复随机d；F0/F2每轮必须重建日向量，不能跨权重更新复用。所有结果记录clocks.sm、clocks.max.sm、power.draw、power.limit、temperature.gpu、throttle_reasons；驱动不支持power.limit时保留null。

## 低利用率、TFLOPS与预算

原始trace/算子时间分布见以下路径。短窗含spawn启动和队列等待；主对比不包含trace导出开销，诊断trace单独运行；1M小模型大量LayerNorm/dropout/短kernel及CPU派发间隙，F1缓存还包含CPU转换、磁盘memmap写入/flush和GPU→CPU拷贝，因此不要求用增加无效计算凑70%。未声称所有阶段达到70%。最终结果逐环节列出实际利用率；同步诊断与异步墙钟不可相加。profiler FLOPs只统计GEMM等可见算子，SDPA内部未计，属于下界。S全轮投影TFLOPS：1M预训练/F2/F1为2.23/2.50/3.30，10M为5.57/5.28/6.14，核内busy口径另见S报告，不能混用。




## 最终 profiler 窗口 FLOPs 下界

|档位|路径|阶段|窗口 TFLOPS|kernel busy TFLOPS|
|---|---|---|---:|---:|
|1M|repeat_reference|intra|0.323|3.138|
|1M|repeat_reference|cross|0.304|1.714|
|1M|repeat_reference|F0|2.497|3.621|
|1M|repeat_reference|F2|2.452|3.544|
|1M|repeat_reference|F1|1.620|4.788|
|1M|shared|intra|0.875|3.836|
|1M|shared|cross|0.969|4.595|
|1M|shared|F0|1.649|4.586|
|1M|shared|F2|1.345|4.800|
|1M|shared|F1|0.709|3.725|
|10M|repeat_reference|intra|0.354|1.434|
|10M|repeat_reference|cross|0.473|2.137|
|10M|repeat_reference|F0|1.624|6.814|
|10M|repeat_reference|F2|1.453|6.582|
|10M|repeat_reference|F1|4.310|4.414|
|10M|shared|intra|3.938|6.406|
|10M|shared|cross|2.810|8.018|
|10M|shared|F0|4.254|7.266|
|10M|shared|F2|4.021|7.255|
|10M|shared|F1|4.265|4.366|

窗口为实际采集kernel的首末跨度（多数两逻辑批，10M参考F0/F2补测仅一物理微批与逻辑更新），busy为kernel duration总和；算子计数未计fused SDPA内部FLOPs，不是硬件峰值。逐环节CPU派发/等待耗时与实际attention内核名在 results/final_profiler_evidence.json；不可把异步CPU派发占比当GPU执行占比。

## F16 全量逐通道误差

|通道|最大绝对误差|最大相对误差|非零值变零比例|小非零值变零比例|
|---|---:|---:|---:|---:|
|log_open|0.001448631|1|2.477488%|71.262675%|
|log_high|0.001448631|1|2.471652%|71.252338%|
|log_low|0.001448631|1|2.506173%|71.275405%|
|log_close|0.001448631|1|2.455103%|71.268559%|
|relative_amount|0.003905296|0.009104261|0.000000%|0.000000%|
|relative_volume|0.003900528|0.004718344|0.000000%|0.000000%|
|record_valid|0|0|0.000000%|0.000000%|
|positive_volume|0|0|0.000000%|0.000000%|

小值为0<abs(x)<2^-14。价格极小变化相对误差可达100%，须结合绝对误差与完整验证IC；非有限值/上溢均为0，8通道全部保留。

## 更新后的静音预算（取代前文S初步估算）

|档位|主网格h|含F0及已授权对照/消融h|含30%余量h|
|---|---:|---:|---:|
|1M|1.65|3.56|4.63|
|10M|5.26|6.36|8.27|

原S预算是中间交付参考；此表用最终完整验证/缓存成本替换，并修正为三覆盖面各3次共同SSL验证（共9次，不随覆盖面缩放）。K60/rank独立缓存已计。未测消融仍是成本投影，逐项公式和原始锚点见 results/final_budget.json。性能模式粗估区间为1M静音含余量预算÷1.29至÷1.16，10M÷1.24至÷1.23；不构成受控测量。

## 关键代码与原始材料

- engine.py::train/loss_value/evaluate_ssl，runtime.py::EpochRunner.run：唯一训练循环与事务恢复。
- model.py::EngineeringL4.shared_cross/decode_patch，../model.py::strict_past_context/cross_loss/optimizer：随机d、D4及fused策略。
- data.py::PackedDataset.__getitems__/worker_init/Reader/prepare_arrays：标准加载、排序、内存保护与索引摘要。
- identity.py::build/verify/bind，cache.py::build/validate/requests/predict，checkpoint.py::save/load：统一身份与缓存保护。
- trials.py::run_job/require_review、job_specs.py::jobs、grid.py::main：受审查保护的串行17任务。
- metrics.py::ValidationScorer、grid_metrics.py::execution_eligibility/differentiable_rank_loss：两种口径逐日IC与配对HAC。排名损失 r_i=1/2+Σ_j sigmoid((p_i−p_j)/0.1)，L=1−corr(r,target_rank)，每个完整交易日独立计算，作为MSE替代。
- ../access.py::public_scan、../store.py::Store、resources.py::enforce_tree_limit：留出期、按折和12GiB进程树边界。
- profiler原始输出：results/production_final_r2/{1M,10M}/{repeat_reference,shared}/{intra,cross,F0,F1,F2}/trace_5.json、operators_5.json/.txt；完整F0/F2验证在shared/full_validation。
- 冻结验证/缓存 profiler：results/frozen_final/{1M,10M}/{ssl_validation,build,validation}/trace_5.json、operators_5.json/.txt。
- D8两段验证profile：results/full_equivalence/patch{15,5}/trace_*.json及operators_*.json/.txt；分别含日内cache与跨日推理。
- S全轮及loader sweep：results/speed_S_quiet_final/result派生文件、{1M,10M}/result.json、loader_sweep.json；S_STAGE_REPORT.md。历史before原始trace仍在results/before，微批更新口径不作为预算。
- 全部最终测试输出：results/tests_release.stdout.txt、tests_release.stderr.txt；恢复前状态：tests_resume_all.stdout.txt。D7身份/真实循环故障测试 test_identity_runtime.py；协议 test_random_target_protocol.py；数据边界 test_holdout_resource_boundary.py。

## 尚可改进但本轮未做

缓存目前按完整run身份独立建，后续可另设严格encoder/data身份后安全共享K60/rank缓存，减少磁盘和初始化。加载器降并行后采用保守sticky上限，内存恢复时可设计有滞回的升档；需再证明游标/内存一致性。验证可增加双缓冲和GPU窗口索引常驻以减少CPU调度。没有引入Lightning/Hydra/MLflow、torch.compile或Triton；当前自定义事务恢复已有真实循环测试，迁移收益不足。

## 停止点

不启动1M或10M研究网格。评审通过后才可由架构师登记当前源码摘要对应的独立批准；入口缺批准时会在读取研究标签和初始化GPU前拒绝执行。后续命令为 D:\quant\.venv\Scripts\python.exe -X utf8 -m research_reframe.l4.engineering_v2.grid --run。此命令本轮没有执行。
