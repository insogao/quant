"""Read engineering evidence only; never open market/test data or train models."""
import json,csv,re
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def read(path): return json.loads((ROOT/path).read_text(encoding='utf8'))
def main():
    summary=read('results/production_timing/summary.json')
    lines=['# L4 engineering_v2 加固验收报告','',
    '执行依据为 ROUND1_SYNTHESIS 第 3–4 节及用户后续裁决。当前为评审交付，研究网格仍停止；没有建立 APPROVED.json。所有标签与 IC 仅涉及 2025 折训练和 2024 验证。',
    '', '## 协议与安全边界','',
    '跨日编码器保持 v1 双向 20 日窗口。共享日内编码保留梯度，块前留 19 天历史。目标 d 均匀抽取零基索引 1–19，仅以 d 之前的日向量构建右对齐历史；d 及之后完全不参与预测。唯一目标修订是 D4 的 patch 位置/时段条件。生产、普通验证及缓存验证均同步恢复随机 d。S 末日目标的测速仅作等计算量参考，不能当作正式研究结果。',
    '', '显式 public_scan 在投影前下推 date < 2026-10-01；索引若含封存行会拒绝该 store，监督接口拒绝 test。新任务只运行 train/valid。新增进程树保护为 12GiB，worker 预估在 11GiB 留出余量，新增 worker/队列预算 3.75GiB，系统可用内存不足 3GiB 时降至串行；已有文件全部保留。',
    '', '## D1–D13 核对','',
    '|项|实现与验收证据|','|---|---|',
    '|D1|唯一生产优化循环 engineering_v2/engine.py::train；EpochRunner、S 试跑、最终 profiler 全调用它。旧 pilot/grid_E/profile/loader_benchmark 优化循环退役并保留源码文本档案。记录 microsteps、optimizer_steps、逻辑批1024；同步分段计时仅诊断。|',
    '|D2|model.L4.optimizer 默认 CUDA fused AdamW，异常退回 foreach；CPU foreach。固定三步 BF16 fused/foreach 损失与恢复测试通过，实际损失见完整测试 stdout。|',
    '|D3|设备累计损失，异步设备有限性断言，每逻辑批一次更新，pinned + non_blocking，session索引注册buffer；前向不重复创建CPU常量。逐组件CPU派发计时不是互斥GPU占比。|',
    '|D4|EngineeringL4.decode_patch/shared_cross；model.cross_loss、cached_cross_loss、ssl_validation.evaluate 同步。遍历所有19个d，未来/目标梯度为零，扰动预测逐位不变；随机d参考损失差0，CPU最大梯度差5.05e-7。|',
    '|D5|F0/F1/F2 起始 lr 统一3e-4，decay0.01、梯度clip1、余弦调度随已提交optimizer step更新；无分层学习率。|',
    '|D6|job_specs.jobs 注册17任务：5预训练、12微调，含random_frozen_F1；patch5 单独预训练，逻辑批1024；K60仅F1，缺历史mask；四消融完整注册。仅列任务，未执行。|',
    '|D7|identity.RunManifest 包含全部l4源哈希、架构/目标、权重、数据/索引/归一化、软件、采样和批量。checkpoint/cache/done校验不符即拒绝；lookup有效行必须>=0；EpochRunner 实际循环测试覆盖epoch末、验证后、早停、预取未消费及best写入前崩溃，权重/RNG/优化器/调度器/游标一致。旧v1全部运行按job/attempt/code身份追加superseded_engineering_v1，未改旧记录。|',
    '|D8|固定checkpoint、完整2024年1,196,923行/224日，15/5分钟两种patch重复编码与去重缓存预测、日均IC均通过；见下表与results/full_equivalence。|',
    '|D9|标准map Dataset + BatchSampler、spawn worker_init自行开memmap、persistent_workers、pin_memory；batch排序读取再还原；worker不抽样。Config/TrialConfig规范JSON+SHA；psutil进程树统计。8格loader实测及自动降并行记录保留于S原始结果，最终测量保守用2 worker/prefetch1并动态下降。|',
    '|D10|CPU deterministic LightGBM n_jobs4；冻结键重训H1/H5，本地哈希键逐行相等；IC与记录四舍五入一致。原始树哈希有差，唯一文本差num_threads6→4，规范化后整份相同。保存本机逐日IC与预测；比较使用本机完整精度基准。|',
    '|D11|ValidationScorer 每轮原子保存all/ex_open_limit逐日IC、行数、HAC6及与L3配对HAC；执行口径沿用V2宽涨停。文件摘要和manifest验证，已提交轮不重复记账。测试覆盖落盘和重用。|',
    '|D12|Store/get_store、切分、冻结键路径、归一化、指标执行过滤均传fold；2022/2024/2026 factory合成测试通过。研究入口仅授权2025/H5/1M；D10复核工具和工程证据有意固定本次2025折。|',
    '|D13|全量F32→F16逐通道误差/上下溢审计及固定checkpoint完整验证IC差通过；保留8通道及原F32，job默认F16，计算BF16+FP32参数/状态。|',
    '', '## 数值、测试及 L3 基准','',
    '首次恢复全套测试 100 passed / 74.28s，日志 results/tests_resume_all.stdout.txt。修改后中间全套102 passed /81.61s，新增按折等保护5项另通过。最终全套输出见 results/tests_acceptance.stdout.txt、.stderr.txt；这两份文件为最终验收依据。',
    '', '|patch分钟|行数|预测最大绝对差|日均IC绝对差|重复/去重完整验证秒|','|---|---:|---:|---:|---:|']
    for patch in [15,5]:
        r=read(f'results/full_equivalence/patch{patch}/result.json')
        lines.append(f"|{patch}|{r['rows']:,}|{r['maximum_absolute_prediction_difference']:.9f}|{r['absolute_daily_ic_difference']:.3g}|{r['old']['seconds']:.2f} / {r['new']['seconds']:.2f}|")
    lines += ['', '以上为同一检查点、相同F16输入的完整验证；BF16 rtol0.016/atol0.004，IC门槛1e-4。FP32关闭TF32的五个完整验证日诊断最大预测差2.384e-7，见 fp32_diagnostic.json。共享训练与逐窗口梯度的数值等价测试关闭dropout；启用dropout后共享一个日向量会共享其dropout实现，改变跨窗口噪声相关性，这一共享方式已获用户明确授权。相同新路径的并行/串行及断点恢复测试保留dropout并要求逐位一致。', '', '|期限|训练/验证行数|本机验证IC|记录值|','|---|---:|---:|---:|']
    for r in read('results/l3_audit/summary.json')['results']:
        lines.append(f"|H{r['horizon']}|{r['train_rows']:,} / {r['validation_rows']:,}|{r['validation_ic']:.12f}|{r['recorded_validation_ic']:.5f}|")
    lines += ['', 'L3 原始/本机树SHA及逐格结果见 results/l3_audit/summary.json，完整文本比较见 tree_text_comparison.json。本轮重核实际两份模型文件摘要和规范化树文本仍一致。之前通用账本将CPU试验默认标成BF16的元数据问题已追加 metadata_correction，实际训练始终为CPU。', '', '## 最终生产循环诊断（静音模式）','',
    '每项20个已提交的1024逻辑批，包含启动与短窗profiler开销，不能直接作为完整epoch预算。repeat_reference与shared都用F16、相同DataLoader框架及fused优化器；参考路径重复日内计算，用于工程隔离比较，不能冒充历史v1全部实现。两者微批由显存约束确定，原始config/计数可复核。不计算跨电源模式的历史加速比。', '', '|档位|路径|环节|秒|samples/s|GPU %|micro/optimizer steps|树RSS GiB|reserved GiB|','|---|---|---|---:|---:|---:|---:|---:|---:|']
    for r in summary['results']:
        lines.append(f"|{r['size']}|{r['path']}|{r['phase']}|{r['seconds']:.2f}|{r['samples_per_second']:.0f}|{r['mean_gpu_utilization']:.1f}|{r['microsteps']}/{r['optimizer_steps']}|{r['peak_tree_rss']/2**30:.2f}|{r['peak_reserved']/2**30:.2f}|")
    lines += ['', '完整验证（含构建去重日向量）与F1磁盘缓存：', '', '|档位|环节|秒|GPU %|树RSS GiB|reserved GiB|','|---|---|---:|---:|---:|---:|']
    for size in ['1M','10M']:
        v=read(f'results/production_timing/{size}/shared/full_validation/result.json')
        lines.append(f"|{size}|F0/F2完整验证同一路径|{v['seconds']:.2f}|{v['mean_gpu_utilization']:.1f}|{v['peak_tree_rss']/2**30:.2f}|{v['peak_reserved']/2**30:.2f}|")
        for name,r in read(f'results/frozen_final/{size}/result.json')['stages'].items():
            lines.append(f"|{size}|F1/{name}|{r['seconds']:.2f}|{r['mean_gpu_utilization']:.1f}|{r['peak_tree_rss']/2**30:.2f}|{r['peak_reserved']/2**30:.2f}|")
    lines += ['', '完整冻结SSL验证恢复随机d；F0/F2每轮必须重建日向量，不能跨权重更新复用。所有结果记录clocks.sm、clocks.max.sm、power.draw、power.limit、temperature.gpu、throttle_reasons；驱动不支持power.limit时保留null。', '', '## 低利用率、TFLOPS与预算','',
    '原始trace/算子时间分布见以下路径。短窗含spawn启动和队列等待；1M小模型大量LayerNorm/dropout/短kernel及CPU派发间隙，F1缓存还包含CPU转换、磁盘memmap写入/flush和GPU→CPU拷贝，因此不要求用增加无效计算凑70%。未声称所有阶段达到70%。最终结果逐环节列出实际利用率；同步诊断与异步墙钟不可相加。profiler FLOPs只统计GEMM等可见算子，SDPA内部未计，属于下界。S全轮投影TFLOPS：1M预训练/F2/F1为2.23/2.50/3.30，10M为5.57/5.28/6.14，核内busy口径另见S报告，不能混用。',
    '', '静音模式完整轮次的预算锚点仍是 S 的两档端到端实测，用户已认可末日目标与随机d计算量相当。1M主网格约1.53h，全队列（新增随机冻结+四消融，按最多8轮、不计早停）约3.17h，含30%余量约4.12h；本次严格run身份绑定令K60/rank各自建缓存，已在原3.12h上另加两次缓存。10M主网格约5.69h，含F0约6.83h，含30%余量约8.88h，仅预算，不运行。未实测消融的49/17 token、K60×3.2、rank×1.25成本仍是投影，实际受内存降并行影响可能更慢。',
    '', '性能模式仅作非受控参考：1M吞吐约静音的1.16–1.29倍，预算约3.19–3.55h；10M约1.23–1.24倍，预算约7.16–7.22h。切换前v1缺完整功耗记录，不能直接计算工程加速比。最终短诊断没有替代完整epoch锚点；后续若生产条件变化应重新测完整轮次。',
    '', '## 关键代码与原始材料','',
    '- engine.py::train/loss_value/evaluate_ssl，runtime.py::EpochRunner.run：唯一训练循环与事务恢复。',
    '- model.py::EngineeringL4.shared_cross/decode_patch，../model.py::strict_past_context/cross_loss/optimizer：随机d、D4及fused策略。',
    '- data.py::PackedDataset.__getitems__/worker_init/Reader/prepare_arrays：标准加载、排序、内存保护与索引摘要。',
    '- identity.py::build/verify/bind，cache.py::build/validate/requests/predict，checkpoint.py::save/load：统一身份与缓存保护。',
    '- trials.py::run_job/require_review、job_specs.py::jobs、grid.py::main：受审查保护的串行17任务。',
    '- metrics.py::ValidationScorer、grid_metrics.py::execution_eligibility/differentiable_rank_loss：两种口径逐日IC与配对HAC。排名损失 r_i=1/2+Σ_j sigmoid((p_i−p_j)/0.1)，L=1−corr(r,target_rank)，每个完整交易日独立计算，作为MSE替代。',
    '- ../access.py::public_scan、../store.py::Store、resources.py::enforce_tree_limit：留出期、按折和12GiB进程树边界。',
    '- profiler原始输出：results/production_final/{1M,10M}/{repeat_reference,shared}/{intra,cross,F0,F1,F2}/trace_5.json、operators_5.json/.txt；完整F0/F2验证在shared/full_validation。',
    '- 冻结验证/缓存 profiler：results/frozen_final/{1M,10M}/{ssl_validation,build,validation}/trace_5.json、operators_5.json/.txt。',
    '- D8两段验证profile：results/full_equivalence/patch{15,5}/trace_*.json及operators_*.json/.txt；分别含日内cache与跨日推理。',
    '- S全轮及loader sweep：results/speed_S_quiet_final/result派生文件、{1M,10M}/result.json、loader_sweep.json；S_STAGE_REPORT.md。历史before原始trace仍在results/before，微批更新口径不作为预算。',
    '- 全部最终测试输出：results/tests_acceptance.stdout.txt、tests_acceptance.stderr.txt；恢复前状态：tests_resume_all.stdout.txt。D7身份/真实循环故障测试 test_identity_runtime.py；协议 test_random_target_protocol.py；数据边界 test_holdout_resource_boundary.py。',
    '', '## 尚可改进但本轮未做','',
    '缓存目前按完整run身份独立建，后续可另设严格encoder/data身份后安全共享K60/rank缓存，减少磁盘和初始化。加载器降并行后采用保守sticky上限，内存恢复时可设计有滞回的升档；需再证明游标/内存一致性。验证可增加双缓冲和GPU窗口索引常驻以减少CPU调度。没有引入Lightning/Hydra/MLflow、torch.compile或Triton；当前自定义事务恢复已有真实循环测试，迁移收益不足。',
    '', '## 停止点','',
    '不启动1M或10M研究网格。评审通过后才可由架构师登记当前源码摘要对应的独立批准；入口缺批准时会在读取研究标签和初始化GPU前拒绝执行。后续命令为 D:\\quant\\.venv\\Scripts\\python.exe -X utf8 -m research_reframe.l4.engineering_v2.grid --run。此命令本轮没有执行。']
    errors=read('results/storage_errors.json')
    details=['## F16 全量逐通道误差','', '|通道|最大绝对误差|最大相对误差|非零值变零比例|小非零值变零比例|','|---|---:|---:|---:|---:|']
    for i,name in enumerate(['log_open','log_high','log_low','log_close','volume','amount','channel6','channel7']):
        details.append(f"|{name}|{errors['max_absolute'][i]:.7g}|{errors['max_relative'][i]:.7g}|{errors['nonzero_zero_proportion'][i]:.6%}|{errors['small_zero_proportion'][i]:.6%}|")
    details+=['','小值为0<abs(x)<2^-14。价格极小变化相对误差可达100%，须结合绝对误差与完整验证IC；非有限值/上溢均为0，8通道全部保留。','']
    pos=lines.index('## 关键代码与原始材料'); lines[pos:pos]=details
    text='\n'.join(lines).replace('results/production_final/','results/production_final_r2/')+'\n'
    text=text.replace("|volume|","|relative_amount|").replace("|amount|","|relative_volume|").replace('|channel6|','|record_valid|').replace('|channel7|','|positive_volume|')
    evidence=[]
    for r in summary['results']:
        folder=ROOT/f"results/production_final_r2/{r['size']}/{r['path']}/{r['phase']}"
        bounded=r['size']=='10M' and r['path']=='repeat_reference' and r['phase'] in ['F0','F2']
        if bounded: folder=ROOT/f"results/bounded_probe/{r['phase']}"
        ops=json.loads((folder/('operators_bounded.json' if bounded else 'operators_5.json')).read_text())
        trace=json.loads((folder/('trace_bounded.json' if bounded else 'trace_5.json')).read_text())
        ids={e.get('args',{}).get('External id') for e in trace['traceEvents'] if e.get('cat')=='cpu_op'}
        kernels=[e for e in trace['traceEvents'] if e.get('cat')=='kernel' and (not bounded or e.get('args',{}).get('External id') in ids)]; del trace
        busy=sum(e.get('dur',0) for e in kernels)
        span=max(e['ts']+e.get('dur',0) for e in kernels)-min(e['ts'] for e in kernels)
        flops=sum(e['flops'] for e in ops)
        evidence.append(dict(size=r['size'],path=r['path'],phase=r['phase'],counted_flops=flops,kernel_busy_us=busy,kernel_span_us=span,counted_busy_tflops=flops/max(busy,1)/1e6,counted_window_tflops=flops/max(span,1)/1e6,attention_ops=[e['op'] for e in ops if 'attention' in e['op']],phase_cpu_dispatch_seconds=r['phase_seconds']))
    (ROOT/'results/final_profiler_evidence.json').write_text(json.dumps(evidence,indent=2),encoding='utf8')
    table=['','## 最终 profiler 窗口 FLOPs 下界','', '|档位|路径|阶段|窗口 TFLOPS|kernel busy TFLOPS|','|---|---|---|---:|---:|']
    for r in evidence: table.append(f"|{r['size']}|{r['path']}|{r['phase']}|{r['counted_window_tflops']:.3f}|{r['counted_busy_tflops']:.3f}|")
    table+=['','窗口为两个已提交逻辑批的首末kernel跨度，busy为kernel duration总和；算子计数未计fused SDPA内部FLOPs，不是硬件峰值。逐环节CPU派发/等待耗时与实际attention内核名在 results/final_profiler_evidence.json；不可把异步CPU派发占比当GPU执行占比。','']
    text=text.replace('## F16 全量逐通道误差','\n'.join(table)+'\n## F16 全量逐通道误差')
    budgets={}
    for size in ['1M','10M']:
        s=read(f'results/speed_S_quiet_final/{size}/result.json')['stages']
        f=read(f'results/frozen_final/{size}/result.json')['stages']
        v=read(f'results/production_timing/{size}/shared/full_validation/result.json')
        pre=s['pretrain']['seconds']; ssl=f['ssl_validation']['seconds']; fine=s['F2_train']['seconds']+v['seconds']
        frozen=s['F1_train']['seconds']+f['validation']['seconds']; build=f['build']['seconds']
        main_seconds=5.25*pre+9*ssl+24*fine+24*frozen+3*build
        total=main_seconds+8*fine
        if size=='1M': total+=(build+8*frozen)+(3*pre+3*ssl+build+8*frozen)+(49/17*(3*pre+3*ssl+build)+8*frozen)+(build+8*3.2*frozen)+(build+8*1.25*frozen)
        budgets[size]=dict(main_hours=main_seconds/3600,total_hours=total/3600,reserved_hours=total/3600*1.3,formula='5.25 pretrain-train + 9 common-held SSL validations + 24 F2 train/val + 24 F1 train/val + 3 caches; F0 and registered controls/ablations added separately',basis='S full-epoch train times plus FINAL full SSL/F0F2/F1 validation and cache times; no early-stop saving')
    (ROOT/'results/final_budget.json').write_text(json.dumps(budgets,indent=2),encoding='utf8')
    update=['## 更新后的静音预算（取代前文S初步估算）','', '|档位|主网格h|含F0及已授权对照/消融h|含30%余量h|','|---|---:|---:|---:|']
    for size,r in budgets.items(): update.append(f"|{size}|{r['main_hours']:.2f}|{r['total_hours']:.2f}|{r['reserved_hours']:.2f}|")
    update+=['','原S预算是中间交付参考；此表用最终完整验证/缓存成本替换，并修正为三覆盖面各3次共同SSL验证（共9次，不随覆盖面缩放）。K60/rank独立缓存已计。未测消融仍是成本投影，逐项公式和原始锚点见 results/final_budget.json。性能模式粗估区间为1M静音含余量预算÷1.29至÷1.16，10M÷1.24至÷1.23；不构成受控测量。','']
    text=text.replace('## 关键代码与原始材料','\n'.join(update)+'\n## 关键代码与原始材料')
    text='\n'.join(line for line in text.splitlines() if not line.startswith(('静音模式完整轮次的预算锚点仍是 S','性能模式仅作非受控参考：')))+'\n'
    text=text.replace('包含启动与短窗profiler开销','包含启动，主对比关闭profiler；原始profiler另跑相同配置').replace('短窗含spawn启动和队列等待','短窗含spawn启动和队列等待；主对比不包含trace导出开销，诊断trace单独运行')
    log=(ROOT/'results/tests_release.stdout.txt').read_text(encoding='utf8')
    passed=re.search(r'(?m)^(\d+) passed in ([\d.]+)s',log)
    if passed is None: raise RuntimeError('Final full test suite has not passed')
    text=text.replace('## 协议与安全边界',f"最终完整测试：**{passed.group(1)} passed，{passed.group(2)} 秒**。原有测试与新增测试均包含在同一次运行。\n\n## 协议与安全边界")
    peaks=[read(f'results/bounded_probe/{mode}/result.json')['peak_tree_rss']/2**30 for mode in ['F0','F2']]
    note=f"内存偏差及修复：旧两逻辑批 profiler 在10M重复编码F0/F2导出时曾达到12.09/12.71GiB，且系统可用内存最低0.87GiB，违反新增约束。记录保留并排除验收。默认profiler已改为仅采集一个物理微批及其原本的逻辑批优化器更新，未改变训练更新次数；补测峰值分别{peaks[0]:.2f}/{peaks[1]:.2f}GiB。正式无profiler测量峰值6.46GiB、冻结路径6.30GiB；两者最低可用内存均超过7GiB。补测证据为 results/bounded_probe/F0、F2 的result.json/trace_bounded.json/operators_bounded.json。最终FLOPs表两项已改用补测trace；其余有效trace仍保留。\n\n"
    note=note.replace('一个物理微批及其原本的逻辑批优化器更新','一个物理微批，训练仍保留原本的逻辑批优化器更新').replace('10M参考F0/F2补测仅一物理微批与逻辑更新','10M参考F0/F2补测仅一物理微批')
    text=text.replace('## D1–D13 核对',note+'## D1–D13 核对')
    text=text.replace('窗口为两个已提交逻辑批的首末kernel跨度','窗口为实际采集kernel的首末跨度（多数两逻辑批，10M参考F0/F2补测仅一物理微批与逻辑更新）')
    text=text.replace('tests_acceptance.stdout.txt','tests_release.stdout.txt').replace('tests_acceptance.stderr.txt','tests_release.stderr.txt')
    (ROOT/'HARDENING_REPORT.md').write_text(text,encoding='utf8')
if __name__=='__main__': main()
