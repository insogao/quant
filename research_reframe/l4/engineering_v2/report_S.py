"""Reproducible S-stage speed report; reads engineering/validation artifacts only."""
import csv,hashlib,json,statistics,math
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/'results/speed_S_quiet_final'
PHASES=['pretrain','ssl_validation','F2_train','F2_validation','F1_build_cache','F1_train','F1_validation']
NAMES={'pretrain':'预训练训练','ssl_validation':'自监督验证','F2_train':'F2 训练','F2_validation':'F2 完整验证含建缓存','F1_build_cache':'F1 建缓存','F1_train':'F1 训练','F1_validation':'F1 完整验证'}

def load(path): return json.loads(path.read_text(encoding='utf8'))
def exclusive(path,value):
    with path.open('x',encoding='utf8') as f: json.dump(value,f,indent=2,ensure_ascii=False)

def derived(size):
    path=RESULTS/size/'result.json'; raw=load(path); rows=[]
    for name in PHASES:
        r=raw['stages'][name]
        if name in ['F2_validation','F1_validation']: n=1196923
        elif name in ['pretrain','F2_train','F1_train']: n=r['samples']
        else: n=r.get('rows',r.get('unique_days'))
        q=dict(size=size,phase=name,seconds=r['seconds'],count=n,samples_per_second=n/r['seconds'],gpu_utilization=r['mean_gpu_utilization'],peak_allocated_gib=r['peak_allocated']/2**30,peak_reserved_gib=r['peak_reserved']/2**30,peak_tree_rss_gib=r['peak_tree_rss']/2**30,minimum_system_available_gib=r['minimum_system_available']/2**30,power_mode=r['power_mode'],gpu_state_summary=r['gpu_state_summary'],monitor_samples=r['monitor_samples'])
        power=sorted(v['power_draw'] for v in r['gpu_state_samples'] if v.get('power_draw') is not None)
        median=statistics.median(power)
        q['power_draw_robust']=dict(median=median,p95=power[max(0,math.ceil(len(power)*.95)-1)],flagged_above_3x_median=[v for v in r['gpu_state_samples'] if v.get('power_draw',0)>3*median],rule='flag only; original raw samples and unfiltered statistics preserved')
        if name in ['pretrain','F2_train','F1_train']:
            assert abs(n-r['samples_per_second']*r['seconds'])<.01
            operators=load(RESULTS/size/name/'operators_5.json'); summary=load(RESULTS/size/name/'summary_5.json')
            flops=sum(e['flops'] for e in operators)
            q.update(profiled_counted_flops=flops,profiled_logical_samples=2048,estimated_counted_wall_tflops=flops/2048*q['samples_per_second']/1e12,profiled_counted_busy_tflops=summary['counted_busy_tflops'],attention_ops=summary['attention_ops'],microsteps=r['microsteps'],optimizer_steps=r['optimizer_steps'])
        rows.append(q)
    return raw,rows

def budget(raw):
    p=raw['stages']; pre=p['pretrain']['seconds']+p['ssl_validation']['seconds']; f2=p['F2_train']['seconds']+p['F2_validation']['seconds']; f1=p['F1_train']['seconds']+p['F1_validation']['seconds']; cache=p['F1_build_cache']['seconds']
    # Three coverages (25/50/100), three full epochs: 3*1.75=5.25.
    main=5.25*pre+24*f2+24*f1+3*cache; f0=8*f2
    pieces=dict(main_3_coverages=main,F0=f0)
    if raw['size']=='1M':
        patch=49/17
        pieces.update(random_frozen_F1=cache+8*f1,no_scale=3*pre+cache+8*f1,patch5=3*patch*pre+patch*cache+8*f1,K60=8*3.2*f1,rank_loss=8*1.25*f1)
    total=sum(pieces.values())
    return dict(components_hours={k:v/3600 for k,v in pieces.items()},main_hours=main/3600,total_hours=total/3600,with_30percent_reserve_hours=1.3*total/3600,assumptions=dict(max_finetuning_epochs=8,early_stopping_savings=0,patch5_multiplier=49/17,K60_cross_multiplier=3.2,rank_loss_multiplier=1.25,ablation_status='projections only; not measured',F0_status='uses F2 same-shape timing proxy',cache_reuse='one frozen encoder cache per pretrained checkpoint; K60/rank share base100 encoder',initialization_and_later_epoch_memory_adaptation='covered by 30% reserve'))

def main():
    data={}; rows=[]; budgets={}; power_factors={}
    for size in ['1M','10M']:
        data[size],rr=derived(size); rows.extend(rr); budgets[size]=budget(data[size])
        old=load(ROOT/f'results/speed_S_r2/{size}/result.json')['stages']; new=data[size]['stages']
        factors=[new[k]['seconds']/old[k]['seconds'] for k in ['pretrain','F2_train']]
        power_factors[size]=dict(reference_training_time_ratios=factors,estimated_faster_mode_throughput_factor_range=[min(factors),max(factors)],warning='Estimate from the shared implementation before/after the user switch. Earlier windows lack complete GPU telemetry. Not a v1/v2 engineering speedup or a controlled power-mode experiment.')
    final=dict(created_utc=datetime.now(timezone.utc).isoformat(),power_mode='quiet_user_confirmed',timings=rows,budgets=budgets,power_estimates=power_factors,test_access=False,research_grid_started=False,comparison_policy='Historical v1 before and current quiet after have different/unverified power conditions; do not calculate an engineering speedup ratio.',tflops_policy='Operator-counted GEMM lower bound; fused SDPA FLOPs omitted. Busy denominator uses kernel-only durations. Wall figure projects two profiled logical batches onto full-epoch throughput; not an exact whole-epoch hardware FLOP counter.')
    exclusive(RESULTS/'derived_summary.json',final)
    with (RESULTS/'phase_timings.csv').open('x',encoding='utf8',newline='') as f:
        fields=['size','phase','seconds','count','samples_per_second','gpu_utilization','peak_allocated_gib','peak_reserved_gib','peak_tree_rss_gib','minimum_system_available_gib','monitor_samples']; writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); writer.writeheader(); writer.writerows(rows)
    lines=['# S 阶段速度实测与等价性报告','', '本报告仅交付 S 阶段。未启动研究网格；未读取测试标签、预测、IC 或损失。全部端到端测量只用 2025 折训练期和 2024 验证期。预算采用用户确认静音模式之后的新一批完整轮次。','', '## 完整轮次（静音模式）','', '| 项目 | 1M 秒 | 10M 秒 |','|---|---:|---:|']
    for label,keys in [('100% 预训练一轮，含自监督验证',['pretrain','ssl_validation']),('F2 一轮，含完整验证和建缓存',['F2_train','F2_validation']),('F1 建缓存、一轮训练、完整验证',['F1_build_cache','F1_train','F1_validation'])]:
        values=[sum(data[s]['stages'][k]['seconds'] for k in keys) for s in ['1M','10M']]; lines.append(f'| {label} | {values[0]:.2f} | {values[1]:.2f} |')
    lines+=['','每档预训练覆盖 3,859,127 个 fit 股票日，475,641 个自监督验证股票日；H5 微调训练 490,496 行，完整验证 1,196,923 行、224 天。F1 缓存覆盖实际所需的 5,289,841 个唯一股票日。两档同一份执行源码快照，参数量分别为 1,036,793 / 9,567,865。','', '计时包括本轮 profiler 的短窗口采集、初始化与 trace 导出开销，属于保守实测。分阶段 CPU dispatch / GPU event 计时会互相重叠，不将其相加当作墙钟分解。F0 使用 F2 同形状路径估算；本轮未另训 F0。','', '## 吞吐、GPU 和进程树内存','', '| 档位/阶段 | 秒 | 样本或股票日/s | GPU % | allocated / reserved GiB | 进程树 RSS GiB | 最低可用 GiB |','|---|---:|---:|---:|---:|---:|---:|']
    for r in rows: lines.append(f'| {r["size"]} {NAMES[r["phase"]]} | {r["seconds"]:.2f} | {r["samples_per_second"]:,.0f} | {r["gpu_utilization"]:.1f} | {r["peak_allocated_gib"]:.2f} / {r["peak_reserved_gib"]:.2f} | {r["peak_tree_rss_gib"]:.2f} | {r["minimum_system_available_gib"]:.2f} |')
    lines+=['','预训练/SSL/缓存的计数单位是股票日，微调/验证单位是监督样本。10M 在 F2 验证达到 3GiB 可用内存阈值时由 4 降为 0 workers；后续 F1 沿用了该保守状态，因此 F1 缓存/验证成本包含串行取数，独立 F1 工作进程的恢复并行策略尚待单独实测。RSS 按 psutil 求整个进程树之和，可能重复计共享 DLL/映射页；Windows private 字段是私有提交，不当作物理驻留内存。DataLoader 的独立扫描、预取预算与运行中 4→2 worker 的适配记录保存在原始 result.json。F1 CPU 缓存读取已显式校验有效行 lookup≥0；GPU 缓存的统一身份与断言验收属于后续 D7。','', '## GPU 测量条件','', '| 档位/阶段 | SM 均值 MHz | 读到的 max.sm MHz | 功耗中位数 / P95 W | 温度均值 °C |','|---|---:|---:|---:|---:|']
    for r in rows:
        x=r['gpu_state_summary']; robust=r['power_draw_robust']; lines.append(f'| {r["size"]} {NAMES[r["phase"]]} | {x["clocks_sm"]["mean"]:.0f} | {x["clocks_max_sm"]["max"]:.0f} | {robust["median"]:.2f} / {robust["p95"]:.2f} | {x["temperature_gpu"]["mean"]:.1f} |')
    lines+=['','每个测量窗口的原始 `gpu_state_samples` 包含时间戳，以及 `clocks.sm`、`clocks.max.sm`、`power.draw`、`power.limit`、`temperature.gpu`、`clocks_throttle_reasons.active` 六项（JSON 用下划线键名）。本机驱动对 power.limit 返回 N/A，保留为 null；clocks.max.sm 是驱动报告的硬件上限，并不等于静音模式下持续可达频率。原始功耗含离群读数（例如 10M 预训练一条 588.21W）；摘要另给中位数/P95，超过本窗口中位数三倍的读数在 derived_summary.json 标记，原值未删除或改写，预算不按功耗外推。','', '旧 before 基线在切换静音模式前采集，且缺少完整六项 GPU 状态；因此不与当前静音数据直接计算加固加速比。旧同步微批诊断的“optimizer 42%”结论已撤回。历史记录均保留，模式分类见 `results/speed_S_r2/POWER_MODE_CLASSIFICATION.json`。','', '## 实测预算更新','', '| 档位 | 三覆盖面主网格 h | 含 F0 和本档规定对照/消融 h | 加 30% 工程余量 h |','|---|---:|---:|---:|']
    for size,b in budgets.items(): lines.append(f'| {size} | {b["main_hours"]:.2f} | {b["total_hours"]:.2f} | {b["with_30percent_reserve_hours"]:.2f} |')
    lines+=['','主网格是 25/50/100% × 三轮预训练 × F1/F2，各最多八轮微调；包含每轮完整验证。1M 另含 F0、随机冻结编码器与四个消融；10M 不含仅规定在 1M 做的消融/随机冻结对照。未运行这些网格。未测消融按 49/17 token 比例、K60 的 3.2 倍跨日成本、排名损失的 1.25 倍 F1 成本投影；缓存按冻结编码器复用。早停收益未计。精确公式与分项在 derived_summary.json，30% 余量涵盖初始化、后续轮次加载器降并行度及消融估算误差。','']
    for size,v in power_factors.items():
        lo,hi=v['estimated_faster_mode_throughput_factor_range']; b=budgets[size]['with_30percent_reserve_hours']; lines.append(f'- {size} 性能模式参考估算：约 {lo:.2f}–{hi:.2f}× 静音训练吞吐；若整网格获得相同比例，含余量约 {b/hi:.2f}–{b/lo:.2f} 小时。该估算来自共享方案切换前后训练段，旧段缺完整功耗状态，不能作为受控实验结论。')
    lines+=['','## TFLOPS 与低利用率环节','', '| 档位/训练阶段 | kernel-only busy TFLOPS | 按全轮吞吐投影 TFLOPS |','|---|---:|---:|']
    for r in rows:
        if 'profiled_counted_busy_tflops' in r: lines.append(f'| {r["size"]} {NAMES[r["phase"]]} | {r["profiled_counted_busy_tflops"]:.2f} | {r["estimated_counted_wall_tflops"]:.2f} |')
    lines+=['','这些是 profiler 计入的 GEMM/算子 FLOPs 下界，未计 fused SDPA 的内部 FLOPs；busy 数值只对应启动附近的短 profiling 窗口，其时钟/工作集与全轮不同，不将它当作全轮投影的上界。全轮值由两个 1024 样本逻辑批的计数投影，不冒充整轮硬件 FLOP 计数器。1M 小模型的 trace 含大量短 kernel、LayerNorm/dropout、调度间隙，且取数等待占预训练墙钟较少；不能将未到 70% 一概归因于磁盘。完整验证的 data_wait/GPU event、F1 缓存的取数和落盘仍存在低利用率，详见原始阶段数据。完整验收前还需补全冻结验证/缓存的独立 profiler 诊断；本轮不声称全部阶段已达到 70%。','', '## 历史参照（不同电源条件，不计算加速比）','', '| 1M 项目 | 切换静音前 v1 生产日志秒 | 当前静音共享路径秒 |','|---|---:|---:|']
    p=data['1M']['stages']
    for label,old,key in [('F2 训练一轮',271.92001460003667,'F2_train'),('F2 完整验证',452.0401187001262,'F2_validation'),('F1 缓存构建',131.48275620001368,'F1_build_cache'),('F1 首轮训练',8.84603579994291,'F1_train'),('F1 首轮验证',17.98699489980936,'F1_validation')]: lines.append(f'| {label} | {old:.2f} | {p[key]["seconds"]:.2f} |')
    lines+=['','旧 v1 为 25% 预训练后 F1/F2 的生产日志；新 S 为 100% 预训练一轮后的一轮测速，均使用相同冻结 H5 训练/验证键，但功耗条件、缓存覆盖范围和工程路径不同。10M 尚无同口径的旧完整轮次 before；旧 200 微批诊断不能替代它。历史 Stage-D 主网格预算是估算，1M 约 7.71h、10M 约 26.01h；与当前预算并列保留，不据此宣称受控加速倍数。','', '## 因果性、等价性和精度','', '- 专项测试：`results/quiet_final_equivalence_tests.txt`，10 项全部通过；开启/关闭并行加载与已提交点断点恢复的最终权重逐位一致。','- 固定权重、dropout=0，新旧共享日内路径的 BF16 预测最大绝对差 0.00390625；损失最大差 0.0003160015；梯度最大绝对差 0.03125，按每个参数的幅度检查相对+绝对容差。跨日 patch 条件分支预测/损失差为 0，梯度最大差 0.0001220703125。','- 未来扰动、目标日遮挡、块边界和目标 patch 条件变化测试通过；细节和 dropout 说明在 `S_EQUIVALENCE_EVIDENCE.md`。','- float16 保留全部 8 通道。全量非有限值/上溢均为 0；量化误差与下溢逐通道统计在 `results/storage_errors.json`。固定已有检查点的完整 2024 验证 IC 差 1.09747e-5，低于 1e-3 门槛，因此两档统一使用 float16 store。原 float32 保留。','', '## 原始材料','', '- 本批原始 result：`results/speed_S_quiet_final/{1M,10M}/result.json`，含各阶段 GPU 状态逐样本记录、内存和加载器降并行度事件。','- profiler：`results/speed_S_quiet_final/{1M,10M}/{pretrain,F2_train,F1_train}/trace_5.json`、`operators_5.json`、`operators_5.txt`、`summary_5.json`。使用 memory-efficient SDPA 与 fused AdamW。','- 统一生产循环：`engine.train`；每个逻辑批 1024，记录实际 microsteps/optimizer_steps。原始 trace 的 busy TFLOPS 仅用 kernel duration，不重复累加 GPU annotation/operator。','- 执行源码归档：`results/speed_S_quiet_final/source_snapshot.zip`；原始日志 `results/speed_S_quiet_final.stdout.log` / `.stderr.log`。','- 推导结果：`results/speed_S_quiet_final/derived_summary.json`、`phase_timings.csv`。','', 'S 阶段交付不代表 D1–D13 的全部验收门已完成。其余 D 项与完整独立评审材料随后处理；研究网格继续保持停止。']
    report=ROOT/'S_STAGE_REPORT.md'
    with report.open('x',encoding='utf8') as f: f.write('\n'.join(lines)+'\n')
    print(report); print(json.dumps(budgets,ensure_ascii=False))

if __name__=='__main__': main()
