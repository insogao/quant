"""Evidence-only v1.2 repair report, no model result selection or training."""
import json,re
from pathlib import Path
from ..common import CODE,write_json,sha256
ROOT=CODE/'engineering_v2'
def read(path): return json.loads((ROOT/path).read_text(encoding='utf8'))
def main():
    audit=read('results/v12_plan_audit/summary.json'); cases={(r['kind'],r['block']):r for r in audit['cases']}
    old=read('results/speed_S_quiet_final/1M/result.json')['stages']; frozen=read('results/frozen_final/1M/result.json')['stages']
    verification=read('results/content_v12_entry_verified.json')
    p=cases['pre',8]; f=cases['fine',8]
    pre_factor=(p['core_rows']+p['physical_encoded_days'])/(p['core_rows']+old['pretrain']['encoded_day_visits'])
    fine_factor=f['physical_encoded_days']/old['F2_train']['encoded_day_visits']
    pre=old['pretrain']['seconds']*pre_factor; ssl=frozen['ssl_validation']['seconds']; cache=frozen['build']['seconds']
    fine=old['F2_train']['seconds']*fine_factor+read('results/production_timing/1M/shared/full_validation/result.json')['seconds']
    latent=2*old['F1_train']['seconds']+frozen['validation']['seconds']
    main_seconds=5.25*pre+9*ssl+24*fine+24*latent+3*cache
    total17=main_seconds+8*fine+(cache+8*latent)+(3*pre+3*ssl+cache+8*latent)+(49/17*(3*pre+3*ssl+cache)+8*latent)+(cache+8*3.2*latent)+(cache+8*1.25*latent)
    added=2*(3*pre+3*ssl+16*fine+16*latent+2*cache)
    entry=27*verification['seconds']; total=(total17+added+entry)/3600
    budget=dict(main_hours=main_seconds/3600,total_hours=total,reserved_hours=total*1.3,original17_hours=total17/3600,noise10_hours=added/3600,content_entry_hours=entry/3600,pretrain_encoding_factor=pre_factor,finetune_encoding_factor=fine_factor,projection_only=True,F1_random_access_training_multiplier=2.,basis='actual physical encoded-day counts against S full-epoch train timings; full validation/cache measurements; 27 verified content entries; 30% reserve')
    path=ROOT/'results/v12_budget.json'
    if not path.exists(): write_json(path,{'1M':budget})
    text=(ROOT/'results/tests_v12_release.stdout.txt').read_text(encoding='utf8'); passed=re.search(r'(?m)^(\d+) passed in ([\d.]+)s',text)
    if passed is None: raise RuntimeError('Final full tests are not yet passing')
    lines=['# v1.2 修复报告','', '网格保持停止；旧pre_25/last.pt及暂停请求全部保留。旧部分运行已追加superseded_v1.1；0个任务完成、0个轮末候选、未产生best.pt。旧APPROVED.json未改写，新源身份与协议守门均拒绝其授权。', '', f"最终全套测试：**{passed.group(1)} passed / {passed.group(2)}秒**，包含原research_reframe/tests及l4/tests。完整stdout/stderr：results/tests_v12_release.stdout.txt、.stderr.txt。", '', '## 逐项证据','',
    '|项|最终实现与证据|','|---|---|',
    '|B-A|plan.ssl_validation_requests恢复endpoint>=held_min+19，并核对所有有效窗口行属于held；trials只调用此入口。test_v12的跨边界生产计划fixture遍历19个d；真实held生产计划亦已核验，见下文。缺日维持mask。|',
    '|B-B|EngineeringL4.cross_query在原窗口d槽写入day_mask+目标patch/session，经过原双向cross层，在d槽读出reconstruct。目标及未来原向量全部被替换且不能成为有效key。普通cross_loss、cached_cross_loss、旧缓存验证入口同步。雅可比随patch改变；原19种d/两种patch的未来零梯度测试保留。|',
    '|B-C|Config.block_days从256改为8个目标日（先评估32，不足100后缩短）。plan按股票分成目标行块，主进程RNG混排；F1恢复独立随机行排列，rank保持完整交易日。trials逐epoch落盘每更新stocks/dates、均值及分位数；完整1024更新少于100股拒绝训练。|',
    '|M-1|content_audit：F16当前字节SHA与转换output_sha匹配；mask字节SHA；panel全文件SHA；允许年份内标签及执行参考投影SHA；L3模型/逐日IC/预测/键/折号全部冻结。入口重新计算核对，任一不符拒绝；panel若含封存行，整体文件hash之前先拒绝。原test数据值不被投影或评分。内容摘要进入canonical manifest。|',
    '|M-2|ssl_global按逻辑批有界暂存CPU批，并一次抽完整hidden/d/patch；分别累计有效元素数，物理分块只贡献各自误差和/逻辑批全局分母。engine最终逻辑批只更新一次。普通验证也复用此归约。关闭dropout对不同物理划分测试：mask高度不均、缺失目标且含非零cross分母；CPU、CUDA BF16、15/5分钟均通过。|',
    '|M-3|grid_report模块实际存在，ROOT改指v12新目录；27任务合成端到端测试真正生成summary/Markdown，验证固定轮次、3种子及18项Holm输出。|',
    '|M-4|job_specs27任务，前17保持原比较，后面两个种子各5：F0/pre_100/pre_100_F1/pre_100_F2/random_frozen_F1；父子使用同种子，改变初始化/掩码/数据排列。代码测试核对依赖。没有运行这些研究任务。|',
    '|M-5|先创建l4_design/L4_GRID_PREREG.md，再写实现/跑测试；主比较族18项all双侧HAC6正态近似p，Holm校正；ex为辅助。报告best及固定3/8轮，早停未到为NA不填补。三个种子IC离散度与配对差同时报告；覆盖面与优化步数混杂明确登记。|',
    '', '## 生产计划股票数与日期数','', '|路径|目标块长|完整更新股票均值|股票min/p25/p50/p75/max|日期均值|日期分位数|实际编码日访问数|','|---|---:|---:|---|---:|---|---:|']
    for kind,block in [('pre',32),('pre',8),('fine',32),('fine',8),('frozen',8)]:
        r=cases[kind,block]; lines.append(f"|{kind}|{block if kind!='frozen' else '随机排列'}|{r['full_stocks_mean']:.2f}|{r['full_stocks_quantiles']}|{r['full_dates_mean']:.2f}|{r['full_dates_quantiles']}|{r['physical_encoded_days']:,}|")
    lines+=['', '32个目标日的块不满足100股目标，所以预训练和F0/F2统一8。表只统计完整1024批，尾部短批逐项保留在case.updates。所有更新明细在 results/v12_plan_audit/{pre,fine,frozen}_{block}.json；实际训练每epoch另存composition_XX.json。', '', f"真实SSL held首日 day_id={audit['held_first']}，旧端点{audit['held_endpoints_before']:,}，过滤后{audit['held_endpoints_after']:,}；共检查{audit['all_19_target_choices_checked']:,}个可抽目标选择，实际生产计划边界通过={audit['actual_ssl_plan_boundary_passed']}。",'', '## 新预算（27任务、静音、投影）','',
    f"原17任务投影{budget['original17_hours']:.2f}小时；新增10任务种子复现{budget['noise10_hours']:.2f}小时；27次入口内容重核{budget['content_entry_hours']:.2f}小时。合计{total:.2f}小时，含30%工程余量{budget['reserved_hours']:.2f}小时。",'',
    f"预训练按日内core+跨日实际访问数缩放S实测，因子{pre_factor:.3f}；F0/F2按实际编码访问数缩放，因子{fine_factor:.3f}。F1随机读取训练时间保守取旧值2倍，完整验证、缓存以已有全量实测为锚；5分钟/K60/rank未重新训练，仍用既有成本投影。未计早停节省。此预算不是v1.2完整轮次实测，CPU扫描IO争用和全局归约暂存可能增加耗时，重启后再按实测修订。明细results/v12_budget.json。",'',
    f"M-1真实入口重新核对耗时{verification['seconds']:.2f}秒，进程树峰值{verification['peak_tree_rss']/2**30:.2f}GiB。摘要明细results/content_v12_2025_H5.json，验证资源记录content_v12_entry_verified.json。文件内容变化和投影变化的合成测试已通过。",'',
    '## 限制与停止点','', '共享dropout已登记，不声称启用dropout时不同物理分块逐位等价；全局归约等价测试关闭dropout，仅GPU计算采用BF16。目标查询、内部SSL选择集合和抽样顺序均有协议变化，因此旧部分训练不续用。未跑任何v1.2金融验证选择、未启动研究网格。第二折复现与v1.2随机标签阴性对照留待进入10M之前，未擅自执行。', '', '新源及协议需要架构师重新批准；本轮停在修复验收。旧权重和日志未删除。代码位置：model.cross_query、plan.ssl_validation_requests/block_order/composition、ssl_global.prepare/items、engine.loss_value/train/evaluate_ssl、content_audit.audit、identity.build、job_specs.jobs、grid_report.main。']
    (ROOT/'FIX_V12_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    write_json(ROOT/'results/v12_delivery_identity.json',dict(prereg_sha256=sha256(CODE.parent/'l4_design/L4_GRID_PREREG.md'),report_sha256=sha256(ROOT/'FIX_V12_REPORT.md'),test_access=False,holdout_access=False,grid_started=False))

if __name__=='__main__': main()
