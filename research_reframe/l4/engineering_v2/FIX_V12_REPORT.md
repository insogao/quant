# v1.2 修复报告

网格保持停止；旧pre_25/last.pt及暂停请求全部保留。旧部分运行已追加superseded_v1.1；0个任务完成、0个轮末候选、未产生best.pt。旧APPROVED.json未改写，新源身份与协议守门均拒绝其授权。

最终全套测试：**118 passed / 89.49秒**，包含原research_reframe/tests及l4/tests。完整stdout/stderr：results/tests_v12_release.stdout.txt、.stderr.txt。

## 逐项证据

|项|最终实现与证据|
|---|---|
|B-A|plan.ssl_validation_requests恢复endpoint>=held_min+19，并核对所有有效窗口行属于held；trials只调用此入口。test_v12的跨边界生产计划fixture遍历19个d；真实held生产计划亦已核验，见下文。缺日维持mask。|
|B-B|EngineeringL4.cross_query在原窗口d槽写入day_mask+目标patch/session，经过原双向cross层，在d槽读出reconstruct。目标及未来原向量全部被替换且不能成为有效key。普通cross_loss、cached_cross_loss、旧缓存验证入口同步。雅可比随patch改变；原19种d/两种patch的未来零梯度测试保留。|
|B-C|Config.block_days从256改为8个目标日（先评估32，不足100后缩短）。plan按股票分成目标行块，主进程RNG混排；F1恢复独立随机行排列，rank保持完整交易日。trials逐epoch落盘每更新stocks/dates、均值及分位数；完整1024更新少于100股拒绝训练。|
|M-1|content_audit：F16当前字节SHA与转换output_sha匹配；mask字节SHA；panel全文件SHA；允许年份内标签及执行参考投影SHA；L3模型/逐日IC/预测/键/折号全部冻结。入口重新计算核对，任一不符拒绝；panel若含封存行，整体文件hash之前先拒绝。原test数据值不被投影或评分。内容摘要进入canonical manifest。|
|M-2|ssl_global按逻辑批有界暂存CPU批，并一次抽完整hidden/d/patch；分别累计有效元素数，物理分块只贡献各自误差和/逻辑批全局分母。engine最终逻辑批只更新一次。普通验证也复用此归约。关闭dropout对不同物理划分测试：mask高度不均、缺失目标且含非零cross分母；CPU、CUDA BF16、15/5分钟均通过。|
|M-3|grid_report模块实际存在，ROOT改指v12新目录；27任务合成端到端测试真正生成summary/Markdown，验证固定轮次、3种子及18项Holm输出。|
|M-4|job_specs27任务，前17保持原比较，后面两个种子各5：F0/pre_100/pre_100_F1/pre_100_F2/random_frozen_F1；父子使用同种子，改变初始化/掩码/数据排列。代码测试核对依赖。没有运行这些研究任务。|
|M-5|先创建l4_design/L4_GRID_PREREG.md，再写实现/跑测试；主比较族18项all双侧HAC6正态近似p，Holm校正；ex为辅助。报告best及固定3/8轮，早停未到为NA不填补。三个种子IC离散度与配对差同时报告；覆盖面与优化步数混杂明确登记。|

## 生产计划股票数与日期数

|路径|目标块长|完整更新股票均值|股票min/p25/p50/p75/max|日期均值|日期分位数|实际编码日访问数|
|---|---:|---:|---|---:|---|---:|
|pre|32|33.32|[31.0, 33.0, 33.0, 34.0, 37.0]|600.76|[421.0, 568.0, 600.0, 633.0, 772.0]|5,889,262|
|pre|8|127.39|[119.0, 127.0, 128.0, 128.0, 131.0]|597.22|[510.0, 581.0, 597.0, 614.0, 676.0]|11,753,022|
|fine|32|38.79|[34.0, 37.0, 39.0, 40.0, 47.0]|425.82|[390.0, 421.0, 427.0, 432.0, 446.0]|4,170,908|
|fine|8|132.17|[126.0, 131.0, 132.0, 134.0, 139.0]|423.85|[402.0, 419.0, 424.0, 429.0, 443.0]|4,706,481|
|frozen|随机排列|924.55|[904.0, 919.0, 925.0, 930.0, 946.0]|422.30|[405.0, 418.0, 423.0, 426.0, 441.0]|0|

32个目标日的块不满足100股目标，所以预训练和F0/F2统一8。表只统计完整1024批，尾部短批逐项保留在case.updates。所有更新明细在 results/v12_plan_audit/{pre,fine,frozen}_{block}.json；实际训练每epoch另存composition_XX.json。

真实SSL held首日 day_id=868，旧端点100,436，过滤后77,244；共检查1,467,636个可抽目标选择，实际生产计划边界通过=True。

## 新预算（27任务、静音、投影）

原17任务投影4.93小时；新增10任务种子复现2.66小时；27次入口内容重核0.21小时。合计7.80小时，含30%工程余量10.15小时。

预训练按日内core+跨日实际访问数缩放S实测，因子1.935；F0/F2按实际编码访问数缩放，因子1.143。F1随机读取训练时间保守取旧值2倍，完整验证、缓存以已有全量实测为锚；5分钟/K60/rank未重新训练，仍用既有成本投影。未计早停节省。此预算不是v1.2完整轮次实测，CPU扫描IO争用和全局归约暂存可能增加耗时，重启后再按实测修订。明细results/v12_budget.json。

M-1真实入口重新核对耗时27.97秒，进程树峰值1.46GiB。摘要明细results/content_v12_2025_H5.json，验证资源记录content_v12_entry_verified.json。文件内容变化和投影变化的合成测试已通过。

## 限制与停止点

共享dropout已登记，不声称启用dropout时不同物理分块逐位等价；全局归约等价测试关闭dropout，仅GPU计算采用BF16。目标查询、内部SSL选择集合和抽样顺序均有协议变化，因此旧部分训练不续用。未跑任何v1.2金融验证选择、未启动研究网格。第二折复现与v1.2随机标签阴性对照留待进入10M之前，未擅自执行。

新源及协议需要架构师重新批准；本轮停在修复验收。旧权重和日志未删除。代码位置：model.cross_query、plan.ssl_validation_requests/block_order/composition、ssl_global.prepare/items、engine.loss_value/train/evaluate_ssl、content_audit.audit、identity.build、job_specs.jobs、grid_report.main。

## 重启前磁盘容量门

当前 D 盘可用约 43.58GiB。按 12 份 F1 独立缓存（K60 另留该缓存 20% 余量）和检查点估算，新增需求约 32.10GiB；保留 20GiB 工程余量后尚缺约 8.52GiB。当前 cache.build 空间门会拒绝不足空间的写入。需要在重启前安排额外空间或另行审定安全的缓存复用方案；本轮没有删除、迁移任何旧缓存或权重，也没有启动网格。此项为容量预估，不改变研究协议。
