"""Build the architecture-review handoff strictly from engineering/validation evidence."""
import json
from pathlib import Path
from .common import CODE,DATA,write_json

def main():
    out=CODE/'runs/pilot_1m'; bench=CODE/'runs/throughput'
    throughput=json.loads((bench/'throughput.json').read_text())
    pre=json.loads((out/'pretrain.json').read_text()); cache=json.loads((out/'cache.json').read_text())
    fine=json.loads((out/'pilot_1m_F1.json').read_text()); neg=json.loads((out/'pilot_1m_random_control.json').read_text())
    frozen=json.loads((DATA/'protocol/manifest.json').read_text()); store=json.loads((DATA/'store/manifest.json').read_text())
    coverage=json.loads((CODE/'coverage_evidence.json').read_text())
    lines=['# L4 A–D 实现交付与架构复核','',
        '| 分段 | 年化 | 最大回撤 | 夏普 | 累计 |','|---|---|---|---|---|',
        *[f'| {s} | N/A | N/A | N/A | N/A |' for s in ['ALL','S1','S2','S3']],
        '', '本次为工程先导，没有计算测试集指标或策略收益。测试标签未读取；已有冒烟日志仅原样补登，不据此评价本实现。阶段 E 尚未执行。','',
        '## A 协议冻结','',
        '- 30 个逐折逐期限 train/valid/test 键文件：`data/l4/protocol/`；SHA-256 在该目录 manifest.json。',
        '- 2025/H5：490,496 / 1,196,923 / 1,281,647。',
        '- `models_v2/*_L3Rank_*` 模型文件已记录哈希。',
        '- 2026-11-30 冒烟源日志逐条嵌套复制进 attempts.jsonl，scope=smoke，明确 read_2025_test_year=true。',
        f'- 材料缺口：本工作区缺失 {len(frozen["missing_baseline_predictions"])} 份 L3Rank 原预测文件，无法给出其预测哈希或与之逐键比较；未重新推断测试值。','',
        '## B/C 数据与泄漏审计','',
        f'- 完整 memmap：{store["rows"]:,} 股票日，float32 [N,17,120]，股票优先、日期升序；token 文件 {store["rows"]*17*120*4:,} 字节。',
        '- 索引、mask 位定义、schema、排序、版本和全部输入 SHA-256：`data/l4/store/manifest.json`。',
        f'- 月度验收 {len(store["audit"])} 个月；股票日合计 {sum(x["stock_days"] for x in store["audit"]):,}；重复分钟发现即停止，不静默去重。',
        f'- 最大 OHLC 相对差 {max(max(x["price_relative_error"].values()) for x in store["audit"]):.9g}；float64 成交额累加对面板 float32 最大相对差 {max(x["amount64_vs_panel32_relative"] for x in store["audit"]):.9g}。该差值是面板原有量化误差，不声称 float64 原金额逐位等于 float32。',
        f'- float64 → float32 特征最大绝对差 {max(x["float32_max_abs"] for x in store["audit"]):.9g}。',
        '- 小样本覆盖跨年、竞价、午休、零成交、16 个因子变化日及三只已退市股票，详见 sample_evidence.json；实际 B 股样本 200054.XSHE 的 241 根分钟排除证据在 b_share_evidence.json。',
        '- 未来价格、金额和生效因子扰动测试通过；ADV20 使用 shift(1) 后 rolling_mean(20)，不含 T；输入归一化仅拟合自监督训练前段。',
        '- 10 组测试候选仅做键和窗口端点对齐，所有行都有输入窗口，包括历史不足行；没有调用测试模型或计算测试损失。coverage_evidence.json 记录逐组行数。',
        f'- 月度检查点最大 RSS {max(x["rss_gib"] for x in store["audit"]):.3f} GiB；最少剩余空间 {min(x["free_gib"] for x in store["audit"]):.3f} GiB。另见运行监测日志与下方限制。','',
        '## D 工程先导','',
        '- 精确总参数：1M=1,034,617，10M=9,563,513，50M=50,610,809；逐项公式与配置在 architecture.json。',
        '- 两级 pre-LN/SDPA、掩码池化、逐日掩码分支、股票五日分块哈希端点、F0/F1/F2、BF16、等效批1024、余弦调度、耐心2早停已实现。',
        '- CPU 与 CUDA/BF16 固定短序列断点恢复测试逐位一致；last 用 fsync + 原子替换，保存 Python/NumPy/Torch/CUDA RNG、优化器、调度器与采样游标。','',
        '| 档位 | 读取 | 步数 | 微批 | samples/s | token/s | allocated GiB | reserved GiB |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in throughput:
        lines.append(f'| {r["size"]} | {r["read"]} | {r["steps"]} | {r["batch"]} | {r["samples_per_second"]:.1f} | {r["tokens_per_second"]:.0f} | {r["peak_allocated"]/2**30:.3f} | {r["peak_reserved"]/2**30:.3f} |')
    lines += ['', 'token/s 按每样本20×17=340个日内输入token计，不额外把20个跨日隐藏向量重复计入。吞吐覆盖实际memmap读取、前后向和优化器；首次200步包含启动开销。']
    v=fine['validation'][-1]; n=neg['validation'][-1]
    lines += ['', f'1M 100% 股票覆盖短程预训练：{pre["steps"]} 步，拟合期 {pre["fit_days"]:,} 股票日 / {pre["fit_stocks"]:,} 股票；训练损失前20步均值 {pre["loss_first"]:.6f} → 后20步 {pre["loss_last"]:.6f}，自监督验证损失 {pre["self_supervised_validation_loss"]:.6f}。',
        '',f'F1：{fine["steps"]} 步完整监督训练轮；损失 {fine["loss_first"]:.6f} → {fine["loss_last"]:.6f}；验证日均 IC={v["ic"]:.6f}，HAC6 SE={v["se"]:.6f}。',
        '',f'日内打乱训练标签阴性对照：IC={n["ic"]:.6f}，2×SE={2*n["se"]:.6f}，通过={neg["negative_control_pass"]}。只报告验证集。',
        '', '## 用实测更新的预算','',
        '下表是从本机吞吐、1M 两分支预训练短程和完整 F1 轮推算的预算，不把投影写成已跑完的网格。10M 预训练通过两档 F2 吞吐比投影；F2 验证速度按训练速度3倍近似。50M/A100 未实测，保留原设计的8–9小时情景，不据此承诺 CU。','',
        '| 项目 | 1M 小时 | 10M 小时 |','|---|---:|---:|']
    speeds={s:next(r['samples_per_second'] for r in throughput if r['size']==s and r['read']=='repeat_pass') for s in ['1M','10M']}
    p_epoch=pre['seconds']/pre['day_samples']*pre['fit_days']
    f1_epoch=v['train_seconds']+v['validation_seconds']
    budgets={}
    for s in speeds:
        ratio=speeds['1M']/speeds[s]
        p=p_epoch*ratio
        f2=(490496+1196923/3)/speeds[s]
        f1=f1_epoch*ratio
        budgets[s]=dict(pretrain_epoch_hours=p/3600,pretrain_grid_hours=p*5.25/3600,
            F2_grid_hours=f2*24/3600,F1_grid_hours=(f1*24+cache['seconds']*3*ratio)/3600)
    for title,key in [('预训练1轮100%','pretrain_epoch_hours'),('预训练3轮×25/50/100%','pretrain_grid_hours'),('F2三比例各8轮含验证','F2_grid_hours'),('F1三比例各8轮含缓存/验证','F1_grid_hours')]:
        lines.append(f'| {title} | {budgets["1M"][key]:.3f} | {budgets["10M"][key]:.3f} |')
    write_json(CODE/'budget.json',budgets)
    lines += ['', '## 偏差与复核事项','',
        '- 冷热测试使用首次读取与相同键重复读取。没有清除 Windows 系统页缓存，因此首次读取是冷启动代理，不能声称严格物理冷读。',
        '- 测试候选覆盖通过索引与窗口可构造性验证；遵守任务限制，没有对测试行实际运行预测。这一项需架构师确认是否接受为 A–D 验收。',
        '- ADV20 来自面板过去20个观察股票日，缺失市场日不插值；前收仅在前一市场交易日连续时有效。因子是事后快照，不能声称 PIT 修订风险已经解决。',
        '- log ADV20 使用日向量中的显式线性嵌入，保持17个日内token；元信息含可用性和因子变化标记，不额外加入日内注意力token。',
        '- 全量 ETL 优化期间数次主动中断，启用解除映射、按文件单次 Arrow 流式扫描及百万行合批；已完成月份的审计保留，从未完成月份续跑，没有删除文件。初期进程峰值工作集约14.7 GiB，后续流式进程另行监测。',
        '- 会话中断恢复：2020–2023 已提交的4,461,431行通过逆变换OHLC/金额、有限值、掩码及源哈希复核；未提交的3,610,110行清零后从源文件重做。保留数据SHA-256见 recovery_evidence.json。后续流水线使用独立后台进程，stdout/stderr写文件，重任务串行。',
        '- 预训练为100%股票覆盖的短程，不是完成3轮；3轮完整遍历仅为待审核的阶段E命令。',
        '', '## 下一步阶段 E 命令（未执行）','',
        '```powershell',
        "foreach ($size in @('1M','10M')) {",
        '  foreach ($coverage in @(0.25,0.5,1.0)) {',
        '    $pre = "research_reframe/l4/runs/E_${size}_${coverage}_pretrain"',
        '    .\\.venv\\Scripts\\python.exe -X utf8 -m research_reframe.l4.pilot pretrain-job --size $size --coverage $coverage --out $pre',
        "    foreach ($mode in @('F1','F2')) {",
        '      .\\.venv\\Scripts\\python.exe -X utf8 -m research_reframe.l4.pilot grid-job --size $size --coverage $coverage --mode $mode --pretrained "$pre/pretrain_best.pt" --epochs 8 --out "research_reframe/l4/runs/E_${size}_${coverage}_${mode}"',
        '    }','  }',
        '  .\\.venv\\Scripts\\python.exe -X utf8 -m research_reframe.l4.pilot grid-job --size $size --mode F0 --epochs 8 --out "research_reframe/l4/runs/E_${size}_F0"','}',
        '```','', 'Drive 队列：`colab/runner.ipynb`、`colab/queue_tool.py`、`colab/README.md`。默认根目录 G:\\我的云端硬盘\\quant_l4，enqueue/status/claim/collect 已在该挂载路径实测，测试任务文件已清理，见 drive_queue_evidence.json。本地工具无网络调用，未连接 Colab。',
        '', '停止点：阶段 D 与队列代码交付，等待架构师复核；未开始 E。']
    (CODE/'IMPLEMENTATION_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('Report written:',CODE/'IMPLEMENTATION_REPORT.md')

if __name__=='__main__': main()
