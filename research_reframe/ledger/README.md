# 每日预测账本

CPU 实现，导入不读取数据。运行位置为 `D:\quant`，解释器为 `.venv\Scripts\python.exe -X utf8`。不需要新增依赖。

```python
from research_reframe.ledger import PredictionLedger, file_sha256, paired_evidence
book = PredictionLedger('research_reframe/ledger/live')
book.register(
    model_id='challenger-v1',
    code_sha256=file_sha256('my_strategy.py'),
    config_sha256=file_sha256('frozen_config.json'),
    signal_date='2026-09-01', generated_at='2026-09-01T15:01:00+08:00',
    prediction_file='predictions_20260901.json',
    sessions=exchange_sessions, horizon=6)
# 标签成熟日结束之后；labels 是 symbol -> 已成熟收益。
book.score('challenger-v1', '2026-09-01', labels)
book.compare('challenger-v1', 'champion-v1', '2026-09-01', labels)
evidence = paired_evidence(book.pairs, 'challenger-v1', 'champion-v1')
```

预测文件为 JSON 数组，每行 `{"symbol":"600000.XSHG","prediction":0.001,"probability":0.55}`，probability 可省略，表示未来收益大于零的概率。模型、配置要采用冻结的完整版本哈希；多文件代码请先生成不可变归档再求哈希。交易日历必须排序去重，maturity 是 T 后第 horizon 个交易日，默认 T+6。生成时间必须带时区且不晚于信号日和当前时刻；不能通过参数伪造打分时钟。成熟日按 UTC 全日结束保守放行。调用者负责交易日历和标签真实性。

`predictions.jsonl`、`scores.jsonl`、`pairs.jsonl` 独立形成 SHA-256 链，每次写入先验证历史，单文件排他锁避免并发覆盖；重复模型/日期或重复配对会拒绝。文件 flush+fsync，异常残行拒绝后续追加。锁冲突立即报错；崩溃残留锁必须经人工核查后处理。所有输入符号必须恰好一致，禁止按模型分别筛选样本。分数包含 Pearson IC、RankIC、MSE、均值校准偏差；有概率时增加 Brier、概率偏差和十箱 ECE。常数预测 IC 为 null，不能进入配对 e 检验。标签本身和预测均记录哈希。

哈希链提供篡改检测，不是文件系统不可写权限。请将每次链头另存到受控的外部审计存储，并使用 `chain.read(expected_head=...)` 核验；没有外部锚时，完整重写并重算哈希或删掉尾部无法仅凭本文件检测。更改预测文件可被单独记录的 SHA-256 检出。

## 序贯检验

使用 bounded betting e-process，而非假设正态的 mSPRT。令每日配对差 d 为 challenger IC 减 champion IC，x=d/2∈[-1,1]。固定三种下注率 λ∈{0.1,0.25,0.5}，各自财富为 ∏(1+λx)，e 值取三者等权平均。实现用 log1p 和 log-sum-exp 避免溢出；超过浮点范围的 e_value 仅作饱和显示，应以 log_e 判断阈值。显著性 α 的拒绝界为 1/α，返回路径上曾经越界的状态。

依据 Ramdas, Grünwald, Vovk & Shafer (2023), *Game-Theoretic Statistics and Safe Anytime-Valid Inference*, Statistical Science 38(4), 576–601，[DOI:10.1214/23-STS894](https://doi.org/10.1214/23-STS894)。这里采用该文讨论的非负检验超鞅框架，公式为本工具固定的有界下注实现。

有效性要求预先固定冠军、挑战者、方向、指标、样本口径，并在零假设下满足 E[x_t | 已揭示历史]≤0；仅仅长期平均为零不够。程序保守拒绝标签窗口重叠的配对序列，应事先登记间隔大于 horizon 的取样日程，不能事后挑好日子。非重叠仍不能证明条件零均值。逐日配对账本可全部保留，正式 e 检验应使用单独目录中的预注册非重叠序列。多个挑战者需要事前分配 α；不能筛选赢家后仍宣称单次检验水平。尚未实现无效早停，应在冻结协议中事前声明并由调用方执行。
