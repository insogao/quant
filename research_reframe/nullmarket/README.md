# 合成市场阴性对照

`generate(MarketConfig(...))` 仅用 NumPy/Polars 在 CPU 生成数据，绝不加载真实行情。返回 `(panel, audit)`。panel 与现有 `data/panel.parquet` 的 **56 个字段及 Arrow 类型一致**；核对仅使用原面板 schema 元数据，没有读取数据行。复用 `dataset.add_features/add_labels`，使标签持有期、停牌连续性检查、size_group、day_id、label_end 与现有流程一致。audit 是测试 oracle，含制度边界和注入真值，禁止作为模型特征。

```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:POLARS_MAX_THREADS='1'
.venv\Scripts\python.exe -X utf8 -m research_reframe.nullmarket.generator research_reframe/nullmarket/output/null_panel.parquet --days 700 --stocks 96
# 正向对照（单独文件，已存在的文件会拒绝覆盖）
.venv\Scripts\python.exe -X utf8 -m research_reframe.nullmarket.generator research_reframe/nullmarket/output/signal_panel.parquet --days 700 --stocks 96 --signal-strength 0.0015
```

默认仅252日×96股，上限40万股票日（最多2000日、512股），不自动落盘 oracle，不创建多种子大型批次。日期为周一至周五的合成交易日，不是中国节假日日历。生产研究如需多年样本应明确选定合成交易日切分，不能将日期误认为真实开市日。

## 构造与保证

价格在整数分上生成。主板±10%、科创±20%、北交所±30%，创业板在2020-08-24前±10%、之后±20%，限价按分四舍五入。新股无涨跌幅限制期、ST、除权及退市未模拟。封板为收盘到边界，开板为盘中触及后离开，一字板 OHLC 相等。停牌整行缺失，库存保留最后价格，标签跨停牌自动失效。`can_sell` 明确禁止同交易日卖出，V2 接入时仍由交易引擎执行库存 T+1 约束；单纯输出日频表不能强迫任意外部回测器守规。

共同对称因子冲击带来截面相关，静态规模暴露与流动性差异、成交额和绝对收益相关；波动递推使用过去平方冲击形成波动聚集。所有非事件价格增量的幅度由历史决定，符号为新鲜对称随机量；使用对称可行区间，避免边界截断造成条件漂移。封板/开板/一字板事件独立选择且涨跌对称。开板事件从昨收开盘、盘中触板、收在昨收，不用“已知涨停开盘再确定回落”引入日频可预测收益。

当 signal_strength=style_premium=0 时，未来有符号持有收益的条件均值为零；预测分母时点以后的价格是鞅。有限样本 IC 和策略收益不会精确等于零，必须用事先固定的种子组、容差和多重检验规则判断，不能要求每次回测零收益。有交易成本时预期净收益往往为负。可预测波动率、流动性和风险不是 alpha，也不意味着 `future_vol5`、`next_mdd`、`next_mup` 或符号反转概率完全不可预测；零保证针对未来残差收益的条件均值，不是所有分布统计量相互独立。

注入模式令 `min_skew[T]` 为±1，在下一交易日通过符号概率偏置注入指定的条件期望日内收益。禁用停牌和限价事件时，hold_resid1 对该特征的回归系数约为 signal_strength（截面去均值和随机分母有有限样本误差）。开启限价事件时平均注入衰减约为 1-limit_event_rate，停牌会进一步影响可用配对；oracle 的 conditional_intra_mean 给出逐行基准。`style_premium` 可设静态规模溢价；开启后是带风险溢价的市场，不能再要求原流程的简单截面去均值标签完全无收益，应按预注册风格暴露中和。精确阴性对照使用两个参数均为零。

## 接入 V2 决策引擎（说明，未执行）

```python
from research_reframe.nullmarket import generate, MarketConfig
from research_reframe.decision_v2 import run_ledger, Policy
panel, audit = generate(MarketConfig(days=700, stocks=96))
# 通过现有预测层取得仅包含样本外 date/symbol/prediction 的 pred。
# 不得把 hold_resid*、label_end 或 audit 合并入特征。
daily, trades, stats = run_ledger(panel, pred, Policy(n=20, h=1), record=True)
```

保留买卖阻塞、T+1、费用和缺失处理。遵守项目最新 tick 成本口径，调用项目已有校正成本实现；本生成器不修改现有 decision_v2 的费用函数。检验资产恒等式、可成交收益、固定种子上的净收益区间，再以信号模式确认流程能找到正向收益。这里不实际执行策略或 L4。

## 接入 L3（说明，未执行）

`ranking_v2.run` 内部硬编码 `OUT/data/panel.parquet` 和结果路径，不能直接传入 panel。**不要覆盖生产 panel**。建立单独运行目录或临时在进程中重定向 `ranking_v2.OUT` 到隔离目录，创建其 `data/`、`research_log/`，将合成 panel 写作隔离目录 `data/panel.parquet`，并配置年份切分。`split_masks` 需要完整的训练/验证/测试年份；默认252日不够，用显式的700–1000日样本或单独合成切分。原代码内部训练 n_jobs=6，与当前低资源条件不符，未来执行时须在隔离副本中降为1，确认内存预算后再运行。

更轻量的接口是把内存 panel 交给 `dataset.add_filters`，按 `CLASSIC+FILTERS` 构造矩阵，复用原流程的 purging、训练中位数填补及样本外预测步骤；用 `ranking_v2.daily_ic` 评分。必须保持原模型的参数选择和报告规则，阴性与注入模式共用同一流程。L4 需要分钟张量，本工具只提供日频 schema；不能伪称日频表能原样接入 L4 编码器，需要另行建立并冻结分钟级适配器。本次未运行 L3、V2 策略或 L4。
