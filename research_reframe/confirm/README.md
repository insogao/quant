# 确认管线交付

目前只完成复现、合成测试与冻结；没有运行确认检验，没有读取真实2011–2019股票行情或封存行情。不要为了检查程序而运行确认入口。

数据准备好之后，在 D:\quant 执行一次

```powershell
& D:\quant\.venv\Scripts\python.exe -B -X utf8 -m research_reframe.confirm.run --sample historical
```

入口会生成锁文件 historical.lock、输入哈希、完整性摘要、日频面板、结果JSON和 ideas/CONFIRM_RESULTS.md。锁即使运行失败也保留，无覆盖或重试选项。新增产物限制1.8GiB、RSS守门3.7GiB；定时守门不是操作系统硬配额。真实历史大样本还未运行，其峰值不能用复现峰值代替。

用户应提供 qdc_daily/2011.parquet … 2019.parquet，按年一个，含当年退市/终止上市股票。字段

| 字段 | 约定 |
|---|---|
| ts | Unix毫秒；UTC→Asia/Shanghai→日期；不能给秒或本地时间数字 |
| symbol | 600000.XSHG / 000001.XSHE；全市场，不能只给现存股 |
| open/high/low/close | 正数、不复权，元 |
| volume | 股，非负 |
| amount | 元，非负 |
| source | 来源字符串 |

同一(symbol,北京时间日期)只能一行，不补停牌行。完整性会检查每年至少200个市场交易日、价格有效性、重复、日期界限，并输出逐日覆盖/无成交数；这些检查不能单凭数据本身证明供应商没有漏掉退市股。复权因子文件仍应位于 复权因子/all.parquet，字段 symbol、d（生效日期）、hfq_factor，按生效日期asof沿用。转债数据和映射复用 cb_quant_db 原路径。

日内字段全缺失，不拟造bars和分钟特征。S4-O无已冻结的纯日频基线，历史记无法确认。S5主检验是系统性相对特异性的改善，不能将其显著误写为绝对盈利。科创板在2019年下半年已经存在，具体制度和适配差异见预登记。

封存样本只有 sealed_interface.py 的拒绝式接口。它现在不能运行确认；须由独立守门脚本接入并冻结完整输入/模型/样本期后才能解封，且当前约316股的捕获集不足以代替全A同伴总体。

复现命令（只读已看数据，各输出目标必须不存在）

```powershell
& D:\quant\.venv\Scripts\python.exe -B -X utf8 -m research_reframe.confirm.replay cb --output <新JSON路径>
& D:\quant\.venv\Scripts\python.exe -B -X utf8 -m research_reframe.confirm.replay s4 --output <新JSON路径>
& D:\quant\.venv\Scripts\python.exe -B -X utf8 -m pytest research_reframe/confirm/test_confirm.py -q -p no:cacheprovider
```

CB复现从原已合格的bond_stock_days连接面板重新选信号、重算交易成本，S5重算残差与同伴（信号代码通过AST精确复用），重取3日退出。S4重算U、完整重放对照与K20 carry账本。没有将原汇总数字抄作复现值；原CSV仅用作断言目标。它验证核心信号/成本/统计与账本，不代表对真实日线供应商数据的全链路比对；日线建板仅完成合成端到端测试。
