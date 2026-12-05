# 一次性封存守门器

`gatekeeper.py` 是新增的合作式唯一解封入口；导入、检查协议、测试都不会自动读取封存行情。原有代码未修改，因此本交付无法阻止其他 Python 程序绕过函数直接读取文件。需要强制隔离时，应由管理员把封存目录 ACL 设为仅独立守门账户可读。不能把本函数宣称为操作系统沙箱。

其他加载器应在读取请求时调用 `forbid_holdout(requested_dates)`，加载后再对返回日期调用一次。日期 ≥2026-10-01 或无法解析都会拒绝；混合文件必须使用 parquet 谓词下推选择早期行，不能先全量加载再过滤。代码不能在不检查内容的情况下替调用者证明一个无分区文件完全不含封存日期。

## 冻结协议

支持两种固定评分规则，不执行任意 Python 回调、不训练模型。`pooled-v1` 接受预先登记哈希的 parquet 评分表，含日期、数值预测、数值标签，概率列可选，在全部封存行上计算 pooled IC/RankIC/MSE/校准指标。不能把 pooled IC 当作逐日 IC 均值或收益显著性。

`daily-close-v1` 可读取清单中已有的原始分钟或日频 parquet：按上海交易日和股票取最后一条 close，构造 T 收盘至 T+h 收盘收益，按 date/symbol 与冻结预测表一对一匹配，随后计算同样的 pooled 指标。协议另需 `symbol_column`、`price_column`、`prediction_file`、`prediction_sha256`，`config.horizon` 为1–20；日频输入用 `date_column`，分钟输入用 `timestamp_column` 和 `timestamp_unit`（ms/us/ns/s，UTC epoch，转换到上海日期）。预测表列为 date/symbol/预测列及可选概率列，且必须全部属于封存期、标签完整成熟，所选股票必须覆盖完整交易日序列。required_days 指预测表信号日数量，输入行情须额外含 h 日结算尾部。重复股票/时间戳直接拒绝；不能同时选重叠的 supplement 和 daily_capture 源。冻结预测表哈希会随协议一起冻结，读取时再次核对；不允许解封后生成预测。本实现 close-to-close 只用于预测层确认，不是 T+1 可成交收益，也未做公司行动/风格中和；需要这些口径时必须先新增、测试并重新冻结评分器。

JSON 协议示例（占位值必须在真正冻结时填写，不要运行本示例解封）：

```json
{
  "protocol_id": "my-confirmation-v1",
  "frozen": true,
  "code_sha256": "gatekeeper.py 文件的 SHA-256",
  "config": {"model_id": "frozen-model-v1", "model_code_sha256": "冻结模型代码哈希"},
  "scoring_rule": "pooled-v1",
  "stopping_rule": "one batch",
  "required_days": 30,
  "files": ["path/to/registered_scoring_table.parquet"],
  "metrics": ["ic", "rank_ic", "mse", "calibration_bias"],
  "date_column": "date",
  "prediction_column": "prediction",
  "truth_column": "truth"
}
```

协议文件冻结后，在 `research_reframe/research_log/attempts.jsonl` **追加**一行，字段必须包含 `protocol_id`、`protocol_file`（解析后的绝对路径）、`protocol_sha256`（协议文件原始字节 SHA-256）、`status:"frozen"`。同一协议必须恰有一条匹配的冻结登记。架构师书面冻结授权属于上游职责，本工具不替代授权。可用 `trial_family:"infra"` 区分基础设施登记。

获准正式解封时，从项目根目录执行：

```powershell
.venv\Scripts\python.exe -X utf8 -m research_reframe.holdout.gatekeeper C:\absolute\frozen_protocol.json
```

脚本验证登记、协议及评分器哈希、白名单字段、清单条目，然后先 fsync 一条 `reserved` 访问记录，再打开数据文件。按清单校验 SHA-256，校验与解码使用同一打开句柄，过滤日期≥2026-10-01，检查所需天数，只输出声明的指标。结果写入 `research_reframe/ledger/holdout_access/results.jsonl`，访问记录在同目录 `access.jsonl`，两者均为哈希链。保留协议 ID 和文件哈希双重一次性检查。校验失败、打分失败和进程崩溃均消耗资格；不得删日志重试。排他锁覆盖整个流程。

清单来自本目录 `*_sha256.txt`，路径相对 D:\quant。没有登记的新增数据拒绝访问。预算为总压缩输入≤128MiB、parquet元数据声明的总解压大小≤256MiB、总行数≤100万，单线程解码；超限会拒绝，须另行审查批处理实现。库函数 root/attempts/manifest_dir/ledger_dir 参数仅供合成夹具隔离；生产只能使用默认受控位置。

封存期仅约两个月、约316只正股及转债，主要用于预测层确认；本工具输出不构成收益层有统计功效的证据。
