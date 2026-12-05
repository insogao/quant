# L4 v1 工程实现

协议优先级：`../l4_design/L4_DESIGN_REVIEW.md` 定稿 v1。只复用现有模块，不修改基线实现。阶段 D 不提供测试集评分入口。

文件职责：freeze.py 冻结键与基线哈希；etl.py 小样本/月度加工；stream_etl.py 全量单次扫描；store.py 数据读取和训练归一化；model.py 两级模型；checkpoint.py 原子断点；pilot.py 工程先导和待审核网格入口；audit.py 工程验收；report.py 汇报；colab/ 为离线文件队列。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m research_reframe.l4.freeze
.\.venv\Scripts\python.exe -X utf8 -m research_reframe.l4.etl --dest research_reframe/data/l4/sample --months 2020-12 2021-01
.\.venv\Scripts\python.exe -X utf8 -m research_reframe.l4.etl
# 已分配但未完成的全量存储，可在停止旧进程后改用单次扫描恢复
.\.venv\Scripts\python.exe -X utf8 -m research_reframe.l4.stream_etl
.\.venv\Scripts\python.exe -X utf8 -m research_reframe.l4.audit
.\.venv\Scripts\python.exe -X utf8 -m research_reframe.l4.pilot throughput --out research_reframe/l4/runs/throughput
.\.venv\Scripts\python.exe -X utf8 -m research_reframe.l4.pilot train --out research_reframe/l4/runs/pilot_1m --steps 200
.\.venv\Scripts\python.exe -X utf8 -m pytest research_reframe/l4/tests research_reframe/tests -q
.\.venv\Scripts\python.exe -X utf8 -m research_reframe.l4.report
```

新产物使用独占创建；冻结、样本和最终报告应使用新路径或保留已验收结果，不可盲目重跑覆盖。stream_etl.py 只恢复未提交月度审计的范围；先决条件是存在完整长度的 tokens.f32、masks.u8 和匹配的 index.parquet。绝不能同时运行两个写入进程。已完成最终 manifest 后会拒绝恢复。

内存设置：DuckDB 3GB、4线程、spill 在 `data/l4/store/spill`；Arrow 合批上限约100万行加一个源 record batch，按批释放。进程预算16GiB，磁盘预留20GiB；预算失败即停止，不删文件腾空间。

预训练的25/50/100%是股票SHA-256嵌套覆盖率，监督行保持L3固定哈希样本。默认短程100%覆盖仅确认工程可行，完整3轮通过明确的 grid-job 入口执行，当前任务停止在D。

首次/重复吞吐读数并非严格清除系统缓存后的物理冷/热读；应保留这一限制。测试候选只审计键与窗口可构造性，不运行测试预测或读取测试标签。
