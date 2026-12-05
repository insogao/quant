# 第 1 轮独立评审任务书：L4 代码与框架（2026-11-30）

你是独立评审人，只读不改。另有一位评审人做同样的任务，**不要打开 `research_reframe\l4_design\reviews\` 下除本任务书以外的任何文件。**

## 背景
- 项目：A 股量化研究。L4 是用全 A 股 1 分钟原始序列训练两级 Transformer：日内编码器 + 跨日编码器，先自监督预训练，再微调。基准是 LightGBM 加人工多尺度特征的 L3Rank。
- 硬件与环境：Windows 11，RTX 4060 Laptop 8GB，32 核 CPU，32GB 内存（当前已占用约 80%），NVMe SSD。venv 为 `D:\quant\.venv`（Python 3.13、torch 2.11+cu128、polars 2.2）。**不能用 WSL，不能做系统级安装。**
- 设计依据：
  - `D:\quant\research_reframe\l4_design\L4_DESIGN_REVIEW.md`（定稿 v1 协议）；
  - `L4_DESIGN_codex.md`、`L4_DESIGN_claude.md`（细节参考）。
- 实现：`D:\quant\research_reframe\l4\`，包括：
  - `etl.py`、`stream_etl.py`、`store.py`、`common.py`；
  - `model.py`、`pilot.py`、`loading.py`、`fast_inference.py`、`checkpoint.py`；
  - `grid_E.py`、`grid_report.py`；
  - `colab/`、`tests/`；
  - `IMPLEMENTATION_REPORT.md`。
  - 加固中的新代码在 `l4\engineering_v2\`。
- 实测数据：
  - 加固前的 profiler 结果：`l4\engineering_v2\results\before\{1M,10M}\*\result.json`，以及同目录下的 `operators.txt`；
  - 早期网格日志：`l4\runs\grid_E\`。
- 已知现象：
  - grid_E 运行时 GPU 利用率约 30%。
  - F2 每轮训练 272 秒、验证 452 秒，验证每个样本都重新读 20 日窗口，约 194GB 重复读取。
  - 10M 的 F2 训练中，optimizer 阶段约占每步 42%（3.38s/8.1s，microbatch=32，等效批 1024）。
  - 1M 各环节 GPU 利用率 37–70%。

**注意：** 另一个实现代理正在修改 `l4\` 和 `l4\engineering_v2\` 的代码。请在报告开头写明你审阅的主要文件及其修改时间；以架构和设计问题为主，不要只抠可能马上被改掉的细节。

## 评审范围（每一项都要覆盖）
1. **重复造轮子 / 成熟组件。** 逐项判断数据存储与加载、训练循环、断点、性能分析、试验登记与日志、配置管理、任务队列与 Colab runner，是否应改用成熟方案。每项说明：替代方案是什么（库名和版本，必须在 Windows 原生 + pip 可用）、收益、风险、迁移成本。也要指出哪些部分是研究协议特有、必须自写的。
2. **效率。** 结合 profiler 数据，找出瓶颈和根因。例如：optimizer 占 42% 是否意味着每个 microbatch 都调用了 step，或者没有用 fused/foreach；小模型受 kernel 启动开销限制；验证存在重复读取；float32 存储；主机到 GPU 的传输。给出具体修复办法和预期提速；凡涉及 torch.compile/triton 的方案，都要说明 Windows 可用性。
3. **正确性与泄漏风险。** 抽查以下环节在代码中是否和协议一致，指出具体的文件和行号：
   - 切分、purge 和 embargo；
   - 归一化只拟合训练期；
   - ADV20 不含 T 日；
   - 复权参考价；
   - 抽样：偶数日、每日 1,024 只、哈希方式；
   - 标签对齐；
   - mask 与缺失处理；
   - 预训练语料边界；
   - 断点续跑。
4. **模型与框架设计是否合理。** 评估以下方面，以及有没有更成熟、更有文献依据的做法（引用必须是真实、可核查的 arXiv 或期刊链接）：
   - 两级结构；
   - 15 分钟 patch；
   - 掩码重建 + 跨日整日遮挡两个预训练目标；
   - F0/F1/F2 三种微调方式；
   - 4 个消融；
   - 存储布局 [N,17,120] float32。
5. **结论与建议，按优先级排序。** 每条写明：问题、证据（文件:行号或实测数字）、建议、预期收益、风险、工作量；并分成"重跑 1M 网格之前必须做""可以以后做""不建议做"三类。

## 约束
- 只读。不修改、不删除任何文件。不运行训练，不使用 GPU，不启动长进程。
- 可以运行很小的、只用 CPU 的检查脚本：单次少于 2 分钟，内存少于 2GB，用 `D:\quant\.venv\Scripts\python.exe -X utf8 -I`，脚本放在你自己的临时目录。
- 不读取任何测试集的预测或指标。
- 引用文献只写你确认存在的。

## 输出
中文报告，写到任务开头指定的文件路径。完成后在回复里给出文件路径和 10 条以内的要点摘要。
