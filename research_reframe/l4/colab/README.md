# Drive 本地队列

本机默认队列根目录为 `G:\我的云端硬盘\quant_l4`，对应 Colab `MyDrive/quant_l4`。`--root` 可覆盖默认值。已通过该挂载路径进行 enqueue/status/claim/collect 实测，测试任务已移除，证据在 `../drive_queue_evidence.json`。Drive 桌面客户端使用流式挂载及其自身缓存；脚本不操作 `D:\GoogleDriveCache`。

本地工具只操作文件，不访问网络，也不安装软件。尚未连接或运行 Colab。

准备 Drive 目录 `MyDrive/quant_l4/{queue,ckpt,results,workspace}`，把项目代码、只读依赖模块与派生训练/验证数据放到 workspace。Colab Python 环境须已具备 torch、numpy、polars、duckdb、scipy、sklearn、lightgbm、pyarrow，并选用支持 BF16 的 CUDA GPU（如 A100/L4）；笔记本不自动安装，也不静默切换精度。不要上传测试标签或测试预测。

任务 JSON 示例（路径可通过桌面版同步，也可手工上传）

```json
{"job":"pilot_1m","argv":["-m","research_reframe.l4.pilot","train","--out","{ckpt}","--steps","200"]}
```

```powershell
.\.venv\Scripts\python.exe -X utf8 -m research_reframe.l4.colab.queue_tool --root D:\Drive\quant_l4 enqueue job.json
.\.venv\Scripts\python.exe -X utf8 -m research_reframe.l4.colab.queue_tool --root D:\Drive\quant_l4 status
.\.venv\Scripts\python.exe -X utf8 -m research_reframe.l4.colab.queue_tool --root D:\Drive\quant_l4 collect --dest D:\quant\research_reframe\l4\collected
```

领取使用 pending → running 原子改名。Drive FUSE/桌面同步跨机器不保证分布式原子性，因此同一队列同时只启动一个 runtime。运行日志与最终状态在 results，训练 last/best 和报告在 ckpt；last 每 20 分钟原子替换，包含模型、优化器、调度器、全部 RNG 和采样游标。中断后确认旧 runtime 已停止，再手动把 running 改名 pending；保留原 ckpt 路径即可恢复。失败任务不自动重复，修复原因后手动重新排队。

队列耗尽后笔记本自动断开 runtime。整个队列 worker 只执行任务指定的 argv，不自行开始阶段 E；目前提供的是阶段 D 入口。不要把任意来源的任务 JSON 放入队列。
