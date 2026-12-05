# 基础设施交付记录

2026-12-01，CPU、单线程数值库，无新安装依赖。

- 每日账本：`research_reframe/ledger/core.py`；说明见同目录 README.md。
- 封存守门器：`research_reframe/holdout/gatekeeper.py`；说明见 holdout/README.md。
- 合成市场：`research_reframe/nullmarket/generator.py`；说明见 nullmarket/README.md。
- 测试：`research_reframe/tests/test_validation_infra.py`。

最终测试 **17 passed，4.21s**。唯一警告为禁用 pytest cacheprovider 后，现有项目配置的 cache_dir 选项不识别，不影响测试。

测试命令（项目根目录）：

```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:POLARS_MAX_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
.venv\Scripts\python.exe -X utf8 -m pytest research_reframe/tests/test_validation_infra.py -q -p no:cacheprovider
```

同一测试运行使用 psutil 读取 Windows 进程资源统计，峰值工作集 424079360 字节（404.43 MiB），峰值私有提交 437379072 字节（417.12 MiB）。没有运行研究分析；合成数据只作为临时单元测试夹具，未保存大型面板。实际新源码、文档和测试总量小于 100 KiB。

验证包括哈希篡改、外部链头检测截断、残行和写锁冲突、重复写入、未成熟标签拒绝、同日精确符号配对、e 值公式和重叠窗口拒绝、冻结协议登记不匹配、封存哈希失败、失败也消耗资格、成功解封不可重复、仅输出声明指标、合成分钟数据 close-to-close 评分、日期守卫、价格边界/OHLC/一字板/停牌/T+1、固定种子可复现、零信号统计容差、注入强度恢复及创业板制度切换。

边界：链头需外部锚定，守卫需现有加载器主动调用，未修改原始加载器或系统 ACL；日频合成表不能直接输入 L4 分钟编码器。当前原始行情评分器仅支持固定 close-to-close 标签；不代表 T+1 可成交收益。既有文件未改动，仅向 attempts.jsonl 追加 trial_family=infra 的交付登记。未读取真实封存数据内容；读取过政策、哈希清单前几行和原 panel 的 schema 元数据。
