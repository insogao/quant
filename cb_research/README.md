# 可转债研究：第 0–3 阶段

固定窗口 **2020-01-02—2026-09-30**，当前包括第 3 阶段 A/B/C/D、新式双低与两项想法，完成后停止。不开发第 4 阶段，不做外部数据补采。所有原始数据只读。

## 复现

在 `/Users/jiangao/work/quant` 下运行，建议 Python 3.12：

```sh
python3 -m venv cb_research/.venv
cb_research/.venv/bin/python -m pip install -r cb_research/requirements.txt
cb_research/.venv/bin/python -m pytest cb_research/tests -q
cb_research/.venv/bin/python -m cb_research.run --stage all
```

当前工作环境已建立 `.venv`，可直接使用后两条命令。分开执行：

```sh
cb_research/.venv/bin/python -m cb_research.run --stage panel
cb_research/.venv/bin/python -m cb_research.run --stage backtest
cb_research/.venv/bin/python -m cb_research.render_reports   # 只按最新批次重渲染报告，不新增回测
```

每次回测都会追加尝试日志并生成独立批次，不覆盖以往批次；操作记录与策略选择数分别统计，同配置重跑不增加DSR选择N。源数据发生变化后，必须先重建 panel；面板阶段记录所有实际输入文件的 SHA256。`--stage backtest` 在已有派生文件上运行，不会自动补采或补字段。不得把新数据和旧面板混用。

## 交付

- `reports/STAGE0_COVERAGE.md`：逐月、分段、退出、价格/发行规模/评级及映射缺失。
- `reports/ENGINE_SELF_CHECK.md`：三个实跑数值自检、独立 10 债账本与成交假设。
- `reports/STAGE1_BASELINE.md`：等权、000832、双低 4 版、质量/成本/容量等敏感性（已按修订 01 主模型重新生成）。
- `reports/STAGE1_REVISION_01.md`：修订 01（成本模型、未成交分解与顺延、陈旧估值）的诊断、修正与前后对比；`output/revision01_*.csv`、`output/cost_calibration.csv`、`output/p0_01_exit_date_suspects.csv`。
- `DATA_REQUESTS.md`：交给数据 session 的明确缺口。
- `output/metrics.csv`、`annual_metrics.csv`、`stress_2024.csv`：机器可读指标。
- `output/panel.parquet`：保留缺失行和质量标记的研究面板。
- `output/input_manifest.json`：输入 SHA256 版本。
- `output/runs/<batch>/`：所有净值、主版本交易/持仓、报告副本与源码快照；派生产物哈希见批次 `derived_manifest.json`。
- `research_log/attempts.jsonl`：运行前 started，结束 completed/failed；含配置、角色、随机种子、输入/代码/产物哈希。诊断实验明确标成不可投资。
- `research_log/METHODOLOGY_NOTES.md`：包括失败自检和修正理由。

## 口径和边界

`amount` 保持源值。新浪日线的大量成交额缺失；`amount_capacity_lower_bound=volume*10*low` 是以日最低价构造的保守容量下界，成立依赖成交量确为手及日低价正确，未经过独立成交量源确认。主表使用这个模型，严格观测额版本同时列出。不能据主表宣称真实容量已验收。

`rating`、`issue_scale` 是静态描述字段，不作为历史可知评级或余额；`rating_asof`、`remaining_balance` 及触发进度/公告状态缺失留 NULL。小余额过滤有引擎参数，但主回测明确不应用，未知不能假装已知足够大。

`last_tradable_endpoint` 仅是窗口内最后观测行情日的**候选端点**（历史命名保留），不等于核实的最后交易日，不参与交易信号或提前清算。引擎若有独立核实的 `last_trading_date` 才可按它执行；本次没有，采用条款端点结算，缺价持仓持续按最后已知价格标记。当前未满足真实强赎/到期/违约结算的完整验收。

定期付息、历史评级/余额、可靠公告时间、赎回登记/付款日和兑付价缺失。收益为不复权价格路径的条件模拟，无现金利息、连续张数；交易成本、质量开关、容量及数据缺口会改变结论。000832 是本地已有单一来源，未独立核实。

原 478 条溢价率不一致记录全部发生于 2016—2018 年，固定窗口内为 0；1,172 条平价不一致在本窗口按标记处理。候选公告和推算转股价从未进入信号。

## 修订 01 引擎开关（`engine/core.py: Spec`）

主结果默认值：`cost_model='spread'`（半价差+平方根冲击；`'abs_median'` 为旧模型 stress）、`impact_k=1.0`、`spread_mult=1.0`、`carry_days=0`（放弃；>0 为顺延 N 日）、`buy_scaling='pro_rata'`（旧为 `'code_order'`）、`size_on_tradable=True`（T 日无行情持仓不下单且不计入定目标净值）、`stale_rule='mark'`（冻结至条款端点；`'presumed_exit'`/`'haircut_exit'` 配合 `stale_days`、`stale_haircut` 为敏感性）。成本参数由 `costs.py` 计算。


## 第 2 阶段：收益归因、版本对比与增量接入

一条命令重新构建冻结面板、覆盖率、全部第 1 阶段实验/报告及第 2 阶段归因：

```sh
cb_research/.venv/bin/python -m cb_research.run --stage all
```

仅在已冻结且与最近第 1 阶段批次一致的面板上重跑归因：

```sh
cb_research/.venv/bin/python -m cb_research.run --stage attribution
cb_research/.venv/bin/python -m pytest cb_research/tests -q
```

`reports/STAGE2_ATTRIBUTION.md` 按七节规格输出，先写偏差；`output/latest_attribution.json` 指向独立批次。批次包含两种 delta 的债券日分解、组合日账本、S1/S2/S3 及自然半年归因、五种风格因子与 HAC 回归、S2 全券贡献及各策略前 20 名、利率/成本/冻结敏感性、数据/代码/产物哈希和源码。逐日五项之和必须等于净收益，否则运行失败。累计贡献使用净值链接，不冒充年化贡献。

用两个批次号、绝对目录或唯一输入版本 SHA 前缀比较：

```sh
cb_research/.venv/bin/python -m cb_research.compare OLD_BATCH NEW_BATCH --output cb_research/output/version_comparison.csv
```

输出每策略各段年化、最大回撤、归因有符号和绝对占比的旧值/新值/差。输入版本若对应多个批次会要求明确批次，不静默挑一个；旧第 1 阶段批次没有归因时该项留空。自比较差值为零。基于已保存账本计算，不会把当前数据混进旧批次。

`panel/enrich.py` 是可选数据适配层，所有源只读并进入输入哈希清单：

- `eastmoney_valuation/*.parquet`：债底与未转股余额候选。USWAPTVOL 是面值 100 元单位，SYFE 是元，余额候选为 SYFE/1e8（亿元）。剩余比例 USWAPTRATE 与初始发行规模交叉核实，公开可知日期仍未知；不回填非空记录之前的历史。`remaining_balance_candidate` 与已核实 `remaining_balance` 分开。
- `stock_adjustment_factors/all.parquet`：`symbol,d,hfq_factor`；按生效日向后 as-of 合并，不复权价用于平价，复权价用于收益。无因子留缺失和标记。
- `exit_sources/verified_exit_facts.csv`：`bond_code,fact_type,fact_value,known_by_date`；仅 last_trading_date 且公开日期不晚于末日时驱动末日清算；不把计划兑付或其他候选当实际现金。
- `exit_sources/neeq/*.parquet`：独立三板代码 OHLC + amount_yuan；数值型字符串转数值、原始成交量单位未知则不生成容量下界。不自动把原交易所持仓转登记，不伪造缺失尾部。
- `exit_sources/eastmoney_daily/*.parquet` 或 `research_inputs/amount*.parquet`：标准 `bond_code,trading_date,amount_yuan`；只补缺失真实成交额，缺源则继续 `volume*10*low` 下界并标记。其他 schema 先在适配层显式转换。
- `research_inputs/bond_daily.parquet`：标准 `bond_code,trading_date,open,high,low,close,volume,amount,source`，新增行情保留原代码，优先保留现有主源重叠日。
- `research_inputs/balance_history.parquet`：`bond_code,known_by_date,remaining_balance`（亿元）；按公开日期 as-of 接入可靠历史余额，未知不填。新源放入以上标准输入即可，无需改引擎；缺源全部退回原逻辑并留标记。

主引擎默认 `Spec(balance_mode='verified',min_balance=0)` 不启用余额过滤；正阈值默认只使用已核实余额且排除未知。`Spec(min_balance=0.3,balance_mode='candidate')` 是明确使用来源候选的诊断开关，不能作为时点可交易事实。风格中的小规模是转债规模代理，不能说是正股小盘。

项目决定为用现有数据持续推进：未来补数据后重跑 `--stage all` 相当于扩大/修正样本，报告必须继续把剩余缺口放在结论最前。源码不抓任何外部数据、不写入 `cb_quant_db`。

## 第 3 阶段：溢价再分解、因子 A 与信用过滤 C

`--stage all` 顺序重建 panel、基准回测、归因及 A/C；已有同版本冻结基准可单独运行：

```sh
cb_research/.venv/bin/python -m cb_research.run --stage factors
```

- `reports/STAGE3_FACTOR_A.md`：机械/市场曲线/相对重估三项精确再分解；每日截面残差、5/20 日 IC/分组、Top20/50 周/月净组合及等权排名与双低合成的增量。
- `reports/STAGE3_FACTOR_C.md`：固定信用先验过滤；回撤、最差5%周收益、单券净损失贡献、五只重点退出券提前预警和误杀标签覆盖。
- `output/latest_stage3.json`：独立批次指针；批次含 factor_panel、曲线系数、逐券分解、全部净值/指标、IC/五分组、尾部、逐券损失、预警/结果审计、DSR、CSCV/PBO、源码及输入/派生产物哈希。
- `compare` 支持 A/C/合成策略及信用尾部、溢价三项指标；旧批次不存在的结果明确为 NA，不混入当前数据。

主 A 用至少滞后1个市场交易日的 SYFE/1e8 候选规模，公开时间未知仍是时点风险；不用规模、滞后20日以及含快照评级（明确前视、不可投资）为敏感性。主 C 不使用快照评级、债底、退出名称或结果标签；债底只做显式候选敏感性。五分组/IC 的 T+1 开盘至 T+h 收益在缺末价时冻结，不静默删除退出券；缺下一开盘的选券留现金。全部尝试在执行前登记；DSR 使用配置去重后日收益相关聚类的N_eff与簇间Sharpe方差，旧累计started只作对照。CSCV只在同一信号定义的TopN/频率参数网格内计算，高PBO不等于因子无效。正常兑付事实太少时，误杀率点估计为 NA，同时报告确证下界和未知数。

## 第3阶段方法修订与两项想法

`run --stage all` 现在顺序完成原阶段0—3及本次四份报告。已有匹配冻结基准与A/C时，可只运行：

```sh
cb_research/.venv/bin/python -m cb_research.run --stage revision
```

- `reports/STAGE3_METHODS_REVISION.md`：选择尝试分类与去重、相关聚类有效N、全部可投资版本重算DSR、同家族PBO，以及A/双低持券重合、双向超额回归、控制双低后的IC和逐券回撤归因。
- `reports/STAGE3_FACTOR_C_REVISION.md`：两硬条件轻剔除、风险券半权重留现金，对比原版、尾部/机会成本/换手和缺失标签。
- `reports/STAGE3_IDEA_MEDIAN_TIMING.md`：价格/转股溢价/纯债溢价中位数，固定110/125先验和只用过去的扩展分位数，叠加等权及dl50月度、现金0/2%、删2024低点和预热敏感性。
- `reports/STAGE3_IDEA_SECTOR_LAUNCH.md`：快照行业代理、3个先验动量/突破/放量定义、1/5/10/20日事件弹性与涨停可成交代理；只有固定跨状态证据门槛通过才产生可交易网格。

批次指针 `output/latest_revision.json`；逐次计数 `attempt_census.csv`、选择/簇收益矩阵、`revised_dsr.csv`、明确候选集合的`revised_pbo.csv`及所有日净值/账本均归档。行业额外源单列`revision_input_manifest.json`，原始数据始终只读。未产生可交易日净值的行业定义单列，不伪造收益来计算N_eff；提供额外3个独立试验的DSR压力情景。

`compare OLD NEW` 现在还包括ALL累计收益、有效DSR/N与C的年化代价/回撤改善；仅全期DSR附在ALL行，新旧缺指标明确留NA，自比较为零。每份新报告同时列000832、等权和dl50月度以及ALL/S1/S2/S3年化、全期MDD/夏普/累计收益。

比较命令同时写出 `<output_stem>_diagnostics.csv`，逐项比较同家族PBO、A条件IC/Jaccard、温度周期/删除窗口与行业事件表；旧批次缺项保留NA，不填零。


## 第3阶段完成：新式双低、A池内、B、D与汇总

`run --stage all` 现在顺序执行panel、backtest、attribution、factors、revision、extended，止于第3阶段；本次未开发第4阶段。已有匹配冻结的前三个研究批次可增量执行：

```sh
cb_research/.venv/bin/python -m cb_research.run --stage extended
cb_research/.venv/bin/python -m pytest cb_research/tests -q
```

- `STAGE3_NEW_DOUBLE_LOW.md`：来源PUREBONDOR百分数直接和/百分位排名和，Top20/50×周/月、C半仓及同覆盖传统对照，信用事件实际持仓权重/贡献；来源债底仍是PIT未认证候选。
- `STAGE3_A_IN_POOL.md`：先DL 2N再A N；保持原DL N并按A最优/最差三分之一1.5/0.5倾斜，预算归一。报告相对dl50月度配对日收益HAC增量t、CAGR差与相对净值回撤。
- `STAGE3_FACTOR_B.md`：个股20/60动量、5日反转、60波动、20日成交额对数代理换手率，按Delta×平价/债价映射；平价/Delta分档、partial IC控制DL/平价/弹性、五分组及DL池增强/过滤。
- `STAGE3_FACTOR_D.md`：T开盘股债跳空差，弹性/可交易池/溢价都用T−1；不按T开盘成交。T+1引擎与严格同日09:31—09:45 VWAP分开；缺分钟留现金、缺收盘或退出容量不足持有续记，观察样本与可交易模拟分离。前期T收盘和T+1开盘期限单列预测诊断。
- `STAGE3_SUMMARY.md`：九项研究结论、证据与第4阶段候选理由；不会创建或优化第4阶段组合。

`output/latest_extended.json` 指向新冻结批次，含全部报告、净值/账本、因子面板、b/d的IC/partial IC/五分组/逐日统计、`incremental_metrics.csv`、`new_dl_comparison.csv`、信用暴露、完整选择去重/簇矩阵、DSR/PBO和哈希/源码。D同日版DSR/PBO只用2024-07后样本，收益共同日历表之前留现金且明确不是该段有效性证据。

`compare OLD NEW` 及伴生diagnostics表自动包含这些新诊断；旧批次缺项保持NA，不造零。纯债来源、股票日线/复权源均已在核心input_manifest冻结，本研究不抓外部数据、不写cb_quant_db、不修改cb_intraday。新增P1-16/17/18与既有P1-03/07/08/09配合，不等待数据缺口。
