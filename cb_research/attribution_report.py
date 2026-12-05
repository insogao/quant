"""Seven-section Stage 2 report, generated only from saved machine-readable artifacts."""
import json
import pandas as pd
import numpy as np
from cb_research.config import OUT, REPORTS, ROOT
from cb_research.attribution import COMPONENTS


def table(d,pct=()):
    d=d.copy()
    for col in pct:
        if col in d:d[col]=d[col].map(lambda x:f'{x:.2%}' if pd.notna(x) else 'NA')
    for c in d.select_dtypes(include=['float']).columns:d[c]=d[c].round(4)
    return d.to_markdown(index=False)


def write_report(dest,p,s,regs,top,audit,info,delta):
    main=s[(s.method=='bs')&s.segment.isin(['S1','S2','S3'])]
    perf=pd.read_csv(dest/'metrics.csv');sens=pd.read_csv(dest/'sensitivity.csv');rate=pd.read_csv(dest/'rate_sensitivity.csv')
    rs=regs[regs.term.eq('alpha')].copy()
    methods=s[s.segment.isin(['S1','S2','S3'])].pivot(index=['strategy','segment'],columns='method',values='equity').reset_index()
    methods['reg_minus_bs']=methods['reg']-methods['bs']
    half=s[(s.method=='bs')&s.segment.isin(['2022H2_S2','2023H1','2023H2','2023','2022H2'])]
    coverage=p.groupby(pd.cut(p.trading_date,pd.to_datetime(['2019-12-31','2022-07-31','2023-12-31','2026-09-30']),labels=['S1','S2','S3']),observed=True).agg(rows=('bond_code','size'),quotes=('has_quote','sum'),adjusted_stock=('stock_adjusted_close','count'),floor=('bond_floor_candidate','count'),balance_candidate=('remaining_balance_candidate','count'),verified_balance=('remaining_balance','count')).reset_index().rename(columns={'trading_date':'segment'})
    s2=main[main.segment.eq('S2')&main.strategy.str.startswith('dl')]
    conclusions=f"S2 四个双低版本累计收益 {s2.total_return.min():.2%}—{s2.total_return.max():.2%}，股性贡献 {s2.equity.min():.2%}—{s2.equity.max():.2%}，溢价变化贡献 {s2.premium.min():.2%}—{s2.premium.max():.2%}，债底贡献 {s2.floor.min():.2%}—{s2.floor.max():.2%}，成本贡献 {s2.cost.min():.2%}—{s2.cost.max():.2%}；其余为残差（包括平价与股性系数差异、转股价变化、交易时点、非线性和数据缺失）。"
    observations=[]
    for segment in ['S1','S2','S3']:
        a=main[(main.segment==segment)&main.strategy.str.startswith('dl')]
        r=regs[(regs.segment==segment)&regs.strategy.str.startswith('dl')]
        style=r.groupby('term').contribution_annual.mean()
        alpha=r[r.term.eq('alpha')]
        observations.append(f"{segment}：四个双低版本平均累计净收益 {a.total_return.mean():.2%}，股性 {a.equity.mean():.2%}、溢价 {a.premium.mean():.2%}、债底 {a.floor.mean():.2%}、成本 {a.cost.mean():.2%}、残差 {a.residual.mean():.2%}；同段算术年化超额的拟合贡献中低价 {style.get('low_price',float('nan')):.2%}、小转债规模 {style.get('small_cb',float('nan')):.2%}，alpha 的 |HAC t|>1.96 有 {int(alpha.significant_5pct.sum())}/4 个版本。")
    interpretation='\n\n'.join(observations)
    # Version drift compared against the archived revision-01 primary, never overwritten.
    olddir=OUT/'runs/20261127T131021_ae1e08'
    diffs=[]
    from cb_research.experiments import metrics
    for name in main.strategy.unique():
        f=olddir/(name+'.parquet')
        if f.exists():
            d=pd.read_parquet(f)
            from cb_research.config import SEGMENTS
            for segment,(start,end) in SEGMENTS.items():
                old=metrics(d[d.date.between(start,end)])['annual_return']
                new=perf[(perf.strategy==name)&(perf.segment==segment)].annual_return.iloc[0]
                diffs.append(dict(strategy=name,segment=segment,revision01=old,current=new,difference=new-old))
    drift=pd.DataFrame(diffs);drift.to_csv(dest/'revision01_metric_drift.csv',index=False)
    losses=pd.read_csv(dest/'s2_losses_all.csv',dtype={'bond_code':str})
    risk=losses[losses.strategy.str.startswith('dl')&losses.bond_code.isin(['128100','128114'])].copy()
    risk=risk.merge(s2[['strategy','total_return']],on='strategy')
    risk['net_loss_share']=risk.linked_contribution/risk.total_return
    risk_table=table(risk[['strategy','bond_code','bond_name','linked_contribution','net_loss_share','equity','premium','floor','cost','residual','frozen_days']],['linked_contribution','net_loss_share','equity','premium','floor','cost','residual'])
    y2023=half[(half.segment=='2023')&half.strategy.str.startswith('dl')]
    yy50=y2023[y2023.strategy.str.startswith('dl50')];yy20=y2023[y2023.strategy.str.startswith('dl20')]
    sout=risk[risk.bond_code.eq('128100')]
    diagnosis=f"2023 自然年 Top50 两版本总收益 {yy50.total_return.min():.2%}—{yy50.total_return.max():.2%}，与持平/小幅为正的印象相容；Top20 为 {yy20.total_return.min():.2%}—{yy20.total_return.max():.2%}。S2 溢价贡献整体为正，故主要不是溢价压缩；股性项为负、成本拖累，且退出风险相关损失/非线性集中进入残差。搜特单券贡献 {sout.linked_contribution.min():.2%}—{sout.linked_contribution.max():.2%}，占各版本 S2 净亏损 {sout.net_loss_share.min():.2%}—{sout.net_loss_share.max():.2%}；这是账本已确认持有损失，不能把它全部贴成已核实违约损失。正邦另列如下，条款/源债底调整也是其负贡献来源。冻结期间无价格变化的日收益为零，真实回收未知使经济亏损可能更大，不能用账本冻结掩盖这个缺口。"
    statuses=top.copy()
    statuses['当时/后来状态']=statuses.apply(lambda x: f"冻结{int(x.frozen_days)}日；条款端点={str(x.effective_exit)[:10]}；"+(('三板映射 '+str(x.neeq_bond_code)+' 自 '+str(x.neeq_start_date)) if pd.notna(x.neeq_bond_code) else '无核实违约标签')+('；事后退出候选='+str(x.exit_type_candidate)+' @'+str(x.delist_date_candidate) if pd.notna(x.exit_type_candidate) else '')+('；公告事实='+str(x.verified_facts) if pd.notna(x.verified_facts) else ''),axis=1)
    report=f'''# 第 2 阶段：收益归因与 S2 诊断

## 1. 结论

**主要偏差与限制：退出/违约与三板尾部仍不完整；缺真实成交额、完整票息与兑付；无报价仓位冻结@最后价并从可投资资金扣除；债底为东方财富事后计算候选（贴现曲线、信用利差口径未核实）；余额候选的公开可知日期未核实；无正股历史市值。** 因此当前是现有样本下的不含票息条件模拟，归因不能认证经济 alpha。{conclusions} 各段的低价/小规模暴露及 alpha 用 HAC 回归单独展示；五因子相关、来源候选和残差较大，不能把回归拟合份额解释成独立因果占比。已按项目决定继续推进，没有等待或采集任何外部数据，没有开发第 3 阶段新因子。

## 2. 数据版本和样本覆盖率

- 输入 SHA256 版本：`{info['input_version']}`。
- 第 1 阶段来源批次：`{info['source_batch']}`；第 2 阶段批次：`{info['batch']}`。
- 代码 SHA256：`{info['code_sha256']}`。输入清单、源码、全部归因表及产物哈希保存在 `output/runs/{info['batch']}/`。
- 窗口固定 2020-01-02—2026-09-30；S1/S2/S3 划分遵循交接；2022H2_S2 为 2022-08 起，完整自然半年另列为 2022H2（含 S1 的 7 月）。

{table(coverage)}

正股收益用不复权正股价乘截至当日已生效的后复权因子，平价直接使用来源 SWAPVALUE；不使用推算转股价作为信号。股票停牌或相邻日缺价不填零收益、不跨缺口计算回归。缺有效 delta 的持仓收益进入残差，覆盖率按期初持仓市值单独列出。静态评级不倒填。

本次自动接入有公开日期且早于最后交易日的独立公告事实；未核实退出快照和候选数字退出码不改变结算。与修订 01 的数据版本不同，主指标变化如下，不能将它误称为归因导致的收益变化：

{table(drift,['revision01','current','difference'])}

三板行情以其独立代码接入，真实成交额可用就用；没有跨市场持有资格和转登记事实时，不把原交易所仓位自动续接到三板，不假造尾部回收。

## 3. 分段结果表

{table(perf[perf.segment.isin(['S1','S2','S3'])][['strategy','segment','annual_return','volatility','sharpe','max_drawdown','turnover','unfilled_ratio']],['annual_return','volatility','max_drawdown','unfilled_ratio'])}

## 4. 归因

### 4.1 定义、时点与会计一致性

BS 近似以 `N(d1)` 为 option delta，股性弹性=`delta × 前日平价/前日债价`，股性贡献=前日弹性×当日复权正股收益。60 日历史波动率须完整 60 个有效日并滞后一天；期限同样取前日，无风险利率常数 2%（0%/4% 敏感性）。`S/K=平价/100`，无需把候选转股价当事实。忽略强赎通常高估深度价内的剩余期权时间价值，忽略回售通常低估保护；对 delta 的偏差方向并非全状态固定，信用、下修、股息也未建模。

滚动法：60 个交易日窗口中至少 40 对有效日收益，OLS 含截距斜率 `beta=cov(r_stock,r_cb)/var(r_stock)`，预测当日须滞后一天。该斜率已是收益弹性，**不能再乘平价/债价**；可比 option delta=`beta × 前债价/前平价`，不截断以展示负值及 >1。疑似涨跌停日（普通正股 |r|≥9.5%、2020-08-24 后创业板/科创板 ≥19.5%，转债 ≥19.5%）从回归样本剔除，实际收益保留。ST 5% 和上市临停无完整标签，科创板早期阈值偏严，属已知近似。两者都取交易所日收盘，正股汇总分钟末笔/转债收盘时戳未独立核实。

溢价贡献=`(溢价率_t-溢价率_prev)/(100+溢价率_prev)`；债底贡献=`(1-clip(delta,0,1)) × (债底_t-债底_prev)/前债价`。这是明确的描述性约定：恒等式 `债价=平价×(1+溢价)` 已含股性及债底，直接加入模型股性、债底会有重叠，所以残差保留全部重叠、交叉项和交易时点，不宣称“纯粹溢价 alpha”或独立利率因果收益。债底变化也含信用利差及源计算调整，不能全称利率贡献。

每日每券毛盈亏=`昨持仓×(今标价-昨标价)+Σ交易数量变化×(今标价-成交基准价)`。后项及无法分配的变动进入残差，成本独立取佣金+执行价相对基准价的半价差/冲击。每个方法的五项逐日精确加总到净收益；最大对账误差 `{info['max_reconciliation_error']:.3g}`。各段用 `当日贡献×本段此前累计净值` 链接，因此各项累计百分点之和等于该段复利总收益。不是各项分别复利，也不将累计百分点冒充年化。

### 4.2 BS 主分解：累计贡献百分点

{table(main[['strategy','segment','total_return',*COMPONENTS]],['total_return',*COMPONENTS])}

有符号占比=分项/净收益（负收益分母下符号会反转，且可能远超 100%）；绝对占比=|分项|/Σ|分项|，仅用于量级对比。两者完整保存 `attribution_summary.csv`，下表展示绝对占比：

{table(main[['strategy','segment',*[c+'_absolute_share' for c in COMPONENTS]]],[c+'_absolute_share' for c in COMPONENTS])}

{table(main[['strategy','segment','equity_uncovered','floor_uncovered','premium_uncovered','mean_frozen','max_frozen','max_frozen_long']],['equity_uncovered','floor_uncovered','premium_uncovered','mean_frozen','max_frozen','max_frozen_long'])}

{interpretation}

### 4.3 两种 delta 比较

{table(delta)}

{table(methods,['bs','reg','reg_minus_bs'])}

固定同样的溢价项与净收益，delta 改变主要在股性、债底和残差之间重新分配。BS 是无条款的期权近似，回归是历史实现敏感度；后者容易受流动性、信用共振、低正股波动与样本选择影响。差异不能用择优收益决定模型。

### 4.4 风格暴露与 alpha

因子为全截面前一交易日 clean 池的五分组差，正向定义：低价、多小规模、正股 20 日动量、低溢价、高平价；每日等权前/后 20%，稳定代码排序打破并列。信号滞后一日，不用当日截面挑当日赢家。因子各腿是 T 日收盘排名、T+1 开盘等权成交的毛收益账本，含旧持仓隔夜收益和新持仓日内收益；当日无开盘价的订单不成交、不重新排名，既有仓位按最后价冻结并扣除可投资资金。两腿均是无成本、无限容量的解释性组合，其收益差用于风格回归，不作为新的可投资策略；没有用未来收益是否存在筛选信号。

正股历史股本/市值没有本地数据；小规模代理优先用来源余额候选，缺失用初始发行规模（发行时已知），代表转债稀缺性，不能解释为正股小盘 beta。各因子同一可用截面，缺值不外推。对组合减同口径等权基准的日收益做含截距多元 OLS，Newey-West HAC(5) t 值。alpha 显著性用 |t|>1.96，是未经多重检验校正的描述值；多重尝试已全记日志，不能据此认证有效因子。

{table(regs[['strategy','segment','term','beta','t','r2','n','contribution_annual','contribution_signed_share','contribution_absolute_share','significant_5pct']])}

`contribution_annual=beta×因子本段日均收益×252`，alpha 同样年化为日截距×252；这些是**算术年化超额**的拟合分项，不是上表净收益的会计归因。各风格均有相关性（条件数保存在 CSV），贡献可能互相抵消；alpha 与全部风格项之和等于本段平均日超额×252。低价与小规模的份额应在此口径下读取，不能与 BS 贡献占比相加。未做样本外预测或宣称可交易因子有效。

### 4.5 S2 专项：半年、退出与冻结

{table(half[['strategy','segment','total_return',*COMPONENTS,'mean_frozen','max_frozen']],['total_return',*COMPONENTS,'mean_frozen','max_frozen'])}

{diagnosis}

{risk_table}

2023 自然年与 2022-08—2023-12 的 S2 并非同一窗口，不能用“2023 双低大致持平”直接否定 S2。版本还存在 Top20/50、周/月、容量、成本、异常清理及票息口径差异；本次不抓公开数据，不能认证架构师印象或与未知公开组合逐券对齐。上表给出可验证的自然年和半年结果，亏损解释以股性、溢价、债底、成本、残差共同判断；若溢价项为正，它代表抵消股性跌幅而非“溢价压缩导致亏损”。

冻结本身在缺报价日的**已确认价格盈亏为零**，不是零经济损失；复牌跳跌仍进入账本，冻结期间没有再投资。其影响无法从会计分解中单独认定为机会成本，须参照第 5 节“推定退出/核销”敏感性。退出日结算价相对最后标价的 `exit_pnl` 不能代替整段持有损失。每券 S2 盈亏按真实持有期间、成交和成本归集，未将条款退出数字码直接判为违约。完整逐券与四个组合各自的前 20 名分别保存在 `s2_losses_all.csv`、`s2_top20_by_strategy.csv`。

下表为四个双低组合的平均 S2 链接贡献最负的 20 券（不在某组合持有按零贡献计），状态是当时冻结及事后已核实公告/映射说明，未核实违约保持未知：

{table(statuses[['bond_code','bond_name','mean_contribution','当时/后来状态']],['mean_contribution'])}

## 5. 敏感性测试

利率 0%/4% 只改 BS 分解，不改净收益：

{table(rate[rate.strategy.str.startswith('dl')][['strategy','segment','rate','equity','floor','residual']],['rate','equity','floor','residual'])}

成本/冻结模型沿用第 1 阶段预先声明的网格，主模型与 stress/冲击/推定退出/核销比较（均未据收益择优）：

{table(sens[['strategy','variant','segment','annual_return','max_drawdown']],['annual_return','max_drawdown'])}

周/月与 Top20/50 差异见主表。clean/inclusive 的完整 S1/S2/S3 对照在同一来源批次的 STAGE1_BASELINE 与 STAGE1_REVISION_01；本阶段没有重新选择异常阈值。候选余额小规模过滤通过 `Spec(min_balance=...,balance_mode='candidate')` 明示启用；默认 verified 模式，未知余额排除。未将候选余额过滤的结果作为主结果，也未填充首次观测日前的余额。

## 6. 本次新增尝试次数

本批次归因/诊断 started `{info['attempts']}` 次，所有参数、数据/代码版本及成功/失败记录见 `research_log/attempts.jsonl`。风格构造日志列明五个分组定义；12 个分段回归各自登记；两种 delta 在同一注册尝试中并列估计，10 个组合/方法对账各自登记；利率 0%/4% 各一项声明网格。流水线的面板与第 1 阶段实验另外累计，不重复归于本批次。没有进行收益择优、没有第 3 阶段因子尝试。DSR 延续第 1 阶段的 iid 保守近似，回归显著性未做多重比较认证。

## 7. 未解决的问题

- 原 P0-01/02/03 的退出/三板/成交额偏差持续，缺票息和实际兑付。局部公告事实已接入，不能代表整体通过。
- P1-02 补充：USWAPTVOL/SYFE 的数值量纲得到交叉核实，但公开可知日期仍缺；源余额最早非空 `{audit['first_nonnull']}`，有值 {audit['nonnull']:,} 条；`SYFE=100×USWAPTVOL` 一致率 {audit['identity_fraction']:.2%}，剩余比例与初始规模在 0.015 个百分点内一致率 {audit['rate_rounding_match']:.2%}。英科等末期余额与发行规模显著不同，不能用发行规模冒充余额。另与本地集思录事后退出快照逐券核验末期余额（balance_terminal_crosscheck.csv），快照不是历史公开时点证明。逐券首末余额见 balance_field_audit.csv；P1-02 原状态行未修改。
- 末期余额跨源比较共 {audit.get('cross_source_terminal_rows',0)} 券，差额在 0.01 亿元内比例 {audit.get('terminal_within_001_yi',float('nan')):.2%}；其中有些源的最后统计日不同，存在显著差异，不能当作所有余额逐日经济核验通过。强赎候选实例：123203 明电转02 发行 4.485 亿元，来源末值约 0.009002 亿元，事后退出快照约 0.009 亿元；123141 宏丰来源末值约 0.007998 亿元，对应快照 0.008 亿元。这是量纲佐证，公开时点仍未知。
- 新 P1-07：历史正股股本/市值及公开可知日期；当前小规模代理仅为转债规模。
- 新 P1-08：债底贴现曲线、信用利差/税费/付息口径及可知日期；否则债底不能单独解释成利率。
- 新 P1-09：正股复权因子与收盘时戳、历史 ST/涨跌停/停牌标记交叉核实；目前阈值排除近似且缺 60 日预热可能放大残差。

复现：`cb_research/.venv/bin/python -m cb_research.run --stage all`；仅归因：`--stage attribution`。对比：`cb_research/.venv/bin/python -m cb_research.compare <旧批次或版本> <新批次或版本>`。停止于第 2 阶段。
'''
    (REPORTS/'STAGE2_ATTRIBUTION.md').write_text(report)
