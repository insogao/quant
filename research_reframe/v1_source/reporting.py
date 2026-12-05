"""Reports generated only after successful causality/execution tests."""
from pathlib import Path
import json,subprocess,sys,time
import numpy as np
import pandas as pd
import polars as pl
from .dataset import OUT,ROOT,CLASSIC,FILTERS
from .benchmark import hac

def table(x):return x.astype(object).where(x.notna(),None).to_markdown(index=False,floatfmt='.4g',missingval='N/A')

def data_audit(panel):
    p=panel
    coverage=p.group_by(pl.col('date').dt.year().alias('year')).agg(pl.col('symbol').n_unique().alias('symbols'),pl.len().alias('stock_days'),pl.col('bars').median().alias('median_bars'),pl.col('suspect_action').sum().alias('suspect_days'),pl.col('actual_action').sum().alias('known_factor_events')).sort('year').to_pandas()
    known=p.filter(pl.col('factor_known'));flag=known.filter(pl.col('gap_flag'));actual=known.filter(pl.col('actual_action'));hit=known.filter(pl.col('gap_flag')&pl.col('actual_action'))
    summary={'rows':len(p),'symbols':p['symbol'].n_unique(),'first':str(p['date'].min()),'last':str(p['date'].max()),'factor_known_symbols':known['symbol'].n_unique(),'suspect_days_without_factor':p['suspect_action'].sum(),'gap_flags_on_factor_known':len(flag),'factor_events':len(actual),'hits':len(hit),'gap_precision':len(hit)/len(flag) if len(flag) else None,'gap_recall':len(hit)/len(actual) if len(actual) else None,'partial_days_under_200_bars':p.filter(pl.col('bars')<200).height,'unchanged_zero_amount_days':p.filter(pl.col('amount')<=0).height}
    first=p.group_by('symbol').agg(pl.col('date').min().alias('first_date'),pl.col('date').max().alias('last_date'))
    first.write_parquet(OUT/'data/symbol_lifetimes.parquet',compression='zstd')
    summary['codes_absent_after_2024']=first.filter(pl.col('last_date')<pl.date(2024,1,1)).height
    (OUT/'reports/lightweight_audit.json').write_text(json.dumps(summary,indent=2,default=str));coverage.to_csv(OUT/'reports/coverage.csv',index=False)
    return coverage,summary

def state_metrics(pred_dir,panel):
    out=[]
    for file in sorted(Path(pred_dir).glob('*_pooled_*.parquet')):
        year,level,_,target=file.stem.split('_',3)
        if target not in ['hold_resid1','hold_resid5']:continue
        pp=pl.read_parquet(file)
        if 'actual' not in pp.columns:pp=pp.join(panel.select('date','symbol','market_vol','market_amount',pl.col(target).alias('actual')).filter(pl.col('date').dt.year()==int(year)),on=['date','symbol'],how='left')
        p=pp.to_pandas();train=panel.select('date','market_vol','market_amount').filter(pl.col('date').dt.year()<=int(year)-2).group_by('date').agg(pl.col('market_vol').first(),pl.col('market_amount').first()).to_pandas()
        for col in ['market_vol','market_amount']:
            cuts=train[col].quantile([1/3,2/3]).to_numpy();daily=p.groupby('date')[col].first();state=pd.cut(daily,[-np.inf,*cuts,np.inf],labels=['low','mid','high'])
            daily_ic=p.groupby('date').apply(lambda z:z.prediction.corr(z.actual,method='spearman') if len(z)>20 and z.prediction.nunique()>1 else np.nan,include_groups=False)
            for bucket in ['low','mid','high']:
                a=daily_ic[state==bucket].dropna()
                out.append(dict(year=year,level=level,target=target,state=col,bucket=bucket,days=len(a),rankic=a.mean(),hac_t=hac(a),cut1=cuts[0],cut2=cuts[1]))
    x=pd.DataFrame(out);x.to_csv(OUT/'reports/state_metrics.csv',index=False);return x

def write_report(panel,pred_dir,runtime,reuse_state=False):
    # A failing test aborts publication of the report.
    test=subprocess.run([sys.executable,'-m','pytest',str(OUT/'tests'),'-q'],cwd=ROOT,text=True,capture_output=True)
    (OUT/'research_log/report_test_gate.log').write_text(test.stdout+test.stderr)
    if test.returncode:raise RuntimeError('Tests failed: report publication forbidden')
    smoke_path=OUT/'research_log/smoke_runtime.json'
    if smoke_path.exists():runtime={**runtime,'two_month_smoke':json.loads(smoke_path.read_text())}
    coverage,audit=data_audit(panel)
    state_path=OUT/'reports/state_metrics.csv'
    states=pd.read_csv(state_path) if reuse_state and state_path.exists() else state_metrics(pred_dir,panel)
    ret=pd.read_csv(OUT/'reports/returns.csv');met=pd.read_csv(OUT/'reports/predictive_metrics.csv');inc=pd.read_csv(OUT/'reports/increments.csv');yearly=pd.read_csv(OUT/'reports/metrics_by_year.csv')
    model_all=ret[(ret.segment=='ALL')&ret.strategy.str.startswith(('L0_','L1_','L2_','L2raw_','L3_'))]
    decision_conclusion=f'固定 Top-N 决策层中，{int((model_all.annual_return<0).sum())}/{len(model_all)} 个模型、N 与持有期组合净年化为负（100 万元资金及本报告执行假设）。正 RankIC 没有转化为本规则下可用的净收益。'
    for c in ['annual_return','max_drawdown','cumulative']:ret[c]=ret[c].map(lambda v:f'{v:.2%}' if np.isfinite(v) else 'N/A')
    size_comparison=met[(met.segment=='ALL')&met.target.isin(['hold_resid1','hold_resid5'])].pivot(index=['level','target'],columns='training',values='rankic').dropna(subset=['pooled','size_proxy']).reset_index()
    size_comparison['group_minus_pooled']=size_comparison['size_proxy']-size_comparison['pooled']
    primary=inc[(inc.training=='pooled')&(inc.segment=='ALL')&inc.target.isin(['hold_resid1','hold_resid5'])&inc.comparison.isin(['L2-L1','L3-L2'])]
    control=inc[(inc.training=='pooled')&(inc.segment=='ALL')&inc.comparison.isin(['L2raw-L2','L3-L2raw'])]
    conclusions=[]
    for comparison in ['L2-L1','L3-L2']:
        z=primary[primary.comparison==comparison]
        sig=z[(z.delta_ic>0)&(z.p_holm_primary<.05)]
        negative=z[(z.delta_ic<0)&(z.p_holm_primary<.05)]
        message=('在 '+', '.join(sig.target)+' 上存在经 4 项主检验 Holm 校正后的正向样本外 RankIC 增量。') if len(sig) else ('两个可执行收益目标均为经 Holm 校正后显著的负增量，非线性模型在全截面排序上落后于线性基准。' if len(negative)==2 else '两个可执行收益目标均未证明经 Holm 校正后显著的正向样本外 RankIC 增量。')
        conclusions.append(f'- **{comparison}**：'+message)
    mechanism=control[control.comparison=='L3-L2raw']
    ms=mechanism[(mechanism.delta_ic>0)&(mechanism.p_holm_exploratory<.05)]
    mechanism_conclusion=('在 '+', '.join(ms.target)+' 上观察到超越原始输入通道控制的正向多尺度增量（探索性 Holm 校正 p<.05），尚需独立样本确认。') if len(ms) else '两个可执行收益目标均未证明超越原始输入通道控制的显著正向多尺度增量；本数据不支持据此确认 MDFF 的多尺度压缩假设。'
    sensitivity_path=OUT/'reports/hac_sensitivity.csv'
    sensitivity=pd.read_csv(sensitivity_path) if sensitivity_path.exists() else pd.DataFrame()
    sensitivity_view=sensitivity[sensitivity.comparison=='L3-L2raw'][['target','lags','delta_ic','hac_t','p_holm']] if len(sensitivity) else pd.DataFrame()
    weak=sensitivity[(sensitivity.comparison=='L3-L2raw')&(sensitivity.lags==60)&sensitivity.target.isin(ms.target)&(sensitivity.p_holm>=.05)] if len(sensitivity) else pd.DataFrame()
    if len(weak):mechanism_conclusion+=' 60 阶 HAC 下对应探索性校正 p='+', '.join(f'{v:.4f}' for v in weak.p_holm)+'，显著性对长期相关的处理敏感；现有证据只能视为弱探索性线索，尚不足确认 MDFF 的普遍多尺度压缩假设。'
    attempt_count=sum(1 for line in (OUT/'research_log/attempts.jsonl').open() if json.loads(line).get('status')=='completed')
    text=f'''# 第一阶段 L0–L3 预测基准

## 1. 回报表（扣成本，年化 252 交易日）

{table(ret)}

S1 无严格样本外回报：2020 为初始训练、2021 为首个验证年，首个可报告测试年为 2022。N/A 不代表零收益。ALL 为 2022–2026-09 测试期，每年测试起点另隔离 6 个交易日，隔离期间不产生新信号；存量持仓继续盯市。EW 同步采用对应测试宇宙、成本、T+1 交收和持有期；EW_GROSS 为相同规则的零成本对照。资金 100 万元，N=50/100，等权，每日建立 1/H 资金切片，持有 H 日后开盘退出；同股可在不同切片重叠。退出跌停/无行情顺延，20 日无行情按机械规则归零。期末未到期持仓按当日收盘估值，不假造平仓。每个资金切片严格禁止现金借款；卖出所得加剩余现金不足支付费用时拒单，保留持仓继续盯市、下日再试；未成交订单不计费用。最低佣金可能使小额账户无法继续交易；组合净值不允许为负，耗尽后归零并停止全部交易（年化/累计收益和最大回撤为 -100%），以吸收态记后续每日收益为零；若某分段开始前已归零，该分段回报记 N/A，不能用零资本定义收益率。此为研究记账约定。

同股到期后再入不净额合并，收取两次成本，属于保守的独立切片基准。

成本：双边佣金 2bp、每单最低 5 元；卖出印花税 2023-08-28 前 10bp、之后 5bp（[财政部税务总局 2023 年第 39 号公告](https://www.mof.gov.cn/jrttts/202308/t20230828_3904235.htm)）；双边半价差各 5bp；冲击为 k=1 × T 日历史 20 日波动率 × sqrt(订单额 / T 日 20 日平均成交额)，上限 10%。平方根模型参照 cb_research/engine/core.py；半价差是显式股票假设，未用转债估计冒充股票实测。等权市场同时付真实最低佣金，小额全市场订单成本很高，应结合毛基准诊断。无整手约束且采用可分股，容量结果偏乐观。未单列过户费、股息差别化税负或融资利息，需在生产成本校准时补充；本阶段报告不是完整券商交割单仿真。

## 2. 目标与时点

| 标签 | 起点 | 终点 | 用途 |
|---|---|---|---|
| hold_resid1 | T+1 开盘 | T+2 开盘 | 1 日决策排序 |
| hold_resid5 | T+1 开盘 | T+6 开盘 | 5 日决策排序 |
| resid1 | T+1 开盘 | T+1 收盘 | 日内兑现诊断 |
| resid5 | T+1 开盘 | T+5 收盘 | 原规格对照 |
| close_resid1 / close_resid5 | T 收盘 | T+1 / T+5 收盘 | 收盘口径对照 |
| future_vol5 | T 后 5 日 | 日收益平方和开根号 | 未来波动率 |
| next_mdd / next_mup | T+1 日内 | 分钟 OHLC 路径 | 风险 / 最大涨幅 |
| reversal | T 日内方向 | T+1 日内方向是否相反 | 概率与校准 |

所有收益目标减同日可计算目标的全市场等权收益；缺少历史行业，不做行业残差。复权因子后复权相对比值处理收益和持仓。标签是价格收益，不能保证对应时刻可成交；实际不可成交和退出顺延只在决策层处理。未来停牌、退市或末端缺失不会筛掉当日候选；预测照常，未知标签仅不参与统计。训练日期统一按全市场交易日编号隔日抽取（day_id % 2 == 0），各阶梯和规模分组完全相同；验证与测试保留全量股票日。训练截至 Y-2，验证 Y-1，测试 Y，标签最大到 T+6；各边界训练/验证标签尾端与下一窗隔离 6 日，下窗开始再隔离 6 日。中位数填补和 StandardScaler 均只拟合训练数据；特征存储和树模型输入为 float32，Ridge 线性求解用 float64，避免高度相关特征的 float32 正规方程病态问题；不填补价格、标签或缺失分类。

## 3. 预测指标

日 RankIC 等权汇总，ICIR=日 IC 均值/日 IC 标准差（未年化），HAC 使用 Bartlett 权重、6 阶滞后。days 为 IC 可计算的交易日数；零方差常数预测的 IC 记为缺失，不能当作零 IC，但其 Brier/logloss 仍正常评估。RankIC 衡量全截面排序；Top-N 净值还受最极端预测的误差、佣金门槛、冲击和退出约束影响。波动率等高相关性目标不代表收益 alpha。

{table(met.drop(columns=['pinball10','pinball50','pinball90','coverage80','brier','logloss']))}

ALL 合并训练的分布和概率指标：

{table(met[(met.segment=='ALL')&(met.training=='pooled')][['level','target','pinball10','pinball50','pinball90','coverage80','brier','logloss']])}

分位数采用训练后的条件位置预测加验证期残差经验 10/90 分位；连续目标中位数预测以验证残差中位数校准；概率目标保留条件均值并裁剪至 [0,1]，不做会把概率推向分类标签的中位数平移。二元概率任务的 0/1 上下界不用于解读 80% 连续区间覆盖率。这是位置平移分布基准，尚非异方差分位数回归。逐年 pinball10/50/90、80% 覆盖率、Brier 和 logloss 见 metrics_by_year.csv，概率分桶见 calibration.csv。L0 为训练分布先验加历史收益反转/波动持久性；L1 为 20 个经典量价特征的 Ridge；L2 同特征 LightGBM；L3 的滤波器按测试年递推时均从该股票首条记录（本数据最早 2020）开始，覆盖完整历史，不在年份边界重置；固定随机种子抽取 4 只真实面板股票，验证 2021–2026 各年边界前后 10 日，与一次性全历史计算 check_exact=True 逐值完全一致；另有合成序列因果测试。L3 再加 {len(FILTERS)} 个固定尺度 2/4/8/16/32/64 EMA、快慢差及标准化偏离。L1 alpha∈{{1,100}}，L2/L3/L2_raw num_leaves∈{{15,31}}、80 棵树、学习率 .06、每叶最少 300 行、CPU 6 线程。只按验证 MSE 选参数；反转概率使用平方损失再裁剪至 [0,1]。没有按测试收益选 N 或持有期。

## 4. 增量检验与核心结论

{table(primary)}

{chr(10).join(conclusions)}

**探索性识别控制（L2_raw 单独一个试验家族）：**

{table(control)}

L2_raw（代码标识 L2raw）使用相同 LightGBM 和 20 个经典特征，额外直接加入原始 log_amount、分钟 RV，保持相同训练抽样、验证/测试和两组叶数候选。L2raw−L2 衡量新增输入通道；L3−L2raw 衡量在这些输入已可用后，多尺度历史压缩的剩余贡献。原 L3−L2 是特征组的总增量，不能单独归因于压缩。控制仅对两个可执行收益目标合并训练，四项探索性差异另作 Holm 校正，不混入原四项主检验。

**MDFF 多尺度压缩判断，以 L3−L2_raw 为准：{mechanism_conclusion}**

补充带宽敏感性（主设定仍为 6 阶；20/60 阶为事后稳健性诊断，各带宽对同一组 4 项探索性检验分别 Holm 校正）：

{table(sensitivity_view)}

**决策层结论：{decision_conclusion}**

所有比较按相同交易日的 RankIC 差配对，HAC t；主检验为合并训练、两个可执行目标、两个阶梯差，共 4 项，报告 Holm 校正 p 值。所有目标和分段的完整结果见 increments.csv。并不因单次 p<.05 宣称可交易；多个模型、目标和状态均须纳入后续研究试验预算。本次 completed 尝试记录（含子样本；scope 字段区分）共 {attempt_count} 项。未把预测层 IC 套用收益 DSR；决策层未做独立策略筛选，故不报告伪精确的 DSR/PBO 胜率。

## 5. 规模分组与事前状态

ALL 样本外规模代理分组对照（下表为日均 RankIC）：

{table(size_comparison)}

按当日截面的 20 日平均成交额三分组分别训练，明确是流动性/规模代理，**不是历史市值**。所有分组边界当日可得；模型选择仍仅用验证期。pooled 与 size_proxy 的预测比较见上表和逐年指标。事前市场波动率、总成交额分组三分位阈值仅由训练年市场日序列估计，逐年阈值及 RankIC/HAC 见 state_metrics.csv。不能把事后 S1/S2/S3 当成实时状态信号。

## 6. 数据检查和已知偏差

{table(coverage)}

- 面板 {audit['rows']:,} 个股票日、{audit['symbols']:,} 个代码，{audit['first']}–{audit['last']}。供应商称包含退市；实际 {audit['codes_absent_after_2024']} 个代码在 2024 前结束行情，能反驳“仅当前存续股”的简单假设，但不能证明退市样本完整，也不能代替退市名单核验。留存全代码首末日期于 symbol_lifetimes.parquet。
- 原价不复权。可用因子覆盖 {audit['factor_known_symbols']} 个代码；未覆盖股票疑似除权 {audit['suspect_days_without_factor']:,} 天：原始隔夜跳空超过板块涨跌停幅度+1.5pct，或偏离当日市场隔夜中位数超过 7.5pct。该日隔夜/日收益及跨越该日的全部标签置缺失，日内特征保留；不插值、不猜测除权比例。
- 因子覆盖股票交叉验证：跳空告警 {audit['gap_flags_on_factor_known']:,} 天，可观察的参考因子变动 {audit['factor_events']:,} 天，重合 {audit['hits']:,} 天，告警精度 {audit['gap_precision']:.2%}、因子事件召回率 {audit['gap_recall']:.2%}。小分红通常不会触发大跳空，剩余价格偏差不能视为已消除；过滤也会排除真实极端事件。这是本实验的重要限制。
- 缺历史 ST 和官方逐日涨跌停价。无法可靠排除 ST；采用开盘/全日一字价且方向不利的保守不可成交判据，会误伤部分非涨跌停的一字价日，也不能识别开盘排队后来开板的实际成交机会。
- 行业只有当前快照，禁止回填；换手率和历史市值未核实，使用成交额代理。没有构造虚假行业、市值或 ST。
- {audit['partial_days_under_200_bars']:,} 天少于 200 根，预测候选排除；{audit['unchanged_zero_amount_days']:,} 天零成交额，候选排除。分钟重复按 symbol/ts 去重，上海时区，09:30 为集合竞价。日内回撤采用截至当前分钟最高价到当前最低价，分钟内高低顺序未知，属于保守 OHLC 估计；最大涨幅为日内最高价相对开盘。未使用分钟内不可观测的精确 tick 路径。
- 时间滤波按每只股票实际观察日递推，停牌/缺日不插值；因此 2–64 日尺度是可观察股票日，缺日后的多日跳变可能压成一条历史收益。标签必须连续市场交易日，不能跨缺日当成一日目标。
- 09:30 集合竞价价未逐笔验证能成交，后续分钟虽有成交亦不能保证开盘价可执行；该限制会高估开盘成交能力。
- 训练缺特征仅训练中位数填补；新股历史不足可能产生缺特征，未利用其未来存续信息。EW 与 Top-N 预测宇宙一致，仍不能消除源头漏股/停牌/退市现金结算缺失偏差。缺历史代码变更映射，代码改名也可能被误作长期无行情并触发机械归零；需补权威主表后再作交易结论。

已读取并落实独立 ../DATA_AUDIT.md：过滤 200*.XSHE / 900*.XSHG 共 87 个 B 股代码；全市场候选复权因子实际可匹配，不限于转债正股。因子是事后快照，未记录历史发布时间/修订，匹配完整不等于除权完整或 point-in-time 无修订；此问题仍须独立源抽查。审计确认部分退市样本（600297、002002、002503），全市场退市覆盖仍未知。

## 7. 验证、运行与下一步

{test.stdout.strip()}

两个月（2026-01–02）聚合、切分和全部阶梯冒烟先运行；该样本内部顺序切分仅用于工程检查，不进入正式结论。正式样本仍严格逐年扩展。运行秒数：{json.dumps(runtime,ensure_ascii=False)}。聚合逐月分钟条数与耗时见 research_log/aggregation.jsonl，所有模型尝试和最终选择见 research_log/attempts.jsonl，正式模型见 models/。每次落盘检查剩余空间，低于 2GiB 抛错停止；日频 parquet 使用 zstd、数值 float32，无分钟中间表。为节省系统盘，持久化经典特征与标签，54 个 L3 固定滤波特征按年从首条记录在内存重算，不重复落盘；byte-stream split 已对两个月样本所有列做 check_exact=True 回读验证。资源试跑的旧模型/预测已删除，日志以 scope 保留，不混入正式统计。

下一步优先补齐全市场复权、历史 ST/市值/行业、官方涨跌停及退市结算数据；对显著的预测增量做独立时间段复核，再检验容量和成本敏感性。若预测信号有信息而净收益未覆盖成本，转向已有策略的元标签过滤。第一阶段结果不支持直接跳过 L2/L3 进入复杂深度架构。
'''
    (OUT/'reports/PHASE1_BASELINES.md').write_text(text)
    return OUT/'reports/PHASE1_BASELINES.md'
