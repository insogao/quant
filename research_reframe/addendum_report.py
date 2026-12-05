"""Reviewable addendum; immutable original model/forecast artifacts."""
import json,subprocess,sys,hashlib,re,shutil
import numpy as np
import pandas as pd
from scipy import stats
from .dataset import OUT,disk_check
from .report_v2 import table
from .addendum import R,D,PORT,name


def board(s):
    if 'XBSE' in s:return 'BSE'
    if s.startswith(('688','689')):return 'STAR'
    if s.startswith(('300','301')):return 'ChiNext'
    return 'Main'


def main():
    disk_check();gate=subprocess.run([sys.executable,'-m','pytest',str(OUT/'tests'),'-q'],capture_output=True,text=True);(OUT/'research_log/addendum_report_test_gate.log').write_text(gate.stdout+gate.stderr)
    if gate.returncode:raise RuntimeError(gate.stdout+gate.stderr)
    e=pd.read_csv(R/'exposure_regressions.csv');paired=pd.read_csv(R/'portfolio_paired_hac.csv');conc=pd.read_csv(R/'holding_concentration.csv');dec=pd.read_csv(R/'portfolio_return_decomposition.csv');head=pd.read_csv(R/'entry_rank_contributions.csv');dsr=pd.read_csv(R/'dsr.csv');pbo=pd.read_csv(R/'pbo.csv');crash=pd.read_csv(R/'crash_jan_feb_2024.csv');stret=pd.read_csv(R/'st_exclusion_returns.csv');oldret=pd.read_csv(OUT/'reports/v2/portfolio_returns.csv');flags=pd.read_csv(R/'st_proxy_counts.csv').sort_values('year')
    f=pd.read_parquet(D/'factors.parquet');oosdates=pd.read_parquet(PORT/(name('L3Rank','carry')+'_daily.parquet')).date;f=f.reindex(pd.DatetimeIndex(oosdates));assert f[['EW','micro','reversal','size_LS','CSI1000']].notna().all().all()
    f[['EW','micro','reversal','size_LS','CSI1000']].corr().to_csv(R/'factor_correlation_OOS.csv');factorsummary=f[['EW','micro','reversal','size_LS','CSI1000']].agg(['mean','std']).T;factorsummary['annual_arithmetic_mean']=factorsummary['mean']*252;factorsummary.to_csv(R/'factor_summary_OOS.csv')
    # Two prespecified valuation comparisons, adjusted within each period/bandwidth.
    paired['p_holm_two_valuations']=np.nan
    for _,g in paired.groupby(['period','lags']):
        q=g.p_value.sort_values();paired.loc[q.index,'p_holm_two_valuations']=np.minimum(1,np.maximum.accumulate(q.to_numpy()*np.arange(len(q),0,-1)))
    paired.to_csv(R/'portfolio_paired_hac.csv',index=False)
    boards=[];uplifts=[]
    for val in ['carry','stale20']:
        z=pd.read_csv(R/f'{val}_stock_contributions.csv');z['board']=z.symbol.map(board);b=z.groupby('board')[['L3_gross_pnl','L3_fee','L3_net_pnl','L3_average_weight','raw_gross_pnl','raw_fee','raw_net_pnl','raw_average_weight','uplift_net_pnl']].sum().reset_index();b['valuation']=val;boards.append(b);u=z.uplift_net_pnl.sum();top=z.head(20).uplift_net_pnl.sum();ov=pd.read_csv(R/f'{val}_holdings_overlap.csv').weighted_overlap.mean();uplifts.append(dict(valuation=val,total_uplift_CNY=u,top20_uplift_CNY=top,top20_share=top/u,top1_share=z.uplift_net_pnl.iloc[0]/u,average_weighted_overlap=ov))
    boards=pd.concat(boards,ignore_index=True);boards.to_csv(R/'board_contribution.csv',index=False);uplifts=pd.DataFrame(uplifts);uplifts.to_csv(R/'uplift_concentration.csv',index=False)
    # Match ledger dollar contributions against independent original NAV and bucket totals.
    for model in ['L3Rank','L2rawRank']:
        for val in ['carry','stale20']:
            z=head[(head.model==model)&(head.valuation==val)];target=oldret[(oldret.strategy==name(model,val))&(oldret.segment=='ALL')].end_nav.iloc[0]-1e6;assert abs(z.net_pnl.sum()-target)<1e-5
    s=['# PHASE1 V2 附录：风格暴露、决策层选择偏差与疑似 ST\n']
    s.append('仅复用 v2 固定模型和预测，没有重新训练、没有用本次测试收益调参。主分析固定为宽口径开盘涨停不买、H5 缓冲、N50、100万元、净收益；carry 与 stale20 并列。原 [v2 报告]('+str(OUT/'reports/PHASE1_BASELINES_V2.md')+') 和全部原始输出保留。')
    s.append('## 1. 暴露归因：正绝对收益尚不能认定独立 alpha\n')
    s.append('因子使用同一全 A 股面板、前一交易日 bars≥200 且成交额>0 的候选。T 日收盘到收盘总回报由 HFQ 标记计算；无新价格沿用最后标记，不利用未来存续筛选。每日分组只用 T−1 收盘已知信息：micro 为20日平均成交额最低20%等权多头；size_LS 为该最低20%减最高20%；reversal 为过去5日收益最低20%减最高20%。尾部人数 floor(n/5)，同值按代码稳定排序。均为零成本风格诊断，**micro/size 是成交额/流动性代理，不是已核实的小市值因子**。其再平衡为日收盘，和组合每五日开盘规则不同；不对停牌仓位建立长期强制持有账本，理论再平衡允许按最后标记值重置。该理想化处理不能验证真实退出能力，不伪称可交易因子。')
    s.append('中证1000 使用本地 sh000852 日收盘指数价格收益；覆盖研究期。parquet、缓存文件名和 DuckDB 元数据均未发现中证2000；没有用相似指数替代。EW 为上述候选每日等权总回报，统一与净值收盘日对齐；它不是 v2 每五日再平衡 EW 的完全同一路径。所有回归均含截距，无风险利率未扣，alpha 年化为 **252×日截距**（算术口径，不是 CAGR）。')
    q=e[(e.period=='ALL')&(e.lags==6)&e.model.isin(['L3Rank','L2rawRank'])][['model','valuation','spec','alpha_annual','alpha_hac_t','r2']]
    s.append('### 1.1 逐层加入因子（ALL，HAC6）\n\n'+table(q,percent=['alpha_annual'],digits=5))
    s.append('market=EW；indices=EW+中证1000；micro 再加低成交额多头；reversal 再加短期反转；full 再加规模代理多空。**L3 carry 的市场调整 alpha 为 +7.19%（t=1.10），full 后为 −3.29%（t=−0.57）；stale20 full 为 −4.94%（t=−0.82）。没有显著正的绝对 alpha。** 微盘/反转相关风格可吸收可见正截距，但不能把相关回归当成因果证明，也不能把零成本代理收益视为可以低成本实现。')
    q=e[(e.spec=='full')&(e.lags==6)&e.model.isin(['L3Rank','L2rawRank'])][['model','valuation','period','days','alpha_annual','alpha_hac_t','r2','beta_EW','beta_CSI1000','beta_micro','beta_reversal','beta_size_LS']]
    s.append('### 1.2 full 因子载荷：分段与自然年（HAC6）\n\n'+table(q,percent=['alpha_annual'],digits=5))
    s.append('S2=2022–2023，S3=2024–2026-09；2026为不完整年，S1无样本外组合。HAC 使用 Bartlett Newey–West、n/(n−k) 自由度修正；HAC20/60、系数 t、截距标准误、设计矩阵条件数全部见 [exposure_regressions.csv]('+str(R/'exposure_regressions.csv')+')。未按某个带宽或年度结果选择模型。')
    q=e[(e.period=='ALL')&(e.spec=='full')&(e.lags.isin([6,20,60]))][['model','valuation','lags','alpha_annual','alpha_hac_t','condition_standardized']]
    s.append('### 1.3 带宽敏感性与风格共线性\n\n'+table(q,percent=['alpha_annual'],digits=5))
    s.append('EW、micro 与中证1000 高度相关；单个载荷对因子集合敏感。报告同时给出分层截距和标准化设计条件数，不将 full 中某个负系数解读为稳定空头经济暴露。因子 OOS 相关矩阵和均值见 [factor_correlation_OOS.csv]('+str(R/'factor_correlation_OOS.csv')+')、[factor_summary_OOS.csv]('+str(R/'factor_summary_OOS.csv')+')。这组代理不能穷尽未知风险。')
    s.append('### 1.4 2024 年 1–2 月单独压力窗口\n\n'+table(crash,percent=['cumulative','max_drawdown','worst_day']))
    s.append('37 个交易日，最大回撤计算包含 2023-12-29 的1.0基准；L3 carry 峰值 2024-01-04、谷底 2024-02-07，区间最大回撤 −33.32%，两个月累计 −11.05%。L2_raw 最大回撤 −36.74%。2月反弹会缩小月末累计亏损，所以不能只看两个月累计。')
    s.append('## 2. 决策层多重检验：N_eff、DSR 与 CSCV/PBO\n')
    s.append('按要求纳入全部360条组合日收益（18模型×20执行/规模/估值/成本情景；不含2条EW基准）。共享1,144个完整交易日，不作零填缺日期。主聚类复用 cb_research 的数学口径：距离 sqrt((1−ρ)/2)，average linkage，遍历 k=2..359，以平均 silhouette 最大选 k，同分取更小 k；簇代表为簇内等权日收益，N_eff=簇数，簇代表日 Sharpe 方差用于预期最大 Sharpe。向量化实现已用单元测试核对只读原实现 [methods_revision.py](/Users/jiangao/work/quant/cb_research/methods_revision.py)。')
    ci=json.loads((R/'cluster_info.json').read_text());cit=pd.DataFrame([{'family':k,**v} for k,v in ci.items()]);s.append(table(cit,digits=6))
    s.append('360包含毛/净、carry/减记和成交假设等干扰情景，并不等于360个独立 alpha 研究。按要求全收录作为主诊断，同时预先固定 net180（仅净路径）与 matched18（同为宽口径H5N50carry净路径）的同家族敏感性，防止毛收益永远占优或失败H1扩大候选差异。相关矩阵特征值参与率仅约2–3，而轮廓聚类给出104/61簇，说明“有效数”强烈依赖定义；它不是已证明的独立试验数。没有以收益挑聚类参数。')
    q=dsr[dsr.max_nav_winner][['family','strategy','terminal_nav','N_eff','daily_sharpe','benchmark_daily_sharpe','DSR_iid','DSR_time_sensitivity_6','DSR_time_sensitivity_60']]
    s.append('### 2.1 每个家族净值最高者的 DSR\n\n'+table(q,digits=6))
    q=dsr[dsr.strategy.isin([name('L3Rank','carry'),name('L3Rank','stale20')])][['family','strategy','DSR_iid','daily_sharpe','benchmark_daily_sharpe']]
    s.append('L3 主策略的 DSR 同时列出：\n\n'+table(q,digits=6))
    s.append('DSR 是在假定试验分布与 iid 近似下，Sharpe 超过预期最大虚假 Sharpe 的概率，不是“过拟合概率”的补数。全部360的最高终值来自零成本 H1 ExecL2rawRank，不能作为净收益主张。all360/net180 的极低 DSR 来自失败/高成本策略令簇间 Sharpe 方差很大，预期最大日 Sharpe 达0.368/0.319；结果对家族异质性很保守，不能机械解释为信号必然无效。即便 matched18 缩窄比较，L3 DSR 也仅0.0442，达不到常用0.95门槛。时间相关性敏感性只将 iid 样本数替换为由截距 HAC 方差估计、上限为原 n 的有效时间数，不是标准 DSR 新证明。')
    s.append('### 2.2 同家族 CSCV/PBO\n\n'+table(pbo,percent=['PBO'],digits=5))
    s.append('复用 [factor_statistics.py](/Users/jiangao/work/quant/cb_research/factor_statistics.py) 中的 cscv_pbo：8连续时间块，每块两端各去6日，穷举70个4/4拆分；IS Sharpe最高者在OOS家族排名≤中位数计为过拟合。all360 的 PBO=0 主要表明毛收益候选相对严重亏损策略的排名容易保持，不是可交易认证。净180为5.71%，同规则18模型为24.29%；这与低DSR不矛盾：PBO测相对排名，DSR受候选 Sharpe 分布和绝对阈值影响。')
    s.append('这些是已完成预测/组合路径的再分割诊断，不会重新拟合各 CSCV 训练块里的预测模型。共享既有年度训练历史、缓冲持仓可能跨块、长期未退出头寸超出6日隔离，因此不能冒称嵌套 walk-forward 或独立验证。这里只覆盖360条最终路径，不能消除早期模型、特征与整条研究路线的选择偏差。全部块赢家、OOS分位与聚类归属留在 addendum CSV。')
    s.append('## 3. L3−L2_raw 组合差距来自哪里\n')
    q=paired[paired.period=='ALL'][['valuation','lags','days','annual_arithmetic_delta','hac_t','p_value','p_holm_two_valuations']]
    s.append('### 3.1 每日净收益差的配对 HAC\n\n'+table(q,percent=['annual_arithmetic_delta'],digits=6))
    s.append('carry 的 CAGR 差为13.69%−3.58%=10.11个百分点；表中252×每日差均值为9.44个百分点，口径不同。carry/stale20 的 HAC6 t=2.433/2.426，两种估值口径的 Holm 校正 p均约0.02994；HAC60 t=2.001/1.963，Holm p约0.0908，证据随长带宽减弱。分段/自然年的全部结果在 [portfolio_paired_hac.csv]('+str(R/'portfolio_paired_hac.csv')+')，没有以全样本显著性覆盖稳定性不足。')
    q=e[(e.model=='L3_minus_L2raw')&(e.spec=='full')&(e.lags.isin([6,60]))&e.period.isin(['ALL','S2','S3'])][['valuation','period','lags','alpha_annual','alpha_hac_t','r2','beta_micro','beta_reversal','beta_size_LS']]
    s.append('风格调整后的相对收益差：\n\n'+table(q,percent=['alpha_annual'],digits=5))
    s.append('full 风格只能解释约2.2%的相对日收益方差；carry 相对截距仍约+9.34%、HAC6 t=2.39，但HAC60 t≈1.97；stale20长带宽t≈1.89。L3不是简单持有“更多微盘”：其 ALL micro 载荷比 L2_raw 低约0.19、反转载荷高约0.052。两者绝对 alpha 未显著为正，与相对改善有一定证据可以同时成立。分段相对截距均没有稳定强显著性。')
    s.append('### 3.2 毛 PnL、费用、减记与换手\n\n'+table(dec,percent=['annual_mean_net','annual_mean_market_pnl','annual_cost_drag','annual_writeoff_drag','turnover_one_way'],digits=6))
    s.append('carry 的9.44个百分点算术差中，约7.72个百分点来自费用前价格 PnL，约1.72个百分点来自较低费用拖累；stale20另有约0.46个百分点减记拖累差。L3 日均单边换手13.12%，L2_raw14.93%，平均已退出持有期7.34 vs6.31交易日。L3的绝对累计费用反而更高（账户增长、成交资金量更大）；解释净收益差应看相对各自NAV的费用拖累，不能只减人民币费用总额。')
    s.append('### 3.3 头部买入排名与持仓集中度\n\n'+table(head, digits=6)+'\n\n'+table(conc,percent=['mean_cash_weight','mean_largest_weight','max_single_weight','st_mean_NAV_share','st_max_NAV_share'],digits=5))
    s.append('按原始信号日预测排名，将逐笔买入及其最终卖出/减记/终值 PnL归入1–10、11–20、21–50。carry前10名净 PnL差约40.92万元，占61.76万元总增量约66%；stale20也约66%。这与“全截面平均IC弱增量、Top-N头部改善较大”一致，但不是新的头部预测检验，也受到实际持期和不同再投资资金的影响。')
    s.append('两者平均有效股票数均约49，L3平均最大单股权重约2.28%，并未靠更高静态持仓集中度；平均持仓权重交集仅约32.7%，说明实际选股路径差异很大。部分增量是少买亏损票，并非只多买暴涨票。终值、减记、费用一并分到股票，逐日重建误差<1.3e−9元，总股票净PnL和各头部桶总和均与独立原净值闭合（容差1e−5元）。')
    s.append(table(uplifts,percent=['top20_share','top1_share','average_weighted_overlap'],digits=6))
    s.append('### 3.4 贡献最大前20只股票\n\n以 L3 减 L2_raw 的累计净 PnL（人民币）排序；不是按 L3 单独盈利排序。两者初始资金同为100万元，因此净 PnL差/100万元可加总为累计收益差；不能加总成 CAGR差。')
    for val in ['carry','stale20']:
        q=pd.read_csv(R/f'{val}_top20_uplift.csv')[['symbol','L3_net_pnl','raw_net_pnl','uplift_net_pnl','uplift_initial_capital','L3_holding_days','raw_holding_days']];s.append(f'**{val}**\n\n'+table(q,percent=['uplift_initial_capital'],digits=7))
    s.append('### 3.5 板块与缺失的行业归因\n\n'+table(boards,percent=['L3_average_weight','raw_average_weight'],digits=7))
    s.append('板块仅由代码规则识别主板/创业板/科创板/北交所，是交易板块而非行业。缺历史行业分类，不能从当前行业快照倒填，也无法排除行业集中解释；没有声称模型已行业中性。完整正负股票贡献见 [carry_stock_contributions.csv]('+str(R/'carry_stock_contributions.csv')+') 和 [stale20_stock_contributions.csv]('+str(R/'stale20_stock_contributions.csv')+')。这项缺口仍是宣称可交易前的必要数据补充。')
    s.append('## 4. 疑似 ST 粗估与剔除敏感性\n')
    s.append('仅主板，要求正成交额、全日 high=low，且封板价在“前收×前因子/今因子”按分取整的±5%价位；排除与标准±10%价位重合的模糊样本。符合一次则从该日收盘起持续标为“历史曾出现5%一字封板”；缺历史摘帽日，不擅自恢复普通身份。该规则可能误报偶然5%一字价，也会漏报从未一字封板的真实ST。**不是官方ST名单，无法估计真阳性率。**')
    s.append(table(flags))
    q=conc[conc.model=='L3Rank'][['valuation','st_mean_NAV_share','st_max_NAV_share','st_stockdays','holding_stockdays','unique_held','unique_suspected_held']].copy();q['st_stockday_share']=q.st_stockdays/q.holding_stockdays;s.append('### 4.1 实际持仓中截至当日已被识别的占比\n\n'+table(q,percent=['st_mean_NAV_share','st_max_NAV_share','st_stockday_share'],digits=5))
    s.append('carry 平均约10.24% NAV处于截至当日已识别的疑似股票，股票持仓日占比12.11%，272只曾在实际持有期间被识别；不能用全时期未来名单回溯该占比。stale20 平均NAV占比约8.96%。')
    q=oldret[(oldret.strategy.isin([name('L3Rank','carry'),name('L3Rank','stale20')]))].copy();q=pd.concat([q,stret],ignore_index=True);q=q[['strategy','segment','days','annual_return','max_drawdown','sharpe','cumulative','orders','status']]
    s.append('### 4.2 固定预测与规则，剔除股票后重新记账\n\n'+table(q,percent=['annual_return','max_drawdown','cumulative'],digits=5))
    s.append('主敏感性 suspected_pit：从信号T收盘已知名单中剔除，重新生成同一Top50排序，缓冲/整手/涨停限制/费用完全沿用；已持仓在下次既定审查退出，遇卖不出仍逐日延后。carry/stale20 年化从13.69%/11.75%变为15.53%/14.13%，没有因剔除而坍塌。suspected_hindsight 使用整个2020–2026期间曾出现过5%封板的股票，回溯全期剔除，结果16.28%/15.75%；含未来身份信息，**只作事后压力描述，不能部署或据此选模型**。')
    s.append('因此，按这个粗代理，正结果并非必须依赖这些已识别股票；不能推断真实ST偏差已经排除。ST可能与退市、未解终值及涨停误判重叠，官方历史状态到位后仍需重算。')
    s.append('## 5. 结论、验证与可用边界\n')
    s.append('本次三个便宜检验不支持现在宣称已找到独立可交易 alpha：L3绝对截距在微盘/反转代理控制后无显著正值；360/180/18家族的DSR均未给出强选择后证据；2024微盘崩盘期曾回撤约33%。同时也没有否定全部信息：组合相对 L2_raw 的头部和换手改善有一定证据，疑似ST剔除不致收益消失。长带宽、分段与家族定义敏感，下一步应先补历史行业、官方ST/限价、真实公司行动现金和停牌退市结算，再用新时间段检验；不追加测试集参数搜索。')
    s.append('原模型/预测只读复用，493个文件的修改时间均早于附录协议，已保存SHA256清单 [addendum_immutable_inputs.json](/Users/jiangao/work/quant/research_reframe/research_log/addendum_immutable_inputs.json)。新增因子与归因不是新模型尝试；ST两个门控定义及两种估值情景按诊断家族写入研究日志，未用结果选择参数。严格规则详见 [addendum_protocol.json]('+str(OUT/'research_log/addendum_protocol.json')+')。\n\n测试门禁：\n\n```text\n'+gate.stdout.strip()+'\n```\n\n新增测试覆盖HAC协方差、聚类与原实现一致、疑似ST时点、不因未来5%事件回改过去、板块排除、前日因子分组、未来价格不改过去因子、公司行动与费用下股票PnL重建。')
    runtime=json.loads((OUT/'research_log/addendum_all_runtime.json').read_text());runtime['remaining_disk_GiB']=shutil.disk_usage(OUT).free/1024**3;s.append('串行计算耗时约'+str(round(runtime['seconds'],2))+'秒（补充相对回归重放另记），峰值 RSS约3.29GB；40项测试通过。剩余磁盘约'+str(round(runtime['remaining_disk_GiB'],2))+'GiB，高于2GiB阈值。没有下载数据、没有重训模型、没有改动旧报告或旧预测。所有新数据均在 data/addendum、reports/addendum，数值体量约数十MB，parquet zstd。')
    (OUT/'reports/PHASE1_V2_ADDENDUM.md').write_text('\n\n'.join(s)+'\n');chart(f,e);disk_check();print('ADDENDUM_REPORT_COMPLETE',runtime,flush=True)


def chart(f,e):
    dates=f.loc['2024-01-01':'2024-02-29'].index;data=[]
    for val in ['carry','stale20']:
        lines=[]
        for model in ['L3Rank','L2rawRank']:
            r=pd.read_parquet(PORT/(name(model,val)+'_daily.parquet')).set_index('date').return_.reindex(dates);eq=np.r_[1.,np.cumprod(1+r)];dd=eq/np.maximum.accumulate(eq)-1;lines.append({'name':model,'values':dd.tolist()})
        r=f.loc[dates,'micro'];eq=np.r_[1.,np.cumprod(1+r)];lines.append({'name':'低成交额20%','values':(eq/np.maximum.accumulate(eq)-1).tolist()});data.append({'mode':val,'lines':lines})
    alpha=e[(e.period=='ALL')&(e.lags==6)&e.model.eq('L3Rank')][['valuation','spec','alpha_annual','alpha_hac_t']].to_dict('records')
    html='''<!doctype html><html><head><meta charset="utf-8"><style>body{margin:0;color:var(--foreground);font-family:var(--font-sans)}p{font-size:12px;line-height:1.5;color:var(--muted-foreground)}h3{font-size:16px;margin:12px 0}.box{border:1px solid var(--border);padding:16px;border-radius:var(--radius);margin:12px 0}button{border:1px solid var(--border);border-radius:var(--radius);background:var(--secondary);color:var(--secondary-foreground);padding:7px 14px;cursor:pointer}button[aria-pressed=true]{background:var(--primary);color:var(--primary-foreground)}svg{width:100%;height:250px;display:block}text{font:11px var(--font-sans);fill:var(--foreground)}line{stroke:var(--border)}.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:12px}</style></head><body><h3>正收益的风格归因与崩盘压力</h3><p>L3Rank · H5缓冲 · N50 · 宽口径 · 净收益；alpha为252×日截距，非CAGR。</p><button id="carry" aria-pressed="true">carry</button> <button id="stale20" aria-pressed="false">20日无价归零</button><div class="box"><h3>加入风格因子后，绝对 alpha 不再为正</h3><svg id="alpha" viewBox="0 0 680 250" aria-label="逐层风格调整alpha"></svg></div><div class="box"><h3>2024年1–2月：最大回撤约33%</h3><div class="legend"><span style="color:var(--chart-1)">● L3Rank</span><span style="color:var(--chart-2)">● L2rawRank</span><span style="color:var(--chart-3)">● 低成交额20%</span></div><svg id="dd" viewBox="0 0 680 250" aria-label="2024年一二月回撤轨迹"></svg></div><p>代理因子无成本、非真实市值；暴露回归非因果证明。原家族104个相关簇，DSR未给出强选择后证据；疑似ST剔除后收益未坍塌。</p><script>const DATA=DATAJSON,ALPHA=ALPHAJSON,NS='http://www.w3.org/2000/svg';function el(t,a,s){let n=document.createElementNS(NS,t);Object.keys(a).forEach(k=>n.setAttribute(k,a[k]));if(s!==undefined)n.textContent=s;return n}function draw(mode){document.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',b.id===mode));let s=document.getElementById('alpha');s.innerHTML='';const names={market:'市场EW',indices:'+中证1000',micro:'+低成交额多头',reversal:'+短期反转',full:'+规模代理多空'},x=v=>150+(v+.08)/.22*420;[-.05,0,.05,.1].forEach(v=>{s.append(el('line',{x1:x(v),x2:x(v),y1:15,y2:220}));s.append(el('text',{x:x(v),y:242,'text-anchor':'middle'},(100*v).toFixed(0)+'%'))});ALPHA.filter(a=>a.valuation===mode).forEach((a,i)=>{let y=34+i*42;s.append(el('text',{x:140,y:y+4,'text-anchor':'end'},names[a.spec]));s.append(el('rect',{x:Math.min(x(0),x(a.alpha_annual)),y:y-8,width:Math.abs(x(a.alpha_annual)-x(0)),height:16,rx:3,fill:a.alpha_annual>0?'var(--chart-1)':'var(--chart-4)'}));s.append(el('text',{x:Math.max(x(0),x(a.alpha_annual))+8,y:y+4},(a.alpha_annual*100).toFixed(2)+'% · t='+a.alpha_hac_t.toFixed(2)))});s=document.getElementById('dd');s.innerHTML='';const lines=DATA.find(a=>a.mode===mode).lines,L=lines[0].values.length,xx=i=>45+i/(L-1)*580,yy=v=>20-v/.4*190;[0,-.1,-.2,-.3,-.4].forEach(v=>{s.append(el('line',{x1:45,x2:625,y1:yy(v),y2:yy(v)}));s.append(el('text',{x:37,y:yy(v)+4,'text-anchor':'end'},(v*100).toFixed(0)+'%'))});lines.forEach((a,i)=>{let p=a.values.map((v,j)=>(j?'L':'M')+xx(j)+','+yy(v)).join(' ');s.append(el('path',{d:p,fill:'none',stroke:'var(--chart-'+(i+1)+')','stroke-width':2.4}));});s.append(el('text',{x:45,y:240},'2023-12-29'));s.append(el('text',{x:625,y:240,'text-anchor':'end'},'2024-02-29'))}document.getElementById('carry').onclick=()=>draw('carry');document.getElementById('stale20').onclick=()=>draw('stale20');draw('carry');</script></body></html>'''.replace('DATAJSON',json.dumps(data)).replace('ALPHAJSON',json.dumps(alpha));(R/'addendum_results.html').write_text(html)

if __name__=='__main__':main()
