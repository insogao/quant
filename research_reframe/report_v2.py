"""Build v2 review report only after tests and all serial experiment outputs exist."""
from pathlib import Path
import json,subprocess,sys,shutil,re
import numpy as np
import pandas as pd
from .dataset import OUT,disk_check
from .portfolio_v2 import MODELS
R=OUT/'reports/v2'


def table(df,percent=(),digits=4):
    q=df.copy()
    for c in q:
        if c in percent:q[c]=q[c].map(lambda x:f'{x:.2%}' if pd.notna(x) else 'N/A')
        elif pd.api.types.is_float_dtype(q[c]):q[c]=q[c].map(lambda x:f'{x:.{digits}g}' if pd.notna(x) else 'N/A')
    return q.fillna('N/A').to_markdown(index=False)


def load(name):return pd.read_csv(R/(name+'.csv'))


def main():
    disk_check()
    gate=subprocess.run([sys.executable,'-m','pytest',str(OUT/'tests'),'-q'],capture_output=True,text=True)
    (OUT/'research_log/report_test_gate_v2.log').write_text(gate.stdout+gate.stderr)
    if gate.returncode:raise RuntimeError('v2 report test gate failed')
    ret=load('portfolio_returns');cost=load('portfolio_costs');actual=load('actual_buy_vs_blocked_labels');metrics=load('ranking_metrics');inc=load('ranking_increments');ei=load('execution_ic');ed=load('execution_ic_deltas');blocked=load('blocked_candidates');old=load('v1_exact_cost_reconciliation');match=load('p0_label_reconciliation');bridge=load('p0_execution_bridge')
    assert len(cost)==len(MODELS)*20 and len(ret)==(len(MODELS)*20+2)*4,(len(cost),len(ret))
    assert cost.max_cash_identity_error.max()<1e-4 and cost.final_asset_pnl_identity_error.abs().max()<1e-4
    sections=['# 第一阶段预测基准 V2：执行对账、排序目标与 H5 缓冲\n']
    sections.append('## 1. 回报表：毛收益 / 净收益，carry / 20 日归零并列\n')
    sections.append('下表是 **2022–2026-09 样本外、100 万元初始资金、H5 单组合、总持仓 N、每 5 个交易日检查一次、仍在前 2N 名则保留** 的情景结果。宽口径禁止在 T+1 开盘涨停价买入；卖出遇一字跌停逐日顺延。每笔买入按整百股取整，科创板至少 200 股；不补买 Top-N 以外股票。终点仍持有的股票按收盘盯市，没有假定全部完成变现。')
    sections.append('**carry** 保留最后可见复权标记价值；**20 日归零** 对退出时已连续至少 20 个市场交易日没有价格的仓位作机械减记。后者不是经核实的退市清算价，二者也不是严格数学上下界：减记会改变后续再投资。未解仓占比指终日无正成交额股票的最后标记价值 / NAV；不能把它当成已实现现金。未知停牌、退市终点待 Tushare 主表和清算信息补齐后再定。')
    def summary(fill,n):
        rows=[]
        for model in MODELS:
            row={'模型':model}
            for val,vname in [('carry','carry'),('stale20','20日归零')]:
                for kind,kname in [('gross','毛'),('net','净')]:
                    name=f'{model}_H5_buffer_{fill}_N{n}_{val}_{kind}';z=ret[(ret.strategy==name)&(ret.segment=='ALL')].iloc[0];row[vname+kname+'年化']=z.annual_return
                c=cost[cost.strategy==f'{model}_H5_buffer_{fill}_N{n}_{val}_net'].iloc[0];row[vname+'未解仓']=c.terminal_unresolved_fraction
            rows.append(row)
        return pd.DataFrame(rows)
    for n in [50,20]:
        q=summary('open_limit',n);sections.append(f'### 1.{1 if n==50 else 2} 宽口径，N={n}\n\n'+table(q,percent=q.columns[1:]))
    sections.append('预先指定的 L3Rank 在宽口径 N50 下，carry 毛/净年化为 27.17%/13.69%，20日归零为 25.19%/11.75%；净最大回撤约 33.3%/33.2%，carry 无正成交额终值占比 5.70%。剔除开盘涨停训练样本的 ExecL3Rank 对应净年化 10.56%/8.76%，未优于基础模型。H5 缓冲的改善值得独立样本继续核验，但本次没有把组合收益差的显著性或模型选择后的净 alpha 证明出来；平均 IC 的压缩增量检验仍以第四节为准。')
    sections.append('### 1.3 窄口径敏感性：仅拦截全日一字涨停，N=50\n\n窄口径事后用全日 high=low 判断，开盘当时并不知道是否全天不开板；允许开盘涨停、后来开板的股票在开盘价全部成交，属于较乐观的成交情景。宽口径也是排队能力未知时的情景假设，并非所有开盘涨停必然无法成交。两种口径均不是已验证的撮合模型。\n\n'+table(summary('one_price',50),percent=summary('one_price',50).columns[1:]))
    detail=ret[ret.strategy.str.match(r'(RidgeRank|L2Rank|L2rawRank|L3Rank|ExecL3Rank)_H5_buffer_open_limit_N50_')].copy()
    detail['model']=detail.strategy.str.split('_').str[0];detail['valuation']=detail.strategy.str.extract('(carry|stale20)');detail['basis']=detail.strategy.str.extract('(gross|net)$')
    detail=detail[['model','valuation','basis','segment','days','annual_return','max_drawdown','sharpe','cumulative','orders','status']]
    detail.to_csv(R/'main_returns_detailed.csv',index=False)
    # Compact risk table for the prespecified primary L2/L3, all evaluable segments, every scenario.
    q=detail[(detail.model.isin(['L2Rank','L3Rank']))&(detail.segment.isin(['ALL','S2','S3']))]
    sections.append('### 1.4 主比较的完整风险口径（宽口径 N=50）\n\n'+table(q,percent=['annual_return','max_drawdown','cumulative']))
    ew=ret[ret.strategy.str.startswith('MarketEW')][['strategy','segment','days','annual_return','max_drawdown','sharpe','cumulative','orders','status']]
    sections.append('### 1.5 等权市场参照\n\n'+table(ew,percent=['annual_return','max_drawdown','cumulative'])+'\n\n市场参照也从当日预测候选出发，每 5 日开盘等权重置，宽口径买入限制、零成本、碎股允许；不是官方指数，也未将全市场数千笔最低佣金强行归入可交易基准。完整所有模型、N、口径、ALL/S1/S2/S3 的回报与活动状态见 [portfolio_returns.csv](v2/portfolio_returns.csv)。S1 没有样本外测试，统一 N/A。H1 全换仓仅供诊断，不作为主结论。')
    sections.append('## 2. P0 对账：旧结果的成因、现金闭合与修复\n')
    q=old[['model','segment','annual_return','orders','active_order_days','charged_fees','mean_actual_order_notional','weighted_order_cost_bps','mean_closed_gross_return','writeoff_positions','writeoff_value','fee_rejections','final_cash']]
    sections.append('### 2.1 精确复现旧引擎，而非用新引擎冒充旧账\n\n对封存的 v1 源码作只观察不改运算的逐笔审计，重现原 CAGR。\n\n'+table(q,percent=['annual_return','mean_closed_gross_return']))
    sections.append('L0_N50_H1 的 S2 累计损失为 −99.9843%，对应 478 日年化 −99.0113%；不是年化 −99.98%。L0 在 S3 的 666 日 **没有任何成交、没有持仓，只剩 157.38 元现金**，所以 0%/0% 代表休眠账户。L1 的 S3 也无成交，只余 0.487 元现金及约 27 元的细碎盯市仓位；2.36% 年化同样不能解释为可交易策略收益。')
    q=old[old.segment=='ALL'][['model','commission','minimum_premium','stamp','spread','impact','charged_fees','mean_order_fee','mean_closed_gross_return']]
    sections.append('### 2.2 费用分项（人民币）\n\n'+table(q,percent=['mean_closed_gross_return']))
    sections.append('L0 初始每票应为 100万/50=2万元；旧 H5 每个切片为 100万/5，每票为 4,000 元，并非仍为 2万元。账户缩小后 L0 实际平均每笔仅 5,945.57 元，最低佣金溢价累计 15.25 万元，单边成交额加权成本 23.12bp。S2 成本 / 前日 NAV 的日均值达到 122.92bp，原因是分母持续缩小、最低费固定，不能用初始 2万元票面与恒定 20–30bp 来外推整个过程。卖出印花税、5bp 单边半价差、波动率×参与率平方根冲击也都计入。')
    sections.append('L1 的 31,752 次卖出费用不足拒单首次发生在 2023-10-24；拒单时 NAV 中位数 26.84 元、拟卖金额中位数 0.416 元、现金中位数 0.487 元。大部分是账户已耗尽后的细碎仓位反复重试，不是每次拒单都继续扣费。L0 有 28 笔无价格 20 日减记，损失 96,816 元；此假设必须和 carry 分开展示。')
    q=cost[cost.strategy.str.match(r'(RidgeRank|L2Rank|L2rawRank|L3Rank|ExecL3Rank)_H5_buffer_open_limit_N(20|50)_(carry|stale20)_net$')][['model','n','valuation','commission','minimum_premium','stamp','spread','impact','average_order_fee','mean_closed_gross_return','mean_roundtrip_fee_bps','weighted_roundtrip_fee_bps']]
    sections.append('本次 H5 主控制组净路径费用和单笔统计如下；毛交易收益包含已经触发的 writeoff，未平仓盈亏另在 NAV 体现。零成本独立路径仍见第一节。\n\n'+table(q,percent=['mean_closed_gross_return']))
    sections.append('### 2.3 标签与实际执行逐笔核对\n')
    q=match[match.strategy.isin(['L0_N50_H1_gross','L1_N50_H1_gross','L2_N50_H1_gross','L3_N50_H1_gross'])][['strategy','scheduled_matched','delayed','label_unavailable','max_label_error','mean_label_return','mean_actual_scheduled_return','mean_delayed_return','mean_delayed_minus_planned']]
    sections.append(table(q,percent=['mean_label_return','mean_actual_scheduled_return','mean_delayed_return','mean_delayed_minus_planned'],digits=7))
    sections.append(f'同一笔按计划退出的成交，其复权开盘收益与 hold_residH + 同一标签窗口的全市场 EW 均值一致；全套 P0 最大误差 {match.max_label_error.max():.3g}（float32 标签舍入）。新 H5 全情景现金开盘闭合误差最大 {cost.max_cash_identity_error.max():.3g} 元，期末资产 PnL 恒等式误差最大 {cost.final_asset_pnl_identity_error.abs().max():.3g} 元。已验证 NAV = 初始资金 + 已退出毛 PnL + 未退出盯市 PnL − 全部费用。')
    sections.append('标签按持有区间的开盘到开盘定义，组合净值每日收盘盯市；二者的单日日历收益不应直接强行相等。计划成交区间的标签核对必须用同一股票、同一权重、同一起止点；现金闲置、Top-N 拦截、延期卖出、持仓缓冲、最后未完成标签分别改变实际组合路径。表中 delayed 的大额损失说明只看成功按期退出的标签均值也会漏掉执行尾部。')
    q=bridge[(bridge.segment=='ALL')][['strategy','annual_return','max_drawdown','cumulative']]
    sections.append('### 2.4 零成本执行桥（原判据，仅作归因，非 v2 主结果）\n\n'+table(q,percent=['annual_return','max_drawdown','cumulative']))
    sections.append('L1 从不设涨跌停限制的 +43.82% 年化，加入买入限制降至 −16.57%，再加入卖出限制为 −22.76%，另加 20 日减记为 −34.20%。**毛 alpha 的 Top-N 尾部集中在难执行样本，和固定费用共同放大亏损**；没有发现足以独自解释亏光的巨额重复扣款或现金失踪。carry 的无价格标记价值也可能占终值大部分，不能将无过滤正 CAGR 当作可实现收益。')
    sections.append('### 2.5 已修复的代码问题与尚未验证的经济假设\n\n- 现金、价格、持有量和费用改为 float64。合成 50 等权票测试中，v1 因 float32 余款漂移有 19/79 日少买一只，新引擎每日 50 只，影响真实但不足解释极端亏损。\n- 买入金额精确解含费预算；删除 v1 同时预留固定 5 元和比例费的过度预留。它是少买，不是每笔实际双扣佣金。\n- 除权参考价使用前收×前因子/今因子；不再将所有一字小涨或小跌当成涨跌停。\n- 同一开盘先执行净现金流为正的卖单，避免插入顺序制造费用不足拒单；卖出成本使用退出日前可得的最新波动率/成交额，缺值用最近历史值。\n- H5 改为总 N 的单组合，缓冲旧持仓；待卖仓位每个后续交易日重试。v1 的 H 个轮换切片仍日买 N，总仓位可达 HN，不是低换手策略。\n- 以复权总回报单位记仓，已用已知送转与除息合成数据验证零成本 NAV=标签；这不等于独立验证现金分红到账日、税费和送股可售日。所有费用仍在原价成交金额上计。\n- 20 日无价格归零是压力假设，carry 是保留盯市假设；真实清算和停牌终点均待补数据。')
    sections.append('## 3. 开盘涨停：数量、标签尾部与可执行宇宙 IC\n')
    sections.append('标准板块价格候选为主板 10%、科创/改革后创业板 20%、北交所 30%，历史 ST 状态缺失，主板另将 5% 价位列为“可能 ST”候选并取并集；没有把这些样本认定为真正 ST。已同时报告只采用标准板块价位的诊断。价格按分取整，参考价按因子调整；IPO、重上市、特殊退市期与规则变更例外未逐日核验。')
    q=blocked[(blocked.n==50)&blocked.model.isin(['Old_L1','Old_L3','L2Rank','L3Rank','ExecL3Rank'])&blocked.criterion.isin(['one_price_upper','open_upper'])][['model','horizon','criterion','selected','blocked','blocked_fraction','blocked_known_labels','allowed_known_labels','unknown_labels','blocked_label_mean','allowed_label_mean']]
    corrections=load('p0_reference_fix_diagnostics')[['strategy','blocked_buy','blocked_sell']]
    sections.append('在同一零成本、碎股、carry 的 P0 控制中，将除权参考价统一调整后，再把“所有一字上涨”改成涨停价位判据，旧 L1 blocked_buy 从 1,733 降到 1,666，旧 L3 从 1,594 降到 1,524；小涨误伤确实存在，但不是主要缺口。控制明细：\n\n'+table(corrections))
    sections.append('### 3.1 每个信号日原始 Top-50 候选（还未受现金、缓冲和仓位改变）\n\n'+table(q,percent=['blocked_fraction','blocked_label_mean','allowed_label_mean']))
    sections.append('blocked_label_mean 是反事实的原计划开盘到开盘复权标签，非实际可成交收益。空标签不作零填充；数量与均值的有效样本数分开列出。两口径为包含关系，宽口径新增的后来开板样本可能有较低甚至负标签，不能默认“拦得越多，拦掉的收益越高”。')
    a=actual[actual.strategy.str.match(r'(Old_L1|L2Rank|L3Rank|ExecL3Rank)_H1_diagnostic_.*_N50_carry_gross$')]
    sections.append('### 3.2 实际尝试买入：成功买单 vs 被挡买单\n\n'+table(a,percent=['label_mean'])+'\n\n该表来自真正的订单流水；与 3.1 不同，已经反映持仓、现金、整手约束和信号日期。H5 每 5 日才审查且有缓冲，全部 H5/H1 实际订单的数量与标签均值见 [actual_buy_vs_blocked_labels.csv](v2/actual_buy_vs_blocked_labels.csv)。')
    q=ei[(ei.segment=='ALL')&ei.model.isin(['Old_L1','RidgeRank','L2Rank','L2rawRank','L3Rank','L2Lambda','L3Lambda','ExecRidgeRank','ExecL2Rank','ExecL2rawRank','ExecL3Rank'])].pivot(index=['model','target'],columns='universe',values='rankic').reset_index()
    sections.append('### 3.3 全宇宙与可执行诊断 RankIC 并列\n\n'+table(q,digits=5))
    sections.append('all 是原预测主口径；ex_one_price / ex_open_limit 分别剔除 T+1 全日一字涨停 / 开盘在涨停候选价，同时要求次日有正成交额；board 后缀只采用标准板块价位，去掉“可能 ST5”并集。过滤是未来执行条件诊断，只作为标签元数据，**从不作为 T 日模型输入**。过滤不改变剩余股票的相对残差收益排序；每日有效股票不足时不构造 IC。全 RankIC 可以基本保留，而 Top-N 端点的可交易收益消失，这两者并不矛盾。')
    sections.append('## 4. P1：厚尾目标、网格与排序目标对照\n')
    sections.append('九个模型先验固定为 RidgeRaw / RidgeRank / L2Return / L2Rank / L2rawRank / L3Rank / L2Lambda / L2rawLambda / L3Lambda。相同训练股票日期：偶数 day_id，再按固定 hash 每日最多 1,024 只；验证、测试全量。rank 目标按训练日期当日全体有效股票的标签截面构造为 [−0.5,0.5]，不是对未来测试期归一化。验证年和测试年标签隔离沿用 v1。')
    sections.append('Ridge α∈{1,100}；GBDT 小网格 num_leaves∈{15,63}、min_data_in_leaf∈{200,2000}，learning_rate=0.05，feature_fraction=0.7，λL2=10，最大 300 树、早停 30，CPU 6 线程。回归按验证 L2 早停，LambdaRank 按日分组、32 级线性相关性、NDCG@50 早停；最终候选都只按验证期日均 RankIC 选择。LambdaRank 优化头部 NDCG，不保证全截面 IC 最优。')
    q=metrics[metrics.segment=='ALL'].pivot(index='model',columns='target',values=['rankic','hac_t']);q.columns=['_'.join(c) for c in q.columns];q=q.reset_index()
    sections.append('### 4.1 预测层主指标（ALL）\n\n'+table(q,digits=5))
    q=inc[(inc.segment=='ALL')&inc.protocol_comparison].pivot(index=['target','comparison','delta_ic'],columns='lags',values=['hac_t','p_holm']);q.columns=['_'.join(map(str,c)) for c in q.columns];q=q.reset_index()
    sections.append('### 4.2 每日配对增量检验\n\n'+table(q,digits=5))
    sections.append('主检验每个分段、每个 HAC 带宽的 9 对模型×2 个标签共 18 次比较，用 Holm 校正；HAC6 为主，20/60 为敏感性。所有差值为同一交易日 IC 的配对差，不能按股票行当独立样本。旧模型到新原始收益控制的差异同时含训练 hash 限额与网格变化，只作诊断；新设定内部的 RidgeRank vs L2Rank 才是匹配目标与训练样本的线性/非线性比较。')
    sections.append('**新结论：** 原始残差收益下 L2Return 仍弱于 RidgeRaw；换成截面 rank 后 L2 的 1/5 日 IC 为 0.06047/0.08154，RidgeRank 为 0.05699/0.08285，差值 +0.00348/−0.00130，Holm p=0.304/0.721，未发现稳定的非线性增量。L2Rank−L2Return 大幅改善，说明目标尾部和样本尺度是旧版树模型劣势的重要设定因素；不能由此把全部因果归于一个参数。')
    sections.append('特征数为经典 20、L2_raw 22（加当期 log_amount/rv）、L3 74（经典 20 加 54 个滤波摘要）；L3 未另行保留两个当期原始通道，属于原始输入与历史滤波摘要的对照，不能解释为严格嵌套的 54 特征边际贡献。**MDFF 多尺度压缩的判断仍以 L3−L2_raw 为准：** rank 回归的 1/5 日增量仅 +0.002332/+0.001764，Holm p=0.0813/0.7185（HAC60 为 0.0910/0.7242），不显著；LambdaRank 下为 −0.008643/−0.011415，且显著为负。L2_raw−L2 的原始 log_amount/rv 通道反而有正增量。因此当前样本不支持“多尺度压缩有稳健样本外收益”的主张。可执行宇宙的一日探索检验用较小比较家族有 p≈0.0456，但 HAC60 为≈0.0595，且主 18 比较不显著，不能据此改主结论。')
    sections.append('### 4.3 训练时剔除 T+1 开盘涨停样本（独立探索家族）\n\n额外 4 个 Exec 模型只从已固定的训练抽样中删除开盘涨停候选样本，不补抽；rank 标签仍用原截面排名，不重新排名。保留原基础模型仅验证期选定的网格参数，只重新早停；验证/测试股票及其预测不删除，也不按测试结果选模型。四模型×两标签×五年共 40 个最终模型，试验家族 executable_training_exclusion_v2 单独记账。')
    q=ed[(ed.universe=='ex_open_limit')&(ed.lags==6)&ed.family.eq('execution_training_control')][['target','comparison','delta_ic','hac_t','p_holm']]
    sections.append(table(q,digits=5))
    sections.append('剔除训练样本后模型选择的开盘涨停股票数显著减少，但可执行宇宙 IC 改善不显著；不能将“少选买不进的票”直接等同“已证明净盈利”。Exec 的 H5 组合与费用结果已在第一节同口径并列。全部验证参数和训练删除数见 [ranking_selection.json](v2/ranking_selection.json)，完整尝试见 [attempts.jsonl](../research_log/attempts.jsonl)。')
    sections.append('## 5. 标签、费用与已知偏差\n')
    q=pd.DataFrame([['hold_resid1','T+1 开盘→T+2 开盘','H1 诊断决策'],['hold_resid5','T+1 开盘→T+6 开盘','H5 缓冲排序；缓冲后实际持期可延长'],['resid1 / exec1','T+1 开盘→T+1 收盘','仅日内信息兑现诊断，不用于选仓'],['resid5 / exec5','T+1 开盘→T+5 收盘','仅保留诊断'],['close-start targets','T 收盘起算','诊断对照，非本次成交口径'],['future_vol5 / next_mdd / next_mup / reversal','未来波动/次日日内风险/反转概率','v1 预测附表，v2 不重复筛选'] ],columns=['标签','收益区间','用途'])
    sections.append(table(q))
    sections.append('费用：买卖佣金比例 2bp，每单最低 5 元，minimum_premium 仅指补足部分；卖出印花税 2023-08-28 前 10bp、以后 5bp；单边半价差 5bp；冲击为 σ20×sqrt(订单金额/20日平均成交额)，上限 10%。gross 与 net 是各自随资金再投资运行的两条路径，并非从净 CAGR 简单加回费用。全部策略费用分项、平均毛交易收益、平均每单费用、平均/加权回合成本、参与率、换手率见 [portfolio_costs.csv](v2/portfolio_costs.csv)。')
    sections.append('印花税历史调整依据[财政部公告](https://www.mof.gov.cn/jrttts/202308/t20230828_3904235.htm)；创业板历史 20% 与新股例外见[深交所 2020 说明](https://www.szse.cn/aboutus/trends/conference/t20200821_580925.html)，北交所 30% 见[2021 交易规则](https://www.bse.cn/uploads/6/file/public/202111/20211119182131_imqohh30d0.pdf)。主板 ST 价位与各类特例仍缺历史状态，所以这里只是价位候选情景。')
    sections.append('数据仍为 2020–2026-09 的 8,071,541 股票日、5,799 代码；已过滤 87 个 B 股、预测候选排除 15,339 个零成交额日。年度代码数 4,194/4,697/5,145/5,383/5,432/5,499/5,592，退市样本存在但完整性未知。原价不复权；供应商历史 HFQ 因子覆盖全部代码，事后快照的发布时间、修订和事件完整性未验证，不能把覆盖率视为真实除权现金流正确。无因子股票疑似除权为 0 日；跳空规则对有因子样本 48,138 告警中 3,238 命中因子变化，精度 6.73%、召回 11.82%，不作为可靠除权探测器。')
    sections.append('尚缺历史 ST、官方逐日涨跌停、IPO 特例、停牌原因/终点、退市结算、分红到账/送股上市日、可靠市值和行业分类、代码变更映射、开盘排队和撮合。市值分组用 trailing20 成交额代理，行业中性未做；不虚构或回填当前行业。分钟集合竞价字段与后续正成交额不能保证以开盘价成交。因子总回报单位允许复权量变化，未独立重建所有原股数与现金分红税收。')
    sections.append('v2 专注执行和排序目标控制；v1 的日内诊断、风险预测、分位数损失、概率校准、事前状态分组与规模代理分组训练结果保留在 [原报告](PHASE1_BASELINES.md) 及原 CSV，不把 rank/Lambda 原始分数冒充收益分位数或校准概率。规模代理分组原 L2 的 1 日 IC 0.02190→0.03817 是待解释现象，v2 匹配 rank 目标的合训 IC 已提高至 0.06047，但这里没有重跑完整分组网格，不能宣称分组已无增益。')
    sections.append('## 6. 验证、运行记录和后续\n')
    sections.append('测试门禁：\n\n```text\n'+gate.stdout.strip()+'\n```\n\n覆盖特征时点、未来价格/因子扰动、两侧 embargo、标签端点/缺日、分年 EMA 与从首条历史全算在随机真实股票年界附近逐值一致、已知送转/分红合成 NAV、零成本标签一致、费用分项/买入预算、现金与资产 PnL 闭合、整票现金漂移、涨停窄/宽分离、缓冲总 N 和延期逐日退出。')
    attempts=[json.loads(line) for line in (OUT/'research_log/attempts.jsonl').read_text().splitlines() if line.strip()];times={}
    for scope in ['v2_smoke','v2','v2_exec_training']:
        rows=[a for a in attempts if a.get('scope')==scope and a.get('status')=='completed'];times[scope]={'completed_attempts':len(rows),'summed_fit_seconds':sum(a.get('seconds',0) for a in rows)}
    plog=(OUT/'research_log/portfolio_v2.log').read_text()
    wall=re.search(r'([\d.]+) real',plog);rss=re.search(r'(\d+)  maximum resident set size',plog)
    if wall:times['portfolio_v2_wall_seconds']=float(wall.group(1))
    if rss:times['portfolio_v2_max_RSS_bytes']=int(rss.group(1))
    free=shutil.disk_usage(OUT).free/1024**3;times['remaining_disk_GiB']=free
    (OUT/'research_log/runtime_v2_summary.json').write_text(json.dumps(times,indent=2))
    sections.append('先做两个月子样本及 rank 模型工程冒烟，再跑正式扩展窗口；分钟聚合与训练未并发，测试年依次处理，CPU6。特征 float32；仅记账数值 float64。无分钟中间表，parquet zstd，模型/预测只留最终版本。v1 源码与报告封存、原路径保留。130 个 v2 模型/预测组合已逐一核对 parquet 行数、模型特征数组与文件存在性；全部情景逐日断言现金、NAV 非负。每阶段和落盘后检查磁盘，低于 2GiB 抛错停止。\n\n运行汇总：`'+json.dumps(times,ensure_ascii=False)+'`。原聚合 870.33 秒（约 19.60 亿分钟行），两个月冒烟构建 1.30 秒、拟合 18.10 秒；细节与各模型耗时留在 research_log。')
    sections.append('下一步先补权威历史停牌/退市/涨跌停与公司行动现金事件，完成独立源抽查和真实可卖终点对账，再评估容量与执行。后续若继续识别压缩本身，应另做严格嵌套的 L2_raw+54滤波摘要控制；本次没有新增该模型。当前可以保留“存在可预测的截面信息”；不能据此认定低成本可交易 alpha，不能把 carry 正收益当现金结算收益；也没有理由由本次结果跳过 GBDT 直接投入复杂 MDFF 架构。')
    report_text='\n\n'.join(sections)+'\n'
    report_text=re.sub(r'\]\((?!https?://)([^)]+)\)',lambda m:']('+str((OUT/'reports'/m.group(1)).resolve())+')',report_text)
    (OUT/'reports/PHASE1_BASELINES_V2.md').write_text(report_text)
    disk_check();print('REPORT_V2_COMPLETE',free,flush=True)

if __name__=='__main__':main()
