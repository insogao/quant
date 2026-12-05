"""Seven-section Stage 3 reports, every conclusion starts with known limitations."""
import json
import numpy as np
import pandas as pd
from cb_research.config import REPORTS, OUT
from cb_research.revision_reports import table, summary, segmented

LIMIT=('**主要偏差与数据缺口：违约/退出与三板回收、实际票息、历史ST/财务/股本仍缺；'
       '来源 PUREBONDOR/债底与A余额的历史公开时点未认证；正股开盘由分钟汇总得到，复权/首笔时戳未核实；'
       '成交额常用容量下界，分钟VWAP集中于2026年近期存续券。以下是不含票息的本地价格路径条件模拟，不能当作实盘或独立样本外认证。** ')
END=('复现：`cb_research/.venv/bin/python -m cb_research.run --stage all`；已有匹配基准/A/C/方法修订时可用 '
     '`cb_research/.venv/bin/python -m cb_research.run --stage extended`；'
     '`cb_research/.venv/bin/python -m pytest cb_research/tests -q`；'
     '`cb_research/.venv/bin/python -m cb_research.compare OLD_BATCH NEW_BATCH`。本次止于第3阶段，不实施第4阶段。')


def write_extended_reports(dest,info,perf,ndlnames,anames,bnames,dnames):
    def csv(name):return pd.read_csv(dest/name)
    inc=csv('incremental_metrics.csv');cov=csv('extended_coverage.csv');dsr=csv('revised_dsr.csv');pbo=csv('revised_pbo.csv')
    rev=OUT/'runs'/info['revision_batch']
    version=(f"输入 `{info['input_version']}`；panel SHA256 `{info['panel_sha256']}`；代码 `{info['code_sha256']}`。\n"
             f"批次 `{info['batch']}`；基准 `{info['source_batch']}`；A/C `{info['factor_batch']}`；方法修订 `{info['revision_batch']}`。\n"
             '固定窗口2020-01-02—2026-09-30，S1至2022-07、S2为2022-08—2023-12、S3自2024-01。'
             '原始文件清单与哈希、派生哈希、源码和每项净值/账本随批次冻结；运行前后验证输入字节。')
    common_stats=(f"累计去重可投资策略选择 **N={info['N_selection']}**，相关聚类 **N_eff={info['N_eff']}**，"
                  f"相对来源方法修订批增加 **{info['selection_added']}** 个定义，本次执行新唯一选择 **{info.get('new_unique_selections_this_execution',info['selection_added'])}**；另有 **{info['sector_unmapped_definitions']}** 个无日净值行业定义单列。"
                  '成本/质量/公开时点压力、IC分档和流水线不计新选择；相同配置重跑去重。'
                  '相关距离与簇内等权沿用方法修订，DSR用簇间日Sharpe方差、偏度/峰度修正；仍是iid近似。'
                  '所有阈值事前固定，没有用全样本择优调参；S1/S2/S3为状态验证，不冒称嵌套样本外。')
    cluster_sizes=info.get('cluster_sizes',{})
    cluster_warning=(f"聚类从前批N_eff={info.get('previous_N_eff',14)}变为{info['N_eff']}；簇大小{cluster_sizes}。"
                     '稀疏同日D的历史零段与候选集变化会主导轮廓系数，N_eff降低不代表证据增强。'
                     '共同支持期与排除稀疏D的计算仅为方法敏感性，不删除失败选择或替换主计数。')
    common_stats += cluster_warning
    def emit(name,text):
        (REPORTS/name).write_text(text);(dest/'reports').mkdir(exist_ok=True);(dest/'reports'/name).write_text(text)
    def stat_tables(names):
        return table(dsr[dsr.strategy.isin(['dl50_monthly_clean',*names])][['strategy','DSR_effective_iid','N_selection','N_eff']])
    def increments(names):
        return table(inc[inc.strategy.isin(names)],['cagr_difference','increment_annual_mean','drawdown_improvement','relative_mdd'])
    def row(name,seg='ALL'):return perf[perf.strategy.eq(name)&perf.segment.eq(seg)].iloc[0]
    def gate(names):
        passed=[]
        for name in names:
            z=inc[inc.strategy.eq(name)].set_index('segment')
            if z.loc[['S1','S2','S3'],'cagr_difference'].gt(0).all() and z.loc['ALL','increment_hac_t']>1.96:
                passed.append(name)
        return passed
    ndlpass=gate(ndlnames);apass=gate(anames);bpass=gate(bnames);dpass=gate(dnames)
    # Stronger-than-DL pool increment gate already entails beating both market refs.
    defense=[]
    for name in ndlnames:
        stem=name.split('monthly')[0]+'monthly' if 'monthly' in name else name.split('weekly')[0]+'weekly'
        n=50 if '50_' in name else 20;f='monthly' if 'monthly' in name else 'weekly';reference=f'dl{n}_{f}_clean'
        for seg in ['ALL','S1','S2','S3']:
            a=row(name,seg);b=row(reference,seg)
            defense.append(dict(strategy=name,reference=reference,segment=seg,annual_excess=a.annual_return-b.annual_return,
                                mdd_improvement=a.max_drawdown-b.max_drawdown))
    defense=pd.DataFrame(defense);defense.to_csv(dest/'new_dl_comparison.csv',index=False)
    aa=row('ndl_rank50_monthly');ab=row('ndl_sum50_monthly')
    ndltext=(f"两种新双低共{len(ndlnames)}个主配置，跨段净增量门槛通过{len(ndlpass)}个。"
             f"排名和Top50月度年化{aa.annual_return:.2%}、MDD{aa.max_drawdown:.2%}；"
             f"直接和为{ab.annual_return:.2%}/{ab.max_drawdown:.2%}。"
             f"排名和月50的S2 MDD={row('ndl_rank50_monthly','S2').max_drawdown:.2%}，"
             f"优于传统{row('dl50_monthly_clean','S2').max_drawdown:.2%}；"
             f"但S3 MDD={row('ndl_rank50_monthly','S3').max_drawdown:.2%}，"
             f"较传统{row('dl50_monthly_clean','S3').max_drawdown:.2%}更深，债底保护未跨状态成立。"
             '低纯债溢价不能自动解释为信用安全，低价违约券也会出现很低甚至负的该溢价；C半仓仍应单独评估。')
    text=f'''# 第3阶段：新式双低（债底与股性）

## 1. 结论

{LIMIT}{ndltext} {"只列为有条件研究候选，未认证的债底历史时点禁止升级成可交易事实。" if ndlpass else "未获得替代传统双低的跨状态可投资增量证据。"}

### 收益汇总

{summary(perf,ndlnames)}

## 2. 数据版本和样本覆盖率

{version}
直接读取本地eastmoney_valuation.PUREBONDOR，单位是百分数，与SWAPOR/面板premium_pct同量纲。
核对 `PUREBONDOR=(来源价/PUREBONDVALUE−1)×100`；缺FCLOSE时仅在审计中由SWAPVALUE×(1+SWAPOR/100)还原来源价。
该还原价不进入策略信号，来源债底亦未变成事实。来源价和本地价误差另列，原始源不改写。

{table(cov,['pure_coverage','b_coverage','b_vol_coverage','d_vwap_coverage'])}

## 3. 分段结果表

{segmented(perf,ndlnames)}

同TopN/同调仓频率传统双低差值（S2/S3重点）：

{table(defense[defense.segment.isin(['S2','S3'])],['annual_excess','mdd_improvement'])}

## 4. 归因与信用事件暴露

先验1：同日可交易且PUREBONDOR有效的池内，两个百分位秩等权相加；先验2：两项百分数直接相加，均取最低N。
Top20/50×周/月全列；半仓版沿用C三硬预警任一命中后目标×0.5，差额留现金、不向其他券转移。
传统同覆盖对照 `ndl_common_dl*` 区分新增源缺失和排序定义变化。
信号T收盘、成交T+1；2024-07后有效VWAP，否则沿用已披露开盘回退与成本/容量。

{table(csv('new_dl_credit_exposure.csv').query("segment in ['S2','S3'] and bond_code == 128100"),['max_weight','mean_calendar_weight'])}

上表搜特；所有五只重点券见new_dl_credit_exposure.csv，实际持有日数、峰值与全段日均权重均列。
信用贡献见new_dl_credit_contributions.csv，尾部与全段最差券见credit_tail.csv；未命中重点券的信用结果仍未知。

{stat_tables(['ndl_rank50_monthly','ndl_sum50_monthly','ndl_rank50_monthly_half','ndl_sum50_monthly_half'])}

{table(pbo[pbo.family.str.startswith('ndl')])}

## 5. 敏感性测试

{summary(perf,['ndl_common_dl50_monthly','ndl_rank50_monthly_lag1','ndl_rank50_monthly_cost10','ndl_rank50_monthly_spread3','ndl_rank50_monthly_inclusive'])}

来源值滞后1日只检验数值稳健性，不能解决事后重算/历史公开时点问题；质量inclusive重新生成其池，A残差本身仍沿用已冻结主模型。
没有把其他先验输掉后的最佳新式版本命名主版本。宏观债底、信用和条款不可精确分离，来源纯债价值不代表可实现的违约回收值。

## 6. 本次新增的尝试次数

新式双低2定义×4TopN/频率×2风险处理=16个策略选择；同覆盖传统对照与执行/公开时点压力单列干扰敏感性。
{common_stats}

## 7. 未解决的问题

继续P1-08，新增P1-16开盘/复权时戳核验、P1-17纯债溢价异常/历史重算留痕；P0退出与回收优先。
不等待、不抓外部数据、不写cb_quant_db，不改cb_intraday。{END}
'''
    emit('STAGE3_NEW_DOUBLE_LOW.md',text)
    text=f'''# 第3阶段：因子A在传统双低池内排序与倾斜

## 1. 结论

{LIMIT}原A控制双低后的5日partial IC=0.0406、HAC t=7.05说明截面关联，仍需净增量确认。
本次8个先验配置跨段净增量门槛通过{len(apass)}个；通过清单：{', '.join(apass) if apass else '无'}。
{'池内应用可作为有条件候选，保留全部配置以防胜者偏差。' if apass else '两种自然用法仍不足以支持可投资独立增量，A只用于相对价值观察，不进入主收益组合。'}

### 收益汇总

{summary(perf,anames)}

## 2. 数据版本和样本覆盖率

{version}
使用已冻结factor_a_main，不重估模型或用未来收益定方向；候选规模公开时点风险与原A相同。
2N池先按传统双低取2N，随后只在其中按低残差取N；缺A不从2N外补券，若少于N则对有效券等权。
倾斜版保持原DL N名单，按可观察A排序的最好/最差各floor(n_valid/3)分别1.5/0.5，中间和缺A为1，池内归一使目标合计100%。

## 3. 分段结果表

{segmented(perf,anames)}

## 4. 相对dl50月度的净增量与回撤

{increments(anames)}

CAGR差是两个可投资净组合年化之差；增量t是配对日净收益差均值的HAC(5)t，非两个独立样本t。
relative_mdd为两组合净值比的最大回撤，drawdown_improvement为两者各自段内MDD差；正值表示改善。
事前统一门槛：对dl50月度S1/S2/S3 CAGR差均正且ALL增量t>1.96，不能事后只用最好频率。
IC统计信息、独立alpha和风险分散是不同命题；原A深回撤分散在多券多期，不能仅靠池内排序消除。

{stat_tables(anames)}

{table(pbo[pbo.family.str.startswith(('A_pool','A_tilt'))])}

## 5. 敏感性测试

{summary(perf,['ap_pool50_monthly_cost10','ap_pool50_monthly_spread3','ap_pool50_monthly_inclusive'])}

TopN/频率并列无调参，成本10bp、价差×3、inclusive单列；倾斜总敞口与原池一致，改变权重不会偷偷加杠杆。
A模型余额、信用/条款遗漏与样本内拟合风险仍在；已有条件IC不能代替严格样本外。

## 6. 本次新增的尝试次数

2用法×Top20/50×周/月=8个策略选择；重跑与执行敏感性不另计。{common_stats}

## 7. 未解决的问题

P1-02/08/10/11/12仍适用；当前无完整可靠余额/评级/信用条款的历史可知版本。
{END}
'''
    emit('STAGE3_A_IN_POOL.md',text)
    bic=csv('b_ic.csv');bpartial=csv('b_partial_ic.csv');bq=csv('b_quintiles.csv')
    text=f'''# 第3阶段因子B：个股正股因子按弹性映射

## 1. 结论

{LIMIT}没有历史流通股本，换手率用20日平均成交额的对数替代，带规模/流动性混杂；不能称真实换手率。
B是每只转债对应正股的个股信息；此前行业启动在S2失败不直接否定B，也不允许用行业2026快照给B倒填历史。
本次10个可投资增强/过滤配置跨段增量门槛通过{len(bpass)}个，清单：{', '.join(bpass) if bpass else '无'}。
{'有条件候选仍需通过低Delta逻辑与样本外确认。' if bpass else '未获得稳定替代或增强dl50月度的证据；原始IC显著也不能直接升级为alpha。'}

### 收益汇总

{summary(perf,bnames)}

## 2. 数据版本和样本覆盖率

{version}
正股本地数据止于2026-09；完整交易日网格，无停牌填收益、无窗口跳日，20/60动量、5日反转、60日年化波动需对应完整历史。
先验方向：20/60正动量、5日反转、低波动、低成交额代理。全部乘BS近似Delta×平价/价格，Delta使用T收盘60日波动与剩余期限、2%利率先验。
B在T收盘形成，T+1交易；正股拆分/分红通过本地as-of复权因子，可靠公开时点仍待核验。

{table(cov[['segment','eligible_days','b_coverage','b_vol_coverage']],['b_coverage','b_vol_coverage'])}

## 3. 分段结果表

{segmented(perf,bnames)}

## 4. IC、五分组、平价与Delta逻辑检验

{table(bic[bic.bucket.eq('all') & bic.horizon.eq(5)],['rank_ic','q1_q5'])}

{table(bic[bic.segment.eq('ALL') & bic.horizon.eq(5) & bic.bucket.ne('all')],['rank_ic','q1_q5'])}

平价<80、80—120、≥120，另直接检验Delta<0.3与≥0.7。低Delta档若也显著且不弱于高档，不能宣称“按Delta映射”的传导逻辑被验证。
Delta低时乘权减少幅度，但截面排序仍可能主要选债性/低平价风格；故同时控制双低、平价和映射弹性的秩及平方项，给出事后partial IC：

{table(bpartial[bpartial.horizon.eq(5)],['partial_rank_ic'])}

{table(bq[bq.segment.eq('ALL') & bq.horizon.eq(5) & bq.bucket.eq('all')],['mean_return'])}

Q1为低得分强方向；IC/五分组为T+1开盘至T+h收盘的无成本诊断，缺下一开盘留现金、缺末价保留最后标记，最后h日没有完整窗口记NA。
5/20日、全部分档和逐日样本数在b_ic/b_quintiles/b_daily.csv，按交易日均值HAC(h)，截面至少15券、partial至少30券，不把债券日当独立样本。
增强：先DL100再B50；过滤：原DL50内最差可观察三分之一目标归零留现金、不补券，缺B保持中性。

{increments(bnames)}

{stat_tables(bnames)}

B每个信号/用法只有一个Top50月参数，PBO记不适用；不能把五个经济假设或两种处理混为同参数家族。

## 5. 敏感性测试

{summary(perf,['b_mom20_pool50_monthly_cost10','b_mom20_pool50_monthly_spread3','b_mom20_pool50_monthly_inclusive'])}

20/60动量和5日反转同时并列，未事后反转方向；无财务质量/审计数据，未伪造这些因子。
个股映射与行业启动关系仅作解释；不因前者失败自动切换后者信号，也不利用行业快照参与排序。

## 6. 本次新增的尝试次数

5信号×2用法=10个可投资选择；分档/期限/partial IC为同信号诊断，不额外当策略选择。
{common_stats}

## 7. 未解决的问题

P1-07流通股本/市值，P1-09复权与停牌时戳，P1-10/11历史ST财务仍缺；新增P1-16核验真实开盘来源。
{END}
'''
    emit('STAGE3_FACTOR_B.md',text)
    dic=csv('d_ic.csv');dq=csv('d_quintiles.csv');dp=csv('d_partial_ic.csv')
    text=f'''# 第3阶段因子D：隔夜跳空消化与严格成交时点

## 1. 结论

{LIMIT}D的同日VWAP支持样本极稀疏，集中2026年，S1/S2没有该执行口径，不能把不可交易的开盘至收盘预测力当收益。
T开盘才知道u，本次绝不按T开盘成交；日频延迟版在T+1执行，同日版从09:31—09:45窗口买入、收盘退出，缺分钟留现金。
日频可投资版本跨段净增量门槛通过{len([n for n in dpass if 'intraday' not in n])}个；同日版只有支持期条件模拟，不作跨S1/S2有效性宣称。
无论原始IC多强，u含−g_b，必须与普通转债开盘缺口反转区分；partial结果与净成本结果并列。

### 收益汇总（共同日历；同日版S1/S2为缺数据现金，非有效性）

{summary(perf,dnames)}

## 2. 数据版本和样本覆盖率

{version}
定义 `g_s=复权正股open_T/复权close_(T−1)−1`，`g_b=open_CB,T/close_CB,T−1−1`，
`u=Delta_(T−1)×平价_(T−1)/债价_(T−1)×g_s−g_b`。
昨日Delta、平价/债价、溢价分档与可交易资格全部lag1；缺昨天完整栏不跨日回填。只用今天open和昨日信息构建u，不用今天close/估值/成交额筛选。
正股open来自分钟汇总，是否准确为集合竞价/首笔价以及何时可知待P1-16核验。同日版是该字段在09:31前可观察的条件模拟。

{table(cov[['segment','d_signal_days','d_vwap_observed','d_vwap_eligible','d_vwap_coverage','d_no_close_given_signal']],['d_vwap_coverage'])}

## 3. 分段结果表与执行口径

{table(csv('d_vwap_year.csv'),['vwap_coverage'])}

{segmented(perf,dnames)}

{table(csv('d_supported_era_metrics.csv')[['strategy','sample','annual_return','sharpe','max_drawdown','total_return','turnover','unfilled_ratio']],['annual_return','max_drawdown','total_return','unfilled_ratio'])}

第一执行组：T+1，正常引擎2024-07前开盘、后有VWAP则用下一日窗口，否则开盘回退；T开盘u已早于执行一天。
第二执行组：同日只限2024-07后，严格已有15条1分钟且单位检查通过的09:31—09:45 VWAP，不回退T开盘；Top20/50先按u>0选，缺分钟各自留现金，不按事后覆盖补券。
同日版买入限额≤窗口成交额10%，卖出限额≤当日成交额下界10%，双边佣金/价差/冲击；缺收盘或限额未卖出按账本持有至下一可退出收盘，不事后取消买入。
价格为均价与收盘成交假设，未知排队、涨停、收盘拍卖深度；同日资金一般不可整笔参与该VWAP，同日版不能称真实成交验收。

## 4. 不同收益期限、分档与机械反转控制

{table(dic[dic.bucket.eq('all')],['rank_ic','q1_q5'])}

`d_open_close` 是不可按T开盘成交的上界诊断；`d_vwap_observed`只在事后有窗口样本内计算，含覆盖选择偏差；
`d_vwap_cash`对所有开盘已选合格券缺VWAP留现金；`d_close_nextclose`为T收盘至T+1收盘；`d_nextopen_close`为T+1开盘至该日收盘。
以上为无成本预测诊断，不与净组合CAGR混用；close/nextopen期限保留末价，窗口末日不能补未来收益。

{table(dic[dic.segment.eq('ALL') & dic.signal.eq('d_nextopen_close') & dic.bucket.ne('all')],['rank_ic','q1_q5'])}

固定溢价<30/≥30（昨日），跳空up/down/flat，|g_s|<0.5%、0.5—2%、≥2%。完整所有交叉期限的分档在d_ic.csv，不事后挑最大t。
按交易日截面均值HAC(1)，不能把成千上万债券日当IID。下表控制g_s、g_b、昨日溢价与Delta的秩/平方项；因u由其组合而成，partial仍只是非线性残余关联，不证明新闻消化因果。

{table(dp,['partial_rank_ic'])}

{table(dq[dq.segment.eq('ALL') & dq.signal.isin(['d_vwap_observed','d_nextopen_close']) & dq.bucket.eq('all')],['mean_return'])}

{increments(dnames)}

## 5. 敏感性与统计校正

{summary(perf,['d_score_nextopen50_gross','d_score_nextopen50_cost10','d_score_nextopen50_spread3','d_vwap_intraday50_gross','d_vwap_intraday50_cost10','d_vwap_intraday50_spread3'])}

零摩擦（佣金/价差/冲击为零）、佣金10bp和价差×3是执行干扰敏感性，不计新策略选择。
原始u>0及正股向上跳空≥0.5%的两先验延迟版、Top20/50全列；同日版和延迟版分开，不能事后只选最高收益期限。
同日版ALL共同日历包含2024-07之前现金，仅用于同一投资期的参照；DSR的样本长度和PBO仅使用2024-07后支持期。
低覆盖会使净策略多数时间留现金，也会改变与持有型dl50的风险比较；不按事后有分钟的券重新筛出“可交易池”。

{stat_tables(dnames)}

{table(pbo[pbo.family.str.startswith(('d_','D_'))])}

## 6. 本次新增的尝试次数

延迟2定义×2TopN=4，09:31—09:45同日2TopN=2，共6个策略选择；期限和分档仅诊断。
{common_stats}同日版与全样本选择矩阵聚类的零填充历史会影响相关性，N_eff仍为方法敏感估计，不能认证分钟策略的独立性。

## 7. 未解决的问题

P1-03分钟覆盖、P1-09正股复权/停牌，新增P1-16首笔开盘时点和除权参考价、P1-18窗口/收盘实际成交深度。
无外部补采；未查看或修改cb_intraday，不扩展至更细的日内研究。{END}
'''
    emit('STAGE3_FACTOR_D.md',text)
    # Synthesis values come from frozen prior revision plus this run, never from
    # a hand-picked strategy path or from a separately changed local dataset.
    aic=pd.read_csv(rev/'a_partial_ic.csv');a5=aic[aic.segment.eq('ALL') & aic.horizon.eq(5)].iloc[0]
    conclusions=[
        dict(研究='传统双低',是否有效='条件有效',分段='S1/S3正收益，S2亏损',证据=f"dl50月年化{row('dl50_monthly_clean').annual_return:.2%}；PBO见表",推荐用途='选券核心基准'),
        dict(研究='A独立/排名合成',是否有效='截面有效；净增量未证实',分段='条件IC三段同正；收益回撤不稳定',证据=f"partial IC {a5.partial_rank_ic:.4f} / t {a5.partial_rank_ic_hac_t:.2f}；独立增量t≤1.37",推荐用途='相对价值观察'),
        dict(研究='C信用防御',是否有效='部分防御价值',分段='特定信用尾部，非普遍MDD改善',证据='dl50月半仓MDD约-19.47%；完整误杀率NA',推荐用途='风险券半权重/风险预算'),
        dict(研究='中位数温度',是否有效='未证实择时',分段='删除2024低点后全部年化超额负',证据='有效独立周期不足；固定版以收益换回撤',推荐用途='仓位观察，不自动择时'),
        dict(研究='板块启动',是否有效='未通过',分段='S2失败；0/3先验跨段过门',证据='行业快照前视、个股映射另检验',推荐用途='放弃当前可交易规则'),
        dict(研究='新式双低',是否有效=f'{len(ndlpass)}/16配置通过净增量门槛',分段='详见S2/S3回撤/信用暴露',证据='债底PIT未认证；DSR/PBO见下',推荐用途='有条件候选' if ndlpass else '观察，不替代双低'),
        dict(研究='A池内应用',是否有效=f'{len(apass)}/8配置通过净增量门槛',分段='配对增量t和各段见A池内报告',证据='2N先筛及1.5/0.5倾斜，无调参',推荐用途='有条件增强候选' if apass else '观察，不进收益组合'),
        dict(研究='B个股映射',是否有效=f'{len(bpass)}/10配置通过净增量门槛',分段='个股5/20日IC与低Delta证伪并列',证据='成交额替代换手，partial控制DL/平价/弹性',推荐用途='有条件候选' if bpass else '观察，放弃当前增强规则'),
        dict(研究='D跳空消化',是否有效=f'{len([n for n in dpass if "intraday" not in n])}/4延迟配置通过',分段='同日仅2024-07后且覆盖稀疏',证据='不可成交open诊断与VWAP/延迟净收益分离',推荐用途='仅观察，时点/分钟补验后再议')]
    pd.DataFrame(conclusions).to_csv(dest/'stage3_conclusions.csv',index=False)
    candidates=['传统双低：保留Top20/50×周/月候选网格，dl50月度作为固定比较基准，避免按全期赢家挑参数。',
                'C半仓风险预算：预先固定三项可观察硬预警；风险券目标减半留现金，作为防御模块，承认完整误杀率未知。']
    if ndlpass:candidates.append('新式双低仅条件候选：'+', '.join(ndlpass)+'；须先核验来源债底PIT，不能因样本内胜出直接替代传统双低。')
    if apass:candidates.append('A池内条件候选：'+', '.join(apass)+'；保留同家族参数并继续样本外确认。')
    if bpass:candidates.append('B条件候选：'+', '.join(bpass)+'；个股传导须通过低Delta逻辑复核，不能仅靠原始IC。')
    picks=['c_half_dl50_monthly','a50_monthly_main','median_dl50_price_fixed_cash0','ndl_rank50_monthly','ndl_sum50_monthly','ap_pool50_monthly','ap_tilt50_monthly',*bnames,'d_score_nextopen50','d_vwap_intraday50']
    text=f'''# 第3阶段研究汇总与第4阶段候选清单

## 1. 结论

{LIMIT}数据缺口不等待；本次完成新式双低、A池内、B、D和全部第3阶段汇总，未实施第4阶段组合。
是否有效须分清截面统计、跨状态可投资净增量、防御与可成交性，不能把高IC或高DSR单独当alpha。

### 收益汇总

{summary(perf,picks)}

## 2. 数据版本和样本覆盖率

{version}
{table(cov,['pure_coverage','b_coverage','b_vol_coverage','d_vwap_coverage'])}

## 3. 全部因子与想法结论表

{table(pd.DataFrame(conclusions))}

## 4. 证据强度与第4阶段候选

统一净增量门槛：对dl50月度S1/S2/S3 CAGR差均正、ALL配对日净收益差HAC(5)t>1.96。
这项严于只跑赢000832/等权，但仍不是样本外认证，C作为防御模块不按收益门槛筛掉。

{chr(10).join('- '+x for x in candidates)}

A独立/合成、市场温度、板块启动和D当前不列核心收益来源；B未过门规则不进入组合。
若新式双低或A池内通过，也只能列条件候选，先检查信用/风格和时点局限。此处仅给候选及理由，没有拟合组合权重。

{stat_tables(picks)}

{table(pbo)}

{cluster_warning}

{table(csv('extended_cluster_sensitivity.csv'))}

{table(csv('dsr_unmapped_sensitivity.csv').query("strategy in ['dl50_monthly_clean','ndl_rank50_monthly','ap_tilt50_monthly','b_vol60_pool50_monthly']"))}

DSR是正Sharpe相对多重选择基准的概率近似，非相对dl50超额显著概率；PBO只在同信号TopN/频率内比较，不能把高PBO等同无效。
B每个定义/用法只有一个参数点，PBO不适用；3个无日路径行业定义加到独立试验数的压力表见dsr_unmapped_sensitivity.csv。

## 5. 归因与敏感性纪律

新式双低同覆盖传统对照、C半仓和五只重点券权重/贡献；A同池重排与预算中性倾斜；B平价/Delta、控制DL/平价/弹性的partial IC；
D不可交易开盘收益、同日严格VWAP与次日执行明确分离，控制转债缺口自身反转。统计原始结果与全部失败版本都归档。
执行压力只检验先验代表配置，不根据成本压力再挑新信号；未重算未知真实票息、违约回收与财务事实。

## 6. 尝试数与复现

本批主选择：新式双低16、A池内8、B10、D6，共40；其余为诊断/干扰敏感性，不改写旧日志。
{common_stats}
新增请求P1-16开盘/复权时戳、P1-17债底历史重算留痕、P1-18窗口/收盘可成交深度；P1-07/08和P0尾部继续优先。
{END}

## 7. 未解决的问题

完整历史时点、票息/退出实际损失、正股股本和分钟覆盖仍是主要限制。第4阶段只能在这些限制显式保留的前提下后续开展。
本次不抓外部数据、不写数据库、不修改cb_intraday，交付后停止。
'''
    emit('STAGE3_SUMMARY.md',text)
    write_overview(dest,info,perf)


def write_overview(dest, info, perf):
    """Self-contained, theme-aware comparison artifact; no network or server."""
    from html import escape
    examples=[('000832','index000832'),('等权','equal_weekly_clean'),('传统双低50月','dl50_monthly_clean'),
              ('新双低排名50月','ndl_rank50_monthly'),('新双低直接和50月','ndl_sum50_monthly'),
              ('A池内重排50月','ap_pool50_monthly'),('A池内倾斜50月','ap_tilt50_monthly'),
              ('B动量20池内','b_mom20_pool50_monthly'),('D次日50','d_score_nextopen50'),('D同日VWAP50','d_vwap_intraday50')]
    rows=[]
    allrows=perf[perf.segment.eq('ALL')].set_index('strategy')
    scale=max(.20,max(abs(float(allrows.loc[name,'annual_return'])) for _,name in examples))
    ddscale=max(abs(float(allrows.loc[name,'max_drawdown'])) for _,name in examples)
    for label,name in examples:
        a=allrows.loc[name];value=float(a.annual_return);dd=float(a.max_drawdown)
        width=abs(value)/scale*48;left=50 if value>=0 else 50-width
        color='var(--chart-1)' if value>=0 else 'var(--destructive)'
        rows.append(f'<div class="row"><span>{escape(label)}</span><div class="metric"><i class="zero"></i>'
            f'<i class="bar" style="left:{left:.2f}%;width:{width:.2f}%;background:{color}"></i><b>{value:.2%}</b></div>'
            f'<div class="metric"><i class="bar drawdown" style="width:{abs(dd)/ddscale*100:.2f}%"></i><b>{dd:.2%}</b></div></div>')
    html='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>html,body,main{background:transparent;margin:0;padding:0}main{font-family:var(--font-sans);color:var(--foreground);font-size:13px}.row{display:grid;grid-template-columns:142px 1fr 1fr;gap:12px;align-items:center;min-height:32px}.head{color:var(--muted-foreground);font-size:12px;border-bottom:1px solid var(--border);margin-bottom:8px}.metric{position:relative;height:25px}.metric b{position:absolute;inset:3px 4px;text-align:right;font:12px var(--font-mono);color:var(--foreground);text-shadow:0 0 4px var(--background)}.bar{position:absolute;top:3px;height:20px;border-radius:3px;opacity:.65}.drawdown{left:0;background:var(--chart-2);opacity:.35}.zero{position:absolute;left:50%;top:0;bottom:0;border-left:1px solid var(--border)}p{font-size:11px;color:var(--muted-foreground);line-height:1.6;margin:10px 0 0}@media(max-width:480px){.row{grid-template-columns:112px 1fr 1fr;gap:6px;font-size:11px}.metric b{font-size:10px}}</style>
<main aria-label="第3阶段主要版本全期年化及最大回撤比较"><div class="row head"><span>2020-01—2026-09</span><span>ALL年化（零轴居中）</span><span>全期最大回撤</span></div>'''+''.join(rows)+f'<p>净价格收益，含模型成本；同一日历比较。D同日版在2024-07前为现金，不能表示该段有效性。<br>冻结批次：{escape(info["batch"])}</p></main></html>'
    (dest/'reports'/'STAGE3_OVERVIEW.html').write_text(html)
    (REPORTS/'STAGE3_OVERVIEW.html').write_text(html)
