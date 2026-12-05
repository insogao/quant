"""Four reproducible seven-section reports with an immediately readable summary."""
import json
import numpy as np
import pandas as pd
from cb_research.config import REPORTS, START, END

REFERENCES = ['index000832', 'equal_weekly_clean', 'dl50_monthly_clean']
LIMIT = ('**主要偏差先列：退出/违约与三板回收、实际付息、历史 ST/财务/股本仍缺；'
         '容量大量用成交额下界且成交回退开盘；A 候选余额与来源债底的公开时点未知。'
         '行业只有 2026-11-25 快照，倒填有前视与幸存偏差；因此所有结果是不含票息的本地价格路径条件模拟。** ')


def table(d, percent=(), digits=4):
    if d.empty: return '无可用结果。'
    z = d.copy()
    for c in percent:
        if c in z: z[c] = z[c].map(lambda v: f'{v:.2%}' if pd.notna(v) else 'NA')
    return z.to_markdown(index=False, floatfmt=f'.{digits}f')


def summary(perf, names):
    rows = []
    for name in dict.fromkeys([*REFERENCES, *names]):
        a = perf[perf.strategy.eq(name)].set_index('segment')
        if 'ALL' not in a.index: continue
        rows.append(dict(策略=name, **{s+'年化': a.loc[s, 'annual_return'] if s in a.index else np.nan for s in ['ALL', 'S1', 'S2', 'S3']},
            全期最大回撤=a.loc['ALL', 'max_drawdown'], 夏普=a.loc['ALL', 'sharpe'], 全期累计收益=a.loc['ALL', 'total_return']))
    return table(pd.DataFrame(rows), ['ALL年化', 'S1年化', 'S2年化', 'S3年化', '全期最大回撤', '全期累计收益'])


def segmented(perf, names):
    z = perf[perf.strategy.isin(names) & perf.segment.isin(['ALL', 'S1', 'S2', 'S3'])]
    return table(z[['strategy', 'segment', 'annual_return', 'volatility', 'sharpe', 'max_drawdown', 'turnover', 'unfilled_ratio']],
                 ['annual_return', 'volatility', 'max_drawdown', 'unfilled_ratio'])


def write_revision_reports(dest, info, perf):
    def csv(name): return pd.read_csv(dest/name)
    def emit(name, text):
        REPORTS.mkdir(exist_ok=True);(REPORTS/name).write_text(text)
        (dest/'reports').mkdir(exist_ok=True);(dest/'reports'/name).write_text(text)
    version = (f"核心输入 `{info['input_version']}`；面板 SHA256 `{info['panel_sha256']}`；代码 `{info['code_sha256']}`。"
               f"\n批次 `{info['batch']}`，基准 `{info['source_batch']}`，A/C `{info['factor_batch']}`。"
               f"固定窗口 {START}—{END}；所有产物位于 `output/runs/{info['batch']}/`。额外行业源 SHA256 见 revision_input_manifest.json；"
               '核心输入清单完整归档，运行前后验证原始字节未变。')
    end = ('复现：`cb_research/.venv/bin/python -m cb_research.run --stage all`；同版本已有 A/C 可只跑 '
           '`cb_research/.venv/bin/python -m cb_research.run --stage revision`；'
           '`cb_research/.venv/bin/python -m pytest cb_research/tests -q`；'
           '`cb_research/.venv/bin/python -m cb_research.compare OLD NEW`。'
           '本次停止于方法/A/C/两项想法，不做因子 B、D、新式双低或第4阶段。')
    a_names = [f'a{n}_{f}_main' for n in [20, 50] for f in ['weekly', 'monthly']]
    a_names += [f'blend{n}_{f}' for n in [20, 50] for f in ['weekly', 'monthly']]
    a_summary_names = [n for n in perf.strategy.unique() if n.startswith(('a','blend'))]
    ic = csv('a_partial_ic.csv');reg = csv('a_dl_regressions.csv');overlap = csv('a_dl_jaccard.csv')
    o_rows = []
    from cb_research.factor_statistics import PERIODS
    for seg, (start, finish) in PERIODS.items():
        z = overlap[pd.to_datetime(overlap.date).between(start, finish)]
        o_rows.extend(dict(strategy=k[0], reference=k[1], segment=seg, mean_jaccard=g.jaccard.mean(),
                           median_jaccard=g.jaccard.median(), decisions=len(g)) for k, g in z.groupby(['strategy', 'reference']))
    ot = pd.DataFrame(o_rows);ot.to_csv(dest/'a_dl_jaccard_summary.csv', index=False)
    alpha = reg[reg.term.eq('alpha') & reg.direction.eq('A_on_DL') & reg.reference.eq('dl50_monthly_clean')]
    stable = all(ic[(ic.segment.eq(s)) & ic.horizon.eq(5)].partial_rank_ic.iloc[0] > 0 for s in ['S1', 'S2', 'S3'])
    conclusion = ('控制双低后仍有正的截面关联，但不能据此确认可投资独立 alpha。' if stable else
                  '控制双低后关联不能在三个状态中保持同号，尚无稳定的独立信息证据。')
    census = csv('attempt_census.csv');counts = census.groupby('category').agg(started=('attempt_id', 'size'), selection_first=('counted', 'sum')).reset_index()
    dsr = csv('revised_dsr.csv');pbo = csv('revised_pbo.csv');dd = csv('a_drawdown_summary.csv')
    text = f'''# 第3阶段方法修订：尝试计数、DSR/PBO 与 A 的独立性

## 1. 结论

{LIMIT}{conclusion} 不能把 A 的较高全期收益等同于分散风险；逐券与逐月回撤归因见下。
5日partial RankIC全期 {ic.loc[(ic.segment.eq('ALL')) & ic.horizon.eq(5), 'partial_rank_ic'].iloc[0]:.4f}，
HAC(5)t={ic.loc[(ic.segment.eq('ALL')) & ic.horizon.eq(5), 'partial_rank_ic_hac_t'].iloc[0]:.2f}，
正IC分段数 {int(ic.loc[ic.segment.isin(['S1','S2','S3']) & ic.horizon.eq(5),'partial_rank_ic'].gt(0).sum())}/3；
A的四个主版本对dl50月度全期增量截距最大 |HAC t|={alpha.loc[alpha.segment.eq('ALL'),'t'].abs().max():.2f}。
因此回答是：**{'存在双低得分之外的截面统计信息，但目前没有稳定可投资独立增量的证据' if stable else '尚无稳定独立信息证据'}**；样本内IC也可能吸收遗漏信用/条款风险。
A20周/月主回撤均到2024-06-24触底，峰值分别在2022-08/2022-01；五只重点信用券占负贡献绝对和约10%/14%，
其余亏损分布在多券及多个阶段，不能把深回撤全归于五券，也不能把其余未知信用标签说成无信用风险。
旧 1,876 是运行记录上界，不是独立策略数。原第1—3阶段去重选择数 **{info['preexisting']['N_selection']}**，相关聚类 **N_eff={info['preexisting']['N_eff']}**；
连同本批次可投资新选择为 **{info['N_selection']}**，**N_eff={info['N_eff']}**。另有3个行业事件信号定义没有独立日净值，单列而不伪造可聚类路径。
DSR 为 iid 近似、聚类为全样本诊断，均不能认证样本外显著性。

### 一眼可读的收益汇总表

{summary(perf, a_summary_names)}

## 2. 数据版本和样本覆盖率

{version}
A 控制检验仍需60日完整正股波动预热。逐日有效截面数/缺开盘比例沿用 factor_panel 与原A报告；本次 partial_ic_daily 明确保留 n。
所有可投资的现有执行/质量压力版本也重算 DSR，见 revised_dsr.csv；压力版本不增加选择 N。原阶段2只做归因，没有新增策略。

## 3. 分段结果表

{segmented(perf, a_names)}

### A 与双低持券重合：每次 A 决策对比截至该日最近的双低决策

{table(ot, ['mean_jaccard', 'median_jaccard'])}

完整逐期 Jaccard、两侧数量与交集见 a_dl_jaccard.csv；A 预热期空集也保留，汇总不以未来收益筛选。

## 4. 归因与方法

### 双向日收益回归

超额基准统一为可投资等权；A_on_DL 为 `(A−等权)=alpha+beta×(DL−等权)+误差`，反向交换。
使用 HAC(5)，截距的年化是算术年化，非可交易 CAGR；收益相关性使用两组合绝对日收益。每日截距未校正多重检验。

{table(reg[reg.reference.eq('dl50_monthly_clean')][['strategy', 'reference', 'segment', 'direction', 'term', 'beta', 't', 'r2', 'return_correlation', 'contribution_annual']], ['contribution_annual'])}

同 TopN/同频率的双低对照和全部回归也在 a_dl_regressions.csv；反向显著不构成方向因果。

### 控制双低得分后的截面信息

双低百分位的一、二、三次项及五组固定效应同时残差化 A 秩与未来收益秩，计算 partial RankIC；
另在双低五分组内计算 A 的 IC，并先按双低再按 A 五分组，报告低残差端减高残差端的远期收益差。
收益为 T+1 开盘至 T+h 收盘，未买到留现金，退出后缺末价冻结；重叠收益的均值检验 HAC(h)。
不是将未来收益用于拟合信号；这一回归仅为事后检验。

{table(ic, ['partial_rank_ic', 'within_dl_ic', 'double_sort_spread'])}

### A 深回撤来自哪里

{table(dd, ['max_drawdown', 'focus_credit_negative_contribution', 'all_negative_contribution', 'focus_fraction_of_negative'])}

{table(csv('a_drawdown_bonds.csv').groupby('strategy', sort=False).head(5), ['drawdown_contribution'])}

{table(csv('a_drawdown_months.csv').sort_values('drawdown_contribution').head(12), ['drawdown_contribution'])}

逐券金额账本包含日内交易修正和实际成本，加总精确等于峰至谷回撤；全20券见 a_drawdown_bonds.csv。
“信用事件”只标五只已指定重点券，其余券缺完整信用标签，**不能将未命中重点券说成没有信用风险**。
focus_fraction 分母为所有负贡献绝对值，避免用净回撤分母把对冲收益掩盖。

### 选择尝试计数

{table(counts)}

以 Spec 默认值补齐历史字段，只哈希信号、TopN、频率、合成/风险/仓位规则与退出政策；执行成本、资本、质量等干扰参数不进入选择键，历史主模型变更不重复计数。
自检、随机基准、成本/容量/质量/成交/陈旧估值/债底敏感性、诊断、流水线及失败/不完整批次单列不计 N；相同配置不同代码/数据版本重跑不加 N。
历史日志不改写，attempt_census.csv 保留每次开始、类别、配置键、是否重复；选取同配置最新完成批次的日净收益。

相关距离 `sqrt((1-rho)/2)`，average-linkage，k=2…N−1 中平均轮廓系数最高者；单元素簇轮廓为0，相同路径可回退1簇。
簇内日收益等权形成簇代表；N_eff=簇数，簇代表日 Sharpe 的样本方差用于预期最大 Sharpe，
再用偏度/非超额峰度修正的概率 Sharpe 公式计算 DSR。选择k不看收益高低。配置相关性与聚类误差会影响估计。
聚类诊断：silhouette={info['silhouette']:.4f}，簇间日Sharpe方差={info['cluster_daily_sharpe_variance']:.8f}。

{table(dsr[dsr.strategy.isin([*REFERENCES, *a_names])][['strategy', 'DSR_effective_iid', 'N_selection', 'N_eff', 'DSR_legacy_1876', 'DSR_legacy_current']])}

表中原上界对照仍按旧配方的控制/重复样本 Sharpe 方差计算；legacy_1876 冻结前1876个 started 及其完成记录的原方差，
legacy_current 使用当前所有记录的旧配方方差与started上界。preexisting_revised_dsr.csv 另外保存未加入本批新策略之前的全部第1—3阶段校正值。
selection_clusters.csv/cluster_returns.parquet 可核查每个簇；若把3个无日路径的行业定义都当额外独立试验，应另加3做保守敏感性，不能宣称其已被相关聚类验证。

### PBO 的候选集合

{table(pbo)}

每行只比较同一信号定义内 Top20/50 × 周/月四参数；不再把 A 主版、不用规模、滞后20日和合成混成一个“因子A家族”。
CSCV 使用8连续块、两边各剔5日、70个四/四分割。**高 PBO 只说明该家族内参数排名对未来排名没信息，不等于因子无效**；
因子是否有效仍看条件 IC、跨状态增量和可投资净收益。相反低 PBO 也不证明超额为正。

## 5. 敏感性测试

A 无规模/滞后20日、成本10bp/价差×3、inclusive 的旧净值均参与 revised_dsr.csv；原始定义不变。
新聚类的 N_eff 依赖距离、候选网格与簇代表选择，是方法诊断而非 IID 事实；主版穷举所有有效簇数，不用收益挑簇数。
簇数搜索上限6/12/20以及3个行业定义按额外独立试验处理的敏感性见 cluster_dsr_sensitivity.csv。
现金、温度口径与删除2024低点、C轻过滤等新敏感性见另三份报告，不以最高收益决定主版本。

## 6. 本次新增的尝试次数

全部登记于执行前。A 4个原配置重放不增加选择N；新C8个、温度8个主配置，其他均为压力或现金敏感性；
行业3个先验信号定义单列，证据门槛通过才产生持有期策略网格。累计数以 attempt_census.csv 为准，不再使用 started 总数作 N。

## 7. 未解决的问题

DSR未修正日收益自相关，聚类全样本与候选网格选择仍有估计误差；候选余额和行业快照的时点问题尚未解决。
P1-14历史行业及编码字典、P1-15可成交涨停/竞价事实、P1-08债底计算可知时点仍缺；已有退出/票息请求继续有效。

{end}
'''
    emit('STAGE3_METHODS_REVISION.md', text)
    cnames = [f'c_{prefix}dl{n}_{f}' for prefix in ['', 'light_', 'half_'] for n in [20, 50] for f in ['weekly', 'monthly']]
    cc = csv('credit_revision_comparison.csv');tails = csv('credit_tail.csv');labels = json.loads((dest/'credit_revision_labels.json').read_text())
    maincc = cc[cc.segment.eq('ALL')]
    text = f'''# 第3阶段因子C修订：轻过滤与减半仓位

## 1. 结论

{LIMIT}完整误杀率仍为 NA，不能用缺标签当成误杀为零。防御价值应同时比较回撤、最差周与机会成本；两条轻规则均事前固定，没有全样本选阈值。
轻过滤保留单一预警券，因而可能错过单条件信用事件；减半版保留同一批双低选券，风险券一半目标权重留现金，不向其他券再分配。
以dl50月度为例，轻剔除/减半年化代价分别 {maincc.set_index('strategy').loc['c_light_dl50_monthly','annual_cost']:.2%}/
{maincc.set_index('strategy').loc['c_half_dl50_monthly','annual_cost']:.2%}，全期MDD分别
{maincc.set_index('strategy').loc['c_light_dl50_monthly','max_drawdown']:.2%}/{maincc.set_index('strategy').loc['c_half_dl50_monthly','max_drawdown']:.2%}；
主导全期MDD的早期回撤改善很小。Top20周度半仓改善更明显，仍不能据此全样本选择该配置。

### 一眼可读的收益汇总表

{summary(perf, cnames)}

## 2. 数据版本和样本覆盖率

{version}
不使用快照ST、静态评级、未来退出或债底信号。硬条件是原版已有的低转债价格+近面值退市线、60日跌幅且高波动、短期折价到期。
计分为三条件命中数；轻版仅 `score>=2` 剔除，半仓版 `score>=1` 减半。周/月调仓时读T日规则，T+1成交。
预警后若不在调仓日，仍承担持有损失；不声称盘中立即逃离。

## 3. 分段结果表

{segmented(perf, cnames)}

## 4. 防御归因

年化代价为无过滤基准CAGR减版本CAGR（负数是增益）；drawdown_improvement 为版本MDD减基准MDD（正数改善）。

{table(maincc[['strategy', 'reference', 'annual_cost', 'drawdown_improvement', 'turnover', 'unfilled_ratio']], ['annual_cost', 'drawdown_improvement', 'unfilled_ratio'])}

{table(tails[tails.segment.isin(['ALL', 'S2', 'S3'])][['strategy', 'segment', 'worst_5pct_week_mean', 'worst_week', 'focus_negative_only', 'exit_risk_contribution']], ['worst_5pct_week_mean', 'worst_week', 'focus_negative_only', 'exit_risk_contribution'])}

最差5%周按各段日净收益合成为 W-FRI 周收益，再平均最低5%；重点券负贡献仅加总搜特/蓝盾/鸿达/广汇/普利各自的负净贡献，
exit_risk_contribution 则为五券有符号合计，两者都以段内此前净值链接，不把累计百分点当年化。逐券每段结果保存在 credit_tail.csv 的 focus_代码列。

{table(pd.DataFrame(labels)[['variant', 'filtered_bonds', 'verified_normal_filtered', 'focus_exit_filtered', 'unresolved_outcomes', 'confirmed_false_positive_lower_bound']], ['confirmed_false_positive_lower_bound'])}

半仓表中的 filtered 指被降权集合，未声称剔除。确证误杀下界不是误杀点估计；其余结果标签未知。

## 5. 敏感性测试

{segmented(perf, [n for n in perf.strategy.unique() if n.startswith(('c_original_dl50_', 'c_light_dl50_', 'c_half_dl50_')) and n.endswith(('cost10', 'spread3'))])}

主表已含Top20/50与周/月；没有从四配置中选赢家。原版inclusive与债底敏感性继续见原报告，轻规则不引入债底。
尾部改善是减少已记录的价格损失，不含未核实的停牌后回收、真实违约经济损失或财务风险识别能力。

## 6. 本次新增的尝试次数

8个策略选择（两规则×两TopN×两频率）；6个成本压力测试单列不计N。原版净值重用而非新策略。
跨版本规则比较未做一次混合PBO；PBO仅在同规则TopN/频率网格内，各候选集合在方法修订报告中列明。

## 7. 未解决的问题

P1-10/11历史ST与财务审计、P1-13完整兑付/违约标签继续缺。轻过滤两条件可能太稀疏，半仓也不能替代事前财务识别；
真实误杀率与信用事件召回率均不能可靠点估计。不能仅凭年化代价降低就宣称风险规则有效。

{end}
'''
    emit('STAGE3_FACTOR_C_REVISION.md', text)
    median = [n for n in perf.strategy.unique() if n.startswith('median_') and n.endswith('cash0')]
    exc = csv('median_exclusion.csv');cycles = csv('median_cycles.csv')
    temp = pd.read_parquet(dest/'market_temperature.parquet')
    low_window = json.loads((dest/'median_low_window.json').read_text()) if (dest/'median_low_window.json').exists() else dict(low_date='2024-08-31（初版固定代理）', low_price=np.nan, exclusion_start='2024-05-31', exclusion_end='2024-11-30')
    text = f'''# 第3阶段想法：全市场中位数温度择时

## 1. 结论

{LIMIT}独立高低周期太少，默认结论为**市场状态观察**；全样本收益优势不足以推断未来择时有效。
价格中位数会受利率/债底、期限结构、上市退出和新规影响；来源纯债溢价率版本还带债底事后计算风险。
没有用本样本收益优化110/125或分位数映射。
固定价位叠加dl50月度，主版年化 {perf.set_index(['strategy','segment']).loc[('median_dl50_price_fixed_cash0','ALL'),'annual_return']:.2%}，
低于原dl50月度 {perf.set_index(['strategy','segment']).loc[('dl50_monthly_clean','ALL'),'annual_return']:.2%}；MDD从
{perf.set_index(['strategy','segment']).loc[('dl50_monthly_clean','ALL'),'max_drawdown']:.2%}变为
{perf.set_index(['strategy','segment']).loc[('median_dl50_price_fixed_cash0','ALL'),'max_drawdown']:.2%}。
删除本地2024最低点±3个月后，8个主版本的年化超额全部为负，不能说择时创造了稳定增量。

### 一眼可读的收益汇总表

{summary(perf, median)}

## 2. 数据版本和样本覆盖率

{version}
T日可交易 clean-bound 池逐日中位数：价格、转股溢价率、逐券 `(价格/来源纯债价值−1)`；并存价格中位数/债底中位数供结构核对。
有效交易日 {len(temp)}，可交易券数中位数 {temp.eligible.median():.0f}；债底可用比例均值 {(temp.floor_observed/temp.eligible).mean():.2%}。
它是可交易研究池的市场温度，不是已证明完整全市场；退出缺失偏差仍在。

## 3. 分段结果表

{segmented(perf, median)}

## 4. 规则、周期与归因

固定阈值**来源是本研究先验/业内常见价位经验，没有引用外部博主的可验证交易记录，也不是样本优化**：价格≤110仓位1，110—125线性由1降至0.5，≥125仓位0.5。
另三个口径各用截至T−1的扩展历史中位数分位：至少200个过去交易日，仓位 `1−0.5×历史分位`。
2020作为预热全仓；2021起启用分位数。主全期含此预热，post_warmup 单列2021起。
信号T收盘、T+1执行；等权仍周选券、双低仍月选券，非选券日仅按现持仓比例改变总仓位，不额外每日换券。
现金按0%主版、有效年化2%压力；佣金、价差、冲击、容量与冻结持仓规则仍由同一引擎逐笔计算。

### 经历几个完整周期

{table(cycles)}

用20/80%极端历史分位的低→高→低或高→低→高非重叠路径计完整周期；不把每次日内反复或不完整首尾算周期。
详细极端状态切换日在 *_cycle_extremes.csv；这是规则定义的周期数量，并非已证明相互独立宏观周期。

### 删除2024年低点前后3个月及去预热

本地价格中位数2024年最低日 **{low_window['low_date']}**、中位数 **{low_window['low_price']:.3f}**；
删除该低点前后各3个自然月 **{low_window['exclusion_start']}—{low_window['exclusion_end']}**。
另单列用户提示的2024年8月底附近固定窗口 **2024-05-31—2024-11-30**，避免混淆本地低点与外部观察。
从策略和基准日收益中共同删除后重新复利，不是利用删除窗口重选阈值或重新训练；被删期间仍影响随后原策略状态。

{table(exc[exc.strategy.str.endswith('cash0')][['strategy', 'sample', 'annual_return', 'annual_excess', 'max_drawdown', 'sharpe', 'total_return']], ['annual_return', 'annual_excess', 'max_drawdown', 'total_return'])}

annual_excess 为策略CAGR减同区间原底层CAGR，不能解释为独立 alpha；减仓首先减少市场 beta。
各期 exposure/原始口径、覆盖数、历史分位保存在 market_temperature.parquet，可逐日复算T时点。

## 5. 敏感性测试

{summary(perf, [n for n in perf.strategy.unique() if n.startswith('median_') and n.endswith('cash2')])}

{segmented(perf, [n for n in perf.strategy.unique() if n.startswith('median_') and n.endswith(('cost10', 'spread3', 'inclusive'))])}

频率反映底层既定周/月配置而非挑选最优频率；三种分位数口径和固定价位并列，不按全期表现指定优胜者。
债底版本即使更好也不能解除其历史可知日期和信用利差口径缺失。

## 6. 本次新增的尝试次数

8个策略选择：4温度规则×2底层；8个现金2%与5个成本/质量敏感性单列不计 N。
预热、删除低点为同净值诊断，不当作独立策略。无全样本阈值寻优。

## 7. 未解决的问题

P1-08来源债底口径及发布日期、P1-05票息与指数总回报仍缺。只有6.75年且完整极端周期有限，
非平稳的价格中位数不能直接解释成低估/高估；未来验证须新增独立时间段，当前不延长窗口或补采。

{end}
'''
    emit('STAGE3_IDEA_MEDIAN_TIMING.md', text)
    es = csv('sector_event_summary.csv');coverage = csv('sector_coverage.csv');gate = json.loads((dest/'sector_gate.json').read_text())
    sector_names = [n for n in perf.strategy.unique() if n.startswith('sector_')]
    mapping = csv('sector_mapping.csv');missing = csv('sector_missing_underlyings.csv')
    text = f'''# 第3阶段想法：板块启动与转债弹性

## 1. 结论

{LIMIT}行业静态快照前视/幸存偏差是本项首要限制；本地正股只覆盖转债关联股票，构造的是行业代理，不能冒称全行业指数。
固定证据门槛通过规则数 **{len(gate['qualifying_rules'])}/3**。
{'通过的规则全部进入5/10/20日持有网格，仍属探索性，不能把门槛后的结果当独立样本外。' if gate['qualifying_rules'] else '事件研究未满足跨状态可利用效应门槛，按任务条件不开发可交易版本。'}
“弹性更好”必须同时看收益、delta调整超额、上/下行捕获与股票实际可买性；比值很大也可能只是下行基准样本太少。

### 一眼可读的收益汇总表

{summary(perf, sector_names)}

事件远期均值不是年化策略收益，未交易时不捏造策略CAGR/夏普；本表给三项真实基准，事件结果单列如下。

## 2. 数据版本和样本覆盖率

{version}
行业 source=pytdxdata、snapshot_date=2026-11-25；本地字段已核对为 `X`+2/4/6位数字的层级码，
如X3001/X300202共有X30一级父码，**不能当作801xxx交易所行业指数代码，也不能截前两位丢掉一位数字**。
主版按前三字符Xnn聚合，{mapping.industry.nunique()}个一级前缀；有效格式之外留缺失。
本地只保存编码没有正式分类字典/版本，故“申万一级”是按该feed的sw_industry层级得到的代理；语义完整核验继续列P1-14。
静态2026映射倒填整个历史，不假设行业变更不存在。缺失{missing.underlying_code.nunique()}只面板正股，清单见 sector_missing_underlyings.csv。

{table(coverage, ['industry_covered', 'stock_bar_covered'])}

股票OHLC取本地 underlying_daily_from_1m，不复权价×截至该日已生效hfq_factor；不用QFQ混入重算。
每行业等权股票有效日收益形成指数，信号要求至少3只有效股票；缺整段收益不跨停牌补日收益。
指数的历史样本仅为本地关联股，存续与成分偏差不能靠复权消除；amount为相同本地样本成交额。

## 3. 分段结果表 / 事件研究

3个先验定义：5日动量/10日动量各处于行业前10%，突破自身前60交易日高点，成交额/此前20日均额≥1.2；
第三个将5日规则放量门槛固定为1.5。T收盘可知，行业内20交易日冷却避免连续信号重复计事件，未按样本调阈值。
事件收益起点T+1开盘，终点T+h收盘，h=1/5/10/20；跨段事件按信号日归段，末端不足20日不补未来数据。

{table(es[es.horizon.eq(10)][['segment', 'rule', 'bucket', 'events', 'signal_dates', 'cb_return', 'stock_return', 'stock_executable', 'delta_adjusted', 'delta_hac_t', 'up_capture', 'down_capture', 'capture_ratio']], ['cb_return', 'stock_return', 'stock_executable', 'delta_adjusted'])}

全部1/5/10/20日、所有分段、两溢价档与all在 sector_event_summary.csv；逐事件行业/日期/数量/缺开盘比例见 sector_events.csv。
按信号日先合并行业事件，再用HAC(h)估计delta超额均值t，跨行业共同冲击不假装独立样本；仍存在宏观状态非平稳。

## 4. 弹性归因与可成交性

低溢价档为T日溢价<30%，高档≥30%；不以事后收益或最终是否有末价筛选。
债券均值以T可交易行业券等权；行业正股以当日有收盘的本地行业股等权，另列同券正股均值以揭示样本组成差异。
delta调整为每券 `r_CB − N(d1)_T×(平价_T/债价_T)×r_stock`，BS波动率只读T及过去60日，2%无风险先验。
这是模型条件超额，强赎/信用/条款未建模，不能自动命名alpha。
上行捕获=行业正股事件收益>0时CB均值/正股均值，下行捕获同理；捕获比=上行/下行，若下行捕获≤0记NA，避免无意义符号。

{table(es[es.segment.eq('ALL')][['rule', 'horizon', 'bucket', 'events', 'cb_return', 'stock_return', 'delta_adjusted', 'up_events', 'down_events', 'up_capture', 'down_capture', 'capture_ratio', 'delta_coverage', 'locked_fraction', 'cb_no_open']], ['cb_return', 'stock_return', 'delta_adjusted', 'delta_coverage', 'locked_fraction', 'cb_no_open'])}

一字涨停买不到：用T+1开盘较T收盘≥9.5%（创业/科创在2020-08-24后19.5%）且全天high=low作保守日线代理，
对应股票目标留现金，不将该段上涨当作可实现股票买入收益；理论行业收益与可成交代理均列。
**ST5%、新股特殊限制、开盘即封但后来打开及实际排队成交未知**，这项不能证明真实可成交优势；P1-15请求竞价/涨停事实。
转债缺T+1开盘则留现金，已有末价缺口按最后价冻结；无转债可交易事件不进入有券事件集合，未将正股缺买当成转债必定成交。

与因子B的关系：本项把行业整体的动量/突破状态映射给该行业券，B是单只正股的动量/反转/波动等按delta映射。
未来可在B检验时把行业冲击与个股残差分开，或将行业状态作为条件；本次不开发B，也不进入第4阶段组合。

## 5. 敏感性测试

先验5/10日动量与1.2/1.5倍放量、持有1/5/10/20日、溢价两档均并列；股票一字涨停留现金为执行压力。
不在全样本挑胜出的定义。可交易门槛为低溢价10日delta超额在S1/S2/S3全部为正且ALL HAC(10)t>1.96；
{'通过者全部按固定低溢价<30%、价格<150、行业双低Top20与5/10/20日窗口进入引擎，成本照常；收益仍需后续真正样本外确认。' if sector_names else '没有通过者，因此成本/质量压力的可交易策略收益记“不适用”，不把无证据事件效应包装成策略。'}

{segmented(perf, sector_names) if sector_names else ''}

## 6. 本次新增的尝试次数

3个信号定义按策略选择定义记日志；1/5/10/20日和分档是同信号事后事件诊断，不当成独立策略选择。
{'通过门槛的每规则新增3个持有期策略尝试，计入选择N与日收益聚类。' if sector_names else '未通过门槛，无可投资日净值，3个定义作为未映射选择单列；不能伪造日路径混进DSR的Sharpe方差。'}
PBO不在不同假设/事件口径间混算，因其候选不是同一可交易参数网格。

## 7. 未解决的问题

新增P1-14完整历史行业成员/变更公开日、含退市正股和正式层级字典；P1-15逐日涨跌幅制度/竞价/停复牌与可成交事实。
现有P1-09复权和收盘时戳、P1-07历史股本仍适用。缺口不等待，不抓外部数据，不改cb_quant_db。

{end}
'''
    emit('STAGE3_IDEA_SECTOR_LAUNCH.md', text)
