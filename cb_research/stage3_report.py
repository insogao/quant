"""Seven-section A/C reports, entirely generated from saved Stage 3 artifacts."""
import pandas as pd
import numpy as np
from cb_research.config import REPORTS
from cb_research.attribution_report import table
from cb_research.factors import PARTS


METRIC_COLUMNS = ['strategy', 'segment', 'annual_return', 'volatility', 'sharpe', 'max_drawdown', 'turnover', 'unfilled_ratio']
PERCENT_METRICS = ['annual_return', 'volatility', 'max_drawdown', 'unfilled_ratio']
BIAS = ('退出/违约及三板尾部、实际兑付与票息仍缺，容量大量使用成交额下界、执行大量回退开盘；'
        '静态评级不可倒填，正股历史 ST/股本/财务缺失。余额候选公开时间未知，即使滞后 1/20 个交易日也不能证明当时可知；'
        '主 A 因此为带候选规模的条件研究，不用规模版提供较严格对照。债底候选仅用于 C 敏感性。')


def incremental(perf):
    rows = []
    for n in [20, 50]:
        for freq in ['weekly', 'monthly']:
            base = perf[perf.strategy.eq(f'dl{n}_{freq}_clean')].set_index('segment')
            for strategy in [f'a{n}_{freq}_main', f'blend{n}_{freq}']:
                z = perf[perf.strategy.eq(strategy)].set_index('segment')
                for seg in ['S1', 'S2', 'S3', 'ALL']:
                    a = z.loc[seg];b = base.loc[seg]
                    eq = perf[perf.strategy.eq('equal_weekly_clean') & perf.segment.eq(seg)].iloc[0]
                    idx = perf[perf.strategy.eq('index000832') & perf.segment.eq(seg)].iloc[0]
                    rows.append(dict(strategy=strategy, segment=seg, annual_increment=a.annual_return-b.annual_return,
                                     drawdown_improvement=a.max_drawdown-b.max_drawdown,
                                     excess_equal=a.annual_return-eq.annual_return, excess_index=a.annual_return-idx.annual_return))
    return pd.DataFrame(rows)


def credit_comparison(perf, tail):
    rows = []
    for n in [20, 50]:
        for freq in ['weekly', 'monthly']:
            base = f'dl{n}_{freq}_clean';filtered = f'c_dl{n}_{freq}'
            for seg in ['S1', 'S2', 'S3', 'ALL']:
                b = perf[perf.strategy.eq(base) & perf.segment.eq(seg)].iloc[0]
                a = perf[perf.strategy.eq(filtered) & perf.segment.eq(seg)].iloc[0]
                bt = tail[tail.strategy.eq(base) & tail.segment.eq(seg)].iloc[0]
                at = tail[tail.strategy.eq(filtered) & tail.segment.eq(seg)].iloc[0]
                rows.append(dict(strategy=filtered, segment=seg, annual_return_before=b.annual_return, annual_return_after=a.annual_return,
                                 return_increment=a.annual_return-b.annual_return, max_drawdown_before=b.max_drawdown, max_drawdown_after=a.max_drawdown,
                                 drawdown_improvement=a.max_drawdown-b.max_drawdown, tail5_before=bt.worst_5pct_week_mean,
                                 tail5_after=at.worst_5pct_week_mean, tail5_improvement=at.worst_5pct_week_mean-bt.worst_5pct_week_mean,
                                 worst_bond_before=bt.worst_bond_contribution, worst_bond_after=at.worst_bond_contribution,
                                 exit_risk_before=bt.exit_risk_contribution, exit_risk_after=at.exit_risk_contribution))
    return pd.DataFrame(rows)


def write_reports(dest, p, perf, ps, ic, quints, tail, warnings, dsr, pbo, styles, info):
    inc = incremental(perf);inc.to_csv(dest/'factor_a_increment.csv', index=False)
    cc = credit_comparison(perf, tail);cc.to_csv(dest/'credit_comparison.csv', index=False)
    coverage = []
    from cb_research.config import SEGMENTS
    for seg, (start, end) in SEGMENTS.items():
        a = p[p.trading_date.between(start, end)]
        coverage.append(dict(segment=seg, rows=len(a), eligible=int(a.eligible_clean_bound.sum()),
                             A_main=int(a.factor_a_main.notna().sum()), A_no_size=int(a.factor_a_no_size.notna().sum()),
                             lag1_balance=int(a.balance_lag1.notna().sum()), stock_vol60=int(a.stock_vol60.notna().sum()),
                             credit_filtered_days=int((a.credit_exclude & a.eligible_clean_bound).sum()),
                             credit_filtered_bonds=int(a.loc[a.credit_exclude & a.eligible_clean_bound, 'bond_code'].nunique())))
    cov = pd.DataFrame(coverage);cov.to_csv(dest/'factor_coverage.csv', index=False)
    mainic = ic[ic.signal.eq('factor_a_main') & ic.horizon.eq(5) & ic.segment.isin(SEGMENTS)]
    mainq = quints[quints.signal.eq('factor_a_main') & quints.horizon.eq(5) & quints.segment.isin(SEGMENTS)]
    groupwide = mainq.pivot(index='segment', columns='group', values='mean_forward_return')
    groupwide.columns = ['Q'+str(c) for c in groupwide.columns]
    groupwide['Q1_minus_Q5'] = groupwide.Q1-groupwide.Q5
    groupwide['strict_monotonic'] = groupwide[['Q1','Q2','Q3','Q4','Q5']].diff(axis=1).iloc[:, 1:].le(0).all(axis=1)
    groupwide = groupwide.reset_index();groupwide.to_csv(dest/'factor_monotonicity.csv', index=False)
    positive = int(mainic.rank_ic_mean.gt(0).sum());monotonic = int(groupwide.strict_monotonic.sum())
    stability = ('仅为市场状态观察，不能认定跨状态有效因子。' if positive < 3 or monotonic < 3 else
                 'IC 方向与分组在三段一致，但仍须通过双基准、成本及样本外验证，不能据此认证 alpha。')
    avg = ps[ps.segment.isin(SEGMENTS)].groupby('segment')[[*PARTS, 'unassigned', 'premium_total']].mean().reset_index()
    for c in PARTS: avg[c+'_share'] = avg[c]/avg.premium_total
    avg.to_csv(dest/'premium_split_four_mean.csv', index=False)
    performance_a = perf[perf.strategy.str.match(r'^(a(20|50)_(weekly|monthly)_main|blend(20|50)_(weekly|monthly)|dl(20|50)_(weekly|monthly)_clean|equal_weekly_clean|index000832)$') & perf.segment.isin(SEGMENTS)]
    sensitivity_a = perf[perf.strategy.str.startswith('a') & ~perf.strategy.str.endswith('_main') & perf.segment.isin(SEGMENTS)]
    alphas = styles[styles.term.eq('alpha')] if len(styles) else styles
    dsra = dsr[dsr.strategy.str.startswith(('a', 'blend'))]
    metadata = f'''输入版本 `{info['input_version']}`；面板 SHA256 `{info['panel_sha256']}`。
来源基准批次 `{info['source_batch']}`；本批次 `{info['batch']}`；代码 SHA256 `{info['code_sha256']}`。
窗口 2020-01-02—2026-09-30，固定 S1/S2/S3。全部产物、源码与哈希位于 `output/runs/{info['batch']}/`；不抓外部数据、不写 cb_quant_db。

{table(cov)}'''
    stattext = f'''本批次共新增 **{info['attempts']}** 个 started（包括定义、参数/频率、组合、归因与统计诊断），日志累计 started **{info['total_started']}**；它只是操作记录上界，不是策略选择N。每次运行前登记，失败记录保留。所有样条节点、Top20/50、周/月、规模滞后与信用阈值均事前固定，没有按全样本收益选阈值。

DSR 已修订为仅策略选择、配置去重、日收益相关性聚类的N_eff和簇间Sharpe方差；自检/随机/敏感性/失败均不计N，旧started上界只作对照。完整计数与第1—3阶段重算见STAGE3_METHODS_REVISION.md。仍是 **iid 近似**，不能认证显著性。

CSCV：八个连续时间块，块两侧各剔除五个交易日，70 个四/四分割，以 IS Sharpe 最高者的 OOS 排名是否低于中位数统计 PBO。每个A定义/合成和C各自只比较Top20/50×周/月网格，候选集合逐行列明。高PBO仅说明该家族参数选择排名无信息，不等于因子无效。没有用PBO选择因子；它不是嵌套walk-forward，不能清除非平稳和研究选择偏差。

{table(pbo)}'''
    reproduce = '''复现：`cb_research/.venv/bin/python -m cb_research.run --stage all`；已冻结基准上只跑 A/C：`cb_research/.venv/bin/python -m cb_research.run --stage factors`；测试：`cb_research/.venv/bin/python -m pytest cb_research/tests -q`；版本比较：`cb_research/.venv/bin/python -m cb_research.compare <OLD> <NEW>`。新版本不存在的策略/指标差值为 NA；同批次自比较差值为零。停止于 A/C，不做 B、D 或第 4 阶段。'''
    report_a = f'''# 第 3 阶段：因子 A 溢价残差与溢价变化再分解

## 1. 结论

**主要偏差与限制：{BIAS}** 本结果是不含票息的价格路径条件模拟。五日 RankIC 为正的分段 {positive}/3，严格五分组单调 {monotonic}/3。{stability} 相对重估仅是相对截面曲线的残差变化，未排除遗漏条款、信用与特质风险，不能直接命名为“错误定价修复”。四组合平均溢价三项的实际份额与组合增量见下表，负份额表示该项抵消其他项，不能当概率。

## 2. 数据版本和样本覆盖率

{metadata}

60 日波动用截至 T 收盘的 60 个有效复权正股日收益，不跨缺口、不补零；起始预热缺失不产生 A 信号。平价只用来源 SWAPVALUE，不用推算转股价。规模候选 SYFE/1e8 只在身份核验通过时取值，按市场交易日滞后 1（主）或 20 日，不向首次值之前填充；缺值用 T 日横截面中位数加缺失虚拟变量，不用发行规模冒充余额。

## 3. 分段结果表

{table(performance_a[METRIC_COLUMNS], PERCENT_METRICS)}

收益净成本；换手为年化双边倍数。双低和等权从相同冻结来源账本复制，未把复制登记为新回测。只有同时优于等权和 000832 才满足收益基准要求；相减为年化收益率之差（非超额路径年化）。

{table(inc[inc.segment.isin(SEGMENTS)], ['annual_increment','drawdown_improvement','excess_equal','excess_index'])}

## 4. 归因

### 溢价再分解

每日在 clean 可交易截面 OLS 拟合 `y=log(1+溢价率/100)=f_t(x)+ε`，`x=log(平价/100)`。固定自然三次样条节点平价 20/50/80/100/130/200/500，尾部线性，不进行样条节点或收益择优。该前置分解仅用平价，期限/波动率等控制放在因子 A 的相对价值回归中；因此分解中的残差也包含未控制特征，不能视为纯估值误差。

机械项 M=`[f_(t-1)(x_t)-f_(t-1)(x_(t-1))+f_t(x_t)-f_t(x_(t-1))]/2`；市场项 V=`[f_t(x_(t-1))-f_(t-1)(x_(t-1))+f_t(x_t)-f_(t-1)(x_t)]/2`；相对项 R=`ε_t-ε_(t-1)`。逐券逐日精确满足 `M+V+R=Δy`。V 包括整条曲线平移及形状变化，也含截面成分变化，不能解释为独立可交易市场因子。M 是沿曲线移动的几何/债底保护代理，不是已辨识的结构性凸性参数。

为与第 2 阶段原溢价贡献精确对接，三项同乘 `expm1(Δy)/Δy`（Δy=0 时取 1），其和等于 `(prem_t-prem_prev)/(100+prem_prev)`。用期初持仓市值/NAV 加权，再乘本段此前累计净值链接为累计收益百分点；不把各项分别复利。曲线/相邻有效估值缺失的贡献列为 unassigned。保留原账本净收益，交易时点与原第 2 阶段残差不重新分配。

四个双低版本平均累计贡献及有符号占比：

{table(avg, [*PARTS,'unassigned','premium_total',*[c+'_share' for c in PARTS]])}

各版本完整结果（累计 pp 与份额；绝对占比另存 CSV）：

{table(ps[ps.segment.isin(SEGMENTS)][['strategy','segment','premium_total',*PARTS,*[c+'_share' for c in PARTS],'unassigned','uncovered_weight']], ['premium_total',*PARTS,*[c+'_share' for c in PARTS],'unassigned','uncovered_weight'])}

### 因子 A 定义、IC 与分组

每日 `log(1+prem/100) ~ 平价自然样条 + 剩余期限 + 正股60日波动 + log(滞后候选余额)+余额缺失虚拟变量`。残差越低越优。控制变量按 T 日截面标准化，最少 30 只，OLS 不用未来收益。主版不含评级；含评级版是把采集快照倒填的 **前视诊断，不可投资**。触发进度不构造：缺可靠历史条款变更、触发重置/不强赎公开时点，统一滚动阈值不能冒充实际法律触发计数，见 DATA_REQUESTS。

{table(ic[ic.segment.isin(SEGMENTS)], ['positive_fraction','no_next_open'])}

IC 方向为 `corr(-残差,未来收益)`；ICIR=日 IC 均值/标准差，未年化。HAC t 使用 horizon-1 阶 Bartlett 滞后处理重叠。五/二十日收益从 T+1 开盘至 T+h 收盘；缺次日开盘订单当现金，退出或缺末价按最后标价冻结，不因未来回报可见性删掉已选债；窗口末 h 日不计。五分组为每日诊断，跨日持有期重叠、无交易成本，不是引擎净收益组合。

{table(groupwide, ['Q1','Q2','Q3','Q4','Q5','Q1_minus_Q5'])}

Q1 为最低残差。完整 5/20 日各版本分组在 factor_quintiles.csv。与双低合成采用 T 日共同可用截面的等权百分位排名 `0.5*rank(残差)+0.5*rank(双低)`，再取最低 N 只等权，使用同一 T+1 引擎及成本。它是本任务要求的增量检验，不扩展为第 4 阶段多因子优化。

### 风格归因

沿用同数据基准的第 2 阶段五个风格毛多空收益，将组合净收益减等权后的日超额对五风格做 HAC(5) 回归。小规模仍为转债规模代理，非正股市值。全部 beta、贡献及有符号/绝对份额见 factor_styles.csv；下列 alpha 是算术年化、未经多重比较校正，不能作为经济 alpha 认证。

{table(alphas[alphas.strategy.str.startswith(('a','blend'))], ['contribution_annual']) if len(alphas) else '匹配的第 2 阶段风格账本不可用；不混用不同数据版本。'}

## 5. 敏感性测试

不用规模、规模滞后20日、含快照评级（前视）、inclusive、10bp佣金和价差×3均事前固定；周/月和 Top20/50 见主表。评级前视敏感性不可作为主结果。inclusive 重新拟合截面后回测，未仅仅放开执行池。

{table(sensitivity_a[METRIC_COLUMNS], PERCENT_METRICS)}

## 6. 本次新增的尝试次数

{stattext}

{table(dsra)}

## 7. 未解决的问题

- 余额候选滞后不能代替真实公开日期；无规模对照和滞后20日对照必须一起读。
- 快照评级、无历史 ST/市值/财务、来源债底与不完整退出现金流偏差持续；未把事后退出标签接入信号。
- P1-10/11/12（本次 DATA_REQUESTS）：历史名称/ST 生效公开日、财务/审计的原始公开日、条款现金流/法律触发重置历史。因子残差仍可能包含这些风险。
- 五分组/IC 为条件样本描述，CSCV 是已有配置家族的敏感性统计，均非真正独立的样本外 alpha 认证。

{reproduce}
'''
    (REPORTS/'STAGE3_FACTOR_A.md').write_text(report_a)
    fp = info['false_positive'];cmain = perf[perf.strategy.str.match(r'^c_dl(20|50)_(weekly|monthly)$') & perf.segment.isin(SEGMENTS)]
    csens = perf[perf.strategy.str.startswith('c_') & ~perf.strategy.isin(cmain.strategy) & perf.segment.isin(SEGMENTS)]
    s2 = cc[cc.segment.eq('S2')];s3 = cc[cc.segment.eq('S3')]
    report_c = f'''# 第 3 阶段：因子 C 信用风险过滤

## 1. 结论

**主要偏差与限制：{BIAS}正常兑付结果标签只有局部事实，真实误杀率无法点估计；不能把未知当正常或违约。** 固定先验规则下 S2 最大回撤改善 {s2.drawdown_improvement.min():.2%}—{s2.drawdown_improvement.max():.2%}，S3 改善 {s3.drawdown_improvement.min():.2%}—{s3.drawdown_improvement.max():.2%}（正数为改善）。S3 年化收益代价/增益 {s3.return_increment.min():.2%}—{s3.return_increment.max():.2%}。重点五券曾在参考事件之前触发 {int(warnings.before_event.sum())}/5，参考事件前60交易日仍有可交易预警 {int(warnings.warned_in_last60.sum())}/5；参考事件含未核实的行情中断代理，不能称真实“出事前识别率”，不保证可卖出或能捕捉欺诈/审计型风险。

## 2. 数据版本和样本覆盖率

{metadata}

主版使用截至 T 日不复权正股价格、复权60日跌幅和波动、债价、剩余期限。逐市场交易日计算，缺行情或停牌不延续“连续低于1元”计数；波动须60个有效收益。静态债券简称不等于正股 ST 名称历史，stock_daily 没有历史 name、instrument_master 只有事后快照，因此不把“转退”或快照 ST 倒填。无历史股本/市值，不用转债余额伪造正股市值；现有低价/崩跌特征是风险代理，不能称市值过滤。

## 3. 分段结果表

{table(cmain[METRIC_COLUMNS], PERCENT_METRICS)}

四个双低版本逐一比较，正改善值表示回撤变浅、尾部损失变小；收益 increment<0 为付出的收益代价：

{table(cc[cc.segment.isin(SEGMENTS)], [c for c in cc if c not in ['strategy','segment']])}

## 4. 归因

### 固定先验规则与执行

满足任一规则则过滤：（1）转债收盘价<120，正股收盘<1.5元或连续至少5个可观察交易日<1元；（2）转债<120，正股60交易日收益≤-40%且年化60日波动≥60%；（3）转债<100且剩余期限0—1年。120 是以100面值加20%的低价风险观察带，1.5 是相对1元退市线的缓冲；40%跌幅+60%波动是联合崩跌风险先验；临近到期却折价显示偿付/数据风险，规则可能误杀正常债。没有用全样本或五只问题券反推阈值；没有拟合财务信用模型，也没有按 PBO/DSR 择优。

它只从双低可交易候选池过滤，再按原双低排名补足 N 只；周/月调仓日才改变目标，T+1 成交，冻结持仓仍记损失，不能即时清掉无报价仓位。过滤掩码不直接改价或删除面板行；信用阈值不受事后评级或退出标签影响。

纯债位置敏感性额外过滤 `债价<120且债价/滞后1日来源债底<0.8`；与纯债溢价率<-20%等价。债底公开时点/信用贴现口径未核实，所以不进入主版。条款里有票息文字但缺逐次现金流、应计/到期现金拆分、延期违约状态及可靠条款版本，不能计算可验证的 T 日到期收益率，留缺失而不是用发行票息或来源事后 YTM 冒充。财务/审计无本地数据，不构造。

### 尾部与单券损失

最差5%周收益为每段 W-FRI 复合周收益最低5%的均值；另存最差周。单券最大亏损是该段**单券净贡献累计百分点**（用段内净值链接，含实际持有、买卖时点与成本），不是退出当天的结算差，也不是每张债亏损百分比。逐日逐券 P&L 与净收益严格对账，详表 credit_bond_contributions.csv。退出风险损失为五个已知跨市场风险券的全持有贡献；全部有退出端点券的贡献另列，均不冒充已核实违约回收损失。

{table(tail[tail.segment.isin(SEGMENTS)], ['worst_5pct_week_mean','worst_week','worst_bond_contribution','exit_risk_contribution','exiting_bond_contribution'])}

### 搜特、蓝盾、鸿达、广汇、普利的事前检测

事件参考取本地已核实停牌开始日；若之前已经有持续至少20市场交易日的无行情段，则用该段起点作为更早的风险观察代理（未核实为停牌/违约）。两者均缺时才用末次观测报价代理，表内明确区分。这样不会把退市整理期才触发的蓝盾信号称为早于第一次行情中断。first_warning 是任何有报价日首次触发，first_eligible_warning 还要求 clean 可交易；周/月执行日是最早可用调仓信号后的下一市场交易日，**不是实际成功卖出证明**。提前期既给自然日也给交易日，负数表示晚于参考事件；若早期预警随后消退，后来的再进入仍可能发生，不能将首次预警解读为永久避免。另列事件前最后可交易预警日、最后60交易日首次预警和该窗口可交易日被过滤比例，避免将多年前一度出现的信号当作持续避险。

{table(warnings)}

完整组合实际持有损失与这些首次预警必须共同判断；预警后无交易权限、缺报价、容量或下一次回撤，仍会造成损失。普利这类风险可能在正股显著跌至阈值前就已暴露，价量规则不能替代财务审计。

### 误杀率与标签覆盖

可交易池曾被过滤 **{fp['filtered_bonds']}** 只；其中有本地实际正常支付事实且支付晚于首次过滤 **{fp['verified_normal_filtered']}** 只，确证误杀占全部过滤券的**下界 {fp['confirmed_false_positive_lower_bound']:.2%}**。五个重点退出风险券中被过滤 {fp['focus_exit_filtered']} 只；其余 **{fp['unresolved_outcomes']}** 只无足够结果标签。实际支付事实仅覆盖 {fp['verified_payment_bonds']} 只，故要求的“被过滤但后来正常兑付比例”**不能可靠点估计，记 NA**；下界不是点估计，也不能据零确证误杀声称规则精准。逐券 first_filtered/actual_payment/未知状态保存在 credit_filtered_outcomes.csv；需要 P1-13 完整实际兑付/违约标签。

### 风格变化

规则可能减少低价/小规模暴露。相同 Stage 2 风格的全量 beta 与拟合贡献见 factor_styles.csv；下表 alpha 为算术年化回归截距、HAC(5)，未经多重检验，风险过滤不追求 alpha。

{table(alphas[alphas.strategy.str.startswith('c_')], ['contribution_annual']) if len(alphas) else '匹配风格源不可用。'}

## 5. 敏感性测试

周/月和 Top20/50 均为固定版本。另跑候选债底、inclusive、10bp佣金和价差×3，以下为绝对净结果；成本/质量变更与主版之差并非纯信用过滤效应。无任何阈值全样本调优。

{table(csens[METRIC_COLUMNS], PERCENT_METRICS)}

## 6. 本次新增的尝试次数

{stattext}

{table(dsr[dsr.strategy.str.startswith('c_')])}

## 7. 未解决的问题

- P0 退出后回收、三板持仓资格与跨市场路径仍缺，账本尾部改善是样本内已确认损失，不是全部经济损失。
- P1-10：历史 ST/*ST/证券简称及公开生效日；无名称历史就不做该特征。P1-07 历史股本/市值继续缺。
- P1-11：T 日已知的原始/更正财务、连续亏损、审计意见、披露日。无这些信息，普利等风险不能期望完全由价格信号提前识别。
- P1-12：逐次条款现金流、应计与兑付拆分、条款变更/强赎/回售计数重置和公开时点；YTM 目前不可验证。
- P1-13：全部过滤券的事后实际正常兑付/违约/重组/转股结果与证据，当前误杀率只能给已证实下界。

{reproduce}
'''
    (REPORTS/'STAGE3_FACTOR_C.md').write_text(report_c)
