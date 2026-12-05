import json
import numpy as np
import pandas as pd
from scipy import stats
from cb_research.config import *
from cb_research.experiments import metrics
from cb_research.engine.core import sqrt_impact

LITERATURE='https://statics.citicsinfo.com/website/bdp/%E5%8F%A6%E7%B1%BB%E7%AD%96%E7%95%A5%E4%B8%8E%E7%BB%93%E6%9E%84%E5%8C%96%E4%BA%A7%E5%93%81%E7%B3%BB%E5%88%97%E4%B9%8B%E4%B8%80%EF%BC%9A%E9%A3%8E%E9%99%A9%E8%A7%92%E5%BA%A6%E6%9E%84%E5%BB%BA%E8%BD%AC%E5%80%BA%E7%BB%84%E5%90%88%E5%8F%8A%E7%81%B5%E6%B4%BB%E5%AF%B9%E5%86%B2%E6%96%B9%E6%B3%95.pdf'

def md(df):return df.to_markdown(index=False,floatfmt='.4f')
def perf(df):
    cols=['strategy','segment','annual_return','volatility','sharpe','max_drawdown','turnover','unfilled_ratio']
    z=df[cols].copy()
    for k in ['annual_return','volatility','max_drawdown','unfilled_ratio']:z[k]=z[k].map(lambda x:f'{x:.2%}')
    z=z.rename(columns=dict(strategy='版本',segment='分段',annual_return='年化收益',volatility='年化波动',sharpe='夏普(rf=0)',max_drawdown='最大回撤',turnover='年化双边换手(倍)',unfilled_ratio='未成交比例'))
    return md(z)

def independent_reconcile(p,m,reg):
    d,tr,pos=reg.result['dl20_weekly_clean'];codes=tr.bond_code.unique();rng=np.random.default_rng(20261127)
    exit_codes=tr[tr.kind=='exit'].bond_code.unique()
    selected=list(rng.choice(exit_codes,size=min(5,len(exit_codes)),replace=False))
    selected+=list(rng.choice(np.setdiff1d(codes,selected),size=10-len(selected),replace=False))
    rows=[]
    for code in selected:
        a=tr[tr.bond_code==code].sort_values('date');hold=pos[pos.bond_code==code].set_index('date').quantity.reindex(m.dates).fillna(0)
        qty=a.assign(change=a.side*a.quantity).groupby('date').change.sum().reindex(m.dates).fillna(0).cumsum()
        discrepancy=float(np.max(np.abs(qty.to_numpy()-hold.to_numpy())))
        price_errors=[]
        for z in a.itertuples():
            i=m.dates.get_loc(z.date);k=np.searchsorted(m.codes,code)
            if z.kind in ('exit','stale_presumed_exit'):expected=m.mark[i,k]
            else:
                # Independent recomputation of the revision-01 main cost model (spread + sqrt impact).
                base=m.vwap[i,k] if z.fill_source=='vwap15' else m.open[i,k]*(1+m.bias[i,k])
                imp=sqrt_impact(1.0,m.sigma[i,k],z.impact_notional,z.day_amount)
                expected=base*(1+z.side*(m.half_spread[i,k]+imp))
                price_errors.append(abs(z.impact-imp))
            price_errors.append(abs(z.price-expected))
        first=a.iloc[0];last=a.iloc[-1];net_cash=float((-a.side*a.quantity*a.price-a.fee).sum());lastvalue=float(qty.iloc[-1]*m.mark[-1,np.searchsorted(m.codes,code)])
        rows.append(dict(bond_code=code,first_signal=str(first.signal_date.date()),first_trade=str(first.date.date()),buy_quantity=first.quantity,buy_price=first.price,buy_fee=first.fee,last_trade=str(last.date.date()),exit_count=int((a.kind=='exit').sum()),exit_price=a[a.kind=='exit'].price.iloc[-1] if (a.kind=='exit').any() else np.nan,net_cash=net_cash,ending_value=lastvalue,net_pnl=net_cash+lastvalue,max_quantity_error=discrepancy,max_price_error=max(price_errors),pass_check=discrepancy<1e-7 and max(price_errors)<1e-8))
    result=pd.DataFrame(rows);result.to_csv(OUT/'single_bond_reconciliation.csv',index=False)
    reg_events=tr[tr.kind=='rebalance'];caps=(reg_events.quantity*reg_events.price).groupby([reg_events.date,reg_events.bond_code]).sum()
    limits=reg_events.groupby(['date','bond_code']).day_amount.first()*0.1
    assertions=dict(max_capacity_excess=float((caps-limits).max()),nonpositive_cash_days=int((d.cash<-1e-7).sum()),timing_violations=int((reg_events.date<=reg_events.signal_date).sum()),reconciliation_passes=int(result.pass_check.sum()))
    (OUT/'ledger_checks.json').write_text(json.dumps(assertions,indent=2))
    return result,assertions

def reports(p,t,idx,v,reg,summary,cal):
    version=reg.version;coverage=json.loads((OUT/'coverage_summary.json').read_text())
    monthly=pd.read_csv(OUT/'coverage_monthly.csv');groups=pd.read_csv(OUT/'coverage_groups.csv');ex=pd.read_csv(OUT/'exit_last60.csv');maps=pd.read_csv(OUT/'mapping_gaps.csv',dtype={'bond_code':str,'underlying_code':str})
    exg=ex.groupby('exit_reason_raw',dropna=False).agg(exits=('bond_code','size'),complete60=('complete','sum'),mean_quote_days=('quotes','mean'),mean_premium_days=('premiums','mean')).reset_index();exg['complete_rate']=exg.complete60/exg.exits
    legal_complete=int(ex.legal60_complete.sum())
    long_gaps=ex[ex.last_quote_gap_sessions>30][['bond_code','bond_name','exit_date','last_tradable_endpoint','last_quote_gap_sessions','legal60_quotes','quotes']]
    ex['price_group']=pd.cut(ex.last_observed_price,[0,90,110,130,np.inf],labels=['<90','90-110','110-130','>=130']).astype(str);ex.loc[ex.last_observed_price.isna(),'price_group']='unknown'
    exprice=ex.groupby('price_group').agg(exits=('bond_code','size'),complete60=('complete','sum'),mean_quote_days=('quotes','mean')).reset_index()
    header=f'固定窗口：{START}—{END}；数据 SHA256 版本：`{version}`；输入逐文件哈希见 `output/input_manifest.json`。\n\n'
    common='''主要限制：退市换码后的 5 个 404xxx 债券完全没有行情；低价退出债和低评级债缺失明显集中。源清单本身未经独立全市场名录核验，分母只能称“条款清单推算市场”，不能证明覆盖真实全市场。剩余规模历史、公告时间和赎回结算价缺失；评级是采集时快照，仅作偏差描述，不能倒填历史信号。'''
    coverage_text=f'''# 第 0 阶段：覆盖率与面板

## 1. 结论

{common} 可量化现有清单内缺口，但尚不满足“全市场无偏”的验证条件，不把后续收益声明为可信全样本结果。

## 2. 数据版本和样本覆盖率

{header}
面板 {len(p):,} 行；推算存续债券日 {coverage['expected_days']:,}，有行情 {coverage['quote_days']:,}（{coverage['quote_days']/coverage['expected_days']:.2%}），行情与有效来源溢价率同时存在 {coverage['premium_days']:,}（{coverage['premium_days']/coverage['expected_days']:.2%}）；缺行情 {coverage['missing_quote_days']:,} 日。没有删除质量异常债券日。

有效溢价率只要求来源非空且平价正数，并不等于独立验证通过。来源 SWAPOR 单位为百分点，双低分数为 close + SWAPOR。未将估算转股价、观测到的转股价变化或公告候选用作信号。

逐月表采用月末横截面（live_count、with_quote、with_premium）及月内债券日分母两种口径；完整 {len(monthly)} 个月如下：

{md(monthly)}

### 退出前最后 60 个市场交易日

法律退市/登记日之前通常已停止交易，故“最后 60 日”截至已有行情的最后可交易日；完全没有行情者截至条款退出日。先按指数交易日历取 60 日，再计覆盖，绝不是取最后 60 条行情。上市不足 60 日不判完整。法律退出日、末次行情日和日期差保留在 `exit_last60.csv`；因此末次行情日前更早缺失、最后行情以后遗漏的交易日仍可能低估，属于回溯端点假设。

按最后可观测报价锚点，{coverage['exit_count']} 只窗口内退出债中 {coverage['complete_exit60']} 只完整，比例 {coverage['complete_exit60']/coverage['exit_count']:.2%}。退出原因只有源数字码，以下按原始码分组，**没有核实强赎/到期/违约的精确分类**；这是 DATA_REQUESTS P0，而非已完成该项事实分类。

{md(exg)}

**以条款法律退出日为锚的末 60 日，完整债券为 {legal_complete}/{coverage['exit_count']}。两种锚点不等价：正常强赎停止交易、端点字段错误和真正行情尾部缺失目前无法区分。最后报价相对条款端点间隔超过 30 个市场交易日者如下（last_tradable_endpoint 名称只表示候选末次行情日，不是核实的最后交易日）：**

{md(long_gaps)}

因此 {coverage['complete_exit60']}/{coverage['exit_count']} 的末次报价锚点数字不能被当作真实退市前完整率。引擎不按候选末次报价日提前清算，而在条款端点以最后已知标价结算，持有期间保留停牌/缺失估值。

按退出前最后可观测价格分组（完全缺失行情的低价与否无法识别）：

{md(exprice)}

### 缺失偏向

价格档只能描述已知价格日；缺行情日必须保留 unknown，不能利用未来价格回填。规模档使用发行规模，**不能替代剩余规模档**；评级为当前快照，会将评级下调倒映历史，故只作描述。

{md(groups)}

### 退市换码与端点冲突

{md(maps[['bond_code','bond_name','underlying_code','listing_date','effective_exit','all_last']])}

上述记录起点为三板上市日，至 min(条款端点、研究截止日)，无行情的 404005 上市日也缺失。不能把它们与原交易所代码直接拼成已验证时间线。原代码及其历史区间另见 `DATA_REQUESTS.md`。

与后续行情矛盾的退市日期 {coverage['contradictory_exit_dates']} 条，已标记 `exit_date_conflict`，不据该日期提前清仓；缺上市日 {coverage['missing_listing_dates']} 条。

质量标记计数：

{md(pd.DataFrame(coverage['quality_counts'].items(),columns=['标记','债券日数']))}

## 3. 分段结果

本阶段无投资收益、夏普、回撤、换手或未成交指标（不适用）。覆盖按 S1/S2/S3 如下：

{md(p.assign(segment=np.select([p.trading_date<'2022-08-01',p.trading_date<'2024-01-01'],['S1','S2'],default='S3')).groupby('segment').agg(bond_days=('bond_code','size'),quote_days=('has_quote','sum'),premium_days=('valid_premium','sum'),clean_observed_amount_days=('eligible_clean','sum'),clean_bound_amount_days=('eligible_clean_bound','sum')).reset_index())}

## 4. 归因

本报告只归因数据缺失：缺失集中于三板换码债和低评级债；收益归因另见 STAGE2_ATTRIBUTION.md。

## 5. 敏感性

{int((p.has_quote&p.amount.isna()).sum()):,} 个有行情债券日缺成交额。严格已观测成交额版本只剩 {int(p.eligible_clean.sum()):,} 个可交易债券日；成交额下界版本有 {int(p.eligible_clean_bound.sum()):,} 个。下界是 volume(手)×10×low，仅在手数单位和 OHLC 正确时不高于实际成交额；保持原始 amount 为 NULL，未把下界当作已观测事实。无可验证历史余额时不执行小余额筛选。

## 6. 新增尝试

面板与覆盖率不算策略尝试；所有引擎调用从第一次开始写入 `research_log/attempts.jsonl`。

## 7. 未解决问题

真实市场名录分母、退出码字典、三板映射、已观测成交额、历史评级/余额、公告时点、现金兑付/付息均待数据 session；未请求扩展窗口或恢复暂停采集。覆盖率数字清楚，但经济无偏性关卡未通过。
'''
    (REPORTS/'STAGE0_COVERAGE.md').write_text(coverage_text)
    reconciliation,checks=independent_reconcile(p,reg.market,reg)
    trades=reg.result['dl20_weekly_clean'][1]
    exit_codes=trades.loc[trades.kind=='exit','bond_code'].unique()
    closed_rows=[]
    for code in exit_codes:
        z=trades[trades.bond_code==code];cash_pnl=float((-z.side*z.quantity*z.price-z.fee).sum())
        closed_rows.append(dict(bond_code=code,net_pnl=cash_pnl,exit_date=str(z[z.kind=='exit'].date.iloc[-1].date()),exit_price=float(z[z.kind=='exit'].price.iloc[-1])))
    lifecycle=pd.DataFrame(closed_rows).merge(t[['bond_code','bond_name','exit_method']],on='bond_code',how='left')
    lifecycle.to_csv(OUT/'unverified_exit_position_pnl.csv',index=False)
    lifecycle_losses=lifecycle.loc[lifecycle.net_pnl<0,'net_pnl'].sum()
    diag=summary[summary.strategy.isin(['timing_diagnostic_normal','timing_diagnostic_future','dl20_weekly_clean','dl20_weekly_advanced'])]
    random=summary[(summary.strategy.str.match(r'random50_seed\d+$'))&(summary.segment=='ALL')]
    eq=summary[(summary.strategy=='equal_weekly_clean')&(summary.segment=='ALL')].iloc[0]
    rnd_mean=random.annual_return.mean();rnd_sd=random.annual_return.std(ddof=1);rnd_se=rnd_sd/np.sqrt(len(random))
    def restore_cost(name):
        z=reg.result[name][0];prior=z.nav.shift(1).fillna(1_000_000);gross=z.ret+z.cost/prior
        return float(np.prod(1+gross)**(252/len(z))-1)
    random_gross=np.array([restore_cost(name) for name in random.strategy])
    ew_gross=restore_cost('equal_weekly_clean')
    gross_mean=random_gross.mean();gross_se=random_gross.std(ddof=1)/np.sqrt(len(random_gross))
    random_drag=gross_mean-rnd_mean
    expected_net=ew_gross-random_drag
    timing=diag[diag.segment=='ALL'].set_index('strategy')
    uplift=timing.loc['timing_diagnostic_future','annual_return']-timing.loc['timing_diagnostic_normal','annual_return']
    random_pass=abs(rnd_mean-expected_net)<=max(.02,2*gross_se)
    test_summary=dict(timing_annual_uplift=uplift,timing_pass=bool(uplift>.10),random_annual_mean=rnd_mean,random_annual_sd=rnd_sd,random_mean_se=rnd_se,ew_annual=eq.annual_return,random_pass=bool(random_pass),random_gross_annual_mean=gross_mean,ew_gross_annual=ew_gross,random_annual_cost_drag=random_drag,random_expected_net_annual=expected_net,single_bond_pass=bool(reconciliation.pass_check.all()),**checks)
    (OUT/'self_check_summary.json').write_text(json.dumps(test_summary,indent=2))
    engine_text=f'''# 回测引擎自检

## 1. 结论

{common} 本报告检验账本、时点和成交约束；不能据测试通过推断输入数据可信。实跑判定：未来信息敏感性 {test_summary['timing_pass']}，随机基准 {random_pass}，10 债对账 {test_summary['single_bond_pass']}。

## 2. 数据版本和模型

{header}
T 收盘选券，目标张数由 T 净值、T 收盘价确定，T+1 成交。周度用每周最后交易日收盘，月度用月末收盘；研究第一天额外产生初始信号。默认资金 100 万，无杠杆、现金收益率 0；不做张数取整（连续张数研究模型），不模拟税/最低佣金。证券价格按元/张，成交量按手×10。

2024-07 起仅有完整 09:31—09:45 的 15 个结束时间标记分钟 bar、成交额/手数单位检查和 VWAP 在价格范围内的记录才使用 VWAP；排除 09:30 集合竞价。有效 {int(v.valid_vwap.sum()):,} 个债券日。其余使用开盘价回退，逐笔成交记录 `fill_source`；不存在的分钟行情不会伪造。开盘成交方式是数据缺口下的降级，并未完成“2024-07 后全用 VWAP”的验收。

**成本模型（修订 01 起为主模型，详见 `STAGE1_REVISION_01.md`）：** 执行价 = 基准价 ×(1 + 方向 ×(半价差 + 冲击))。基准价：有效 VWAP15 直接使用；否则开盘价 ×(1 + 有符号漂移)，漂移取分钟样本 VWAP15/open−1 的有符号中位数（市场漂移，买卖同向，不是成本）。半价差按 T 日成交额模型分三档，取本地逐笔（含买卖方向标记）开盘 15 分钟有效价差与 1 分钟 Abdi-Ranaldo 估计中的最大中位数；冲击 = k·σ20·sqrt(成交额占比)，k=1，σ20 为截至 T 的 20 日收益波动。佣金默认单边 2bp。原“|VWAP/open−1| 中位数、双向不利”保留为 stress 版本。半价差使用研究窗口外（2026-10/11）的逐笔样本，是**事后执行参数校准**；另列固定额外成本、k 与价差倍数敏感性。没有用未来成交额筛选信号。分档统计：

{md(cal)}

单券单日实际买卖金额合计≤当日观测成交额或下界的 10%；超出部分默认当次放弃（另有顺延 N=5 日开关），下次调仓重新生成订单。无报价/无容量不成交。T 日无报价的持仓不生成卖单，也不计入用于定目标的可投资净值；现金不足时所有买单按同一比例缩减（修订前为按代码顺序）。无行情持仓按最后价冻结、视为不可交易，到条款端点按最后价结算（修订 01 主规则；20 日推定退出为敏感性，见修订报告）。退出结算属于生命周期现金流，单独列出，不伪称满足二级市场成交容量；没有赎回价时不会填 100。

存在已核实 maturity/forced_redemption/违约类型及兑付数据时，支持到期现金结算、强赎末日卖出、持有至登记/付款日结算，以及违约/退市最后价格结算。当前数据**没有可核实历史类型与赎回价**，真实样本在条款端点到来时按最后已知价格结算，类型标记 unverified_exit；窗口内无可靠端点者停牌持续按最后已知价估值。退出价格不影响此前信号；有独立公告事实且提前公开的少量最后交易日优先清算；其余不按最后可观测报价日回溯提前清算；这与要求的强赎最后交易日卖出存在尚未满足的缺口，端点前缺报价的持仓可能长期冻结。没有把研究截止日当退市日。

## 3. 三项自检与分段结果

### 自检 1：未来信息敏感性

完全相同的“当日收盘/开盘涨幅排名”诊断信号，以 T 日信息与故意提前获知 T+1 信息比较，日度调仓。它只用于检验时点，**不是新因子，也不可投资**。收益明显虚高的预设门槛是年化增量>10 个百分点：实测 {uplift:.2%}，通过={uplift>.10}。另把真实双低信号前移一日；其收益方向不必增加，因双低可能偏好次日下跌者，不能把“任何信号泄露都必须增加收益”当成数学定理。

{perf(diag)}

### 自检 2：随机基准

固定随机种子 0—19，每周从同一 clean 池随机选 50 债，使用相同容量/执行模型。全期随机年化均值 {rnd_mean:.2%}，跨随机轨迹标准差 {rnd_sd:.2%}，均值标准误 {rnd_se:.2%}；等权净年化 {eq.annual_return:.2%}。随机每周大幅换券，成本远高于等权，不能错误地要求两者净收益接近。对每条实际账本路径逐日将记录的佣金与滑点成本加回（ret_gross=ret_net+cost/前日NAV），随机毛年化均值 {gross_mean:.2%}，等权毛年化 {ew_gross:.2%}。随机实际年化成本拖累 {random_drag:.2%}；因此“等权毛收益−随机成本”的预期净年化 {expected_net:.2%}，实际与此差 {rnd_mean-expected_net:.2%}。预设容忍 abs(差)≤max(2 个百分点,2×毛收益均值标准误 {gross_se:.2%})，通过={random_pass}。这是同一实际持仓路径的成本还原，不是持仓状态也重新复利后的零成本反事实。第一批错误地直接比较净随机与净等权而未扣随机额外成本，已记录失败及修正理由，未删除旧产物。

{perf(summary[summary.strategy.isin(['equal_weekly_clean','equal_weekly_gross','random50_seed0'])])}

### 自检 3：随机 10 债独立手算式对账

固定种子 20261127，从实际交易券中随机抽 5 只发生退出的券与 5 只其他券（退出不足则补抽）。用成交流水独立累计张数，逐日对照持仓输出；再独立按市场开盘(含漂移)/VWAP、半价差与平方根冲击复算成交价和冲击，并列第一笔张数×价格+佣金、退出价、现金流与期末市值。没有声称有人类手工签字。

{md(reconciliation)}

结果：10 债通过 {checks['reconciliation_passes']}/10；正常交易的信号日≥成交日违规 {checks['timing_violations']} 笔；现金负值 {checks['nonpositive_cash_days']} 日；容量最大超额 {checks['max_capacity_excess']:.6f} 元（负数表示余量）。完整证据见 `single_bond_reconciliation.csv` 与本批次交易/持仓 parquet。

## 4. 归因

仅做会计现金流分解，退出结算差额单列在 metrics.csv 的 exit_pnl；这是结算价相对最后标记的变动和费用，**不是整段持有损失**。未执行第 2 阶段 Delta/风格归因。

## 5. 敏感性

成交额严格版、下界版、额外成本、质量异常开关、强赎开关均在第 1 阶段报告。由于公告时间全空，剔除强赎开关不应改变当前样本；持有赎回开关缺少历史赎回价，实际样本无法验证损失差值。

## 6. 新增尝试次数

本批次 {len(reg.result)-1} 次策略/控制调用（每个随机种子独立计数），每次执行前后都记录。引擎诊断及敏感性也保留，不筛掉失败结果。单元测试见 `tests/`，命令和测试输出见 README 与 `output/pytest.txt`。

## 7. 未解决问题

数据覆盖关卡尚未通过。不能将模拟的强赎、到期、违约夹具测试当作真实市场兑付对账。连续张数、缺付息、执行回退和事后滑点标定限制了经济解释；历史余额/公告过滤不能验收。实盘前需要独立的成交量单位核验。
'''
    (REPORTS/'ENGINE_SELF_CHECK.md').write_text(engine_text)
    baseline_names=['equal_weekly_clean','equal_weekly_inclusive','index000832']+[f'dl{n}_{f}_{q}' for n in [20,50] for f in ['weekly','monthly'] for q in ['clean','inclusive']]
    main=summary[summary.strategy.isin(baseline_names)]
    dl=summary[(summary.strategy.str.match(r'dl(20|50)_(weekly|monthly)_clean$'))&(summary.segment=='ALL')]
    dl3=summary[(summary.strategy.str.match(r'dl(20|50)_(weekly|monthly)_clean$'))&(summary.segment=='S3')]
    years=[]
    for name in baseline_names:
        d=reg.result[name][0]
        for y,z in d.groupby(d.date.dt.year):years.append(dict(strategy=name,year=y,**metrics(z)))
    annual=pd.DataFrame(years);annual.to_csv(OUT/'annual_metrics.csv',index=False)
    draw2024=[]
    for name in baseline_names:
        z=reg.result[name][0];z=z[z.date.between('2024-01-01','2024-08-30')]
        draw2024.append(dict(strategy=name,**metrics(z)))
    draw=pd.DataFrame(draw2024);draw.to_csv(OUT/'stress_2024.csv',index=False)
    dsr=[];attempt_lines=[json.loads(x) for x in reg.log.read_text().splitlines()];attempts=sum(x.get('status')=='started' for x in attempt_lines)
    actual=[name for name in baseline_names if name!='index000832']
    from cb_research.factor_statistics import deflated_sharpe
    dsr=deflated_sharpe({name:reg.result[name][0] for name in actual},attempt_lines)
    N=int(dsr.N_eff.iloc[0]) if 'N_eff' in dsr else 0
    dsr.to_csv(OUT/'deflated_sharpe.csv',index=False)
    base=summary[(summary.strategy=='dl20_weekly_clean')&(summary.segment=='ALL')].iloc[0]
    indexann=summary[(summary.strategy=='index000832')&(summary.segment=='ALL')].iloc[0].annual_return
    falls=summary[(summary.strategy=='dl20_weekly_clean')&(summary.segment=='ALL')].iloc[0].fallback_ratio
    post=reg.result['dl20_weekly_clean'][0];post=post[post.date>='2024-07-01']
    post_fallback=post.open_fallback_orders.sum()/post.executed_orders.sum()
    stale_peak=base.max_stale_weight
    report=f'''# 第 1 阶段：等权、000832 与双低复现（人工审阅检查点）

## 1. 结论

{common} 另有 {int((p.has_quote&p.amount.isna()).sum()):,} 个有行情债券日缺成交额，主表采用量×10×当日最低价的保守下界执行；严格成交额版本单列。Top20 周度最大有 {stale_peak:.2%} 净值当日缺报价、按最后价估值（主规则：按最后价冻结、不计入可投资资金，直到条款端点，见 `STAGE1_REVISION_01.md`）。因退出损失、付息和缺失券的收益不能完整核实，**覆盖与经济可信度关卡未通过**，本报告为条件模拟结果；项目决定继续使用现有样本推进，第 2 阶段见 STAGE2_ATTRIBUTION.md。

**本报告已按修订 01 主模型（半价差+冲击成本、不可交易持仓不下单且不计入可投资资金）重新生成；修订前后对比与量级判断见 `STAGE1_REVISION_01.md`，修订前版本存档于批次 `20261127T110927_80d1f0/reports/`。S2/S3 缺少同窗独立研究，不宣称通过量级关卡。** 四种 clean 双低全期年化范围 {dl.annual_return.min():.2%}—{dl.annual_return.max():.2%}；S3 最大回撤范围 {dl3.max_drawdown.min():.2%}—{dl3.max_drawdown.max():.2%}，并在 2024 年有可见回撤。与公开券商研究中十余个百分点年化的量级比较仅可称有条件的量级复现，不能视为同口径复刻或通过审阅。

## 2. 数据版本和覆盖率

{header}
批次 `{reg.batch}`，代码 SHA256 `{reg.code_hash}`；源文件全部只读，派生面板、逐笔账本、每日净值和所有尝试保存在 cb_research。清单内报价覆盖 {coverage['quote_days']/coverage['expected_days']:.2%}，退出债在末次可观测报价锚点前 60 日完整 {coverage['complete_exit60']}/{coverage['exit_count']}，但在条款法律端点前 60 日完整仅 {legal_complete}/{coverage['exit_count']}，两者差异需要最后交易日事实表才能解释。000832 来自本地新增文件，尚未与官方交叉核验。

主表 clean：剔除估值不一致、溢价率不一致、正股缺价、上市前 5 个交易日、成交额模型低于 100 万、正股当日零成交量；inclusive：保留这些质量标记，但必须有价格、有效来源溢价率。两者均用 T 信息、T+1 执行。剩余规模未知，不伪装完成小规模过滤。评级不用于选券。强赎公告信息未知时不将“空”视为已知未公告。

双低 = 价格 + 来源溢价率百分点。Top20/Top50 等权，周末/月末 T 收盘形成目标张数。主资金 100 万、单边佣金 2bp、容量 10%、成本=半价差+平方根冲击（修订 01）。现金不生息，未模拟定期付息与再投资；收益更接近不复权价格回报，不能直接与总回报指数作严格 alpha 判断。年化 252 日，夏普 rf=0，最大回撤含每段期初净值；双边换手=sum(|买卖额|)/期初 NAV 年化；未成交=放弃时剩余订单额/新订单额，分解为无行情、容量为零、容量不足、现金不足、已关闭；T 日无报价的冻结持仓不生成订单，单独报告。

## 3. 分段结果表

S1=2020-01 至 2022-07，S2=2022-08 至 2023-12，S3=2024-01 至 2026-09；分段连续持仓，不在边界清仓重启。

{perf(main.sort_values(['segment','strategy']))}

### 2024 年前八个月压力区间（用于确认可见回撤，非参数优化）

{perf(draw.assign(segment='2024-01~08'))}

### 与公开研究的量级核对

[中信证券《风险角度构建转债组合及灵活对冲方法》2021-03-04，第 3 页表 2]({LITERATURE}) 在 2017-01-03—2021-02-26、20 个交易日调仓口径下，等权 10 只与最低 10% 组合年化分别 11.68%、12.40%，全期最大回撤均为 21.87%。该报告窗口、排名权重、债券池与本实验不同，只作独立量级锚。当前窗口的 S2/S3 与其不重合，**无法由该文献验证 S2/S3 的同段收益**。不以“收益越高越好”选择版本，也未为贴合文献调参。

按自然年结果（2026 仅到 9 月）：

{md(annual[annual.strategy.isin(['dl20_weekly_clean','dl50_monthly_clean','equal_weekly_clean','index000832'])][['strategy','year','total_return','max_drawdown']])}

## 4. 归因

本阶段只报告相对基准的差值与会计现金流，未做 Delta、风格或新因子归因。Top20 周度 clean 年化 {base.annual_return:.2%}；等权 {eq.annual_return:.2%}，000832 {indexann:.2%}，年化差分别 {base.annual_return-eq.annual_return:.2%}、{base.annual_return-indexann:.2%}。这不是经过风格调整的 alpha；若未同时胜出两个基准，也不满足后续基准要求。

Top20 周度 clean 中发生条款端点清算的 {len(lifecycle)} 只券，按每券全历史买卖现金流及费用计算，亏损券累计亏损 {lifecycle_losses:,.2f} 元；明细 `unverified_exit_position_pnl.csv`，无法可靠区分违约/退市与其他退出，也不把它们误记为全部违约损失。退出账本在条款端点按最后已知价结算的损失已进入 NAV，但无法可靠归为违约/强赎/到期。`exit_pnl` 只计结算对最后标价差和费用，不能当作退出债总持有收益。尚未取得法定赎回价，不能量化持有至赎回损失，也不能用 100 元伪造兑付。

## 5. 敏感性

质量异常包含/剔除及周/月频率主表均给出。额外单边佣金网格 0/10/30bp（仍保留同一半价差与冲击）、1 亿容量、严格已观测成交额、公告强赎/持有到赎回开关结果：

{perf(summary[summary.strategy.isin(['dl20_weekly_clean','dl20_weekly_cost0','dl20_weekly_cost10','dl20_weekly_cost30','dl20_weekly_capital100m','dl20_weekly_observed_amount','equal_weekly_observed_amount','dl20_weekly_exclude_announced','dl20_weekly_hold_redemption'])])}

主版本开盘回退成交占 {falls:.2%}（含 2024-07 前），2024-07 后仍有 {post_fallback:.2%} 成交回退开盘价；没有分钟数据的交易并未满足 VWAP 指定模型。公告与赎回开关相同结果代表字段不可识别，**不代表强赎回避或赎回损失为零**。严格成交额版本改变可交易池，不能把差额全归于容量。

## 6. 尝试计数与多重检验

本批次执行 {len(reg.result)-1} 次策略/控制实验；截至报告研究日志 started 总计 {attempts} 次，含失败与重复运行。每次 spec、随机种子、数据版本、代码版本、产物哈希与指标均留档；指数直接比较序列不计策略参数试验。

Deflated Sharpe 已按方法修订改为策略配置去重、日收益相关性层次聚类后的 N_eff={N}，使用簇代表日Sharpe的簇间方差。自检、随机、敏感性、重复与失败记录不计N。旧上界仅保留为DSR_legacy对照；全部阶段最终校正与完整计数审计见 STAGE3_METHODS_REVISION.md。仍为 **iid 近似**，未消除自相关或证明真正独立性，不能认证显著性：

{md(dsr)}

未跑 CSCV/PBO；本阶段没有优化择优或样本外因子主张，后续需要保留各尝试对齐的收益矩阵后再评估。不可因某版本 DSR 较高就绕过数据关卡。

## 7. 未解决的问题与停止点

见 DATA_REQUESTS：退出事实/兑付/付息、404 映射、缺成交额、全市场名录、历史余额和评级、历史可靠公告和分钟覆盖。只使用现有数据，未采集外部行情/公告，未扩展窗口；公开文献检索只用于量级参照。连续张数、零现金利息、事后价差校准、未核实端点与长期冻结估值、缺付息均为当前模拟限制。

**本报告仅覆盖第 1 阶段；第 2 阶段见 STAGE2_ATTRIBUTION.md，未开发第 3 阶段新投资因子。**
'''
    (REPORTS/'STAGE1_BASELINE.md').write_text(report)
    archive=reg.dir/'reports';archive.mkdir(exist_ok=True)
    import shutil
    for f in REPORTS.glob('*.md'):shutil.copy2(f,archive/f.name)
    shutil.copy2(OUT/'self_check_summary.json',archive/'self_check_summary.json')
    print('REPORTS COMPLETE',test_summary,flush=True)
