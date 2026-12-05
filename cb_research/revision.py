"""Stage 1 Revision 01 report: cost model, unfilled decomposition, stale positions.
Reads only the current batch results (reg) and derived panel; writes reports/STAGE1_REVISION_01.md,
several output/revision01_*.csv files, and the marked P0-01 addendum block in DATA_REQUESTS.md.
"""
import json
import re
import numpy as np
import pandas as pd
from cb_research.config import OUT, REPORTS, ROOT, START, END, SEGMENTS

MAIN5 = ['equal_weekly_clean', 'dl20_weekly_clean', 'dl20_monthly_clean', 'dl50_weekly_clean', 'dl50_monthly_clean']
TAGS = [('orig', '原引擎(旧成本+旧执行)'), ('newcost_origexec', '新成本+旧执行'), ('main', '主结果(新成本+新执行)'), ('stress_absmedian', 'stress(旧成本+新执行)')]
SEGS = ['ALL', 'S1', 'S2', 'S3']
UNF = ['no_quote', 'zero_capacity', 'capacity', 'cash', 'closed', 'position']
UNF_CN = dict(no_quote='无行情/无开盘价', zero_capacity='容量为0', capacity='容量不足', cash='现金不足', closed='已关闭', position='持仓不足')
BLOCK_START = '<!-- REVISION01_P0_01_BEGIN -->'
BLOCK_END = '<!-- REVISION01_P0_01_END -->'


def md(df, fmt='.4f'): return df.to_markdown(index=False, floatfmt=fmt)
def pct(x): return '' if pd.isna(x) else f'{x:.2%}'


def name_for(base, tag): return base if tag == 'main' else f'{base}__{tag}'


def random_mean(summary, tag):
    pat = r'random50_seed\d+$' if tag == 'main' else rf'random50_seed\d+__{tag}$'
    z = summary[summary.strategy.str.match(pat)]
    return z.groupby('segment').mean(numeric_only=True).reset_index().assign(strategy='random50_mean20')


def comparison(summary):
    rows = []
    for tag, label in TAGS:
        parts = [summary[summary.strategy == name_for(b, tag)].assign(strategy=b) for b in MAIN5] + [random_mean(summary, tag)]
        for z in parts:
            for r in z.itertuples():
                rows.append(dict(strategy=r.strategy, model=label, tag=tag, segment=r.segment, annual_return=r.annual_return, max_drawdown=r.max_drawdown,
                                 turnover=r.turnover, cost_drag=r.cost_drag, unfilled_ratio=r.unfilled_ratio))
    return pd.DataFrame(rows)


def pivot_metric(cmp, metric, segs=SEGS):
    z = cmp[cmp.segment.isin(segs)].pivot_table(index=['strategy', 'segment'], columns='tag', values=metric, sort=False).reset_index()
    z = z[['strategy', 'segment'] + [t for t, _ in TAGS]]
    z.columns = ['版本', '分段'] + [lab for _, lab in TAGS]
    order = {s: i for i, s in enumerate(MAIN5 + ['random50_mean20'])}
    z = z.sort_values(['版本', '分段'], key=lambda c: c.map(order) if c.name == '版本' else c.map({s: i for i, s in enumerate(SEGS)}))
    for c in z.columns[2:]: z[c] = z[c].map(pct)
    return z


def unfilled_table(summary, names):
    rows = []
    for nm in names:
        for seg in SEGS:
            r = summary[(summary.strategy == nm) & (summary.segment == seg)]
            if not len(r): continue
            r = r.iloc[0]; row = dict(版本=nm, 分段=seg, 合计=pct(r.unfilled_ratio))
            for k in UNF: row[UNF_CN[k]] = pct(r.get(f'unfilled_{k}_ratio', np.nan))
            row['其中卖单'] = pct(r.get('unfilled_sell_side_ratio', np.nan)); row['其中买单'] = pct(r.get('unfilled_buy_side_ratio', np.nan))
            rows.append(row)
    return pd.DataFrame(rows)


def stale_episodes(pos, m):
    """Held-and-unquoted episodes from recorded positions (bond assets only)."""
    b = pos[pos.asset_type == 'bond'].copy()
    b['i'] = m.dates.get_indexer(b.date); b['k'] = np.searchsorted(m.codes, b.bond_code)
    b = b[np.isnan(m.close[b.i.to_numpy(), b.k.to_numpy()])].sort_values(['bond_code', 'i'])
    if not len(b): return pd.DataFrame(columns=['bond_code', 'start', 'end', 'sessions', 'mean_value', 'resumed'])
    b['ep'] = (b.groupby('bond_code').i.diff() != 1).cumsum()
    ep = b.groupby('ep').agg(bond_code=('bond_code', 'first'), start=('date', 'min'), end=('date', 'max'), end_i=('i', 'max'), sessions=('i', 'size'), mean_value=('value', 'mean')).reset_index(drop=True)
    quoted = ~np.isnan(m.close)
    ep['resumed'] = [bool(quoted[e + 1:, np.searchsorted(m.codes, c)].any()) for c, e in zip(ep.bond_code, ep.end_i)]
    return ep.drop(columns='end_i')


def duration_dist(ep, label):
    bins = [0, 1, 5, 20, 60, 250, np.inf]; labs = ['1', '2-5', '6-20', '21-60', '61-250', '>250']
    c = pd.cut(ep.sessions, bins, labels=labs).value_counts().reindex(labs).fillna(0).astype(int)
    row = dict(版本=label, 段数=len(ep), 中位=ep.sessions.median() if len(ep) else np.nan, p90=ep.sessions.quantile(.9) if len(ep) else np.nan,
               最大=ep.sessions.max() if len(ep) else np.nan, 恢复行情段=int(ep.resumed.sum()) if len(ep) else 0)
    row.update({f'{k}日': int(v) for k, v in c.items()})
    return row


def presumed_exit_errors(tr, m):
    """For each presumed exit: did the bond quote again later, and how far was its first new close."""
    rows = []
    for z in tr[tr.kind == 'stale_presumed_exit'].itertuples():
        i = m.dates.get_loc(z.date); k = np.searchsorted(m.codes, z.bond_code)
        later = np.flatnonzero(np.isfinite(m.close[i + 1:, k]))
        rows.append(dict(bond_code=z.bond_code, date=z.date, exit_price=z.price, value=z.quantity * z.price,
                         resumed=bool(len(later)), resume_date=m.dates[i + 1 + later[0]] if len(later) else pd.NaT,
                         resume_close=m.close[i + 1 + later[0], k] if len(later) else np.nan))
    r = pd.DataFrame(rows)
    if len(r): r['resume_change'] = r.resume_close / r.exit_price - 1
    return r


def exit_date_suspects(p, t, idx):
    """Bonds whose local quotes end > 20 sessions before the terms endpoint (or the window end when no endpoint)."""
    dates = pd.DatetimeIndex(idx.trading_date)
    q = p[p.has_quote].groupby('bond_code').trading_date.max().rename('last_quote')
    z = t.set_index('bond_code')[['bond_name', 'effective_exit', 'delisting_date', 'maturity_date', 'exit_method', 'inferred_maturity_endpoint']].join(q, how='inner')
    endpoint = z.effective_exit.where(z.effective_exit.notna() & (z.effective_exit <= pd.Timestamp(END)), pd.Timestamp(END))
    z['endpoint_used'] = endpoint
    z['tail_sessions'] = dates.searchsorted(endpoint, side='right') - dates.searchsorted(z.last_quote, side='right')
    near = (z.delisting_date - z.maturity_date).abs() <= pd.Timedelta(days=31)
    z['endpoint_kind'] = np.select([z.effective_exit.isna() | (z.effective_exit > pd.Timestamp(END)), z.inferred_maturity_endpoint.fillna(False).astype(bool), near.fillna(False)],
                                   ['no_endpoint_in_window', 'maturity_date_as_endpoint', 'delisting_date_near_maturity'], 'delisting_date')
    z['calendar_days'] = (endpoint - z.last_quote).dt.days
    s = z[(z.tail_sessions > 20)].reset_index().sort_values('tail_sessions', ascending=False)
    return s[['bond_code', 'bond_name', 'last_quote', 'endpoint_used', 'endpoint_kind', 'tail_sessions', 'calendar_days', 'delisting_date', 'maturity_date', 'exit_method']]


def write_data_requests(suspects, cost_table):
    path = ROOT / 'DATA_REQUESTS.md'; text = path.read_text()
    text = re.sub(re.escape(BLOCK_START) + '.*?' + re.escape(BLOCK_END) + r'\n?', '', text, flags=re.S)
    show = suspects.copy()
    for c in ['last_quote', 'endpoint_used', 'delisting_date', 'maturity_date']: show[c] = pd.to_datetime(show[c]).dt.strftime('%Y-%m-%d')
    kinds = suspects.endpoint_kind.value_counts().to_dict()
    block = f"""{BLOCK_START}
### P0-01 补充（修订 01，2026-11-27）：末次行情后长尾缺失、条款退出日远晚于末次行情的券

筛选规则：本地面板末次有行情日之后，到条款退出端点（窗口内无端点则到 {END}）之间超过 20 个市场交易日没有任何行情。共 {len(suspects)} 只（端点类型：{kinds}）。`maturity_date_as_endpoint` 表示条款缺 `DELIST_DATE`、端点由原始到期日代替；`delisting_date_near_maturity` 表示条款退市日与原始到期日相差不超过 31 天，最可能是到期日而不是实际退出日；`delisting_date` 为条款退市日但仍远晚于末次行情（多为违约/退市，名称带“转退”者曾进入退市整理期）；`no_endpoint_in_window` 为窗口内无退出日但行情已中断。请逐券给出真实最后交易日、退出类型、兑付价/日期，或确认确为停牌并给出复牌日。完整表 `output/p0_01_exit_date_suspects.csv`。

{show.to_markdown(index=False)}

影响：修订 01 主结果对这些券按最后价冻结估值、不计入可投资资金，直到条款端点按最后价结算；真实结算（兑付、违约回收或退市整理期成交）与最后价之差无法验证，长尾期间该部分资金不能再投资。另：未成交分解显示，正常强赎/到期券的末次行情通常早于条款退市日数个交易日，该区间持仓无法卖出，属同一字段缺口（真实最后交易日）。
{BLOCK_END}
"""
    marker = '## P0-02'
    text = text.replace(marker, block + '\n' + marker, 1) if marker in text else text + '\n' + block
    entry_marker = '## P1-06：历史盘口（买一/卖一）用于价差校准'
    if entry_marker not in text:
        text += f"""
{entry_marker}

- 字段：转债逐笔或快照的 bid1/ask1/bid1_vol/ask1_vol（`quote_snapshots` 表结构已有字段，但当前为空），时间戳精确到秒。
- 代码/日期：研究窗口内（尤其 2020—2023 年开盘 15 分钟），按成交额三档各抽样即可；现有逐笔 `bond_ticks` 仅 2026-10-27—2026-11-25、199 只、无盘口，只有主动买卖标记。
- 原因：修订 01 的半价差只能由窗口外逐笔有效价差与 1 分钟 Abdi-Ranaldo 估计（2024-07 后）近似，2020—2022 年妖债期与低流动性档的价差可能被低估。
- 影响：开盘回退成交的成本假设（主结果约 {cost_table.half_spread_bps.min():.1f}—{cost_table.half_spread_bps.max():.1f}bp 半价差）。
- 优先级：**P1**。
"""
    path.write_text(text)


def revision_report(p, t, idx, v, reg, summary, cal, cost_table):
    m = reg.market
    cmp = comparison(summary); cmp.to_csv(OUT / 'revision01_cost_comparison.csv', index=False)
    self_check = json.loads((OUT / 'self_check_summary.json').read_text())
    get = lambda nm, seg='ALL', col='annual_return': float(summary[(summary.strategy == nm) & (summary.segment == seg)][col].iloc[0])
    # --- 1. cost
    old_tab = cal.reset_index().rename(columns=dict(bin='成交额档'))
    ct = cost_table.copy()
    eq_orig_drag = get('equal_weekly_clean__orig', col='cost_drag'); rnd_orig = random_mean(summary, 'orig'); rnd_main = random_mean(summary, 'main')
    rnd_drag_orig = float(rnd_orig[rnd_orig.segment == 'ALL'].cost_drag.iloc[0]); rnd_drag_main = float(rnd_main[rnd_main.segment == 'ALL'].cost_drag.iloc[0])
    rnd_drag_nc = float(random_mean(summary, 'newcost_origexec').query("segment=='ALL'").cost_drag.iloc[0])
    # --- 2. unfilled
    unf_names = [name_for(b, 'orig') for b in MAIN5] + MAIN5 + [f'{b}__carry5' for b in MAIN5]
    unf = unfilled_table(summary, unf_names); unf.to_csv(OUT / 'revision01_unfilled_decomposition.csv', index=False)
    eq_orig = reg.result['equal_weekly_clean__orig'][0]
    tail = None
    eq_mark_pos = reg.result['equal_weekly_clean'][2]
    ep_eq = stale_episodes(eq_mark_pos, m)
    tail = dict(episodes=len(ep_eq), never_resumed=int((~ep_eq.resumed).sum()), median=float(ep_eq.sessions.median()),
                never_resumed_median=float(ep_eq[~ep_eq.resumed].sessions.median()))
    # carry comparison
    carry_rows = []
    for b in MAIN5:
        for seg in SEGS:
            a = summary[(summary.strategy == b) & (summary.segment == seg)].iloc[0]; c = summary[(summary.strategy == f'{b}__carry5') & (summary.segment == seg)].iloc[0]
            carry_rows.append(dict(版本=b, 分段=seg, 放弃_年化=pct(a.annual_return), 顺延5_年化=pct(c.annual_return), 放弃_未成交=pct(a.unfilled_ratio), 顺延5_未成交=pct(c.unfilled_ratio),
                                   放弃_换手=a.turnover, 顺延5_换手=c.turnover, 放弃_最大回撤=pct(a.max_drawdown), 顺延5_最大回撤=pct(c.max_drawdown)))
    carry = pd.DataFrame(carry_rows)
    # --- 3. stale
    series = {}
    for nm in MAIN5 + [f'{b}__stale_presumed20' for b in MAIN5] + [f'{b}__orig' for b in MAIN5]:
        if nm in reg.result:
            d = reg.result[nm][0]; series[nm] = (d.stale_value / d.nav).to_numpy()
    sw = pd.DataFrame(series, index=m.dates); sw.index.name = 'date'; sw.to_csv(OUT / 'revision01_stale_weight_daily.csv')
    long_series = pd.DataFrame({nm: (reg.result[nm][0].stale_value_long / reg.result[nm][0].nav).to_numpy() for nm in MAIN5}, index=m.dates)
    stale_sum = []
    for b in MAIN5:
        for nm, lab in [(b, '主规则(冻结至端点,不计入可投资资金)'), (f'{b}__stale_presumed20', '20日推定退出')]:
            d = reg.result[nm][0]; w = d.stale_value / d.nav
            stale_sum.append(dict(版本=b, 规则=lab, 平均陈旧占比=pct(w.mean()), 最大陈旧占比=pct(w.max()), 最大日=str(m.dates[int(np.argmax(w.to_numpy()))].date()),
                                  陈旧超5pct天数=int((w > .05).sum()), 连续20日以上无行情占比_最大=pct((d.stale_value_long / d.nav).max())))
    stale_sum = pd.DataFrame(stale_sum)
    dist = []
    for b in MAIN5:
        for nm, lab in [(b, '主规则'), (f'{b}__stale_presumed20', '20日推定退出')]:
            if len(reg.result[nm][2]): dist.append(duration_dist(stale_episodes(reg.result[nm][2], m), f'{b} {lab}'))
    dist = pd.DataFrame(dist); dist.to_csv(OUT / 'revision01_stale_durations.csv', index=False)
    long_eps = stale_episodes(reg.result['dl20_weekly_clean'][2], m).sort_values('sessions', ascending=False).head(12)
    long_eps = long_eps.assign(start=long_eps.start.dt.strftime('%Y-%m-%d'), end=long_eps.end.dt.strftime('%Y-%m-%d'))
    pe_all = pd.concat([presumed_exit_errors(reg.result[b + '__stale_presumed20'][1], m).assign(strategy=b + '__stale_presumed20') for b in MAIN5], ignore_index=True)
    pe_all.to_csv(OUT / 'revision01_presumed_exits.csv', index=False)
    stale_rows = []
    for b in MAIN5:
        for suffix, lab in [('', '冻结@最后价,不计入可投资资金(主)'), ('__stale_presumed20', '20日推定退出@最后价'), ('__stale_presumed60', '60日推定退出@最后价'), ('__stale_haircut20', '20日推定退出@最后价×0.8'), ('__stale_writeoff', '20日推定退出@0(核销)')]:
            for seg in SEGS:
                r = summary[(summary.strategy == b + suffix) & (summary.segment == seg)].iloc[0]
                stale_rows.append(dict(版本=b, 规则=lab, 分段=seg, 年化收益=pct(r.annual_return), 最大回撤=pct(r.max_drawdown), 夏普=r.sharpe, 最大陈旧占比=pct(r.max_stale_weight)))
    stale_tab = pd.DataFrame(stale_rows)
    # --- data requests
    suspects = exit_date_suspects(p, t, idx); suspects.to_csv(OUT / 'p0_01_exit_date_suspects.csv', index=False)
    write_data_requests(suspects, cost_table)
    # --- cost sensitivity
    sens_names = ['equal_weekly_clean', 'equal_weekly_clean__impact_k0.5', 'equal_weekly_clean__impact_k2', 'equal_weekly_clean__impact_k5', 'equal_weekly_clean__spread_x3', 'equal_weekly_clean__stress_absmedian',
                  'dl20_weekly_clean', 'dl20_weekly_clean__impact_k0.5', 'dl20_weekly_clean__impact_k2', 'dl20_weekly_clean__impact_k5', 'dl20_weekly_clean__spread_x3', 'dl20_weekly_clean__stress_absmedian',
                  'dl20_weekly_cost10', 'dl20_weekly_cost30', 'dl20_weekly_capital100m', 'dl20_weekly_capital100m__impact_k0.5', 'dl20_weekly_capital100m__impact_k2', 'dl20_weekly_capital100m__impact_k5']
    sens = summary[summary.strategy.isin(sens_names) & summary.segment.isin(['ALL', 'S3'])][['strategy', 'segment', 'annual_return', 'max_drawdown', 'turnover', 'cost_drag', 'unfilled_ratio']].copy()
    sens['strategy'] = pd.Categorical(sens.strategy, sens_names); sens = sens.sort_values(['strategy', 'segment'])
    for c in ['annual_return', 'max_drawdown', 'cost_drag', 'unfilled_ratio']: sens[c] = sens[c].map(pct)
    sens = sens.rename(columns=dict(strategy='版本', segment='分段', annual_return='年化收益', max_drawdown='最大回撤', turnover='年化双边换手', cost_drag='年化成本拖累', unfilled_ratio='未成交'))
    # --- main segment table (report format section 3)
    main_names = MAIN5 + ['dl20_weekly_inclusive', 'dl20_monthly_inclusive', 'dl50_weekly_inclusive', 'dl50_monthly_inclusive', 'equal_weekly_inclusive', 'index000832']
    mt = summary[summary.strategy.isin(main_names)][['strategy', 'segment', 'annual_return', 'volatility', 'sharpe', 'max_drawdown', 'turnover', 'unfilled_ratio']].copy()
    mt['strategy'] = pd.Categorical(mt.strategy, main_names); mt = mt.sort_values(['strategy', 'segment'])
    for c in ['annual_return', 'volatility', 'max_drawdown', 'unfilled_ratio']: mt[c] = mt[c].map(pct)
    mt = mt.rename(columns=dict(strategy='版本', segment='分段', annual_return='年化收益', volatility='年化波动', sharpe='夏普(rf=0)', max_drawdown='最大回撤', turnover='年化双边换手(倍)', unfilled_ratio='未成交比例'))
    rnd_tab = pd.concat([random_mean(summary, tag).assign(model=lab) for tag, lab in TAGS])
    # --- headline numbers
    dl_names = MAIN5[1:]
    dl_all_new = [get(n) for n in dl_names]; dl_all_old = [get(n + '__orig') for n in dl_names]
    dl_s3_new = [get(n, 'S3') for n in dl_names]; dl_s3dd_new = [get(n, 'S3', 'max_drawdown') for n in dl_names]
    w_new, w_old = get('dl20_weekly_clean', 'S3'), get('dl20_weekly_clean__orig', 'S3')
    mo_new, mo_old = get('dl20_monthly_clean', 'S3'), get('dl20_monthly_clean__orig', 'S3')
    attempts = [json.loads(x) for x in (ROOT / 'research_log' / 'attempts.jsonl').read_text().splitlines()]
    batch_started = sum(1 for x in attempts if x.get('batch') == reg.batch and x.get('status') == 'started')
    total_started = sum(1 for x in attempts if x.get('status') == 'started')
    rev_batches = sorted({x['batch'] for x in attempts if x.get('role', '').startswith('revision')})
    rev_started = sum(1 for x in attempts if x.get('batch') in rev_batches and x.get('status') == 'started')
    roles = pd.Series([x.get('role') for x in attempts if x.get('batch') == reg.batch and x.get('status') == 'started']).value_counts()
    header = f'固定窗口：{START}—{END}；数据 SHA256 版本：`{reg.version}`；批次 `{reg.batch}`；代码 SHA256 `{reg.code_hash}`。输入逐文件哈希 `output/input_manifest.json`，派生文件哈希 `output/runs/{reg.batch}/derived_manifest.json`。'
    pe_res = pe_all[pe_all.resumed] if len(pe_all) else pe_all
    text = f"""# 第 1 阶段修订 01：成本模型、未成交分解与陈旧估值

## 1. 结论

**主要偏差和限制（先写）：** 覆盖与经济可信度关卡仍未通过（低价退出债、404 换码债缺失；退出类型/兑付价/真实最后交易日缺失；收益不含票息）。本次修订只修正引擎的执行与估值假设，不改变数据。半价差参数来自研究窗口外的 2026-10/11 逐笔样本与 2024-07 后 1 分钟数据，2020—2022 年低流动性时期可能被低估；冻结的陈旧仓位在条款端点按最后价结算，真实兑付/回收无法核对。

三项修正：(1) 原开盘回退"滑点"把 open→VWAP15 的**离散度**（|差|中位数 17/21/44bp，且双向都按不利收取）当作成本；改为“有符号漂移（买卖同向，不是成本）+ 半价差（{ct.half_spread_bps.min():.1f}—{ct.half_spread_bps.max():.1f}bp）+ 平方根冲击”。随机基准年化成本拖累从 {rnd_drag_orig:.2%} 降至 {rnd_drag_main:.2%}。(2) 原引擎全期未成交（等权 {get('equal_weekly_clean__orig', col='unfilled_ratio'):.2%}，S3 {get('equal_weekly_clean__orig', 'S3', 'unfilled_ratio'):.2%}；Top20 周度 {get('dl20_weekly_clean__orig', col='unfilled_ratio'):.2%}）**主要不是容量问题**：约一半是对 T 日已无行情持仓（多为末次交易日之后、条款退市日之前的强赎/到期尾部）反复下的卖单，另一半是因为目标按含这些不可卖持仓的净值计算而导致的现金不足（且按代码顺序砍单）。修正为“不可交易持仓不下单、不计入可投资净值、现金不足时按比例缩减”后，全期未成交降到约 {get('equal_weekly_clean', col='unfilled_ratio'):.2%}（等权）/ {get('dl20_weekly_clean', col='unfilled_ratio'):.2%}（Top20 周度）。(3) 陈旧仓位：主规则为“按最后价冻结、视为不可交易、从可投资资金中扣除”，直到条款端点；“连续 20 日无行情按最后价推定退出”经检验偏乐观（推定退出后复牌的券多为退市整理期、价格大幅下跌），只作为敏感性。

**双低量级判断：** 四个 clean 双低版本全期年化由 {min(dl_all_old):.2%}—{max(dl_all_old):.2%}（原引擎）变为 {min(dl_all_new):.2%}—{max(dl_all_new):.2%}（主结果）。Top20 周度 S3 由 {w_old:.2%} 变为 {w_new:.2%}，Top20 月度 S3 由 {mo_old:.2%} 变为 {mo_new:.2%}；周度与月度的 S3 差距由 {(mo_old-w_old)*100:.1f} 个百分点缩小到 {(mo_new-w_new)*100:.1f} 个百分点，剩余差距与周度更高的换手（冲击成本）及信号本身有关。S3 最大回撤 {min(dl_s3dd_new):.2%}—{max(dl_s3dd_new):.2%}，2024 年仍有可见回撤。修正后各版本落在公开研究“十余个百分点年化”的量级附近，原报告“Top20 周度明显低于公开研究”的结论**主要由成本模型造成，已不成立**；但 S2/S3 无同窗独立研究，且覆盖关卡未通过，仍只能称“有条件的量级复现”。

## 2. 数据版本和样本覆盖率

{header}

数据未改动（未抓取外部数据，未修改 `cb_quant_db`）。覆盖率同 `STAGE0_COVERAGE.md`。新增只读使用：`parquet/bond_ticks`（2026-10-27—2026-11-25，199 只，{int(ct.tick_days.sum()):,} 个债券日，无买一卖一，有主动买卖标记 bs_flag）、`parquet/bond_minute` 与 `supplement/1m`（1 分钟 K，2024-03 起，窗口内用到 {END}）。逐笔仅用于成本参数，不进入信号。

## 3. 诊断与修正

### 3.1 成本模型

**诊断。** open 与 VWAP15 的差是带符号的开盘后 15 分钟价格漂移。原模型取其绝对值中位数，并对买卖双向都按不利方向收取，因此每次换手都被收取一次“波动幅度”。成交额越大的档位开盘后波动越大，导致 ≥5000 万档滑点最高（44bp），与流动性直觉相反。原校准（保留）：

{md(old_tab)}

**修正。** 执行价 = 基准价 ×(1 + 方向 ×(半价差 + 冲击 + 额外 bp))。
- 基准价：2024-07 后有有效 VWAP15 时直接用 VWAP15；否则用开盘价 ×(1 + 有符号漂移)。漂移取有符号中位数（买卖同向，均值/截尾均值同列；不计入成本）。
- 半价差：按 T 日（信号日）成交额模型分档，取三个开盘窗口估计中位数的最大值：逐笔有效半价差（同一分钟内主动买 VWAP 与主动卖 VWAP 之差的一半，按金额加权）、1 分钟 Abdi-Ranaldo 开盘窗口、Abdi-Ranaldo 全日。逐笔没有买一卖一，所以不能直接算报价价差。
- 冲击：k·σ20·sqrt(成交金额/当日成交额)，σ20 为截至 T 的 20 日收益标准差（缺失取 2%），k=1（保守），上限 10%；敏感性 k=0.5/2/5、价差×3。
- 旧方案（|差|中位数、双向不利、无冲击）保留为 `cost_model='abs_median'` stress 版本。

新校准（`output/cost_calibration.csv`，单位 bp）：

{md(ct)}

**前后对比（年化收益）。** 四列分别为：原引擎（旧成本+旧执行，复现上一批次）、只换成本、主结果、stress（旧成本+新执行）。随机基准为 20 个种子均值。

{md(pivot_metric(cmp, 'annual_return'))}

年化成本拖累（佣金+价差/冲击/滑点，占前日净值）：

{md(pivot_metric(cmp, 'cost_drag'))}

只换成本模型这一步，随机基准成本拖累由 {rnd_drag_orig:.2%} 降至 {rnd_drag_nc:.2%}；等权由 {eq_orig_drag:.2%} 降至 {get('equal_weekly_clean__newcost_origexec', col='cost_drag'):.2%}。

成本与容量敏感性（ALL、S3）：

{md(sens)}

### 3.2 未成交分解

**诊断。** 原引擎把每日放弃的订单额全记作“未成交”。分解如下（占新订单额；“其中卖单/买单”是同一金额按方向拆分，不与前面的分类相加）：

{md(unfilled_table(summary, [name_for(b, 'orig') for b in MAIN5]))}

容量为 0 和容量不足几乎为 0：100 万资金下 10% 成交额上限确实不绑定。未成交由两部分组成，规模相当：
1. **无行情卖单**：持仓在 T+1 没有开盘价。这些持仓里，等权账本（冻结至端点）共 {tail['episodes']} 段“持有且无行情”，其中 {tail['never_resumed']} 段在窗口内再也没有行情，中位 {tail['never_resumed_median']:.0f} 个交易日。这是强赎/到期券在**真实最后交易日之后、条款退市日之前**的尾部：数据里仍有大量券没有更早的可靠最后交易日；已核实且提前公开的最后交易日优先，其余到条款端点才结算，期间每次调仓都会对这些持仓下一笔卖不出去的卖单。
2. **现金不足**：目标张数按含这些不可卖持仓的总净值计算，卖不出去就没有对应现金，买单被砍；砍单原本按代码顺序，资金分配也有偏差。

结论：主因是**引擎逻辑**（对 T 日已知不可交易的持仓下单，并把它们计入可投资资金），根源是**数据缺少真实最后交易日**（已在 DATA_REQUESTS P0-01 补充）。

**修正。** (a) T 日无收盘报价的持仓不生成订单，冻结不动，并从定目标用的可投资净值中扣除（赎回应收款也扣除）；冻结金额单独输出 `frozen_value`，不计入未成交。(b) 现金不足时所有买单按同一比例缩减（`buy_scaling='pro_rata'`，旧顺序保留为 `code_order`）。(c) 未成交按 无行情/无开盘价、容量为 0、容量不足、现金不足、已关闭、持仓不足 分类记录；顺延模式下只在订单放弃（到期或被新信号替代）时计入。修正后分解：

{md(unfilled_table(summary, MAIN5))}

**顺延开关。** `carry_days=N`：未成交部分在随后最多 N 个交易日继续按原目标张数执行，新信号到来时替换（被替换部分在信号日计为放弃）；持仓退出后，顺延订单里该券的目标清零。N=5 与放弃对比：

{md(carry)}

修正后未成交已降到 1% 左右，顺延只影响 T+1 恰好停牌或无行情的少数订单，对收益影响很小；顺延下“已关闭”是待买券在顺延期内到达退出端点。主结果保持“放弃”（与交接文档默认一致），顺延作为敏感性保留。

### 3.3 陈旧估值仓位

**诊断。** 没有行情的持仓按最后价冻结，直到可靠的已公告末日或条款退出端点。原数据条款端点有时就是原始到期日（例如 123029 末次行情 2021-06-28，条款退市日 2025-08-18，与到期日只差 2 天），比真实退出晚数年。原引擎的问题有两层：(a) 冻结仓位仍计入定目标用的净值，每次调仓都对它下卖不出去的卖单，并因此砍掉买单（见 3.2）；(b) 冻结期间净值不动，压低波动和回撤。陈旧占比（持有且当日无行情的市值 / 净值）汇总：

{md(stale_sum)}

持有且无行情的连续时长分布（交易日，按段计；推定退出规则下最长 19 日，因为第 20 日即退出）：

{md(dist)}

Top20 周度最长的若干段：

{md(long_eps[['bond_code', 'start', 'end', 'sessions', 'mean_value', 'resumed']])}

每日陈旧占比时间序列见 `output/revision01_stale_weight_daily.csv`（含主规则、20 日推定退出与原引擎）。连续 ≥20 日无行情部分的最大占比：{', '.join(f'{c} {long_series[c].max():.2%}' for c in long_series)}。Top20 周度 2025-04-15 陈旧占比峰值约 32%，来自多只低价深市转债在年报/退市风险窗口集中停牌（部分 5 月以“转退”名称复牌），持续不到 20 日，属于真实暴露，不是数据错误。

**检验 20 日推定退出。** 5 个版本在“20 日推定退出@最后价”下共推定退出 {len(pe_all)} 笔，其中 {int(pe_all.resumed.sum()) if len(pe_all) else 0} 笔之后又出现行情{'，复牌首个收盘相对推定价变动中位 ' + pct(pe_res.resume_change.median()) + '，最差 ' + pct(pe_res.resume_change.min()) if len(pe_res) else ''}（明细 `output/revision01_presumed_exits.csv`）。复牌的主要是 123015 蓝盾转退、123099 普利转退这类进入退市整理期的券。可见“长期无行情”并不意味着已按最后价正常退出，推定退出会把这类损失藏起来，还会把本应冻结的资金拿去再投资。

**主规则与理由。** 主结果采用“冻结@最后价、视为不可交易、从可投资资金中扣除”，即 `stale_rule='mark'` 加 `size_on_tradable=True`。理由如下。(i) 不使用未来信息：T 日只知道“今天没有报价”，冻结就是不交易。(ii) 偏保守：冻结券复牌时（含退市整理期的暴跌）亏损照常计入净值；资金不再投资，不享受再投资收益。(iii) 不再扭曲其他订单：冻结市值不计入定目标的净值，也不生成卖单。(iv) 到条款端点按最后价结算，符合交接文档“违约或退市按最后可交易价格结算”。代价：真正已退出的券在端点前一直按最后价估值，期间不贡献波动，回撤可能被略微低估；连续 ≥20 日无行情的最大占比见上，Top20 周度最高 {long_series['dl20_weekly_clean'].max():.2%}。

敏感性（同一引擎，只换陈旧规则）：

{md(stale_tab[stale_tab.分段.isin(['ALL', 'S3'])])}

20 日/60 日推定退出给出“资金及时释放”的乐观一侧；八折与核销（最后价×0）给出损失一侧，核销是极端下界，相当于所有长尾无行情仓位都违约且回收为零。

## 4. 主结果分段表（修订后，供第 7 节格式第 3 项）

{md(mt)}

随机基准（50 只，20 个种子均值）：

{md(rnd_tab[['model', 'segment', 'annual_return', 'max_drawdown', 'turnover', 'cost_drag', 'unfilled_ratio']].assign(**{c: lambda z, c=c: z[c].map(pct) for c in ['annual_return', 'max_drawdown', 'cost_drag', 'unfilled_ratio']}))}

引擎自检在主模型下重跑（`ENGINE_SELF_CHECK.md`）：未来信息敏感性通过={self_check['timing_pass']}（年化增量 {self_check['timing_annual_uplift']:.2%}）；随机基准通过={self_check['random_pass']}（随机净 {self_check['random_annual_mean']:.2%}，预期 {self_check['random_expected_net_annual']:.2%}，随机成本拖累 {self_check['random_annual_cost_drag']:.2%}）；10 债独立对账通过={self_check['single_bond_pass']}（按新成本公式独立复算价格与冲击）。

## 5. 归因

本报告不包含第 2 阶段归因（见 STAGE2_ATTRIBUTION.md），仅做“修正项”的会计分解：原引擎 → 只换成本 → 主结果，三列之差分别归于成本模型和执行/估值修正（见 3.1 表）。双低各版本相对等权与 000832 的差值见 `STAGE1_BASELINE.md`（已按主模型重新生成）。

**基准口径：** 000832 中证转债指数的口径（价格指数或全价/含息）**未核验**。策略收益是不复权价格路径，不含票息和利息再投资。若 000832 含票息或应计利息，比较对策略不利，策略超额收益被低估，量级约为组合平均票面利率（转债票息低，粗估每年 0.3—2 个百分点，未核验）；若 000832 是纯价格指数，则口径一致。等权基准与策略同口径（都不含票息）。

## 6. 敏感性测试

- 成本：主模型 / stress（旧绝对值中位数）/ k=0.5、2、5 / 价差×3 / 额外佣金 10、30bp / 1 亿资金 × k 网格（3.1）。
- 质量异常数据：clean 与 inclusive 均已重跑（第 4 节）。
- 调仓频率：周度、月度（第 4 节）；成交方式：放弃与顺延 5 日（3.2）。
- 陈旧规则：冻结（主）、20 日推定、60 日推定、八折、核销（3.3）。

## 7. 本次新增尝试次数（计入研究日志）

本批次 started {batch_started} 次（按角色：{roles.to_dict()}）。修订 01 共运行 {len(rev_batches)} 个批次（{', '.join(rev_batches)}），合计 started {rev_started} 次：较早批次以“20 日推定退出”为主规则，检验发现其偏乐观后改为冻结规则（3.3）；另有一个批次因报告脚本缩进错误在全部回测完成后失败，回测结果仍记入日志。这些批次都计入尝试次数，产物保留在 `output/runs/`。截至本报告研究日志 started 累计 {total_started} 次。所有参数网格都在运行前确定，没有按收益挑选参数；主规则的选择理由见 3.1—3.3，与收益无关。DSR 已按累计次数在 `STAGE1_BASELINE.md` 重算。

## 8. 未解决的问题

- 真实最后交易日、退出类型、兑付价仍缺（P0-01，本次补充 {len(suspects)} 只可疑券清单）；冻结仓位的端点结算价无法核对。
- 半价差用窗口外逐笔与 2024-07 后分钟数据外推到 2020—2024 年；缺历史盘口（新增 P1-06）。
- 2024-07 后仍有大量成交回退开盘价（分钟覆盖仅 318 只，P1-03）。
- 冲击模型系数 k 没有本地实测校准（只做了敏感性）；成交额下界模型的容量问题同前（P0-03）。
- 000832 口径与票息未核验；连续张数、现金零利率同前。
- 本报告仅覆盖修订 01；项目决定用现有数据推进第 2 阶段，见 STAGE2_ATTRIBUTION.md；不开发第 3 阶段新因子。
"""
    (REPORTS / 'STAGE1_REVISION_01.md').write_text(text)
    archive = reg.dir / 'reports'; archive.mkdir(exist_ok=True)
    (archive / 'STAGE1_REVISION_01.md').write_text(text)
    print('REVISION REPORT COMPLETE', flush=True)
