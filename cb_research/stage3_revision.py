"""Methods/A/C revisions and two bounded Stage 3 ideas; frozen local data only."""
import hashlib
import json
import shutil
from dataclasses import asdict
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from cb_research.config import ROOT, OUT, REPORTS, DATA, START, END, SEGMENTS
from cb_research.engine.core import Market, Spec
from cb_research.experiments import Registry, MAIN_CLEAN, calibrate, metrics
from cb_research.costs import calibrate_costs
from cb_research.factors import features
from cb_research.factor_statistics import PERIODS, cscv_pbo
from cb_research.methods_revision import trial_census, revised_dsr, attempt_category
from cb_research.revision_signals import light_credit, temperature, complete_cycles
from cb_research.revision_analysis import overlap_and_regressions, conditional_ic, drawdown_sources
from cb_research.stage3 import bond_pnl, tail_summary, credit_audit
from cb_research.sector_launch import load_stocks, sw_level1, industry_series, event_study, RULES


def read_log(): return [json.loads(x) for x in (ROOT/'research_log/attempts.jsonl').read_text().splitlines()]


def selection_matrix(rows):
    audit, unique = trial_census(rows)
    series = {}
    for key, row in unique.items():
        d = pd.read_parquet(ROOT/row['artifact'])
        name = row['spec']['name']
        if name in series: name += '__'+key[:8]
        series[name] = d.set_index('date').ret
    return audit, pd.DataFrame(series)


def run_revision():
    from cb_research.audit import verify_inputs
    verify_inputs()
    baseinfo = json.loads((OUT/'latest_run.json').read_text());factorinfo = json.loads((OUT/'latest_stage3.json').read_text())
    base = OUT/'runs'/baseinfo['batch'];factor = OUT/'runs'/factorinfo['batch']
    if factorinfo['source_batch'] != baseinfo['batch']: raise RuntimeError('Rebuild matching A/C before revision')
    version = json.loads((OUT/'input_manifest.json').read_text())['version']
    if factorinfo['input_version'] != version: raise RuntimeError('Frozen panel does not match A/C')
    for name, expected in json.loads((factor/'derived_manifest.json').read_text()).items():
        if hashlib.sha256((OUT/name).read_bytes()).hexdigest() != expected: raise RuntimeError('Derived mismatch '+name)
    p = pd.read_parquet(OUT/'panel.parquet');t = pd.read_parquet(OUT/'terms.parquet')
    idx = pd.read_parquet(OUT/'index.parquet');v = pd.read_parquet(OUT/'vwap15.parquet');dates = pd.DatetimeIndex(idx.trading_date)
    codes = np.array(sorted(p.bond_code.unique()));slip, _ = calibrate(p, dates, codes, v);costs, _ = calibrate_costs(p, dates, codes, v)
    p = light_credit(features(p, dates))
    fp = pd.read_parquet(factor/'factor_panel.parquet')[['bond_code', 'trading_date', 'factor_a_main']]
    p = p.merge(fp, on=['bond_code', 'trading_date'], how='left', validate='1:1')
    m = Market(p, dates, t, v, slip, costs);reg = Registry(m);dest = reg.dir
    def diagnostic(name, params, fn):
        row=dict(attempt_id=reg.batch+'_'+name,batch=reg.batch,role='stage3_revision_diagnostic',name=name,
                 spec=params,input_version=version,code_sha256=reg.code_hash,utc=datetime.now(timezone.utc).isoformat())
        reg.append(dict(row,status='started'))
        try: result=fn()
        except Exception as error: reg.append(dict(row,status='failed',error=repr(error)));raise
        reg.append(dict(row,status='completed'));return result
    before_rows = read_log()
    new_roles = {'stage3_credit_revision','stage3_median_timing','stage3_median_cash_sensitivity',
                 'stage3_median_sensitivity','stage3_sector_launch','strategy_selection_definition'}
    original_rows = [r for r in before_rows if r.get('role') not in new_roles]
    audit0, matrix0 = selection_matrix(original_rows)
    _, _, before_info, _ = revised_dsr({}, matrix0, original_rows)
    (dest/'methods_preexisting.json').write_text(json.dumps(before_info, indent=2))
    results = {};perfrows = [];tailrows = [];sources = {}
    # Archive all current investable versions, including labelled sensitivities,
    # to recompute their DSR; these sensitivities are not added to selection N.
    for origin in [base, factor]:
        for f in origin.glob('*.parquet'):
            if f.stem.endswith(('_trades', '_positions', '_bond_pnl')): continue
            # Schema reads avoid loading the large attribution/feature tables.
            import pyarrow.parquet as pq
            if not {'date', 'ret', 'nav', 'turnover'}.issubset(pq.read_schema(f).names): continue
            if any(x in f.stem for x in ['LOOKAHEAD', 'advanced', 'timing_diagnostic', 'random']): continue
            d = pd.read_parquet(f);results[f.stem] = d;sources[f.stem] = origin
    for name in results:
        for seg, (start, end) in PERIODS.items(): perfrows.append(dict(strategy=name, segment=seg, **metrics(results[name][results[name].date.between(start, end)])))
    before_dsr, _, _, _ = revised_dsr(results, matrix0, original_rows)
    before_dsr.to_csv(dest/'preexisting_revised_dsr.csv', index=False)
    # Replaying the exact A config adds no selection trial; record its ledger
    # for bond-level drawdown attribution, absent from the original A batch.
    ddrows = [];ddtop = [];ddmonths = []
    names = p[['bond_code', 'bond_name']].drop_duplicates('bond_code').set_index('bond_code').bond_name.to_dict()
    for n in [20, 50]:
        for freq in ['weekly', 'monthly']:
            name = f'a{n}_{freq}_main'
            d, tr, pos = reg.execute(Spec(name, kind='factor', n=n, frequency=freq, signal_column='factor_a_main'), record=True, role='stage3_factor_a')
            if not np.allclose(d.ret, results[name].ret, atol=1e-12): raise AssertionError('A replay changed')
            results[name] = d;detail = bond_pnl(m, d, tr, pos)
            detail.to_parquet(dest/(name+'_bond_pnl.parquet'), index=False)
            summary, top, months = drawdown_sources(d, detail, name, names);ddrows.append(summary);ddtop.append(top);ddmonths.append(months)
    pd.DataFrame(ddrows).to_csv(dest/'a_drawdown_summary.csv', index=False)
    pd.concat(ddtop).to_csv(dest/'a_drawdown_bonds.csv', index=False);pd.concat(ddmonths).to_csv(dest/'a_drawdown_months.csv', index=False)
    overlaps, regressions = diagnostic('A_DL_overlap_regression',dict(HAC=5,excess_reference='equal'),lambda:overlap_and_regressions(p, m, results))
    overlaps.to_csv(dest/'a_dl_jaccard.csv', index=False);regressions.to_csv(dest/'a_dl_regressions.csv', index=False)
    icdaily, ic = diagnostic('A_partial_IC',dict(horizons=[5,20],DL_controls='cubic_rank_and_quintile'),lambda:conditional_ic(p, dates))
    icdaily.to_csv(dest/'a_partial_ic_daily.csv', index=False);ic.to_csv(dest/'a_partial_ic.csv', index=False)
    def wide(col): return p.pivot(index='trading_date', columns='bond_code', values=col).reindex(index=dates, columns=codes).to_numpy()
    m.credit_masks['credit_exclude_light'] = wide('credit_exclude_light').astype(bool)
    m.weight_multipliers = {'credit_half': wide('credit_half')}
    c_comparison = []
    for n in [20, 50]:
        for freq in ['weekly', 'monthly']:
            baseline = f'dl{n}_{freq}_clean';old = f'c_dl{n}_{freq}'
            for tag, kw in [('light', dict(credit_filter=True, credit_column='credit_exclude_light')),
                            ('half', dict(weight_column='credit_half'))]:
                reg.execute(Spec(f'c_{tag}_dl{n}_{freq}', n=n, frequency=freq, **kw), record=True, role='stage3_credit_revision')
            for name, origin in [(baseline, base), (old, factor), (f'c_light_dl{n}_{freq}', dest), (f'c_half_dl{n}_{freq}', dest)]:
                if name in reg.result: d, tr, pos = reg.result[name]
                else:
                    d = results[name];tr = pd.read_parquet(origin/(name+'_trades.parquet'));pos = pd.read_parquet(origin/(name+'_positions.parquet'))
                detail = bond_pnl(m, d, tr, pos);tail, contributions = tail_summary(d, detail, t);tail['strategy'] = name
                from cb_research.stage3 import RISK_CODES
                for seg in PERIODS:
                    focused = contributions[contributions.segment.eq(seg) & contributions.bond_code.isin(RISK_CODES)]
                    tail.loc[tail.segment.eq(seg), 'focus_negative_only'] = focused.linked_contribution.clip(upper=0).sum()
                    for code in RISK_CODES:
                        value = focused.loc[focused.bond_code.eq(code), 'linked_contribution'].sum()
                        tail.loc[tail.segment.eq(seg), 'focus_'+code] = value
                tailrows.append(tail)
                for seg, (start, end) in PERIODS.items():
                    mm = metrics(d[d.date.between(start, end)]);ref = metrics(results[baseline][results[baseline].date.between(start, end)])
                    c_comparison.append(dict(strategy=name, reference=baseline, segment=seg,
                        annual_cost=ref['annual_return']-mm['annual_return'], drawdown_improvement=mm['max_drawdown']-ref['max_drawdown'],
                        **mm))
    for tag, kw in [('original', dict(credit_filter=True)), ('light', dict(credit_filter=True, credit_column='credit_exclude_light')),
                    ('half', dict(weight_column='credit_half'))]:
        for costtag, costkw in [('cost10', dict(commission_bps=10)), ('spread3', dict(spread_mult=3))]:
            reg.execute(Spec(f'c_{tag}_dl50_monthly_{costtag}', n=50, frequency='monthly', **kw, **costkw), role='stage3_credit_sensitivity')
    pd.DataFrame(c_comparison).to_csv(dest/'credit_revision_comparison.csv', index=False)
    pd.concat(tailrows).to_csv(dest/'credit_tail.csv', index=False)
    outcomes = []
    for tag, col in [('original', 'credit_exclude'), ('light', 'credit_exclude_light'), ('half', 'credit_exclude')]:
        q = p.copy();q['credit_exclude'] = q[col]
        _, labels, counts = credit_audit(q, dates, m);labels['variant'] = tag;labels.to_csv(dest/f'credit_{tag}_outcomes.csv', index=False)
        outcomes.append(dict(variant=tag, **counts))
    (dest/'credit_revision_labels.json').write_text(json.dumps(outcomes, indent=2))
    temp = temperature(p, dates);temp.to_parquet(dest/'market_temperature.parquet')
    low2024 = temp.loc['2024', 'price'].idxmin()
    exclusion_start = low2024-pd.DateOffset(months=3);exclusion_end = low2024+pd.DateOffset(months=3)
    (dest/'median_low_window.json').write_text(json.dumps(dict(low_date=str(low2024.date()), low_price=float(temp.loc[low2024, 'price']),
        exclusion_start=str(exclusion_start.date()), exclusion_end=str(exclusion_end.date())), indent=2))
    m.exposures = {c: temp[c].to_numpy() for c in ['price_fixed', 'price_expanding', 'premium_expanding', 'pure_premium_expanding']}
    cycles = []
    for col in ['price', 'premium', 'pure_premium']:
        ncycle, extremes = complete_cycles(temp[col+'_quantile']);extremes.to_csv(dest/(col+'_cycle_extremes.csv'), index=False)
        cycles.append(dict(indicator=col, complete_cycles=ncycle, extremes=len(extremes)))
    ncycle, extremes = complete_cycles(temp.price.map(lambda x: 0. if x <= 110 else 1. if x >= 125 else .5))
    extremes.to_csv(dest/'price_fixed_cycle_extremes.csv', index=False)
    cycles.append(dict(indicator='price_fixed_110_125', complete_cycles=ncycle, extremes=len(extremes)))
    pd.DataFrame(cycles).to_csv(dest/'median_cycles.csv', index=False)
    median_exclusion = []
    for stem, kw in [('equal', dict(kind='equal', frequency='weekly')), ('dl50', dict(n=50, frequency='monthly'))]:
        for signal in m.exposures:
            for cash_rate in [0., .02]:
                name = f'median_{stem}_{signal}_cash{int(cash_rate*100)}'
                d, _, _ = reg.execute(Spec(name, exposure_column=signal, cash_rate=cash_rate, **kw),
                    role='stage3_median_timing' if cash_rate == 0 else 'stage3_median_cash_sensitivity')
                baseline = 'equal_weekly_clean' if stem == 'equal' else 'dl50_monthly_clean'
                # Both sides use the same retained dates. Rebase at the removed
                # interval boundary; this is return deletion, not a fresh strategy.
                for label, mask in [('drop_2024_low', ~d.date.between(exclusion_start, exclusion_end)),
                                    ('drop_2024_august', ~d.date.between('2024-05-31', '2024-11-30')),
                                    ('post_warmup', d.date.ge('2021-01-01'))]:
                    a = metrics(d[mask]);b = metrics(results[baseline][mask])
                    median_exclusion.append(dict(strategy=name, reference=baseline, sample=label,
                        annual_excess=a['annual_return']-b['annual_return'], **a))
    pd.DataFrame(median_exclusion).to_csv(dest/'median_exclusion.csv', index=False)
    for stem, kw in [('equal', dict(kind='equal', frequency='weekly')), ('dl50', dict(n=50, frequency='monthly'))]:
        for tag, stress in [('cost10', dict(commission_bps=10)), ('spread3', dict(spread_mult=3))]:
            reg.execute(Spec(f'median_{stem}_price_fixed_{tag}', exposure_column='price_fixed', **kw, **stress), role='stage3_median_sensitivity')
    inclusive_temp = temperature(p.assign(eligible_clean_bound=p.eligible_inclusive), dates)
    m.exposures['price_fixed_inclusive'] = inclusive_temp.price_fixed.to_numpy()
    reg.execute(Spec('median_dl50_price_fixed_inclusive', n=50, frequency='monthly', clean=False,
                     exposure_column='price_fixed_inclusive'), role='stage3_median_sensitivity')
    # Freeze any additional raw source in a separate manifest, preserving the
    # core panel version when rerunning --stage revision on old frozen inputs.
    extra = list((DATA/'parquet/industry_membership').rglob('*.parquet'))
    extra_manifest = [dict(path=str(f.relative_to(DATA)), sha256=hashlib.sha256(f.read_bytes()).hexdigest(), bytes=f.stat().st_size) for f in sorted(extra)]
    (dest/'revision_input_manifest.json').write_text(json.dumps(extra_manifest, indent=2))
    membership = pd.concat([pd.read_parquet(f) for f in extra if 'pytdxdata' in str(f)], ignore_index=True)
    membership['underlying_code'] = membership.symbol.str[-6:];membership['industry'] = membership.industry_sw.map(sw_level1)
    if membership.duplicated('underlying_code').any(): raise ValueError('Ambiguous snapshot membership')
    membership[['underlying_code', 'industry_sw', 'industry', 'snapshot_date']].to_csv(dest/'sector_mapping.csv', index=False)
    stocks = load_stocks(dates)
    sectors = diagnostic('sector_index_build',dict(membership='2026_snapshot',weight='equal'),lambda:industry_series(stocks, membership, dates))
    sectors.to_parquet(dest/'sector_indices.parquet', index=False)
    # These three event signal definitions are research selections even if the
    # evidence gate prevents an investable backtest; they are separately counted
    # as unmapped definitions because no daily strategy path exists to cluster.
    for rule, params in RULES.items():
        row = dict(attempt_id=reg.batch+'_'+rule, batch=reg.batch, name=rule, role='strategy_selection_definition',
                   spec=dict(horizon=params[0], amount_ratio=params[1], rank=.9, breakout=60, cooldown=20),
                   input_version=version, code_sha256=reg.code_hash, utc=datetime.now(timezone.utc).isoformat())
        reg.append(dict(row, status='started'));reg.append(dict(row, status='completed'))
    events, es = diagnostic('sector_event_diagnostics',dict(horizons=[1,5,10,20],cooldown=20,delta='BS_T'),lambda:event_study(p, stocks, membership, sectors, dates))
    events.to_csv(dest/'sector_events.csv', index=False);es.to_csv(dest/'sector_event_summary.csv', index=False)
    coverage = []
    mapping = membership.set_index('underlying_code').industry
    stockcodes = set(stocks.loc[stocks.close.notna(), 'underlying_code'])
    for seg, (start, end) in PERIODS.items():
        z = p[p.trading_date.between(start, end) & p.eligible_clean_bound]
        coverage.append(dict(segment=seg, bond_days=len(z), industry_covered=float(z.underlying_code.map(mapping).notna().mean()),
            stock_bar_covered=float(z.stock_close.notna().mean()), underlyings=z.underlying_code.nunique(),
            mapped_underlyings=z.loc[z.underlying_code.map(mapping).notna(), 'underlying_code'].nunique(),
            index_stock_universe=len(stockcodes), full_market_index=False))
    pd.DataFrame(coverage).to_csv(dest/'sector_coverage.csv', index=False)
    missing = p.loc[p.underlying_code.map(mapping).isna(), ['bond_code', 'underlying_code', 'bond_name']].drop_duplicates()
    missing.to_csv(dest/'sector_missing_underlyings.csv', index=False)
    # Fixed evidence gate: require positive delta-adjusted 10-day effect in
    # every segment and ALL HAC t>1.96 in low-premium bucket. Still exploratory,
    # not permission to select the highest-return rule.
    qualifying = []
    for rule in RULES:
        z = es[(es.rule == rule) & es.horizon.eq(10) & es.bucket.eq('low_premium')].set_index('segment') if len(es) else pd.DataFrame()
        if set(['ALL', 'S1', 'S2', 'S3']).issubset(z.index) and z.loc[['S1', 'S2', 'S3'], 'delta_adjusted'].gt(0).all() and z.loc['ALL', 'delta_hac_t'] > 1.96:
            qualifying.append(rule)
    if qualifying:
        # Run all qualifying prior definitions; no winner selection. A launch
        # sleeve stays active for H sessions, then sells at next execution.
        industry = p.underlying_code.map(mapping)
        for rule in qualifying:
            for hold in [5, 10, 20]:
                active = {}
                for ev in events[(events.rule == rule) & events.horizon.eq(1) & events.bucket.eq('all')].itertuples():
                    i = dates.get_loc(ev.date)
                    for j in range(i, min(i+hold, len(dates))): active.setdefault(dates[j], set()).add(ev.industry)
                col = f'sector_{rule}_h{hold}';ok = np.array([ind in active.get(day, set()) for ind, day in zip(industry, p.trading_date)])
                p[col] = p.double_low.where(ok & p.premium_pct.lt(30) & p.close.lt(150))
                m.signals[col] = wide(col)
                reg.execute(Spec(col, kind='factor', frequency='daily', n=20, signal_column=col), role='stage3_sector_launch')
    (dest/'sector_gate.json').write_text(json.dumps(dict(qualifying_rules=qualifying, definitions_attempted=3,
        gate='Low-premium h10 delta-adjusted >0 in S1/S2/S3 and ALL HAC(10) t>1.96; no optimization'), indent=2))
    # Merge archived metrics with new ones, replacing exact A replays.
    perf = pd.concat([pd.DataFrame(perfrows), pd.DataFrame(reg.summary)]).drop_duplicates(['strategy', 'segment'], keep='last')
    perf.to_csv(dest/'metrics.csv', index=False)
    for name, (d, _, _) in reg.result.items(): results[name] = d
    for name in ['index000832', *[n for n, _ in MAIN_CLEAN]]:
        if not (dest/(name+'.parquet')).exists(): shutil.copy2(base/(name+'.parquet'), dest/(name+'.parquet'))
    audit, matrix = selection_matrix(read_log());audit.to_csv(dest/'attempt_census.csv', index=False);matrix.to_parquet(dest/'selection_returns.parquet')
    dsr, clusters, cluster_info, cluster_returns = revised_dsr(results, matrix, read_log())
    dsr.to_csv(dest/'revised_dsr.csv', index=False);clusters.to_csv(dest/'selection_clusters.csv', index=False);cluster_returns.to_parquet(dest/'cluster_returns.parquet')
    from cb_research.methods_revision import correlation_clusters, expected_max_sharpe, dsr_probability
    sensitivity=[]
    for cap in [6,12,20]:
        _, ci, _ = correlation_clusters(matrix, max_clusters=cap)
        threshold=expected_max_sharpe(ci['N_eff'],ci['cluster_daily_sharpe_variance'])
        for name in ['equal_weekly_clean','dl50_monthly_clean','a20_weekly_main','a20_monthly_main']:
            sensitivity.append(dict(max_clusters=cap,strategy=name,**ci,DSR_iid=dsr_probability(results[name].ret,threshold)[0]))
    # Three sector event-only selections have no valid daily path: conservative
    # numerical scenario takes them as three extra independent clusters.
    threshold=expected_max_sharpe(cluster_info['N_eff']+3,cluster_info['cluster_daily_sharpe_variance'])
    for name in ['equal_weekly_clean','dl50_monthly_clean','a20_weekly_main','a20_monthly_main']:
        sensitivity.append(dict(max_clusters='plus_3_unmapped',strategy=name,N_selection=cluster_info['N_selection']+3,
            N_eff=cluster_info['N_eff']+3,DSR_iid=dsr_probability(results[name].ret,threshold)[0]))
    pd.DataFrame(sensitivity).to_csv(dest/'cluster_dsr_sensitivity.csv',index=False)
    pbo = []
    families = {'DL_top_frequency': [n for n, _ in MAIN_CLEAN[1:]],
                'A_main_top_frequency': [f'a{n}_{f}_main' for n in [20, 50] for f in ['weekly', 'monthly']],
                'A_no_size_top_frequency': [f'a{n}_{f}_no_size' for n in [20, 50] for f in ['weekly', 'monthly']],
                'A_lag20_top_frequency': [f'a{n}_{f}_lag20' for n in [20, 50] for f in ['weekly', 'monthly']],
                'A_DL_blend_top_frequency': [f'blend{n}_{f}' for n in [20, 50] for f in ['weekly', 'monthly']]}
    for variant in ['original', 'light', 'half']:
        families['C_'+variant+'_top_frequency'] = [f'c_{"" if variant == "original" else variant+"_"}dl{n}_{f}' for n in [20, 50] for f in ['weekly', 'monthly']]
    for family, nameset in families.items():
        r = pd.DataFrame({name: results[name].set_index('date').ret for name in nameset})
        splits = cscv_pbo(r);splits.to_csv(dest/(family+'_pbo_splits.csv'), index=False)
        pbo.append(dict(family=family, candidates=';'.join(nameset), candidates_n=len(nameset), PBO=splits.overfit.mean(), splits=len(splits)))
    pd.DataFrame(pbo).to_csv(dest/'revised_pbo.csv', index=False)
    info = dict(batch=reg.batch, stage='stage3_revision', source_batch=baseinfo['batch'], factor_batch=factorinfo['batch'],
                input_version=version, panel_sha256=reg.derived['panel.parquet'], code_sha256=reg.code_hash,
                **cluster_info, preexisting=before_info,
                new_started=sum(r.get('status')=='started' for r in read_log())-sum(r.get('status')=='started' for r in before_rows),
                sector_unmapped_definitions=3, stopped_at='Stage3 methods/A/C/median/sector; no B,D,new DL,Stage4')
    (dest/'metadata.json').write_text(json.dumps(info, indent=2))
    shutil.copy2(OUT/'input_manifest.json', dest/'input_manifest.json')
    from cb_research.revision_reports import write_revision_reports
    write_revision_reports(dest, info, perf)
    for row in extra_manifest:
        if hashlib.sha256((DATA/row['path']).read_bytes()).hexdigest() != row['sha256']: raise RuntimeError('Revision source changed')
    verify_inputs()
    hashes = {str(f.relative_to(dest)): hashlib.sha256(f.read_bytes()).hexdigest() for f in dest.rglob('*') if f.is_file()}
    (dest/'artifact_manifest.json').write_text(json.dumps(hashes, indent=2))
    (OUT/'latest_revision.json').write_text(json.dumps(info, indent=2));print('REVISION COMPLETE', json.dumps(info), flush=True)
    return info
