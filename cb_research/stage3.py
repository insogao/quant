"""Reproducible Stage 3 A/C pipeline. Local frozen inputs only; no B/D/Stage 4."""
import hashlib
import json
import shutil
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from cb_research.config import ROOT, OUT, REPORTS, DATA, SEGMENTS
from cb_research.experiments import Registry, MAIN_CLEAN, calibrate, metrics
from cb_research.costs import calibrate_costs
from cb_research.engine.core import Market, Spec
from cb_research.factors import features, residual_signal, premium_decomposition, PARTS, KNOTS
from cb_research.factor_statistics import factor_diagnostics, deflated_sharpe, cscv_pbo, PERIODS

RISK_CODES = {'128100': '搜特', '123015': '蓝盾', '128085': '鸿达', '110072': '广汇', '123099': '普利'}


def premium_portfolio_split(split, market, source, dest):
    summaries = [];outputs = {}
    for name, _ in MAIN_CLEAN[1:]:
        d = pd.read_parquet(source/(name+'.parquet'))
        positions = pd.read_parquet(source/(name+'_positions.parquet'))
        q = positions[positions.asset_type.eq('bond')].pivot(index='date', columns='bond_code', values='quantity').reindex(index=market.dates, columns=market.codes).fillna(0).shift(1, fill_value=0).to_numpy()
        prevmark = np.vstack([np.zeros((1, len(market.codes))), market.mark[:-1]])
        prevnav = d.nav.shift(1, fill_value=1e6).to_numpy()
        weights = q*prevmark/prevnav[:, None]
        def wide(c):
            return split.pivot(index='date', columns='bond_code', values=c).reindex(index=market.dates, columns=market.codes).fillna(0).to_numpy()
        z = d[['date', 'ret']].copy()
        for c in PARTS: z[c] = np.sum(weights*wide(c), axis=1)
        z['premium_total'] = np.sum(weights*wide('stage2_premium'), axis=1)
        z['unassigned'] = z.premium_total-z[PARTS].sum(axis=1)
        z['uncovered_weight'] = np.sum(weights*(~wide('split_available').astype(bool)), axis=1)
        z.to_parquet(dest/(name+'_premium_split.parquet'), index=False);outputs[name] = z
        for seg, (start, end) in PERIODS.items():
            a = z[z.date.between(start, end)];link = (1+a.ret).cumprod().shift(1, fill_value=1)
            values = {c: float((a[c]*link).sum()) for c in [*PARTS, 'unassigned', 'premium_total']}
            total = values['premium_total'];denom = sum(abs(values[c]) for c in [*PARTS, 'unassigned'])
            summaries.append(dict(strategy=name, segment=seg, **values,
                                  **{c+'_share': values[c]/total if abs(total) > 1e-12 else np.nan for c in [*PARTS, 'unassigned']},
                                  **{c+'_absolute_share': abs(values[c])/denom if denom > 0 else np.nan for c in [*PARTS, 'unassigned']},
                                  uncovered_weight=a.uncovered_weight.mean()))
    return pd.DataFrame(summaries)


def bond_pnl(market, daily, trades, positions):
    """Exact realized+marked money P&L, including the intraday trade correction."""
    q = positions[positions.asset_type.eq('bond')].pivot(index='date', columns='bond_code', values='quantity').reindex(index=market.dates, columns=market.codes).fillna(0).to_numpy()
    qp = np.vstack([np.zeros((1, q.shape[1])), q[:-1]])
    prevmark = np.vstack([np.zeros((1, q.shape[1])), market.mark[:-1]])
    gross = qp*(market.mark-prevmark)
    if not trades.empty:
        if not trades.kind.isin(['rebalance', 'exit']).all(): raise ValueError('Unsupported settlement in Stage 3 P&L')
        i = market.dates.get_indexer(trades.date);j = pd.Index(market.codes).get_indexer(trades.bond_code)
        correction = trades.quantity_change.to_numpy()*(market.mark[i, j]-trades.base_price.to_numpy())
        cost = trades.fee.to_numpy()+trades.quantity.to_numpy()*np.abs(trades.price.to_numpy()-trades.base_price.to_numpy())
        np.add.at(gross, (i, j), correction-cost)
    prevnav = daily.nav.shift(1, fill_value=1e6).to_numpy()
    if not np.allclose(gross.sum(axis=1)/prevnav, daily.ret, atol=1e-9): raise AssertionError('Bond loss accounting failed')
    i, j = np.where((np.abs(gross) > 1e-12) | (qp > 0))
    return pd.DataFrame(dict(date=market.dates[i], bond_code=market.codes[j], pnl=gross[i, j], contribution=gross[i, j]/prevnav[i]))


def tail_summary(d, detail, terms):
    rows = [];contributions = []
    exits = set(terms.loc[terms.effective_exit.notna(), 'bond_code'])
    for seg, (start, end) in PERIODS.items():
        a = d[d.date.between(start, end)]
        week = a.set_index('date').ret.resample('W-FRI').apply(lambda r: np.prod(1+r)-1)
        cutoff = week.quantile(.05);worst = week[week <= cutoff]
        link = (1+a.set_index('date').ret).cumprod().shift(1, fill_value=1)
        z = detail[detail.date.between(start, end)].copy();z['linked'] = z.contribution*z.date.map(link)
        bonds = z.groupby('bond_code').linked.sum()
        contributions.extend(dict(segment=seg, bond_code=c, linked_contribution=v) for c, v in bonds.items())
        rows.append(dict(segment=seg, worst_5pct_week_mean=worst.mean(), worst_week=week.min(),
                         worst_bond_contribution=bonds.min(), worst_bond=bonds.idxmin() if len(bonds) else None,
                         exit_risk_contribution=bonds.reindex(list(RISK_CODES), fill_value=0).sum(),
                         exiting_bond_contribution=bonds.reindex(list(exits), fill_value=0).sum()))
    return pd.DataFrame(rows), pd.DataFrame(contributions)


def credit_audit(p, dates, market):
    """Retrospective outcome labels are used only for audit, never signal input."""
    f = DATA/'exit_sources/verified_exit_facts.csv'
    facts = pd.read_csv(f, dtype=str) if f.exists() else pd.DataFrame(columns=['bond_code', 'fact_type', 'fact_value'])
    rows = []
    for code, name in RISK_CODES.items():
        a = p[p.bond_code.eq(code)].sort_values('trading_date');quoted = a[a.has_quote]
        hit = a[a.credit_exclude & a.has_quote]
        tradable = a[a.credit_exclude & a.eligible_clean_bound]
        last = quoted.trading_date.max()
        ff = facts[facts.bond_code.eq(code) & facts.fact_type.eq('suspension_start_date')]
        event = pd.to_datetime(ff.fact_value, errors='coerce').min() if len(ff) else last
        event_definition = 'verified_suspension' if len(ff) else 'last_observed_quote_proxy'
        # A warning after a long suspension/resumption is not an early warning
        # of that suspension. Retrospectively audit the first 20-session gap too.
        observed = a.set_index('trading_date').has_quote.reindex(dates, fill_value=False).astype(bool)
        if len(quoted):
            missing = ~observed.loc[quoted.trading_date.min():last]
            runs = missing.ne(missing.shift()).cumsum()
            long_gaps = [missing[runs.eq(k)].index.min() for k, z in missing.groupby(runs) if z.all() and len(z) >= 20]
            if long_gaps and min(long_gaps) < event:
                event = min(long_gaps);event_definition = 'first_20session_quote_gap_proxy_not_verified_default'
        first = hit.trading_date.min();first_eligible = tradable.trading_date.min()
        pre = tradable[tradable.trading_date.lt(event)]
        last_warning = pre.trading_date.max()
        recent_start = dates[max(dates.searchsorted(event)-60, 0)] if pd.notna(event) else dates[-1]
        recent = a[a.trading_date.ge(recent_start) & a.trading_date.lt(event) & a.eligible_clean_bound]
        recent_hits = recent[recent.credit_exclude]
        row = dict(bond_code=code, name=name, event_reference=event, event_definition=event_definition,
                   last_quote=last, first_warning=first, first_eligible_warning=first_eligible,
                   calendar_lead=(event-first).days if pd.notna(first) and pd.notna(event) else np.nan,
                   session_lead=int(dates.searchsorted(event)-dates.searchsorted(first)) if pd.notna(first) else np.nan,
                   reason=hit.credit_reason.iloc[0] if len(hit) else 'none',
                   stock_at_warning=hit.stock_close.iloc[0] if len(hit) else np.nan,
                   bond_at_warning=hit.close.iloc[0] if len(hit) else np.nan,
                   before_event=bool(pd.notna(first) and first < event))
        row.update(last_eligible_warning_before_event=last_warning,
                   first_warning_in_last60=recent_hits.trading_date.min(),
                   last60_eligible_filtered_fraction=float(recent.credit_exclude.mean()) if len(recent) else np.nan,
                   warned_in_last60=bool(len(recent_hits)))
        for freq in ['weekly', 'monthly']:
            candidate = a[a.trading_date.isin(dates[sorted(market.schedule(freq))]) & a.credit_exclude & a.eligible_clean_bound & a.trading_date.lt(event)]
            signal = candidate.trading_date.min()
            execution = dates[dates.searchsorted(signal)+1] if pd.notna(signal) and dates.searchsorted(signal)+1 < len(dates) else pd.NaT
            row[freq+'_signal'] = signal;row[freq+'_execution'] = execution
            row[freq+'_execution_lead_sessions'] = int(((dates >= execution) & (dates < event)).sum()) if pd.notna(execution) else np.nan
        rows.append(row)
    filtered = p[p.credit_exclude & p.eligible_clean_bound].groupby('bond_code').trading_date.min().rename('first_filtered').reset_index()
    paid = facts[facts.fact_type.eq('actual_payment_date')].copy()
    paid['actual_payment'] = pd.to_datetime(paid.fact_value, errors='coerce')
    payment_map = paid.groupby('bond_code').actual_payment.min()
    filtered['actual_payment'] = pd.to_datetime(filtered.bond_code.map(payment_map.to_dict()), errors='coerce')
    filtered['normal_payment_verified'] = filtered.actual_payment.gt(filtered.first_filtered)
    filtered['focus_exit_risk'] = filtered.bond_code.isin(RISK_CODES)
    # Remaining outcomes unresolved: do not equate a delisting snapshot to payment.
    info = dict(filtered_bonds=len(filtered), verified_normal_filtered=int(filtered.normal_payment_verified.sum()),
                verified_payment_bonds=int(paid.bond_code.nunique()), focus_exit_filtered=int(filtered.focus_exit_risk.sum()),
                confirmed_false_positive_lower_bound=float(filtered.normal_payment_verified.mean()) if len(filtered) else np.nan,
                unresolved_outcomes=int((~filtered.normal_payment_verified & ~filtered.focus_exit_risk).sum()),
                true_false_positive_rate=None,
                limitation='Only two local actual-payment facts; full normal-repayment labels unavailable; lower bound is not a point estimate.')
    return pd.DataFrame(rows), filtered, info


def run_stage3():
    from cb_research.audit import verify_inputs
    verify_inputs()
    latest = json.loads((OUT/'latest_run.json').read_text());source = OUT/'runs'/latest['batch']
    version = json.loads((OUT/'input_manifest.json').read_text())['version']
    if latest['input_version'] != version: raise RuntimeError('Rerun backtest: Stage 3 input version mismatch')
    for filename, expected in json.loads((source/'derived_manifest.json').read_text()).items():
        if hashlib.sha256((OUT/filename).read_bytes()).hexdigest() != expected: raise RuntimeError('Rerun backtest: derived input mismatch '+filename)
    p = pd.read_parquet(OUT/'panel.parquet');terms = pd.read_parquet(OUT/'terms.parquet')
    idx = pd.read_parquet(OUT/'index.parquet');v = pd.read_parquet(OUT/'vwap15.parquet');dates = pd.DatetimeIndex(idx.trading_date)
    # Establish Registry before feature fitting so even failed definitions are logged.
    codes = np.array(sorted(p.bond_code.unique()));slip, _ = calibrate(p, dates, codes, v)
    costs, _ = calibrate_costs(p, dates, codes, v)
    m = Market(p, dates, terms, v, slip, costs);reg = Registry(m);dest = reg.dir;attempts = []
    def record(name, params, fn, role='stage3_diagnostic'):
        row = dict(attempt_id=reg.batch+'_'+name, batch=reg.batch, role=role, name=name, spec=params,
                   input_version=version, code_sha256=reg.code_hash, utc=datetime.now(timezone.utc).isoformat())
        reg.append(dict(row, status='started'));attempts.append(name)
        try: result = fn()
        except Exception as e: reg.append(dict(row, status='failed', error=repr(e)));raise
        reg.append(dict(row, status='completed'));return result
    p = record('features_credit_prior', dict(stock_line=1.5, low_cb=120, crash60=-.4, vol60=.6, short_discount_years=1,
                                              below_one_sessions=5, no_snapshot_ST=True), lambda: features(p, dates))
    split, curves = record('premium_split', dict(knots_parity=(100*np.exp(KNOTS)).tolist(), method='Shapley', controls='none'), lambda: premium_decomposition(p, dates))
    split.to_parquet(dest/'bond_premium_split.parquet', index=False);curves.to_csv(dest/'premium_curves.csv', index=False)
    ps = record('premium_portfolio_aggregation', dict(strategies=[n for n, _ in MAIN_CLEAN[1:]]), lambda: premium_portfolio_split(split, m, source, dest))
    ps.to_csv(dest/'premium_split_summary.csv', index=False)
    del split
    definitions = [('main', 'lag1', False, True), ('no_size', 'none', False, True), ('lag20', 'lag20', False, True),
                   ('rating_snapshot_LOOKAHEAD', 'lag1', True, True), ('inclusive', 'lag1', False, False)]
    diagnostics = [];quintiles = []
    for tag, size, rating, clean in definitions:
        col = 'factor_a_'+tag
        signal, fitdiag = record(col, dict(size=size, rating=rating, clean=clean, window=60, minimum_returns=60, knots_parity=(100*np.exp(KNOTS)).tolist()),
                                 lambda: residual_signal(p, size=size, rating=rating, clean=clean))
        p[col] = signal;fitdiag.to_csv(dest/(col+'_fit.csv'), index=False)
        for h in [5, 20] if tag in ['main', 'no_size'] else [5]:
            ic, q, dd, qq = record(col+'_diagnostic_h'+str(h), dict(signal=col, horizon=h, quantiles=5, next_open=True), lambda: factor_diagnostics(p, dates, col, h))
            diagnostics.append(ic);quintiles.append(q)
            dd.to_csv(dest/(col+f'_ic_h{h}.csv'), index=False);qq.to_csv(dest/(col+f'_quintiles_h{h}.csv'), index=False)
    # Equal cross-sectional percentile ranks; equal target weights in selected names.
    eligible = p.eligible_clean_bound & p.factor_a_main.notna()
    ranked = record('blend_a_definition', dict(weights=[.5,.5], signals=['factor_a_main','double_low'], method='common_pool_percentile_rank'),
                    lambda: p.loc[eligible].groupby('trading_date')[['factor_a_main', 'double_low']].rank(pct=True, method='average'))
    p['blend_a_main'] = np.nan;p.loc[eligible, 'blend_a_main'] = ranked.mean(axis=1)
    signal_columns = ['bond_code', 'trading_date', 'stock_vol60', 'stock_mom60', 'below_one_streak', 'balance_lag1', 'balance_lag20',
                      'credit_reason', 'credit_exclude', 'credit_exclude_floor', *[c for c in p if c.startswith('factor_a_') or c.startswith('blend_a_')]]
    p[signal_columns].to_parquet(dest/'factor_panel.parquet', index=False)
    def wide(col, boolean=False):
        z = p.pivot(index='trading_date', columns='bond_code', values=col).reindex(index=dates, columns=m.codes)
        return z.fillna(False).to_numpy(dtype=bool) if boolean else z.to_numpy(dtype=float)
    m.signals = {c: wide(c) for c in p if c.startswith('factor_a_') or c.startswith('blend_a_')}
    m.credit_masks = {c: wide(c, True) for c in ['credit_exclude', 'credit_exclude_floor']}
    for n in [20, 50]:
        for frequency in ['weekly', 'monthly']:
            for tag in ['main', 'no_size', 'lag20', 'rating_snapshot_LOOKAHEAD']:
                name = f'a{n}_{frequency}_{tag}'
                reg.execute(Spec(name, kind='factor', n=n, frequency=frequency, signal_column='factor_a_'+tag), role='noninvestable_snapshot_rating' if 'LOOKAHEAD' in tag else 'stage3_factor_a')
            reg.execute(Spec(f'blend{n}_{frequency}', kind='factor', n=n, frequency=frequency, signal_column='blend_a_main'), role='stage3_factor_a_blend')
            reg.execute(Spec(f'c_dl{n}_{frequency}', n=n, frequency=frequency, credit_filter=True), record=True, role='stage3_credit_filter')
            reg.execute(Spec(f'c_floor_dl{n}_{frequency}', n=n, frequency=frequency, credit_filter=True, credit_column='credit_exclude_floor'), role='stage3_credit_floor_sensitivity')
    # Limited predeclared quality/cost stresses on the designated Top20 weekly reference.
    for name, kwargs in [('a20_weekly_inclusive', dict(clean=False, signal_column='factor_a_inclusive')),
                         ('a20_weekly_cost10', dict(commission_bps=10, signal_column='factor_a_main')),
                         ('a20_weekly_spread3', dict(spread_mult=3, signal_column='factor_a_main'))]:
        reg.execute(Spec(name, kind='factor', **kwargs), role='stage3_factor_a_sensitivity')
    for tag, kwargs in [('inclusive', dict(clean=False)), ('cost10', dict(commission_bps=10)), ('spread3', dict(spread_mult=3))]:
        reg.execute(Spec('c_dl20_weekly_'+tag, credit_filter=True, **kwargs), role='stage3_credit_sensitivity')
    ic = pd.concat(diagnostics, ignore_index=True);quints = pd.concat(quintiles, ignore_index=True)
    ic.to_csv(dest/'factor_ic.csv', index=False);quints.to_csv(dest/'factor_quintiles.csv', index=False)
    # Baselines in this batch are archived copies, explicitly not new attempts.
    if (source/'metrics.csv').exists():
        baseline = pd.read_csv(source/'metrics.csv')
    else:
        # Older archived baselines stored daily ledgers but no metrics.csv.
        # Reconstruct exclusively from those ledgers, never from mutable OUT.
        baseline_rows = []
        for name in [n for n, _ in MAIN_CLEAN]+['index000832']:
            saved = pd.read_parquet(source/(name+'.parquet'))
            for seg, (start, end) in PERIODS.items():
                baseline_rows.append(dict(strategy=name, segment=seg, **metrics(saved[saved.date.between(start, end)])))
        baseline = pd.DataFrame(baseline_rows)
    baseline = baseline[baseline.strategy.isin([n for n, _ in MAIN_CLEAN]+['index000832'])]
    perf = pd.concat([baseline, pd.DataFrame(reg.summary)], ignore_index=True)
    perf.to_csv(dest/'metrics.csv', index=False)
    for name, _ in MAIN_CLEAN:
        shutil.copy2(source/(name+'.parquet'), dest/(name+'.parquet'))
    tail = [];bond_contributions = []
    for name, _ in MAIN_CLEAN[1:]:
        for strategy, origin in [(name, source), ('c_'+name.replace('_clean', ''), dest)]:
            d = pd.read_parquet(origin/(strategy+'.parquet'));tr = pd.read_parquet(origin/(strategy+'_trades.parquet'));pos = pd.read_parquet(origin/(strategy+'_positions.parquet'))
            detail = record(strategy+'_bond_pnl', {}, lambda: bond_pnl(m, d, tr, pos))
            detail.to_parquet(dest/(strategy+'_bond_pnl.parquet'), index=False)
            ts, cs = tail_summary(d, detail, terms);ts['strategy'] = strategy;cs['strategy'] = strategy
            tail.append(ts);bond_contributions.append(cs)
    tail = pd.concat(tail, ignore_index=True);tail.to_csv(dest/'credit_tail.csv', index=False)
    pd.concat(bond_contributions, ignore_index=True).to_csv(dest/'credit_bond_contributions.csv', index=False)
    warnings, outcomes, false_positive = record('credit_outcome_audit', dict(focus_codes=RISK_CODES), lambda: credit_audit(p, dates, m))
    warnings.to_csv(dest/'credit_early_warnings.csv', index=False);outcomes.to_csv(dest/'credit_filtered_outcomes.csv', index=False)
    (dest/'credit_false_positive.json').write_text(json.dumps(false_positive, indent=2))
    # Fit same Stage 2 explanatory styles, if a matching frozen attribution exists.
    style_rows = []
    from cb_research.attribution import hac_regression, FACTORS
    attr = json.loads((OUT/'latest_attribution.json').read_text()) if (OUT/'latest_attribution.json').exists() else {}
    if attr.get('input_version') == version and attr.get('source_batch') == latest['batch']:
        fac = pd.read_parquet(OUT/'runs'/attr['batch']/'style_factors.parquet').set_index('date')[list(FACTORS)]
        eq = pd.read_parquet(source/'equal_weekly_clean.parquet').set_index('date').ret
        names = [n for n in reg.result if n.endswith('_main') or n.startswith('blend') or n in ['c_'+n.replace('_clean', '') for n, _ in MAIN_CLEAN[1:]]]
        for name in names:
            excess = reg.result[name][0].set_index('date').ret-eq
            for seg, (start, end) in SEGMENTS.items():
                rr = record(name+'_style_'+seg, dict(factors=FACTORS, hac_lags=5), lambda: hac_regression(excess.loc[start:end], fac.loc[start:end]))
                if rr is not None: rr['strategy'] = name;rr['segment'] = seg;style_rows.append(rr)
    styles = pd.concat(style_rows, ignore_index=True) if style_rows else pd.DataFrame(columns=['strategy', 'segment', 'term'])
    styles.to_csv(dest/'factor_styles.csv', index=False)
    pbo_rows = []
    grids = [(f'A_{tag}', [f'a{n}_{f}_{tag}' for n in [20,50] for f in ['weekly','monthly']]) for tag in ['main','no_size','lag20']]
    grids += [('A_DL_blend', [f'blend{n}_{f}' for n in [20,50] for f in ['weekly','monthly']]),
              ('C', ['c_'+n.replace('_clean', '') for n, _ in MAIN_CLEAN[1:]])]
    for family, names in grids:
        matrix = pd.DataFrame({n: reg.result[n][0].set_index('date').ret for n in names})
        matrix.to_parquet(dest/(family+'_return_matrix.parquet'))
        pb = record(family+'_CSCV', dict(strategies=names, blocks=8, embargo=5), lambda: cscv_pbo(matrix))
        pb.to_csv(dest/(family+'_cscv_splits.csv'), index=False)
        pbo_rows.append(dict(family=family, candidates=';'.join(names), strategies=len(names), splits=len(pb), PBO=pb.overfit.mean() if len(pb) else np.nan))
    pbo = pd.DataFrame(pbo_rows);pbo.to_csv(dest/'factor_pbo.csv', index=False)
    log_rows = [json.loads(line) for line in reg.log.read_text().splitlines()]
    dsr = deflated_sharpe({n: result[0] for n, result in reg.result.items() if 'LOOKAHEAD' not in n}, log_rows)
    dsr.to_csv(dest/'factor_deflated_sharpe.csv', index=False)
    info = dict(batch=reg.batch, stage='stage3_A_C', input_version=version, source_batch=latest['batch'],
                attribution_batch=attr.get('batch'), code_sha256=reg.code_hash, panel_sha256=reg.derived['panel.parquet'],
                attempts=len(attempts)+len(reg.result), total_started=sum(r.get('status') == 'started' for r in log_rows),
                stopped_at='Stage 3 factors A and C; no B/D/Stage 4', false_positive=false_positive)
    (dest/'metadata.json').write_text(json.dumps(info, indent=2));shutil.copy2(OUT/'input_manifest.json', dest/'input_manifest.json')
    from cb_research.stage3_report import write_reports
    write_reports(dest, p, perf, ps, ic, quints, tail, warnings, dsr, pbo, styles, info)
    (dest/'reports').mkdir(exist_ok=True)
    for name in ['STAGE3_FACTOR_A.md', 'STAGE3_FACTOR_C.md']: shutil.copy2(REPORTS/name, dest/'reports'/name)
    hashes = {str(f.relative_to(dest)): hashlib.sha256(f.read_bytes()).hexdigest() for f in dest.rglob('*') if f.is_file()}
    (dest/'artifact_manifest.json').write_text(json.dumps(hashes, indent=2))
    verify_inputs();(OUT/'latest_stage3.json').write_text(json.dumps(info, indent=2))
    print('STAGE3 COMPLETE', json.dumps(info), flush=True)
    return info
