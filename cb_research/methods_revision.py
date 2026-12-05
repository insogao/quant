"""Selection-only trial census, correlation clusters and explicitly scoped PBO.

Historical logs are immutable. Classification is reconstructed into a separate
audit table; reruns and nuisance sensitivities never increase the selection N.
"""
from dataclasses import asdict
import hashlib
import json
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import linkage, cut_tree
from scipy.spatial.distance import squareform
from cb_research.config import ROOT, OUT
from cb_research.engine.core import Spec


def attempt_category(row):
    role = row.get('role', '')
    s = row.get('spec', {})
    name = s.get('name', row.get('name', ''))
    if role == 'strategy_selection_definition': return 'strategy_selection_definition'
    if role.startswith('noninvestable') or s.get('timing', 'normal') != 'normal': return 'self_check_or_noninvestable'
    if s.get('kind') == 'random' or role == 'random_control': return 'random_benchmark'
    if 'metrics' not in row or not s or 'name' not in s: return 'diagnostic_or_pipeline'
    if ('sensitivity' in role or role.startswith('revision_') or not s.get('clean', True)
        or any(x in name for x in ['_cost', '_capital', '_observed_amount', '_inclusive', '_floor_', '__'])):
        return 'nuisance_sensitivity'
    return 'strategy_selection'


def selection_key(row):
    # Fill old defaults so adding new engine fields does not turn reruns into trials.
    s = asdict(Spec('canonical'))
    s.update(row.get('spec', {}))
    # Execution/capital/cost/quality model revisions do not constitute a new
    # alpha selection. Historical baseline rows changed these defaults, so
    # deduplicating the complete Spec would incorrectly count them twice.
    selection_fields = {'kind','n','frequency','signal_column','credit_filter','credit_column',
                        'weight_column','exposure_column','exclude_announced','min_balance','balance_mode','exit_policy'}
    known_fields = set(asdict(Spec('canonical')))
    selected = {k:v for k,v in s.items() if k in selection_fields or k not in known_fields}
    if selected['kind'] == 'equal': selected.pop('n', None)
    return hashlib.sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest()


def trial_census(rows, root=ROOT):
    terminal = {r['attempt_id']: r for r in rows if r.get('status') in ['completed', 'failed'] and 'attempt_id' in r}
    failed_batches = set();active_pipeline = None;pipeline_batches = set()
    for row in rows:
        role = row.get('role', '')
        if role.endswith('_pipeline') and row.get('status') == 'started':
            active_pipeline = row.get('attempt_id');pipeline_batches = set()
        if active_pipeline and row.get('batch'): pipeline_batches.add(row['batch'])
        if row.get('status') == 'failed' and row.get('batch'): failed_batches.add(row['batch'])
        if active_pipeline == row.get('attempt_id') and row.get('status') in ['completed', 'failed']:
            if row['status'] == 'failed': failed_batches.update(pipeline_batches)
            active_pipeline = None;pipeline_batches = set()
    audit = []; unique = {}; definitions = set()
    for i, start in enumerate(r for r in rows if r.get('status') == 'started'):
        end = terminal.get(start.get('attempt_id'), {})
        row = {**start, **end}
        category = attempt_category(row)
        artifact = root/row['artifact'] if row.get('artifact') else None
        # A complete batch has a report/metrics; partial failed batches are audited only.
        complete_batch = artifact is not None and artifact.exists() and (
            (artifact.parent/'metrics.csv').exists() or (artifact.parent/'reports/STAGE1_BASELINE.md').exists())
        if category == 'strategy_selection_definition':
            complete_batch = bool(row.get('batch')) and (root/'output/runs'/row['batch']/'metrics.csv').exists()
        if end.get('status') != 'completed' or row.get('batch') in failed_batches or (category in ['strategy_selection', 'strategy_selection_definition'] and not complete_batch):
            category = 'failed_or_incomplete'
        key = selection_key(row) if category in ['strategy_selection', 'strategy_selection_definition'] else None
        if category == 'strategy_selection':
            duplicate = key in unique
            unique[key] = row  # latest completed artifact per same strategy configuration
        elif category == 'strategy_selection_definition':
            duplicate = key in definitions;definitions.add(key)
        else: duplicate = False
        audit.append(dict(attempt_id=start.get('attempt_id', f'legacy_{i}'), category=category,
                          selection_key=key, duplicate=duplicate, counted=key is not None and not duplicate,
                          strategy=row.get('spec', {}).get('name', row.get('name')), batch=row.get('batch')))
    return pd.DataFrame(audit), unique


def correlation_clusters(returns, max_clusters=None):
    """Average-linkage sqrt((1-rho)/2), k chosen by mean silhouette (no P&L).

    Singleton silhouette=0. Exact duplicate paths collapse before the search.
    One-cluster fallback is explicit when all paths coincide or no k is valid.
    """
    if returns.isna().any().any(): raise ValueError('Cluster returns must share a complete date grid')
    n = returns.shape[1]
    if not n: raise ValueError('No eligible strategy-selection returns')
    if max_clusters is None: max_clusters = n-1
    corr = returns.corr().fillna(0).clip(-1, 1).to_numpy(copy=True);np.fill_diagonal(corr, 1)
    dist = np.sqrt(np.maximum((1-corr)/2, 0));np.fill_diagonal(dist, 0)
    if n == 1 or np.max(dist) < 1e-7:
        labels = np.zeros(n, int); silhouette = np.nan
    elif n == 2:
        # Silhouette cannot select k for two nonidentical candidates; retain
        # both conservatively instead of asserting independence has vanished.
        labels = np.arange(n);silhouette = np.nan
    else:
        tree = linkage(squareform(dist, checks=False), method='average')
        choices = []
        for k in range(2, min(max_clusters, n-1)+1):
            lab = cut_tree(tree, n_clusters=k).ravel();sil = []
            for i in range(n):
                same = np.flatnonzero(lab == lab[i]);same = same[same != i]
                if not len(same): sil.append(0.);continue
                a = dist[i, same].mean()
                b = min(dist[i, lab == other].mean() for other in np.unique(lab) if other != lab[i])
                sil.append((b-a)/max(a, b) if max(a, b) > 0 else 0.)
            choices.append((float(np.mean(sil)), -k, lab))
        silhouette, _, labels = max(choices, key=lambda x: (x[0], x[1]))
    membership = pd.DataFrame(dict(strategy=returns.columns, cluster=labels))
    cluster_returns = pd.DataFrame({int(k): returns.loc[:, labels == k].mean(axis=1) for k in np.unique(labels)})
    cluster_sharpes = cluster_returns.mean()/cluster_returns.std(ddof=1).replace(0, np.nan)
    variance = float(cluster_sharpes.var(ddof=1)) if len(cluster_sharpes) > 1 else 0.
    return membership, dict(N_selection=n, N_eff=len(cluster_sharpes), silhouette=silhouette,
                            cluster_daily_sharpe_variance=variance), cluster_returns


def expected_max_sharpe(n, variance):
    if n <= 1 or variance <= 0: return 0.
    return np.sqrt(variance)*((1-np.euler_gamma)*stats.norm.ppf(1-1/n)+np.euler_gamma*stats.norm.ppf(1-1/(n*np.e)))


def dsr_probability(r, benchmark):
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    sd = r.std(ddof=1)
    if len(r) < 3 or sd <= 0: return np.nan, 0., np.nan, np.nan
    sr = r.mean()/sd;sk = stats.skew(r, bias=False);ku = stats.kurtosis(r, fisher=False, bias=False)
    denom = np.sqrt(max(1-sk*sr+(ku-1)*sr**2/4, 1e-12))
    return float(stats.norm.cdf((sr-benchmark)*np.sqrt(len(r)-1)/denom)), sr, sk, ku


def revised_dsr(results, selection_returns, rows):
    membership, info, cluster_returns = correlation_clusters(selection_returns)
    benchmark = expected_max_sharpe(info['N_eff'], info['cluster_daily_sharpe_variance'])
    # Retain the precise previous recipe as a labelled comparison, both frozen
    # 1876 and current started upper bound, without calling either selection N.
    old_srs = [r['metrics']['sharpe']/np.sqrt(252) for r in rows if r.get('status') == 'completed'
               and r.get('role') not in ['noninvestable_timing_test', 'noninvestable_snapshot_rating']
               and 'sharpe' in r.get('metrics', {})]
    old_variance = np.var(old_srs, ddof=1) if len(old_srs) > 1 else 0.
    legacy_ids = [r.get('attempt_id') for r in rows if r.get('status') == 'started'][:1876]
    legacy_ids = set(legacy_ids)
    frozen_srs = [r['metrics']['sharpe']/np.sqrt(252) for r in rows if r.get('attempt_id') in legacy_ids
                  and r.get('status') == 'completed' and r.get('role') not in ['noninvestable_timing_test', 'noninvestable_snapshot_rating']
                  and 'sharpe' in r.get('metrics', {})]
    frozen_variance = np.var(frozen_srs, ddof=1) if len(frozen_srs) > 1 else 0.
    upper = max(2, sum(r.get('status') == 'started' for r in rows))
    out = []
    for name, d in results.items():
        prob, sr, sk, ku = dsr_probability(d.ret, benchmark)
        out.append(dict(strategy=name, DSR_effective_iid=prob, N_selection=info['N_selection'], N_eff=info['N_eff'],
                        benchmark_daily_sharpe=benchmark, daily_sharpe=sr, skewness=sk, kurtosis=ku,
                        DSR_legacy_1876=dsr_probability(d.ret, expected_max_sharpe(1876, frozen_variance))[0],
                        DSR_legacy_current=dsr_probability(d.ret, expected_max_sharpe(upper, old_variance))[0],
                        legacy_started_upper=upper))
    return pd.DataFrame(out), membership, info, cluster_returns
