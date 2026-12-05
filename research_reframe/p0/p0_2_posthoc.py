"""P0-2 POST-HOC (not pre-registered): robustness of best group / C decomposition to the 2024-09-30 cluster; daily-weighted means."""
import sys; sys.argv = ['x']
exec(open('p0_2_analyze.py', encoding='utf-8').read().replace("if __name__ == '__main__':\n    main()", ""))
x, arr = load(); base = x[x.variant == 'board']
rows = []
for t, k in [('1400', 0.9), ('1457', 0.9), ('1430', 0.9)]:
    cond, fill = select(base, t, k, None); z = base[cond & fill]
    tr = trade_returns(z, (z[f'amtn_{t}'] / z[f'voln_{t}']).to_numpy(), arr)
    tr['intra'] = np.log(tr.close_T / tr.P); tr['tot'] = np.log1p(tr.gross1); tr['after'] = tr.tot - tr.intra
    for sub, q in [('all', tr), ('excl_2024-09-30', tr[tr.date != '2024-09-30'])]:
        for seal, qq in [('all', q), ('sealed', q[q.sealed_close]), ('not_sealed', q[~q.sealed_close])]:
            dm = qq.groupby('date')[['net1', 'intra', 'after', 'tot']].mean()
            rows.append(dict(t=t, k=k, subset=sub, seal=seal, trades=len(qq), days=len(dm), trade_mean_net=qq.net1.mean(), trade_median_net=qq.net1.median(),
                             daily_mean_net=dm.net1.mean(), daily_mean_intraday_log=dm.intra.mean(), daily_mean_after_close_log=dm.after.mean(), daily_mean_total_log=dm.tot.mean(), hac_t=hac(dm.net1.to_numpy())))
out = pd.DataFrame(rows); out.to_csv(DP0 / 'p0_2_posthoc_robust.csv', index=False)
pd.set_option('display.width', 250); print(out.round(4).to_string())
log_attempt(dict(status='completed', item='P0-2', job='p0_2_posthoc_robustness', post_hoc=True, code_sha256=sha256(__file__)))
