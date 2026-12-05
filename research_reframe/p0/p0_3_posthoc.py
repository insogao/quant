"""P0-3 POST-HOC (not pre-registered): split H-bin Y5/C5 by whether T+1 opened at the board limit (L_board)."""
from p0_3_chinext import *

e = pd.read_parquet(DP0 / 'p0_3_events_raw.parquet'); e['date'] = pd.to_datetime(e.date)
designs = {'real': ('CN', 'SZM', (D(2020, 1, 2), D(2020, 8, 21)), (D(2020, 8, 31), D(2021, 6, 30))),
           'placebo_P2_SZM_vs_SHM': ('SZM', 'SHM', (D(2020, 1, 2), D(2020, 8, 21)), (D(2020, 8, 31), D(2021, 6, 30)))}
rows = []
for name, (tr, ct, pre, post) in designs.items():
    z = design_sample(e, tr, ct, pre, post)
    for (b, p, bn), q in z.groupby(['board', 'P', 'bin']):
        for lv, qq in [('L=1', q[q.L_board == 1]), ('L=0', q[q.L_board == 0])]:
            row = dict(design=name, board=b, period='post' if p else 'pre', bin=bn, split=lv, n=len(qq), share=len(qq) / len(q))
            for y in ['Y5', 'C5', 'G']: row[y], row[y + '_t'] = mean_t(qq[y].to_numpy(float), qq.date.to_numpy())
            rows.append(row)
out = pd.DataFrame(rows); out.to_csv(DP0 / 'p0_3_posthoc_by_L.csv', index=False)
pd.set_option('display.width', 200); print(out.to_string())
log_attempt(dict(status='completed', item='P0-3', job='p0_3_posthoc_split_by_open_limit', post_hoc=True, code_sha256=sha256(__file__)))
