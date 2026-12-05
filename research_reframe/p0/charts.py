"""Dependency-free SVG charts for P0_RESULTS.md (venv has no matplotlib; environment left unchanged)."""
from common import *
import numpy as np, pandas as pd
from html import escape

BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
TXT, TXT2, GRID, BG = '#191919', '#666666', '#e6e6e6', '#ffffff'
FIG = DP0 / 'figures'; FIG.mkdir(exist_ok=True)
W, H, L, R, T, B = 820, 400, 70, 30, 50, 60
FONT = "font-family='Microsoft YaHei, PingFang SC, sans-serif'"


def ticks(lo, hi, n=5):
    step = (hi - lo) / n; mag = 10 ** np.floor(np.log10(step)); step = min([1, 2, 2.5, 5, 10], key=lambda s: abs(s * mag - step)) * mag
    return np.arange(np.ceil(lo / step) * step, hi + 1e-12, step)


def frame(title, ylo, yhi, ylabel):
    sy = lambda v: T + (H - T - B) * (1 - (v - ylo) / (yhi - ylo))
    s = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{W}' height='{H}' viewBox='0 0 {W} {H}' {FONT}>", f"<rect width='{W}' height='{H}' fill='{BG}'/>",
         f"<text x='{L}' y='28' font-size='15' fill='{TXT}'>{escape(title)}</text>",
         f"<text x='16' y='{(T + H - B) / 2}' font-size='11' fill='{TXT2}' transform='rotate(-90 16 {(T + H - B) / 2})' text-anchor='middle'>{escape(ylabel)}</text>"]
    for v in ticks(ylo, yhi):
        y = sy(v); s.append(f"<line x1='{L}' x2='{W - R}' y1='{y:.1f}' y2='{y:.1f}' stroke='{GRID}'/>")
        s.append(f"<text x='{L - 6}' y='{y + 4:.1f}' font-size='11' fill='{TXT2}' text-anchor='end'>{v:g}</text>")
    if ylo < 0 < yhi: s.append(f"<line x1='{L}' x2='{W - R}' y1='{sy(0):.1f}' y2='{sy(0):.1f}' stroke='{TXT2}'/>")
    return s, sy


def legend(s, items, x0=None, y=46):
    x = x0 or L
    for lab, c in items:
        s.append(f"<rect x='{x}' y='{y - 9}' width='12' height='12' rx='2' fill='{c}'/><text x='{x + 17}' y='{y + 1}' font-size='11' fill='{TXT}'>{escape(lab)}</text>"); x += 30 + 12 * len(lab)


def line_chart(path, title, xs, series, ylabel, xlabels):
    allv = np.concatenate([np.asarray(v, float) for _, v, _ in series]); lo, hi = allv.min(), allv.max(); pad = (hi - lo) * .08; lo, hi = lo - pad, hi + pad
    s, sy = frame(title, lo, hi, ylabel); x0, x1 = float(min(xs)), float(max(xs)); sx = lambda v: L + (W - L - R) * (v - x0) / (x1 - x0)
    for xv, lab in xlabels: s.append(f"<text x='{sx(xv):.1f}' y='{H - B + 18}' font-size='11' fill='{TXT2}' text-anchor='middle'>{escape(lab)}</text>")
    for lab, v, c in series:
        pts = ' '.join(f'{sx(a):.1f},{sy(b):.1f}' for a, b in zip(xs, v)); s.append(f"<polyline points='{pts}' fill='none' stroke='{c}' stroke-width='2'/>")
        if len(xs) <= 20: s += [f"<circle cx='{sx(a):.1f}' cy='{sy(b):.1f}' r='4' fill='{c}' stroke='{BG}' stroke-width='2'/>" for a, b in zip(xs, v)]
        else: s.append(f"<text x='{sx(xs[-1]) - 4:.1f}' y='{sy(v[-1]) - 8:.1f}' font-size='11' fill='{TXT}' text-anchor='end'>{v[-1]:.2f}</text>")
    legend(s, [(lab, c) for lab, _, c in series], y=H - 14); s.append('</svg>'); Path(path).write_text('\n'.join(s), encoding='utf-8')


def bar_chart(path, title, cats, series, ylabel):
    allv = np.concatenate([np.asarray(v, float) for _, v, _ in series]); lo, hi = min(0, allv.min()), max(0, allv.max()); pad = (hi - lo) * .1; lo, hi = lo - (pad if lo < 0 else 0), hi + pad
    s, sy = frame(title, lo, hi, ylabel); gw = (W - L - R) / len(cats); bw = gw * .8 / len(series)
    for i, cat in enumerate(cats):
        s.append(f"<text x='{L + gw * (i + .5):.1f}' y='{H - B + 18}' font-size='11' fill='{TXT2}' text-anchor='middle'>{escape(cat)}</text>")
        for k, (lab, v, c) in enumerate(series):
            x = L + gw * i + gw * .1 + k * bw; y0, y1 = sy(0), sy(v[i]); top = min(y0, y1)
            s.append(f"<rect x='{x + 1:.1f}' y='{top:.1f}' width='{bw - 2:.1f}' height='{max(abs(y1 - y0), .5):.1f}' rx='2' fill='{c}'><title>{escape(lab)} {escape(cat)}: {v[i]:.2f}</title></rect>")
            s.append(f"<text x='{x + bw / 2:.1f}' y='{(y1 - 4) if v[i] >= 0 else (y1 + 12):.1f}' font-size='10' fill='{TXT}' text-anchor='middle'>{v[i]:.1f}</text>")
    legend(s, [(lab, c) for lab, _, c in series], y=H - 14); s.append('</svg>'); Path(path).write_text('\n'.join(s), encoding='utf-8')


d = pd.read_parquet(DP0 / 'p0_1_daily.parquet'); d['date'] = pd.to_datetime(d.date)
old = d[d.strategy.str.endswith('carry_old')]; new = d[d.strategy.str.endswith('carry_tick')]
xs = np.arange(len(old)); years = [(int(np.flatnonzero(old.date.dt.year.to_numpy() == y)[0]), str(y)) for y in range(2022, 2027)]
line_chart(FIG / 'p0_1_nav.svg', 'P0-1 L3Rank H5 N50 宽口径 carry 净值（1.0 = 100 万元）', xs, [('旧成本（半价差 5bp）', (old.nav / 1e6).to_numpy(), BLUE), ('新成本 max(5bp, 半 tick/价)', (new.nav / 1e6).to_numpy(), ORANGE)], '净值', years)

b = pd.read_csv(DP0 / 'p0_1_trade_buckets.csv'); order = ['<3', '3-5', '5-10', '10-20', '>=20']
ser = [(lab, (b[b.scenario.str.endswith(nm)].set_index('bucket').reindex(order).net_pnl / 1e4).to_numpy(), c) for nm, lab, c in [('carry_old', '旧成本', BLUE), ('carry_tick', '新成本', ORANGE)]]
bar_chart(FIG / 'p0_1_bucket_pnl.svg', 'P0-1 按买入价格档的净盈亏贡献（万元，carry，2022–2026-09）', [o + ' 元' for o in order], ser, '净盈亏（万元）')

c = pd.read_csv(DP0 / 'p0_3_cells.csv'); c = c[c.design == 'real']
cells = [('CN', 'pre', '创业板 改制前'), ('CN', 'post', '创业板 改制后'), ('SZM', 'pre', '深主板 前'), ('SZM', 'post', '深主板 后')]
ser = [(lab, np.array([c[(c.board == bd) & (c.period == pr)][f'{y}_HminusM'].iloc[0] * 100 for bd, pr, _ in cells]), col) for y, lab, col in [('G', 'T+1 隔夜缺口', BLUE), ('C5', 'T 收盘买入 5 日', ORANGE), ('Y5', 'T+1 开盘买入 5 日', AQUA)]]
bar_chart(FIG / 'p0_3_cells.svg', 'P0-3 收盘 +10% 档减 +7~9% 档的后续收益差（百分点）', [x[2] for x in cells], ser, 'H − M（百分点）')

s = pd.read_csv(DP0 / 'p0_4_smap_rho.csv'); sm = pd.read_csv(DP0 / 'p0_4_smap_summary.csv').set_index('series')
th = s[s.series == 'size_LS'].theta.to_numpy()
ser = [(f"{lab}（E={sm.loc[nm, 'E']}, p={sm.loc[nm, 'p']:.2f}）", s[s.series == nm].rho.to_numpy(), col) for nm, lab, col in [('size_LS', '微盘多空', BLUE), ('reversal_LS', '反转多空', ORANGE)]]
line_chart(FIG / 'p0_4_smap.svg', 'P0-4 S-map 样本外预测相关 ρ 随 θ 变化（2022–2026-09）', th, ser, 'ρ', [(t, f'{t:g}') for t in th if t not in (0.1, 0.3, 0.75)])
print('charts written to', FIG, sorted(p.name for p in FIG.iterdir()))
