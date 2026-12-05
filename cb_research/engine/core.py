"""Share/cash ledger, T close targets -> next exchange session execution.
Daily amount is an ex-post fill limit only; the strategy never screens on it.
No missing bar is a sale: holdings carry the last known mark until an explicit exit,
unless a predeclared stale rule (Spec.stale_rule) is switched on. Stale rules only use
information known at T (count of consecutive sessions without a quote).

Revision 01 (2026-11-27):
- cost_model='spread' (main): price = base*(1+side*(half_spread+impact)), base = VWAP15
  (>=2024-07 with valid VWAP) or open*(1+signed_bias). impact = k*sigma*sqrt(participation).
  cost_model='abs_median' keeps the original |VWAP15/open-1| median as a stress version.
- Unfilled notional is classified (no_quote, zero_capacity, capacity, cash, closed, position).
- carry_days>0 carries the unfilled residual for up to N more sessions (0 = abandon).
- buy_scaling='pro_rata' scales all buys equally when cash is short (old: code order).
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd

VWAP_START = pd.Timestamp('2024-07-01')
UNFILLED_KINDS = ('no_quote', 'zero_capacity', 'capacity', 'cash', 'closed', 'position')
SIDE_KINDS = ('sell_side', 'buy_side')  # diagnostic split of the same residual (not additive with the above)


@dataclass(frozen=True)
class Spec:
    name: str
    kind: str = 'double_low'
    n: int = 20
    frequency: str = 'weekly'
    clean: bool = True
    commission_bps: float = 2.0
    extra_slip_bps: float = 0.0
    capital: float = 1_000_000
    participation: float = 0.10
    seed: int = 0
    timing: str = 'normal'
    exclude_announced: bool = False
    min_balance: float = 0.0
    balance_mode: str = 'verified'  # 'candidate' is a labelled sensitivity only
    exit_policy: str = 'last_close'
    amount_mode: str = 'bound'
    # Revision 01 switches
    cost_model: str = 'spread'        # 'spread' (main) | 'abs_median' (stress, original)
    impact_k: float = 1.0             # square-root impact coefficient
    spread_mult: float = 1.0          # multiplier on half-spread (sensitivity)
    carry_days: int = 0               # 0 = abandon residual until next rebalance
    buy_scaling: str = 'pro_rata'     # 'pro_rata' | 'code_order' (original)
    stale_rule: str = 'mark'          # 'mark' (main: frozen at last price, excluded from sizing) | 'presumed_exit' | 'haircut_exit'
    size_on_tradable: bool = True     # False = original: size on full NAV, sell orders for unquoted holdings
    stale_days: int = 20
    stale_haircut: float = 0.0
    signal_column: str = 'double_low'  # optional T-close cross-sectional score; lower is better
    credit_filter: bool = False
    credit_column: str = 'credit_exclude'
    weight_column: str = ''  # T-known per-bond multiplier, cash retained (no renormalization)
    exposure_column: str = ''  # T-close market exposure overlay
    cash_rate: float = 0.0  # effective annual cash rate, accrued on prior cash


class Market:
    def __init__(self, panel, dates, terms, vwap=None, slippage=None, costs=None):
        self.dates = pd.DatetimeIndex(dates); self.codes = np.array(sorted(panel.bond_code.unique()))

        def wide(col, fill=None):
            a = panel.pivot(index='trading_date', columns='bond_code', values=col).reindex(index=self.dates, columns=self.codes)
            if fill is not None: a = a.fillna(fill)
            return a.astype(float).to_numpy()
        self.close = wide('close').astype(float); self.open = wide('open').astype(float)
        self.amount = wide('amount').astype(float)
        self.amount_bound = wide('amount_model').astype(float) if 'amount_model' in panel else self.amount
        self.eligible_bound = wide('eligible_clean_bound', False).astype(bool) if 'eligible_clean_bound' in panel else wide('eligible_clean', False).astype(bool)
        self.score = wide('double_low').astype(float)
        self.signals = {c: wide(c) for c in panel if c.startswith('factor_a_') or c.startswith('blend_a_')}
        self.credit_masks = {c: wide(c, False).astype(bool) for c in panel if c.startswith('credit_exclude')}
        self.eligible = {True: wide('eligible_clean', False).astype(bool), False: wide('eligible_inclusive', False).astype(bool)}
        self.balance = wide('remaining_balance').astype(float)
        self.balance_candidate = wide('remaining_balance_candidate').astype(float) if 'remaining_balance_candidate' in panel else self.balance
        self.announced = wide('redemption_announced_asof').astype(float)
        self.mark = pd.DataFrame(self.close).ffill().fillna(0).to_numpy()
        # Consecutive sessions without a close quote, as of day i (0 when quoted). Known at T.
        nq = np.isnan(self.close); streak = np.zeros(nq.shape, dtype=np.int32)
        for i in range(len(self.dates)):
            streak[i] = np.where(nq[i], (streak[i - 1] if i else 0) + 1, 0)
        self.noquote_streak = streak
        self.vwap = np.full(self.close.shape, np.nan)
        if vwap is not None:
            vv = vwap[vwap.valid_vwap].pivot(index='trading_date', columns='bond_code', values='vwap15').reindex(index=self.dates, columns=self.codes)
            self.vwap = vv.to_numpy()
        self.slippage = np.zeros(self.close.shape) if slippage is None else slippage
        z = np.zeros(self.close.shape)
        costs = costs or {}
        self.bias = costs.get('bias', z)
        self.half_spread = costs.get('half_spread', z)
        self.sigma = costs.get('sigma', z)
        self.exits = {}; self.exit_meta = {}
        for t in terms.itertuples():
            if t.bond_code not in self.codes or pd.isna(t.effective_exit): continue
            k = np.searchsorted(self.codes, t.bond_code)
            if t.effective_exit > self.dates[-1] or t.effective_exit < self.dates[0]: continue
            # Only a verified last_trading_date can move liquidation earlier. Last observed
            # quote is NOT proof of a final trading day; missing tails stay marked until the legal endpoint.
            endpoint = getattr(t, 'last_trading_date', t.effective_exit)
            if pd.isna(endpoint): endpoint = t.effective_exit
            i = self.dates.searchsorted(endpoint, side='left')
            self.exits.setdefault(i, []).append(k)
            self.exit_meta[k] = dict(exit_type=getattr(t, 'exit_type', 'unverified_exit'),
                redemption_price=getattr(t, 'redemption_price', np.nan),
                redemption_date=getattr(t, 'redemption_date', pd.NaT), endpoint=t.effective_exit)

    def schedule(self, frequency):
        if frequency == 'daily': return set(range(len(self.dates) - 1))
        key = self.dates.to_period('W-FRI' if frequency == 'weekly' else 'M')
        result = {i for i in range(len(key) - 1) if key[i] != key[i + 1]}
        result.add(0)
        return result


def settle(exit_type, last_price, redemption_price=np.nan, policy='last_close'):
    if exit_type == 'maturity' or (exit_type == 'forced_redemption' and policy == 'hold_redemption'):
        if np.isfinite(redemption_price) and redemption_price > 0: return redemption_price, 'verified_redemption'
        return last_price, 'missing_redemption_fallback'
    return last_price, 'last_tradable_price'


def exec_price(base, side, half_spread, impact, extra_bps):
    """Side-dependent execution price. base already contains the signed (non-cost) drift."""
    return base * (1 + side * (half_spread + impact + extra_bps / 10000))


def sqrt_impact(k, sigma, notional, day_amount, cap=0.10):
    if k <= 0 or not np.isfinite(sigma) or sigma <= 0 or not np.isfinite(day_amount) or day_amount <= 0: return 0.0
    return float(min(k * sigma * np.sqrt(max(notional, 0) / day_amount), cap))


def run(m: Market, s: Spec, record=False):
    rng = np.random.default_rng(s.seed); nd, nc = m.close.shape
    shares = np.zeros(nc); cash = s.capital; nav_prev = s.capital; pending = None; closed = np.zeros(nc, dtype=bool)
    signal_days = m.schedule(s.frequency); daily = []; trades = []; positions = []; receivables = {}
    fee = s.commission_bps / 10000
    order = None  # active order: dict(target, signal_date, attempts, breakdown)
    previous_exposure = 1.0
    for i, date in enumerate(m.dates):
        cash_income = cash*((1+s.cash_rate)**(1/252)-1) if i else 0.0
        cash += cash_income
        requested = filled = cost = turnover = 0.0; fallback = executed = 0; exit_pnl = 0.0; exit_notional = 0.0
        unf = dict.fromkeys(UNFILLED_KINDS + SIDE_KINDS, 0.0); carried = 0.0; stale_exit_value = 0.0
        signal_date = None
        # A verified hold-to-redemption position remains locked until its payment date.
        for k, item in list(receivables.items()):
            if date >= item['pay_date']:
                gross = item['quantity'] * item['price']; cash += gross
                exit_pnl += gross - item['book_value']; exit_notional += gross
                if record: trades.append(dict(date=date, signal_date=pd.NaT, bond_code=m.codes[k], side=0, quantity=item['quantity'], quantity_change=0, cash_flow=gross, price=item['price'], base_price=item['book_value'] / item['quantity'], fee=0, kind='redemption_cash', fill_source='verified_redemption', day_amount=np.nan, cash_after=cash))
                del receivables[k]
        if pending is not None:
            # A new signal replaces any carried residual; the replaced residual was finalized on the signal day.
            order = dict(target=pending[0], signal_date=pending[1], attempts=0); pending = None
        if order is not None:
            target = order['target']; signal_date = order['signal_date']; first = order['attempts'] == 0
            raw = np.where(np.isfinite(m.vwap[i]), m.vwap[i], m.open[i]) if date >= VWAP_START else m.open[i].copy()
            fallback_mask = (date < VWAP_START) | ~np.isfinite(m.vwap[i])
            if s.cost_model == 'abs_median':
                # Original stress model: adverse |VWAP-open| median on fallback opens, no spread/impact.
                base = raw; hs = np.where(fallback_mask, m.slippage[i], 0.0); use_impact = False
            else:
                base = np.where(fallback_mask, raw * (1 + m.bias[i]), raw)
                hs = m.half_spread[i] * s.spread_mult; use_impact = True
            delta = target - shares
            day_amount = m.amount_bound[i] if s.amount_mode == 'bound' else m.amount[i]
            capacity = np.nan_to_num(day_amount, nan=0, posinf=0) * s.participation
            ref = np.where(np.isfinite(base) & (base > 0), base, m.mark[max(i - 1, 0)])
            live = np.abs(delta) > 1e-10
            notional = np.abs(delta) * ref
            if first: requested = float(np.sum(notional[live]))
            else: carried = float(np.sum(notional[live]))
            residual = dict.fromkeys(UNFILLED_KINDS, 0.0); side_res = {-1: 0.0, 1: 0.0}
            for k in np.flatnonzero(live & closed): residual['closed'] += notional[k]
            tradable = live & ~closed

            def fill(k, side, q, price, imp=0.0, imp_notional=0.0):
                nonlocal cash, filled, turnover, cost, executed, fallback
                gross = q * price; commission = gross * fee
                cash -= side * gross + commission; shares[k] += side * q; capacity[k] -= gross
                filled += q * ref[k]; turnover += gross; cost += commission + q * abs(price - base[k]); executed += 1
                fallback += int(fallback_mask[k])
                if record: trades.append(dict(date=date, signal_date=signal_date, bond_code=m.codes[k], side=side, quantity=q, quantity_change=side * q, cash_flow=-side * gross - commission, price=price, base_price=base[k], raw_price=raw[k], fee=commission, kind='rebalance', fill_source='open_fallback' if fallback_mask[k] else 'vwap15', day_amount=day_amount[k], cash_after=cash, half_spread=hs[k], impact=imp, impact_notional=imp_notional, sigma=m.sigma[i, k]))

            buys = []
            for side in (-1, 1):
                for k in np.flatnonzero(tradable & (delta * side > 1e-10)):
                    want = abs(delta[k])
                    if not np.isfinite(raw[k]) or raw[k] <= 0: residual['no_quote'] += want * ref[k]; side_res[side] += want * ref[k]; continue
                    if capacity[k] <= 0: residual['zero_capacity'] += want * ref[k]; side_res[side] += want * ref[k]; continue
                    imp_notional = min(want * base[k], capacity[k])
                    imp = sqrt_impact(s.impact_k, m.sigma[i, k], imp_notional, day_amount[k]) if use_impact else 0.0
                    price = exec_price(base[k], side, hs[k], imp, s.extra_slip_bps)
                    q = min(want, capacity[k] / price)
                    if q < want - 1e-12: residual['capacity'] += (want - q) * ref[k]; side_res[side] += (want - q) * ref[k]
                    if side < 0:
                        held = min(q, shares[k])
                        if held < q - 1e-12: residual['position'] += (q - held) * ref[k]; side_res[side] += (q - held) * ref[k]
                        if held > 1e-12: fill(k, side, held, price, imp, imp_notional)
                    else:
                        buys.append((k, q, price, imp, imp_notional))
            if buys:
                need = sum(b[1] * b[2] * (1 + fee) for b in buys); avail = max(cash, 0.0)
                if s.buy_scaling == 'pro_rata':
                    scale = 1.0 if need <= avail else avail / need
                    for k, q, p, imp, ino in buys:
                        qq = q * scale
                        if q - qq > 1e-12: residual['cash'] += (q - qq) * ref[k]; side_res[1] += (q - qq) * ref[k]
                        if qq > 1e-12: fill(k, 1, qq, p, imp, ino)
                else:
                    for k, q, p, imp, ino in buys:
                        qq = min(q, max(cash, 0) / (p * (1 + fee)))
                        if q - qq > 1e-12: residual['cash'] += (q - qq) * ref[k]; side_res[1] += (q - qq) * ref[k]
                        if qq > 1e-12: fill(k, 1, qq, p, imp, ino)
            residual['sell_side'] = side_res[-1]; residual['buy_side'] = side_res[1]
            order['attempts'] += 1; order['residual'] = residual
            if sum(residual[kk] for kk in UNFILLED_KINDS) <= 1e-6 or order['attempts'] > s.carry_days:
                for kk, vv in residual.items(): unf[kk] += vv
                order = None
        # Lifecycle cash flows use explicit endpoints, including non-trading payment dates mapped to the next session.
        for k in m.exits.get(i, []):
            closed[k] = True
            if order is not None: order['target'][k] = 0.0  # a carried order cannot re-buy an exited bond
            if shares[k] <= 0: continue
            meta = m.exit_meta[k]; last = m.mark[i, k]
            price, reason = settle(meta['exit_type'], last, meta['redemption_price'], s.exit_policy)
            q = shares[k]
            if meta['exit_type'] == 'forced_redemption' and s.exit_policy == 'hold_redemption' and pd.notna(meta['redemption_date']) and meta['redemption_date'] > date and reason == 'verified_redemption':
                receivables[k] = dict(quantity=q, price=price, book_value=q * last, pay_date=meta['redemption_date'])
                shares[k] = 0
                if record: trades.append(dict(date=date, signal_date=pd.NaT, bond_code=m.codes[k], side=-1, quantity=q, quantity_change=-q, cash_flow=0, price=last, base_price=last, fee=0, kind='lock_redemption', fill_source='noncash_transfer', day_amount=np.nan, cash_after=cash))
                continue
            gross = q * price
            commission = gross * fee if reason == 'last_tradable_price' else 0
            cash += gross - commission; shares[k] = 0; turnover += gross; cost += commission
            exit_pnl += q * (price - last) - commission; exit_notional += gross
            if record: trades.append(dict(date=date, signal_date=pd.NaT, bond_code=m.codes[k], side=-1, quantity=q, quantity_change=-q, cash_flow=gross - commission, price=price, base_price=last, fee=commission, kind='exit', fill_source=reason, day_amount=m.amount[i, k], cash_after=cash))
        # Stale rule: a holding with >= stale_days consecutive sessions without quote (known at T).
        streak = m.noquote_streak[i]
        stale_long = (shares > 0) & (streak >= s.stale_days) & ~closed
        if s.stale_rule in ('presumed_exit', 'haircut_exit'):
            for k in np.flatnonzero(stale_long):
                last = m.mark[i, k]; q = shares[k]; price = last * (1 - (s.stale_haircut if s.stale_rule == 'haircut_exit' else 0.0))
                gross = q * price; cash += gross; shares[k] = 0
                if order is not None: order['target'][k] = 0.0
                exit_pnl += q * (price - last); exit_notional += gross; stale_exit_value += gross
                if record: trades.append(dict(date=date, signal_date=pd.NaT, bond_code=m.codes[k], side=-1, quantity=q, quantity_change=-q, cash_flow=gross, price=price, base_price=last, fee=0, kind='stale_presumed_exit', fill_source=f'no_quote_{int(streak[k])}d', day_amount=np.nan, cash_after=cash))
            stale_long = np.zeros(nc, dtype=bool)
        nq = np.isnan(m.close[i])
        recv = sum(z['book_value'] for z in receivables.values())
        nav = cash + float(shares @ m.mark[i]) + recv; ret = nav / nav_prev - 1
        unfilled = sum(unf[kk] for kk in UNFILLED_KINDS)
        row = dict(date=date, nav=nav, ret=ret, turnover=turnover / nav_prev, requested=requested, filled=filled, unfilled=unfilled, carried=carried, cost=cost, open_fallback_orders=fallback, executed_orders=executed, exit_pnl=exit_pnl, exit_notional=exit_notional, cash=cash, cash_income=cash_income, receivable_value=recv,
                   stale_value=float(np.sum(shares[nq] * m.mark[i, nq])), stale_value_long=float(np.sum(shares[stale_long] * m.mark[i, stale_long])),
                   stale_max_streak=int(streak[shares > 0].max()) if (shares > 0).any() else 0, stale_exit_value=stale_exit_value, frozen_value=np.nan)
        row.update({'unfilled_' + kk: vv for kk, vv in unf.items()})
        daily.append(row)
        if record:
            for k in np.flatnonzero(shares > 0): positions.append(dict(date=date, bond_code=m.codes[k], quantity=shares[k], mark=m.mark[i, k], value=shares[k] * m.mark[i, k], asset_type='bond', noquote_streak=int(streak[k])))
            for k, z in receivables.items(): positions.append(dict(date=date, bond_code=m.codes[k], quantity=z['quantity'], mark=z['book_value'] / z['quantity'], value=z['book_value'], asset_type='redemption_receivable', noquote_streak=0))
        exposure = float(m.exposures[s.exposure_column][i]) if s.exposure_column else 1.0
        if not np.isfinite(exposure) or not 0 <= exposure <= 1: raise ValueError('Exposure must be finite and in [0,1]')
        overlay_change = s.exposure_column and abs(exposure-previous_exposure) > 1e-10
        if (i in signal_days or overlay_change) and i < nd - 1:
            if order is not None:
                # Residual of the replaced order is abandoned today.
                for kk, vv in order.get('residual', {}).items():
                    daily[-1]['unfilled_' + kk] += vv
                    if kk in UNFILLED_KINDS: daily[-1]['unfilled'] += vv
                order = None
            j = i if s.timing == 'normal' else i + 1
            eligible = (m.eligible_bound[j] if s.clean and s.amount_mode == 'bound' else m.eligible[s.clean][j]).copy() & ~closed
            if s.exclude_announced: eligible &= m.announced[j] != 1
            if s.min_balance > 0:
                bal = m.balance_candidate[j] if s.balance_mode == 'candidate' else m.balance[j]
                eligible &= np.isfinite(bal) & (bal >= s.min_balance)
            if s.credit_filter:
                if s.credit_column not in m.credit_masks: raise ValueError(f'Missing credit mask: {s.credit_column}')
                eligible &= ~m.credit_masks[s.credit_column][j]
            if s.kind == 'factor':
                if s.signal_column not in m.signals: raise ValueError(f'Missing signal: {s.signal_column}')
                eligible &= np.isfinite(m.signals[s.signal_column][j])
            candidates = np.flatnonzero(eligible)
            if s.kind == 'double_low': chosen = candidates[np.argsort(m.score[j, candidates], kind='stable')[:s.n]]
            elif s.kind == 'factor': chosen = candidates[np.argsort(m.signals[s.signal_column][j, candidates], kind='stable')[:s.n]]
            elif s.kind == 'random': chosen = rng.choice(candidates, size=min(s.n, len(candidates)), replace=False)
            elif s.kind == 'diagnostic_winner':
                rank = m.close[j, candidates] / m.open[j, candidates] - 1
                chosen = candidates[np.argsort(-np.nan_to_num(rank, nan=-1))[:s.n]]
            elif s.kind == 'oracle':
                # Diagnostic only: tomorrow's close/open winner signal, intentionally impossible.
                rank = m.close[i + 1, candidates] / m.open[i + 1, candidates] - 1
                chosen = candidates[np.argsort(-np.nan_to_num(rank, nan=-1))[:s.n]]
            else: chosen = candidates
            sizing_nav = nav; frozen = np.zeros(nc, dtype=bool)
            if s.size_on_tradable:
                # Holdings without a T quote cannot be sold at T+1 as far as T knows: no order is
                # generated and they are excluded from investable capital (receivables too).
                frozen = (shares > 0) & np.isnan(m.close[i])
                sizing_nav = nav - float(np.sum(shares[frozen] * m.mark[i, frozen])) - recv
            target = np.zeros(nc)
            if i not in signal_days:
                # Exposure-only changes preserve current relative weights and do
                # not introduce daily cross-sectional selection/rebalancing.
                live_value = np.where(~frozen, shares*m.mark[i], 0.)
                if live_value.sum() > 0:
                    target = shares*np.where(~frozen, max(sizing_nav, 0)*exposure/live_value.sum(), 0.)
            elif len(chosen):
                target[chosen] = max(sizing_nav, 0)*exposure / len(chosen) / m.close[i, chosen]
                if s.weight_column: target[chosen] *= m.weight_multipliers[s.weight_column][i, chosen]
            target = np.nan_to_num(target, nan=0, posinf=0)
            target[frozen] = shares[frozen]
            daily[-1]['frozen_value'] = float(np.sum(shares[frozen] * m.mark[i, frozen]))
            pending = (target, date if s.timing == 'normal' else m.dates[i + 1])
        previous_exposure = exposure
        nav_prev = nav
    if order is not None:
        for kk, vv in order.get('residual', {}).items():
            daily[-1]['unfilled_' + kk] += vv
            if kk in UNFILLED_KINDS: daily[-1]['unfilled'] += vv
    return pd.DataFrame(daily), pd.DataFrame(trades), pd.DataFrame(positions)
