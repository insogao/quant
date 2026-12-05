"""Forward diagnostics and feasible bounded opening-window D ledger."""
import numpy as np
import pandas as pd
from cb_research.factor_statistics import PERIODS, forward_returns
from cb_research.experiments import metrics
from cb_research.engine.core import sqrt_impact, settle, UNFILLED_KINDS, SIDE_KINDS


def mean_hac(values, lags=5):
    a = np.asarray(values, float);a = a[np.isfinite(a)];n = len(a)
    if n < 3: return dict(mean=np.nan, hac_t=np.nan, observations=n)
    x = a-a.mean();var = x@x/n
    for k in range(1, min(lags+1, n)):
        var += 2*(1-k/(lags+1))*(x[k:]@x[:-k])/n
    se = np.sqrt(max(var, 0)/n)
    return dict(mean=a.mean(), hac_t=a.mean()/se if se > 0 else np.nan, observations=n)


def cross_diagnostics(frame, score, ret, buckets, label, horizon=5, min_n=15):
    """Daily cross-sections are sampling units; HAC accommodates overlap.

    Lower score is better; Q1 is the favored long group. Missing execution
    return must be assigned cash by caller; missing end-of-window labels stay NA.
    """
    summaries = [];groups = [];daily = []
    for bucket, mask in buckets.items():
        z = frame.loc[mask & frame[score].notna() & frame[ret].notna(), ['trading_date', 'bond_code', score, ret]].copy()
        if z.empty: continue
        gr = z.groupby('trading_date')
        z['x'] = gr[score].rank(ascending=False);z['y'] = gr[ret].rank()
        z['xc'] = z.x-z.groupby('trading_date').x.transform('mean');z['yc'] = z.y-z.groupby('trading_date').y.transform('mean')
        z['xy'] = z.xc*z.yc;z['xx'] = z.xc**2;z['yy'] = z.yc**2
        d = z.groupby('trading_date').agg(n=(score, 'size'), xy=('xy', 'sum'), xx=('xx', 'sum'), yy=('yy', 'sum'))
        d['rank_ic'] = d.xy/np.sqrt(d.xx*d.yy);d = d[d.n.ge(min_n)]
        z = z[z.trading_date.isin(d.index)].sort_values(['trading_date', score, 'bond_code'])
        z['group'] = z.groupby('trading_date').cumcount()*5//z.groupby('trading_date')[score].transform('size')+1
        q = z.groupby(['trading_date', 'group'])[ret].mean().unstack('group').reindex(columns=range(1,6))
        d['spread'] = q[1]-q[5]
        for segment, (start, end) in PERIODS.items():
            a = d.loc[start:end];stat = mean_hac(a.rank_ic, horizon);sp = mean_hac(a.spread, horizon)
            summaries.append(dict(signal=label, horizon=horizon, bucket=bucket, segment=segment,
                                  rank_ic=stat['mean'], hac_t=stat['hac_t'], days=stat['observations'],
                                  cross_section=a.n.mean(), q1_q5=sp['mean'], spread_hac_t=sp['hac_t']))
            for group in range(1, 6):
                qq = q.loc[start:end, group]
                groups.append(dict(signal=label, horizon=horizon, bucket=bucket, segment=segment, group=group,
                                   mean_return=qq.mean(), dates=qq.count()))
        d['signal'] = label;d['horizon'] = horizon;d['bucket'] = bucket
        daily.append(d.reset_index())
    return pd.DataFrame(summaries), pd.DataFrame(groups), pd.concat(daily, ignore_index=True) if daily else pd.DataFrame()


def b_diagnostics(p, dates):
    from cb_research.extended_signals import B_SIGNALS
    outputs = [[], [], []]
    eligible = p.eligible_clean_bound
    buckets = {'all':eligible, 'parity_lt80':eligible & p.conversion_value.lt(80),
               'parity_80_120':eligible & p.conversion_value.between(80,120, inclusive='left'),
               'parity_ge120':eligible & p.conversion_value.ge(120),
               'delta_lt03':eligible & p.b_delta.lt(.3), 'delta_ge07':eligible & p.b_delta.ge(.7)}
    for h in [5, 20]:
        a = p.merge(forward_returns(p, dates, h), on=['bond_code','trading_date'], how='left', validate='1:1')
        # merge preserves row order (both frames are unique).
        for col in B_SIGNALS:
            for i, out in enumerate(cross_diagnostics(a, col, 'forward_return', buckets, col, h)): outputs[i].append(out)
    return tuple(pd.concat(v, ignore_index=True) for v in outputs)


def gap_returns(p, dates, vwap):
    codes = sorted(p.bond_code.unique())
    def wide(c): return p.pivot(index='trading_date',columns='bond_code',values=c).reindex(index=dates,columns=codes)
    close = wide('close');mark = close.ffill();op = wide('open')
    vv = vwap[vwap.valid_vwap].pivot(index='trading_date',columns='bond_code',values='vwap15').reindex(index=dates,columns=codes)
    # Window VWAP exists only after 2024-07 and is never replaced by T open.
    vv.loc[vv.index < pd.Timestamp('2024-07-01')] = np.nan
    rs = {'d_open_close':(mark/op-1).where(op.gt(0)),
          'd_vwap_cash':(mark/vv-1).where(vv.gt(0), 0.),
          'd_vwap_observed':(mark/vv-1).where(vv.gt(0)),
          'd_close_nextclose':(mark.shift(-1)/close-1).where(close.gt(0)),
          'd_nextopen_close':(mark.shift(-1)/op.shift(-1)-1).where(op.shift(-1).gt(0),0.)}
    rows=[]
    for c, value in rs.items():
        if c in ['d_close_nextclose','d_nextopen_close']: value.iloc[-1] = np.nan
        if c.startswith('d_vwap'): value.loc[value.index < pd.Timestamp('2024-07-01')] = np.nan
        rows.append(value.rename_axis(index='trading_date',columns='bond_code').stack().rename(c))
    z = pd.concat(rows, axis=1).reset_index()
    return p.merge(z,on=['bond_code','trading_date'],how='left',validate='1:1')


def d_diagnostics(p):
    e = p.d_eligible
    buckets = {'all':e,'premium_lt30':e & p.d_premium_lag.lt(30),'premium_ge30':e & p.d_premium_lag.ge(30),
        'gap_up':e & p.s_gap.gt(0),'gap_down':e & p.s_gap.lt(0),'gap_flat':e & p.s_gap.eq(0),
        'gap_abs_lt005':e & p.s_gap.abs().lt(.005),
        'gap_abs_005_02':e & p.s_gap.abs().between(.005,.02,inclusive='left'),'gap_abs_ge02':e & p.s_gap.abs().ge(.02)}
    p = p.copy();p['d_raw_score'] = -p.d_u
    outputs=[[],[],[]]
    for ret in ['d_open_close','d_vwap_cash','d_vwap_observed','d_close_nextclose','d_nextopen_close']:
        for i,out in enumerate(cross_diagnostics(p,'d_raw_score',ret,buckets,ret,1)):outputs[i].append(out)
    return tuple(pd.concat(v,ignore_index=True) for v in outputs)


def incremental_metrics(results, names):
    rows=[]
    for name in names:
        d=results[name].set_index('date');ref=results['dl50_monthly_clean'].set_index('date')
        for segment,(start,end) in PERIODS.items():
            a=d.loc[start:end];b=ref.loc[start:end];diff=a.ret-b.ret
            stat=mean_hac(diff,5);mm=metrics(a.reset_index());bm=metrics(b.reset_index())
            rel=(1+a.ret)/(1+b.ret)-1;wealth=np.r_[1,(1+rel).cumprod()]
            rows.append(dict(strategy=name,reference='dl50_monthly_clean',segment=segment,
                cagr_difference=mm['annual_return']-bm['annual_return'],increment_annual_mean=stat['mean']*252,
                increment_hac_t=stat['hac_t'],drawdown_improvement=mm['max_drawdown']-bm['max_drawdown'],
                relative_mdd=float(np.min(wealth/np.maximum.accumulate(wealth)-1))))
    return pd.DataFrame(rows)


def gap_intraday(m, p, vwap, spec):
    """Open-known signal -> 09:31-09:45 VWAP -> close; no T-open fallback.

    Window availability and volume are fill constraints after selection. If a
    close is missing, the executed holding remains marked and is sold at the
    next observed close. It is never retroactively changed into a cash slot.
    """
    bydate={d:g for d,g in p.groupby('trading_date')}
    vv=vwap[vwap.valid_vwap].set_index(['trading_date','bond_code'])
    nav=spec.capital;cash=nav;holdings={};rows=[];trades=[];positions=[]
    fee=spec.commission_bps/1e4
    for i,date in enumerate(m.dates):
        previous=nav;requested=filled=cost=turnover=exit_pnl=exit_notional=0.;unf=dict.fromkeys(UNFILLED_KINDS+SIDE_KINDS,0.)
        observed_slots=chosen_count=executed=0
        g=bydate.get(date,p.iloc[:0]);quotes=g.set_index('bond_code')
        # Capital in a previously unclosed holding is frozen at yesterday's mark.
        sizing_cash=cash
        if date >= pd.Timestamp('2024-07-01'):
            chosen=g[g[spec.signal_column].notna()].sort_values([spec.signal_column,'bond_code']).head(spec.n)
            chosen_count=len(chosen)
            slot=sizing_cash/len(chosen) if len(chosen) else 0.
            for row in chosen.itertuples():
                requested+=slot;k=np.searchsorted(m.codes,row.bond_code);key=(date,row.bond_code)
                if row.bond_code in holdings:
                    unf['position']+=slot;continue
                if key not in vv.index:
                    unf['no_quote']+=slot;continue
                bar=vv.loc[key];observed_slots+=1
                desired=slot/(1+fee)
                notional=min(desired,spec.participation*float(bar.amount),spec.participation*m.amount_bound[i,k])
                if not np.isfinite(notional) or notional<=0:
                    unf['zero_capacity']+=slot;continue
                impact=sqrt_impact(spec.impact_k,m.sigma[i,k],notional,float(bar.amount))
                hs=m.half_spread[i,k]*spec.spread_mult+spec.extra_slip_bps/1e4
                base=float(bar.vwap15);buy=base*(1+hs+impact);q=notional/buy;commission=notional*fee
                cash-=notional+commission;filled+=notional;turnover+=notional;executed+=1
                cost+=q*(buy-base)+commission;unf['capacity']+=max(0,slot-notional-commission)
                holdings[row.bond_code]=dict(quantity=q,mark=base)
                trades.append(dict(date=date,signal_date=date,signal_time='09:30',execution_window='09:31-09:45',bond_code=row.bond_code,
                    side=1,quantity=q,quantity_change=q,price=buy,base_price=base,fee=commission,cash_flow=-notional-commission,
                    kind='gap_intraday',fill_source='vwap15'))
        for code,holding in list(holdings.items()):
            k=np.searchsorted(m.codes,code);q=holding['quantity']
            close=quotes.loc[code,'close'] if code in quotes.index else np.nan
            if not np.isfinite(close) or close<=0:
                positions.append(dict(date=date,bond_code=code,value=q*holding['mark'],quantity=q,mark=holding['mark']))
                continue
            # Daily observed capacity is ex-post; the opening cap usually makes
            # this nonbinding. Any unsold quantity is carried, not discarded.
            dayamount=m.amount_bound[i,k]
            capacity=spec.participation*dayamount if np.isfinite(dayamount) and dayamount>0 else 0.
            saleq=min(q,capacity/close);requested+=q*close
            impact=sqrt_impact(spec.impact_k,m.sigma[i,k],saleq*close,dayamount)
            hs=m.half_spread[i,k]*spec.spread_mult+spec.extra_slip_bps/1e4
            sell=close*(1-hs-impact);gross=saleq*sell;commission=gross*fee
            cash+=gross-commission;filled+=gross;turnover+=gross;cost+=saleq*(close-sell)+commission
            unf['capacity']+=(q-saleq)*close
            if saleq>0:
                executed+=1
                trades.append(dict(date=date,signal_date=date,signal_time='09:30' if holding['mark']!=close else 'carry',
                    execution_window='close',bond_code=code,side=-1,quantity=saleq,quantity_change=-saleq,price=sell,
                    base_price=close,fee=commission,cash_flow=gross-commission,kind='gap_intraday',fill_source='close'))
            if saleq>=q-1e-12:del holdings[code]
            else:
                holdings[code]=dict(quantity=q-saleq,mark=close)
                positions.append(dict(date=date,bond_code=code,value=(q-saleq)*close,quantity=q-saleq,mark=close))
        # Match the daily engine's explicit legal endpoint; a missing tail
        # never authorizes an earlier retrospective liquidation.
        for k in m.exits.get(i,[]):
            code=m.codes[k]
            if code not in holdings:continue
            holding=holdings.pop(code);meta=m.exit_meta[k];q=holding['quantity']
            price,reason=settle(meta['exit_type'],holding['mark'],meta['redemption_price'],spec.exit_policy)
            commission=q*price*fee;gross=q*price;cash+=gross-commission;cost+=commission
            exit_pnl+=q*(price-holding['mark']);exit_notional+=gross
            positions=[z for z in positions if not (z['date']==date and z['bond_code']==code)]
            trades.append(dict(date=date,signal_date=pd.NaT,signal_time='endpoint',execution_window='legal_endpoint',
                bond_code=code,side=-1,quantity=q,quantity_change=-q,price=price,base_price=holding['mark'],fee=commission,
                cash_flow=gross-commission,kind='exit',fill_source=reason))
        heldvalue=sum(z['quantity']*z['mark'] for z in holdings.values());nav=cash+heldvalue
        if cash < -1e-6:raise AssertionError('Intraday ledger borrowed cash')
        row=dict(date=date,nav=nav,ret=nav/previous-1,turnover=turnover/previous,requested=requested,filled=filled,
            unfilled=sum(unf[k] for k in UNFILLED_KINDS),cost=cost,open_fallback_orders=0,executed_orders=executed,
            exit_pnl=exit_pnl,exit_notional=exit_notional,stale_value=heldvalue,cash=cash,available_slots=observed_slots,selected_slots=chosen_count)
        row.update({'unfilled_'+k:v for k,v in unf.items()});rows.append(row)
    return pd.DataFrame(rows),pd.DataFrame(trades),pd.DataFrame(positions,columns=['date','bond_code','value','quantity','mark'])


def partial_diagnostics(p, dates, family):
    """Ex-post partial rank IC, never a fitted selection rule.

    B controls DL/parity/elasticity to expose mapping-induced bond-style bets.
    D controls stock and bond gaps plus prior premium/elasticity: u contains -g_b,
    so an unconditional same-day IC can largely be ordinary bond-gap reversal.
    """
    from cb_research.extended_signals import B_SIGNALS
    daily=[]
    if family=='B':
        cases=[]
        for h in [5,20]:
            a=p.merge(forward_returns(p,dates,h),on=['bond_code','trading_date'],how='left',validate='1:1')
            cases.append((a,'forward_return',h,B_SIGNALS,['double_low','conversion_value','b_elasticity'],'eligible_clean_bound'))
    else:
        a=p.copy();a['d_raw_score']=-a.d_u
        cases=[(a,c,1,['d_raw_score'],['s_gap','d_gap_b','d_premium_lag','d_delta_lag'],'d_eligible')
               for c in ['d_open_close','d_vwap_cash','d_vwap_observed','d_close_nextclose','d_nextopen_close']]
    for a,ret,h,signals,controls,eligible in cases:
        for date,g in a[a[eligible]].groupby('trading_date'):
            for signal in signals:
                z=g.dropna(subset=[ret,signal,*controls])
                if len(z)<30:continue
                x=z[controls].rank(pct=True).to_numpy();x=np.column_stack([np.ones(len(z)),x,x**2])
                y=z[[signal,ret]].rank(pct=True).to_numpy(copy=True);y[:,0]*=-1
                residual=y-x@np.linalg.lstsq(x,y,rcond=1e-10)[0]
                sd=residual.std(axis=0)
                ic=np.corrcoef(residual.T)[0,1] if min(sd)>1e-12 else np.nan
                daily.append(dict(date=date,signal=signal if family=='B' else ret,horizon=h,partial_rank_ic=ic,n=len(z)))
    d=pd.DataFrame(daily);rows=[]
    for (signal,h),g in d.groupby(['signal','horizon']):
        for segment,(start,end) in PERIODS.items():
            z=g[g.date.between(start,end)];stat=mean_hac(z.partial_rank_ic,h)
            rows.append(dict(signal=signal,horizon=h,segment=segment,partial_rank_ic=stat['mean'],hac_t=stat['hac_t'],days=stat['observations']))
    return pd.DataFrame(rows),d
