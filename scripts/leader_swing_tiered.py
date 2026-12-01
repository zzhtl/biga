"""W首破与相对强势入场，按每日收盘净浮盈分档退出。"""
from collections import Counter, defaultdict
from copy import deepcopy
from fractions import Fraction
from functools import lru_cache
from math import isclose
from types import SimpleNamespace

import leader_swing as swing
from leader_swing_data import CAL,OUT,PROJECT,c
from leader_swing_pit import HistoryGap
from leader_swing_paper import daily
from leader_swing_w_union import UNION, arbitrate, downside, w_nominee
from screening_backtest import fee
from sector_pool_data import ROOT as DATA_ROOT
import leader_swing_dividends as dividends

EXIT = c.load(PROJECT/swing.RULE['exit_rule_reference'])

def closing_average(m, code, end, n=5):
    i = CAL.index(end)
    if m.bar(code,end)['paused']:
        return None
    level = Fraction(swing.cents(m.bar(code, end)['close']), 100)
    total = count = 0
    for d in reversed(CAL[:i+1]):
        b = m.bar(code, d)
        if not b:
            raise ValueError(f'{d} {code} 均线缺有效日线')
        if b['paused']:
            continue
        total += level
        count += 1
        if count == n:
            return total / n
        level *= Fraction(swing.cents(b['previous']), swing.cents(b['close']))
    raise ValueError('MA5 日线窗口不足')

def liquidation_net(pos, close, day, rates):
    qty = pos['quantity']
    gross,tax = dividends.dividends_on_sale(pos,day)
    principal = pos['entry']*pos.get('entry_quantity',qty)
    return round(close*qty-principal-pos['entry_cost']-fee(close*qty,'sell',rates)+gross-tax,2)


def protection_period(net, outlay):
    profit_cents = round(net*100)
    cost_cents = round(outlay*100)
    if profit_cents*100 >= cost_cents*EXIT['high_gain_percent']:
        return EXIT['high_ma_sessions']
    if profit_cents*100 >= cost_cents*EXIT['mid_gain_percent']:
        return EXIT['mid_ma_sessions']
    return 0


def tiered_exit(pos, market, day, rates):
    if 'exit_signal' in pos:
        return pos['exit_signal']
    code,qty = pos['code'],pos['quantity']
    bar = market.bar(code,day)
    hold = dict(side='hold',code=code)
    if bar['paused'] or day <= pos['date']:
        return hold
    close = bar['close']
    outlay = pos['entry']*pos.get('entry_quantity',qty)+pos['entry_cost']
    net = liquidation_net(pos,close,day,rates)
    n = protection_period(net,outlay)
    changes = pos.setdefault('tier_changes',[])
    if not changes or changes[-1]['period'] != n:
        changes.append(dict(day=day,period=n,close=close,net=net,return_pct=round(100*net/outlay,4)))
    signal = dict(side='sell',code=code,quantity=qty,signal_day=day,signal_time='15:00',
                  signal_close=close,signal_net=net,signal_return_pct=round(100*net/outlay,4),ma_sessions=n)
    if n == 0:
        threshold = swing.stop_price(pos['entry'],pos.get('entry_quantity',qty),qty)
        if close > threshold:
            return hold
        signal.update(reason='stop',trigger_price=threshold)
    else:
        avg = closing_average(market,code,day,n)
        if Fraction(swing.cents(close),100) >= avg:
            return hold
        i = CAL.index(day)-1
        while market.bar(code,CAL[i])['paused']:
            i -= 1
        prior = CAL[i]
        prev = market.bar(code,prior)['close']
        old_avg = closing_average(market,code,prior,n)
        if Fraction(swing.cents(prev),100) < old_avg:
            return hold
        signal.update(reason=f'take_profit_ma{n}',average=float(avg),previous_day=prior,
                      previous_close=prev,previous_average=float(old_avg))
    signal['tier_changes'] = list(changes)
    pos['exit_signal'] = signal
    return signal


def held_order(book, market, prior, day, bar, rates):
    pos = book['position']
    order = tiered_exit(pos,market,prior,rates)
    k=pos['code']
    previous=market.bar(k,prior)['close']
    events=()
    if abs(previous-bar['previous'])>.005001 and (day,k) not in dividends.cash_actions():
        events=dividends.published_actions(k,day,day).get(day,())
    dividends.apply_dividend(book,day,previous,bar['previous'],published=events)
    return order

def follow_position(account, market, extra, feed, volume, through):
    """期末估值保留在原账本，之后只跟踪这笔持仓直至退出。"""
    pos = deepcopy(account['summary']['pending'])
    code = pos['code']
    end = market.days[-1]
    nav = account['days'][end]['equity']
    book = dict(cash=nav-pos['quantity']*market.bar(code,end)['close'],position=pos)
    rates = swing.costs(swing.RULE['fees'],extra)
    sources = {}
    @lru_cache(None)
    def bar(k,d):
        if d <= end:
            return market.bar(k,d)
        row = daily(k,d,feed)
        file = DATA_ROOT/'daily'/(d.replace('-','')+'.json.gz')
        sources[str(file.relative_to(PROJECT))] = c.digest(file)
        return row
    tail = SimpleNamespace(bar=bar)
    attempts = []
    prior = end
    for day in CAL[CAL.index(end)+1:]:
        if day > through:
            break
        today_bar = bar(code,day)
        order = held_order(book,tail,prior,day,today_bar,rates)
        outcome = dividends.settle(book,day,order,today_bar,volume,rates)
        if order['side']=='sell':
            attempts.append(dict(day=day,**order,**outcome))
            file = str((OUT/'auction'/day/(code+'.json.gz')).relative_to(PROJECT))
            if file in volume.files:
                sources[file] = volume.files[file]
        if outcome['status']=='sold':
            net = round(book['cash']-swing.RULE['capital'],2)
            return dict(code=code,entry_day=pos['date'],entry=pos['entry'],exit_day=day,price=outcome['price'],
                        reason=order['reason'],pnl=round(outcome['pnl'],2),cohort_net=net,attempts=attempts,sources=sources)
        prior = day
    return dict(code=code,entry_day=pos['date'],as_of=prior,cohort_net=None,attempts=attempts,sources=sources)


def choose_entry(book,day,m,rows,rates):
    facts=m.facts[day]
    records=m.records[day]
    ranked=swing.rank(facts,'strength',records)
    base=swing.plan(book,day,True,ranked,facts,None,records,rates,risk=('confirm',))
    w=w_nominee(book,day,True,rows,facts,records,rates)
    def price(k):
        if k in rows:
            return rows[k]['price']
        if not m.cutoff_state[day][k]['eligible']:
            return None
        if (k,day) not in m.cutoff_prices:
            raise HistoryGap(f'{day} {k} 缺两路裁决所需的14:55报价')
        return m.cutoff_prices[k,day]
    i=CAL.index(day)
    dates=CAL[i-UNION['downside_sessions']:i]
    order,route,_=arbitrate(base,w,facts,price,lambda k:downside([m.bar(k,t) for t in dates]))
    return order,route

def simulate(m,hits,extra,volume):
    book=swing.new_book();rates=swing.costs(swing.RULE['fees'],extra)
    days=m.days; last=len(days)-1-swing.RULE['exit_buffer_sessions']
    peak=swing.RULE['capital'];dd=0.;ledger=[];series={};routes={}
    for i,day in enumerate(days):
        pos = book['position']
        if pos:
            prev = m.prior[day]
            bar = m.bar(pos['code'],day)
            if bar is None: raise ValueError(f'{day} {pos["code"]} 缺持仓行情')
            order,route = held_order(book,m,prev,day,bar,rates),'hold'
        elif i<=last:
            facts=m.facts[day]
            if not facts or 2*sum(v['month']>0 for v in facts.values())<len(facts):
                order,route=dict(side='cash'),'breadth'
            else:
                order,route=choose_entry(book,day,m,hits[day],rates)
                if order['side']=='buy' and 'w' in route:
                    evidence=hits[day][order['code']]
                    order.update(w_evidence=evidence['w'],cutoff_price=evidence['price'])
        else:
            order,route=dict(side='cash'),'hold'
        bar=m.bar(order['code'],day) if order['side'] in ('buy','sell') else None
        outcome=dividends.settle(book,day,order,bar,volume,rates)
        if order['side'] in ('buy','sell'):
            ledger.append(dict(day=day,**order,**outcome))
        if order['side']=='buy':routes[day]=route
        pos=book['position']
        equity=book['cash']+(pos['quantity']*m.bar(pos['code'],day)['close'] if pos else 0.)
        peak=max(peak,equity);dd=max(dd,1-equity/peak)
        series[day]=dict(status=outcome['status'],equity=equity)
    sales=[r for r in ledger if r['status']=='sold']
    pnl=[r['pnl'] for r in sales]
    if not pos and not isclose(book['cash']-swing.RULE['capital'],sum(pnl),abs_tol=1e-6):
        raise ValueError('现金与实际逐笔收益不符')
    account = dict(ledger=ledger,days=series,routes=routes,summary=dict(closed=len(pnl),wins=sum(v>0 for v in pnl),
                winning=round(sum(v for v in pnl if v>0),2),losing=round(-sum(v for v in pnl if v<0),2),
                unfilled=sum(r['status']=='unfilled' for r in ledger),net=None if pos else round(sum(pnl),2),
                realized=round(sum(pnl),2),drawdown=round(100*dd,3),without_best=round(sum(pnl)-max(pnl),2) if pnl and not pos else None,
                pending=pos,fees=round(sum(r.get('costs',0.) for r in ledger),2)))
    return account

def metrics(account, days):
    summary = dict(account['summary'])
    sales = [r for r in account['ledger'] if r['status']=='sold']
    holds = [CAL.index(r['day']) - CAL.index(r['entry_day']) for r in sales]
    by_month = defaultdict(float)
    for r in sales:
        by_month[r['day'][:7]] += r['pnl']
    months = sorted({d[:7] for d in days})
    monthly = {m:round(by_month[m],2) for m in months}
    complete = [m for m in months if all(days[0]<=d<=days[-1] for d in CAL if d.startswith(m))]
    audited = [r['tdx_check'] for r in sales if 'tdx_check' in r]
    return dict(**summary, end_equity=round(account['days'][days[-1]]['equity'],2),
                minute_fills_checked=len(audited), same_price_and_executable=sum(x['same_price'] and x['executable'] for x in audited),
                exits=dict(Counter(r['reason'] for r in sales)), worst=round(min((r['pnl'] for r in sales),default=0.),2),
                max_hold=max(holds,default=0), over_ten=sum(h>10 for h in holds),
                closed_months=len(complete), positive_months=sum(monthly[m]>0 for m in complete), monthly=monthly)
