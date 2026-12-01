"""收盘竞价波段组合。选股、盘前计划和成交核算分别使用各自时点的输入。"""
import json
from math import exp, fsum, isfinite, log, sqrt

from model_benchmark import ACTIVE_REFERENCE
from screening_backtest import fee

RULE_FILE = ACTIVE_REFERENCE
RULE = json.loads(RULE_FILE.read_text())


def costs(rates, extra):
    return {**rates, 'slippage_cost_rate': rates['slippage_per_side'] + extra,
            'stamp_sell_rate': rates['sell_stamp_rate']}


def cents(price):
    if not isfinite(price) or price <= 0 or abs(price * 100 - round(price * 100)) > 1e-6:
        raise ValueError(f'无效的人民币报价 {price}')
    return round(price * 100)


def quantity(budget, limit, rates):
    lot = RULE['lot']
    n = int(budget / (limit * lot)) * lot
    while n and n * limit + fee(n * limit, 'buy', rates) > budget:
        n -= lot
    return n


def factors(bars):
    if len(bars) != 60 or any(b is None or b['paused'] or b['st'] or min(b['close'], b['previous']) <= 0 for b in bars):
        return None
    returns = [log(b['close'] / b['previous']) for b in bars]
    month = returns[-20:]
    mean = fsum(month)/20
    vol = sqrt(fsum((r-mean)**2 for r in month)/20)
    risk = sqrt(fsum(r*r for r in returns[:-5]))
    if min(vol, risk) <= 0:
        return None
    three = fsum(returns[-3:])
    level = total = 1.
    for r in reversed(returns[-9:]):
        level *= exp(-r)
        total += level
    return dict(month=fsum(month), trend=fsum(returns), strength=fsum(returns[:-5])/risk,
                pullback=-three/vol if three < 0 else None, low_vol=-vol, close=bars[-1]['close'],
                above_ma10=total<10-1e-12, ma10=bars[-1]['close']*total/10, amount=fsum(b['amount'] for b in bars[-20:])/20)


def rank(facts, style, record_codes):
    if not facts or sum(r['month'] > 0 for r in facts.values()) * 2 < len(facts):
        return []
    candidates = [k for k, r in facts.items() if k not in record_codes and
                  min(r['trend'], r['month']) > 0 and r[style] is not None]
    return sorted(candidates, key=lambda k: (-facts[k][style], -facts[k]['amount'], k))


def new_book(*, strength_stop_reentry=False):
    book = dict(cash=float(RULE['capital']), position=None)
    if strength_stop_reentry:
        book['strength_stop_fills'] = {}
    return book


def stop_price(entry, entry_quantity=1, quantity=1):
    """跌幅达到约定比例时，收盘价可触发止损的最高一档报价。"""
    stop_bp = round(RULE['stop_fraction']*10000)
    return (cents(entry)*entry_quantity*(10000-stop_bp)//(10000*quantity))/100


def plan(book, day, due_day, ranking, facts, previous_close, record_codes, rates, *, risk=()):
    if book['position']:
        raise ValueError('已有持仓时应按正式退出规则检查')
    if due_day:
        budget = min(book['cash'], RULE['capital']) * RULE['budget_fraction']
        for k in ranking:
            if 'confirm' in risk and not facts[k]['above_ma10']:
                continue
            ref = facts[k]['close']
            limit = cents(ref) * (10000+RULE['entry_cap_bp']) // 10000 / 100
            n = quantity(budget, limit, rates)
            if n:
                last_stop = book.get('strength_stop_fills',{}).get(k) if 'confirm' in risk else None
                if last_stop and last_stop[:4]==day[:4] and last_stop<day:
                    return dict(side='cash',blocked_strength_after_stop=dict(code=k,stop_day=last_stop))
                return dict(side='buy', code=k, reference=ref, limit=limit, quantity=n, budget=budget, due=None)
    return dict(side='cash')


def settle(book, day, order, bar, volume, rates):
    """volume只在价格条件满足后读取。研发价格代理的量检查由调用者明确指定。"""
    side = order['side']
    if side not in ('buy', 'sell'):
        return dict(status=side)
    k, n = order['code'], order['quantity']
    if bar is None:
        raise ValueError(f'{day} {k} 缺少交易状态及未复权收盘价')
    price = bar['close']
    executable = not (bar['paused'] or bar['st']) and price > 0
    if side == 'buy':
        executable = executable and bar['previous'] == order['reference'] and price < min(order['limit'], bar['upper'])
    else:
        executable = executable and price > bar['lower']
    shares = volume(k, day, bar) if executable else None
    if not executable or shares < n:
        if side == 'sell':
            book['position']['sell_reason'] = order['reason']
        return dict(status='unfilled' if side == 'buy' else 'exit_blocked', quote=price, volume=shares)
    value = price * n
    cost = fee(value, side, rates)
    if side == 'buy':
        if book['position'] or value+cost > min(order['budget'], book['cash'])+1e-7:
            raise ValueError('违反单仓或冻结预算')
        book['cash'] -= value+cost
        book['position'] = dict(code=k, date=day, due=order['due'], entry=price, quantity=n, entry_cost=cost)
        return dict(status='bought', price=price, volume=shares, costs=cost)
    pos = book['position']
    if not pos or pos['code'] != k or pos['quantity'] != n or day <= pos['date']:
        raise ValueError('卖出与已持仓或T+1不符')
    pnl = value - pos.get('entry_quantity',n)*pos['entry'] - cost - pos['entry_cost']
    book.update(cash=book['cash']+value-cost, position=None)
    if 'strength_stop_fills' in book and order.get('reason')=='stop':
        book['strength_stop_fills'][k] = day
    return dict(status='sold', price=price, volume=shares, costs=cost, pnl=pnl, entry_day=pos['date'])
