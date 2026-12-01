"""W和基准各自提名后的对称裁决，路线不参与排序键。"""
import json
from math import fsum, log, sqrt

from leader_swing import RULE_FILE, cents, plan

UNION_FILE=RULE_FILE.with_name('leader_swing_w_union.v1.json')
UNION=json.loads(UNION_FILE.read_text())


def downside(bars):
    if len(bars)!=UNION['downside_sessions']:
        raise ValueError('竞争决策缺少20个已完成交易日')
    returns=[min(0.,log(b['close']/b['previous'])) for b in bars]
    return sqrt(fsum(r*r for r in returns)/len(returns))


def w_nominee(book,day,due,hits,facts,records,rates):
    eligible=[v for k,v in hits.items() if k not in records and 'w' in v]
    ranked=[r['code'] for r in sorted(eligible,key=lambda r:(-r['w']['score'],not r['w']['right_holds'],-r['amount'],r['code']))]
    return plan(book,day,due,ranked,facts,None,records,rates)


def arbitrate(base,w,facts,price,risk):
    """price和risk只会在两个不同、合格且可买的标的相遇时被读取。"""
    if base['side'] not in ('buy','cash') or w['side'] not in ('buy','cash'):
        raise ValueError('只在空仓且允许开仓时裁决')
    b=base.get('code');p=w.get('code')
    evidence=dict(baseline=b,w=p)
    if not b or not p or b==p:
        reason='same_stock' if b and p else 'sole_candidate' if b or p else 'cash'
        route='baseline+w' if b and p else 'baseline' if b else 'w' if p else 'cash'
        return (base if b else w),route,{**evidence,'reason':reason}
    orders={b:base,p:w}
    quotes={k:price(k) for k in orders}
    if quotes[b] is None and quotes[p] is not None:
        # None只用于已核实的ST、停牌或前收变化，缺行情必须向上报错。
        return w,'w',{**evidence,'reason':'baseline_ineligible','chosen':p}
    if None in quotes.values():raise ValueError('缺少可交易候选的截点报价')
    rows={k:dict(price=quotes[k],limit=o['limit'],downside=risk(k),amount20=facts[k]['amount']) for k,o in orders.items()}
    for r in rows.values():
        r['below_limit']=cents(r['price'])<cents(r['limit'])
    winner=min(rows,key=lambda k:(not rows[k]['below_limit'],rows[k]['downside'],-rows[k]['amount20'],k))
    br,wr=rows[b],rows[p]
    if br['below_limit']!=wr['below_limit']:reason='below_limit'
    elif br['downside']!=wr['downside']:reason='downside'
    elif br['amount20']!=wr['amount20']:reason='turnover'
    else:reason='code'
    return orders[winner],('baseline' if winner==b else 'w'),{**evidence,'reason':reason,'chosen':winner,'candidates':rows}


WHY=dict(below_limit='仅一股的14:55报价严格低于限价',downside='下跌波动较小',turnover='20日平均成交额较大',
         code='同分按代码升序',same_stock='两路选中同股',sole_candidate='仅一路有合格标的',
         baseline_ineligible='基准提名当日交易状态或参考前收不符',cash='两路均无可买标的')


def explain(evidence):
    reason=WHY[evidence['reason']]
    rows=evidence.get('candidates',{})
    if not rows:return reason+'。'
    detail='；'.join(f"{k} 截点价{v['price']:.2f}元、限价{v['limit']:.2f}元、20日下跌波动{v['downside']:.2%}"
                    for k,v in rows.items())
    return f"{detail}。选择{evidence['chosen']}，依据为{reason}。"
