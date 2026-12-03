"""冻结 Python 统计的核对辅助，以及正式 Rust 报表的兼容入口。"""
from collections import Counter
from datetime import date

import baseline_storage as c
from model_benchmark import FOLDER


def accounts(spec):
    return {mode:[c.load(FOLDER/y/f'{mode}.json') for y in sorted(spec['backtest_windows'])]
            for mode in ('base','stress')}


def summary(series):
    days={d:r for a in series for d,r in a['days'].items()}
    ledger=[r for a in series for r in a['ledger']]
    opening=series[0]['stats']['start_equity'];peak=opening;dd=0.
    for r in days.values():
        peak=max(peak,r['equity']);dd=max(dd,100*(1-r['equity']/peak))
    sales=[r for r in ledger if r['status']=='sold'];pnls=sorted((r['pnl'] for r in sales),reverse=True)
    buys={(r['code'],r['day']):r for r in ledger if r['status']=='bought'}
    returns=[100*r['pnl']/(b['price']*b['quantity']+b['costs']) for r in sales if (b:=buys.get((r['code'],r['entry_day'])))]
    ending=next(reversed(days.values()))['equity']
    elapsed=(date.fromisoformat(max(days))-date.fromisoformat(min(days))).days
    return dict(start=min(days),end=max(days),opening=round(opening,2),ending=round(ending,2),net=round(ending-opening,2),
                ret=round(100*(ending/opening-1),4),cagr=round(100*((ending/opening)**(365.25/elapsed)-1),4),
                drawdown=round(dd,4),closed=len(sales),wins=sum(p>0 for p in pnls),stops=sum(r.get('reason')=='stop' for r in sales),
                worst=round(min(pnls,default=0.),2),worst_pct=round(min(returns,default=0.),4),realized=round(sum(pnls),2),
                without_best=round(sum(pnls[1:]),2),without_best3=round(sum(pnls[3:]),2),
                fees=round(sum(r.get('costs',0.) for r in ledger),2),
                status_counts=dict(Counter(r['status'] for r in days.values())),pending=series[-1]['book']['position'])


def load_verified():
    from model_benchmark import current
    return current()


def report():
    from model_benchmark import entry
    return entry("monthly")
