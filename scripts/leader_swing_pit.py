"""用当日截点前的历史输入复算纸面基准。"""
from functools import lru_cache
from datetime import datetime
import gzip
import hashlib
import json

import leader_market_cap as cap
import pattern_entries as pe
from leader_swing_data import CAL, LEADERS, OUT, PROJECT, Market, c
from retest_pattern import bar, prior_points


class HistoryGap(ValueError):
    pass


def market_inputs(year, spec):
    start,end=spec['backtest_windows'][str(year)]
    if year == 2026:
        stamps=[]
        for path in (LEADERS/'sources').glob('*/industry.json.gz'):
            with gzip.open(path,'rt') as stream:
                stamps.append(datetime.fromisoformat(json.load(stream)['received_at']))
        if not stamps:
            raise HistoryGap('缺少可核验的东方财富时点行业快照。')
        first=min(stamps)
        missing=sum(first>=datetime.fromisoformat(d+'T14:55:00+08:00') for d in CAL if start<=d<=end)
        if missing:
            raise HistoryGap(f'最早可核验的行业快照为{first.isoformat()}，有{missing}个交易日缺当时的行业名单。')
        raise HistoryGap('需按逐日可见的行业快照及财报重建龙头池；现有归档股票池未通过该校验。')
    market = Market(year)
    if market.days!=[d for d in CAL if start<=d<=end]:
        raise ValueError('历史回测交易日历不符')
    frozen=OUT/'pattern-entries'/f'signals-{year}.json'
    if c.digest(frozen)!=spec['historical_signals_sha256'][str(year)] or c.load(frozen)['proof']['files']!=market.files:
        raise ValueError('逐日前日80股历史母池指纹不符')
    rule=c.load(PROJECT/spec['pool_rule_reference'])
    low,high=rule['market_cap_cny']['min'],rule['market_cap_cny']['max']
    # 退市证券的估值缺列由历史披露股本和未复权前收补足。
    shares_path=OUT/'v4-cap-50-1000/older-shares.json'
    shares={}
    for result in c.load(shares_path):
        rows=result['response']['result']['data']
        shares[rows[0]['SECUCODE']]=rows
    valuation_sources={str(shares_path.relative_to(PROJECT)):c.digest(shares_path)}
    market.cutoff_state={}
    for d in market.days:
        p=market.prior[d]
        valuations=cap.valuations(p)
        file=cap.path(p)
        valuation_sources[str(file.relative_to(PROJECT))]=c.digest(file)
        eligible={}
        states={}
        for k,f in market.facts[d].items():
            current=market.bar(k,d)
            if current is None:
                raise HistoryGap(f'{d} {k} 缺当日证券状态')
            symbol=k[3:]+'.'+k[:2].upper()
            value=cap.value(valuations.get(symbol),f['close'])
            if value is None:
                known=[r for r in shares.get(symbol,[]) if r['END_DATE'][:10]<=p and r['NOTICE_DATE'][:10]<d]
                if not known:
                    raise HistoryGap(f'{p} {k} 缺前一交易日的可核总市值')
                row=max(known,key=lambda r:(r['END_DATE'],r['NOTICE_DATE']))
                value=row['TOTAL_SHARES']*f['close']
            if low<=value<=high:
                eligible[k]=f
                # 广度与强势排序只由截至前收的池和K线决定；当日状态仅供W和裁决。
                states[k]=dict(reference=current['previous'],upper=current['upper'],
                               eligible=not (current['st'] or current['paused']) and current['previous']==f['close'])
        market.facts[d]=eligible
        market.pool[d]=list(eligible)
        market.cutoff_state[d]=states

    # 跨年只继承上年已观察到的首破，当前年份的首破全部按日重算。
    previous=OUT/'pattern-entries'/f'signals-{year-1}.json'
    original=c.load(OUT/'daily-profit-tiers/verification.json')['inputs']
    if c.digest(previous)!=original[str(year-1)]:
        raise ValueError('上年W首破档案指纹不符')
    observed=c.load(previous)
    if max(observed['days'])>=start or any(r[2]>=start for r in observed['crossings']):
        raise ValueError('跨年W首破记录晚于回测起点')
    seen={tuple(r) for r in observed['crossings']}
    store=c.Store()
    tapes={}

    @lru_cache(maxsize=256)
    def read_tape(k,d):
        rows=store.db.execute('SELECT provider FROM quality WHERE code=? AND date=? AND status=? ORDER BY provider',
                              (k,d,'verified')).fetchall()
        canonical=store.db.execute('SELECT provider FROM canonical_minutes WHERE code=? AND date=?',(k,d)).fetchone()
        providers=[p for (p,) in rows]
        if canonical and canonical[0] in providers:
            providers.remove(canonical[0])
            providers.insert(0,canonical[0])
        for provider in providers:
            seq=store.get_bars(provider,k,'5m',d+' 09:35:00',d+' 14:55:00')
            if ([r['day'] for r in seq]==[d+' '+t for t in c.GRID] and all(r['code']==k for r in seq)):
                tapes[k+' '+d]=[provider,hashlib.sha256(c.encoded(seq).encode()).hexdigest()]
                return seq
        raise HistoryGap(f'{d} {k} 缺通过核验的14:55之前完整5分钟行情')

    prices={}
    for path in market.files:
        for row in c.load(PROJECT/path)['rows']:
            d,k=row['date'],row['code']
            if d in market.facts and k in market.facts[d]:
                if row['known_at']!=d+' 14:55:00' or (k,d) in prices:
                    raise ValueError('14:55报价时点不符或重复')
                prices[k,d]=row['order']['close']
    hits={}
    try:
        for d in market.days:
            i=CAL.index(d)
            dates=CAL[i-60:i]
            prior=dates[-1]
            matches={}
            for k,f in market.facts[d].items():
                state=market.cutoff_state[d][k]
                if not state['eligible']:
                    continue
                ref=state['reference']
                history=[{**market.bar(k,t),'trade_date':t,'prev_close':market.bar(k,t)['previous']} for t in dates]
                points=prior_points(dates,{t:bar(row) for t,row in zip(dates,history,strict=True)},ref)
                bottom=pe.confirmed_bottom(points,d,state['upper'],ref,structural=True)
                if (not bottom['confirmed'] or ref>bottom['neckline']+pe.EPS or pe.shape_key(k,bottom) in seen
                        or any(t>=bottom['right_confirmed_at'] and close>bottom['neckline']+pe.EPS for t,_,_,close in points)):
                    continue
                now=read_tape(k,d)
                then=read_tape(k,prior)
                price=now[-1]['close']
                w=pe.evaluate_w(k,history,dates,d,price,ref,now[0]['open'],min(r['low'] for r in now),
                                sum(r['volume'] for r in now),sum(r['volume'] for r in then),seen)
                if w['fresh_crossing']:
                    seen.add(pe.shape_key(k,w['double_bottom']))
                if w['matched'] and price<state['upper'] and min(now[-1]['volume'],now[-1]['amount'])>0:
                    matches[k]=dict(code=k,price=price,amount=f['amount'],w=w['double_bottom'])
            hits[d]=matches
        for d in market.days:
            if not hits[d]:
                continue
            for k in (k for k in market.facts[d] if (k,d) not in prices and k not in hits[d]):
                canonical=store.db.execute(
                    "SELECT c.provider FROM canonical_minutes c JOIN quality q USING(provider,code,date) "
                    "WHERE c.code=? AND c.date=? AND q.status='verified'",(k,d)).fetchone()
                if canonical:
                    seq=store.get_bars(canonical[0],k,'5m',d+' 14:55:00',d+' 14:55:00')
                    if len(seq)==1 and seq[0]['code']==k and seq[0]['day']==d+' 14:55:00':
                        prices[k,d]=seq[0]['close']
                        tapes.setdefault(k+' '+d,[canonical[0],hashlib.sha256(c.encoded(seq).encode()).hexdigest()])
    finally:
        store.db.close()
    market.cutoff_prices=prices
    return market,hits,dict(pool_scope='归档逐日前日80股母池按当时市值重筛，当日ST在交易资格中检查',valuation_sources=valuation_sources,
                            known_crossing_source=c.digest(previous),cutoff_tapes=tapes)
