"""W首破信号、逐日池及14:55报价的可复核输入。"""
from collections import Counter
from functools import lru_cache
import gzip
import hashlib
import json
import requests

from leader_swing_data import CAL, OUT, LEADERS, PROJECT, Market, c, code
import market_merge
import pattern_entries as pe
from sector_pool_data import cached, zz_get
from retest_pattern import bar, prior_points

def archive(folder,name):
    path=LEADERS/folder/name
    expected=c.load(path.parent/'verification.json')['sha256'][str(path.relative_to(PROJECT))]
    if c.digest(path)!=expected:
        raise ValueError(f'冻结形态档案指纹不符 {path}')
    return c.load(path)

def w_hit(code,price,amount,signal):
    bottom=signal['double_bottom']
    evidence={key:bottom[key] for key in ('left_day','right_day','right_confirmed_at','left_low','right_low','neckline','score','right_holds')}
    return dict(code=code,price=price,amount=amount,w={**evidence,'volume_ratio':signal['volume_ratio']})

def shape_inputs(m,feed,volume):
    frozen=archive('w-first-volume-2026','features.json')['days']
    raw=m.daily_rows
    store=c.Store(); seen=set();hits={}
    # 使用同一47根截点核验入口，新增股票日按规范分钟或独立补验来源取得。
    class AddedTape:
        def __init__(self):
            self.store,self.feed,self.volume=store,feed,volume
            self.extra={};self.counts=Counter();self.sources={};self.minute_proof={};self.daily=raw
            self.tape=lru_cache(maxsize=260)(self._tape)

        def qualified_primary(self, k, d, cutoff, daily):
            import public_history
            if not market_merge.enabled(c,'TDX2026'):
                raise ValueError('通达信公开分钟源未启用')
            witness=OUT/'w-only/market-checks/primary'/d/(k+'.json')
            if witness.exists():
                proof=c.load(witness)
                path=PROJECT/proof['path']
                if c.digest(path)!=proof['sha256']:
                    raise ValueError(f'{d} {k} 原始分钟快照指纹改变')
                payload=c.load(path)
            else:
                payload,path,_=public_history.fetch(k,[d],CAL)
            bars=[r for r in payload['rows'] if r['day'][:10]==d and r['day'][11:] in c.timeline(5)]
            if ([r['day'] for r in bars]!=[d+' '+t for t in c.timeline(5)] or any(r['code']!=k for r in bars)
                    or bars[-2]['close']!=cutoff
                    or (bars[0]['open'],max(r['high'] for r in bars),min(r['low'] for r in bars),bars[-1]['close'])
                        !=tuple(daily[f] for f in ('open','high','low','close'))
                    or abs(sum(r['volume'] for r in bars)-daily['volume'])>sum(r['volume_precision_shares'] for r in bars)
                    or abs(sum(r['amount'] for r in bars)-daily['turnover'])>sum(r['amount_precision_yuan'] for r in bars)):
                raise ValueError(f'{d} {k} 通达信完整日或截点未对平')
            relative=str(path.relative_to(PROJECT))
            self.sources[relative]=c.digest(path)
            if not witness.exists():
                c.save(witness,dict(path=relative,sha256=self.sources[relative]))
            return bars[:-1]

        def _tape(self,k,d):
            provider=market_merge.choose(c,self.store,k,d) or self.extra.get((k,d))
            if provider:
                rows=self.store.get_bars(provider,k,'5m',d+' 09:35:00',d+' 14:55:00')
            else:
                sym=k[3:]+'.'+k[:2].upper()
                path=OUT/'pattern-entries/minutes'/d/(k+'.json.gz')
                raw=cached(path,lambda:zz_get(self.feed,'minute/'+sym,dict(freq='5min',trade_time=d.replace('-',''))))
                self.sources[str(path.relative_to(PROJECT))]=c.digest(path)
                rows=[]
                for v in raw['response']['data']['list']:
                    stamp=v['trade_time']
                    if v['code']!=sym or stamp[:8]!=d.replace('-',''):
                        raise ValueError(f'{k} {d} 补数范围不符')
                    t=stamp[8:10]+':'+stamp[10:]+':00'
                    if t in c.timeline(5)[:-1]:
                        rows.append(dict(day=d+' '+t,code=k,volume=v['vol'],
                                         **{f:v[f] for f in ('open','high','low','close','amount')}))
                provider='ZZShare当日5分钟'
                if rows:
                    # 验证股票日和截点价。归档内47根的低、量、末根价按原始五分钟源读取。
                    rawday=self.daily[k][d]
                    self.volume(k,d,dict(close=rawday['close'],volume=rawday['volume']))
                    with gzip.open(OUT/'auction'/d/(k+'.json.gz'),'rt') as f: other=json.load(f)['response']['rows']
                    if other[234]['price']!=rows[-1]['close']:
                        try:
                            rows=self.qualified_primary(k,d,other[234]['price'],rawday)
                            provider='通达信公开5分钟与独立日线对账'
                        except (ValueError,OSError):
                            from sector_pool_market import confirmed_secondary
                            folder=OUT/'w-only/market-checks'
                            rows=confirmed_secondary(k,d,rows,folder)
                            receipt=folder/'reconciled'/d/(k+'.json')
                            self.sources[str(receipt.relative_to(PROJECT))]=c.digest(receipt)
                            source=c.load(receipt)
                            path=c.ROOT/source['evidence']
                            self.sources[str(path.relative_to(PROJECT))]=source['sha256']
                            provider='ZZShare与智兔逐根复核'
            if [r['day'] for r in rows]!=[d+' '+t for t in c.timeline(5)[:-1]] or any(r['code']!=k for r in rows):
                raise ValueError(f'{d} {k} 缺少完整盘中47根')
            self.counts[provider]+=1
            values=(rows[-1]['close'],sum(v['volume'] for v in rows),min(v['low'] for v in rows),rows[-1]['volume'],rows[-1]['amount'])
            self.minute_proof[k+' '+d]=(provider,values)
            return values

    tape=AddedTape()
    ruled_out=0
    gaps={}
    try:
        for d in m.days:
            hits[d]={}; dates=CAL[CAL.index(d)-60:CAL.index(d)];fresh=set()
            for k,f in m.facts[d].items():
                state=m.bar(k,d);ref=f['close']
                if not state or state['st'] or state['paused'] or ref!=state['previous']:continue
                known=frozen.get(d,{}).get(k)
                if known:
                    w=dict(known['buy_patterns']);p=known['price'];b=w['double_bottom'];key=pe.shape_key(k,b)
                    if w['reference_close']!=ref:
                        raise ValueError(f'{d} {k} 冻结W报价的参考前收不符')
                    first=(b.get('confirmed') and b.get('first_breakout')==d+' 14:55' and
                           ref<=b['neckline']+pe.EPS and p>b['neckline']+pe.EPS and key not in seen)
                    w['matched']=bool(first and p>ref and w['volume_ratio']>1)
                    if first:fresh.add(key)
                    active=min(known['last_volume'],known['last_amount'])>0
                else:
                    hist=[raw[k][t] for t in dates]; opening=raw[k][d]['open'];bound=state['upper']
                    points=prior_points(dates,{t:bar(raw[k][t]) for t in dates},ref)
                    b=pe.confirmed_bottom(points,d,bound,min(opening,bound),structural=True)
                    if (not b.get('confirmed') or ref>b['neckline']+pe.EPS or pe.shape_key(k,b) in seen or
                            any(t>=b['right_confirmed_at'] and v>b['neckline']+pe.EPS for t,_,_,v in points)):continue
                    # 日最高价仅用于证明该股票日不可能出现突破，候选的输入仍取14:55前的分时。
                    if state['high']<=max(b['neckline'],ref)+pe.EPS:
                        ruled_out+=1
                        continue
                    try:
                        p,vol,low,last,amt=tape.tape(k,d);pv=tape.tape(k,dates[-1])[1]
                    except (ValueError,OSError,requests.RequestException) as error:
                        gaps[k+' '+d]=str(error)
                        continue
                    w=pe.evaluate_w(k,hist,dates,d,p,ref,opening,low,vol,pv,seen)
                    if w['fresh_crossing']:fresh.add(pe.shape_key(k,w['double_bottom']))
                    active=min(last,amt)>0
                if active and p<state['upper'] and w['matched']:
                    hits[d][k]=w_hit(k,p,f['amount'],w)
            seen.update(fresh)
    finally:store.db.close()
    if gaps:
        c.save(OUT/'w-only/minute-gaps.json',gaps)
        raise ValueError(f'有 {len(gaps)} 个 W 候选股票日的分钟数据待核')
    return hits,dict(additional_stock_days=sum(len(set(m.facts[d])-frozen.get(d,{}).keys()) for d in m.days),
                     minute_sources=tape.sources,minute_reads=tape.counts,impossible_crossings=ruled_out,
                     signal_sha256=hashlib.sha256(c.encoded(hits).encode()).hexdigest())

def market_inputs(year,feed,volume,spec,folder):
    pool_rule=c.load(PROJECT/spec['pool_rule_reference'])
    start,end=spec['backtest_windows'][str(year)]
    days=[d for d in CAL if start<=d<=end]
    if year == 2026:
        roster = folder/'rosters.json'
        if not roster.exists():
            from leader_swing_rosters import rebuild_2026
            rebuild_2026(days,roster)
        archive_data=c.load(roster)
        if (archive_data['rule_sha256']!=spec['pool_rule_sha256'] or sorted(archive_data['days'])!=days
                or any(c.digest(PROJECT/p)!=h for p,h in archive_data['sources'].items())):
            raise ValueError('去市值龙头池的规则、日历或原始资料指纹不符')
        market = Market(year,leader_rosters=archive_data['days'])
        hits,proof = shape_inputs(market,feed,volume)
        return market,hits,dict(rosters=c.digest(roster),w=proof,
                                pool_scope='去市值逐日龙头池，行业分类用归档快照')
    signals = OUT/'pattern-entries'/f'signals-{year}.json'
    expected=spec['historical_signals_sha256'][str(year)]
    if c.digest(signals) != expected:
        raise ValueError(f'{year} 历史14:55信号指纹不符')
    market=Market(year,excluded={code(symbol) for symbol in pool_rule['excluded_symbols']})
    archive_data=c.load(signals)
    if market.days!=days or sorted(archive_data['days'])!=days or market.files!=archive_data['proof']['files']:
        raise ValueError(f'{year} 原80股池的日历或来源指纹不符')
    hits={d:{k:v for k,v in rows.items() if k in market.facts[d] and 'w' in v}
          for d,rows in archive_data['days'].items()}
    return market,hits,dict(signals=expected,pool_scope='原逐日前日80股池，应用现行显式排除名单')
