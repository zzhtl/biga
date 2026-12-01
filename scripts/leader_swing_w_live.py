"""纸面账户的W入口。盘前排除不可能首破的股票，截点后只核对可改变决定的报价。"""
from datetime import datetime
from math import isfinite
import re

from leader_swing_data import CAL, DATA, OUT, c, code, sector_bar
import pattern_entries as pe
import industry_leaders
import sector_pool_data as data
import sector_pool_market as market
from leader_swing import factors,plan,rank
from leader_swing_w_union import UNION,UNION_FILE,arbitrate,downside,explain,w_nominee
from baseline_storage import GRID, quotes
from w_watchlist import screen
from model_benchmark import FOLDER

LIVE=FOLDER/'live'
PRIOR_LIVE=(OUT/'w-union-cap-50-700/live',OUT/'w-union/live',OUT/'w-only/live',OUT/'w-union-cap-50-500/live',OUT/'w-union-cap-50-1000/live')


def known_crossings(day,dates):
    if not dates or dates[-1]>=day:raise ValueError('仅可加载决策日前的W观测')
    seen=pe.observed_crossings(DATA/'sector-200/hybrid/forward',dates)
    # 研究版本启用前已经保存的龙头池观测也可用于识别同一个左右底。
    frozen=DATA/'leader-pool/w-first-volume-2026/features.json'
    if frozen.exists() and any(d<'2026-11-24' for d in dates):
        check=c.load(frozen.parent/'verification.json')['sha256'][str(frozen.relative_to(c.PROJECT))]
        if c.digest(frozen)!=check:raise ValueError('历史W首破指纹不符')
        history=c.load(frozen)['days']
        for d in dates:
            for k,r in history.get(d,{}).items():
                w=r['buy_patterns']
                if w['fresh_crossing']:seen.add(pe.shape_key(k,w['double_bottom']))
    for d in dates:
        for folder in (*PRIOR_LIVE,LIVE):
            file=folder/d/'observation.json'
            if file.is_file():
                observed=c.load(file)
                if observed['as_of']!=d+' 14:55:00':raise ValueError('W观测时点不符')
                seen.update(tuple(v) for v in observed['fresh_crossings'])
    return seen


def status_at_submission(codes,day,folder):
    # 仅用日内交易身份、可比前收和是否有交易；此响应的最新成交价不进入裁决。
    blocks=quotes(codes);now=c.now()
    c.save(folder/'submission-status.json',blocks)
    state={}
    for block in blocks:
        received=datetime.fromisoformat(block['received_at']).astimezone(c.ZONE)
        if received.date().isoformat()!=day or received>now:raise ValueError('交易状态时间不符')
        for line in block['body'].splitlines():
            hit=re.fullmatch(r'v_(sh|sz)(\d{6})="(.*)";',line)
            if not hit:continue
            q=hit[3].split('~'); k=hit[1]+'.'+hit[2]
            if (len(q)>30 and q[2]==hit[2] and len(q[30])>=14 and q[30][:14].isdigit() and q[30][:8]==day.replace('-','')
                    and q[30][:14]<=received.strftime('%Y%m%d%H%M%S')):
                ref,volume=float(q[4]),float(q[6])
                if not isfinite(ref) or ref<=0 or not isfinite(volume) or volume<0:raise ValueError('交易状态字段无效 '+k)
                state[k]=(ref,'ST' in q[1].upper() or '退' in q[1] or volume==0)
    if state.keys()!=set(codes):raise ValueError('缺少当日证券身份或参考前收')
    return state


def w_at_cutoff(k,history,dates,day,ref,nowbars,priorbars,seen):
    return pe.evaluate_w(k,history,dates,day,nowbars[-1]['close'],ref,nowbars[0]['open'],
                         min(b['low'] for b in nowbars),sum(b['volume'] for b in nowbars),
                         sum(b['volume'] for b in priorbars),seen)


def verified_w(k,rows,history,dates,day,ref,seen,feed,folder):
    previous=dates[-1]
    def pair(d):
        a=market.canonical(rows,d,k,feed,folder,True)
        b=market.native(k,d,feed,folder)
        if [(v['code'],v['day']) for v in b]!=[(k,d+' '+t) for t in GRID]:
            raise ValueError(f'{k} {d} 第二源时点不全')
        return a,b
    left,right=pair(day);lprev,rprev=pair(previous)
    def evaluate(cur,prior):return w_at_cutoff(k,history,dates,day,ref,cur,prior,seen)
    def liquid(seq):return min(seq[-1]['amount'],seq[-1]['volume'])>0
    def signature(v):return v['fresh_crossing'],v['matched'],pe.shape_key(k,v['double_bottom'])
    w=evaluate(left,lprev)
    if (left[-1]['close']!=right[-1]['close'] or signature(w)!=signature(evaluate(right,rprev))
            or liquid(left)!=liquid(right)):
        left=market.confirmed_secondary(k,day,right,folder)
        lprev=market.confirmed_secondary(k,previous,rprev,folder)
        w=evaluate(left,lprev)
    return w,left[-1]['close'],liquid(left)


def recover_crossings(day,dates,watch,history,feed):
    """若曾可能盘中首破却收回，只补核影响当前左右底的历史截点。"""
    recovered=set()
    for k,item in watch.items():
        sym=item['symbol'];key=(k,item['left_day'],item['right_day'])
        existing={v['trade_date']:v for v in history[k]}
        ref=item['previous_close']
        _,_,points=pe._visible_history(history[k],dates,day,ref,ref,ref,ref)
        confirmed=dates[dates.index(item['right_day'])+pe.A['pivot_side']]
        for t,_,high,_ in points:
            if (t<pe.W_RULE['effective_from'] or t<=confirmed or high<=item['neckline']+pe.EPS):continue
            folder=LIVE/'historical-check'/t;receipt=folder/(k+'-crossing.json')
            if receipt.exists():
                evidence=c.load(receipt)
                if (tuple(evidence['key'])==key and evidence['as_of']==t+' 14:55:00'
                        and evidence['rule_sha256']==c.digest(pe.W_FILE)):
                    recovered.add(key)
                    break
            obs=LIVE/t/'observation.json'
            if obs.is_file() and k in c.load(obs)['watch_codes']:continue
            old=DATA/'sector-200/hybrid/forward'/t/'result.json'
            if old.is_file():
                run=c.load(old)
                if (run.get('mode')=='forward' and run.get('pattern_signals',{}).get('rule')==pe.W_RULE['id']
                        and any(r['code']==k for r in run['rows'])):continue
            i=CAL.index(t);prior=CAL[i-60:i]
            if len(prior)!=60 or prior[-1]<item['right_day']:continue
            roster=DATA/'leader-pool/preview'/t/industry_leaders.pool_rule(t)['id']/'pool.json'
            if not roster.is_file():roster=old.with_name('pool.json')
            if roster.is_file() and sym not in {r['symbol'] for r in c.load(roster)['pool']}:continue
            today=existing[t.replace('-','')]
            if today['is_st'] or today['is_paused']:continue
            raw=[]
            for s in prior:
                ds=s.replace('-','')
                if ds not in existing:
                    existing[ds]=next((r for r in data.daily(s,feed) if r['ts_code']==sym),None)
                if existing[ds] is not None:raw.append(existing[ds])
            if (len(raw)!=len(prior) or today['prev_close']!=raw[-1]['close']
                    or factors([sector_bar(v) for v in raw]) is None):continue
            p=screen(dict(symbol=sym,name=k),raw,prior,t,set())
            if ((k,p.get('left_day'),p.get('right_day'))!=key or
                    p['reason'] not in ('watch_at_1455','price_limit_precludes_entry')):continue
            bars=market.bars([{'symbol':sym}],[prior[-1],t],CAL,folder)[sym]
            w,_,_=verified_w(k,bars,raw,prior,t,today['prev_close'],set(),feed,folder)
            if w['fresh_crossing'] and pe.shape_key(k,w['double_bottom'])==key:
                if not roster.is_file():
                    plan,_=industry_leaders.constituents(t,False,with_shares=False)
                    if sym not in {r['symbol'] for r in plan['pool']}:continue
                recovered.add(key)
                c.save(receipt,dict(key=key,as_of=t+' 14:55:00',checked_at=c.now().isoformat(),rule_sha256=c.digest(pe.W_FILE)))
                break
    return recovered


def observe(day,dates,roster_sha,watch,history,facts,seen,feed):
    folder=LIVE/day;path=folder/'observation.json'
    codes=set(watch)
    now=c.now()
    if now.date().isoformat()!=day or not '14:55:00'<=now.strftime('%H:%M:%S')<'14:57:00':
        raise ValueError('当日W决策报价须在14:55数据结束至14:57之间取得')
    if path.exists():
        saved=c.load(path)
        if (saved['as_of']==day+' 14:55:00' and saved['pool_sha256']==roster_sha and saved['covered']==sorted(codes)
                and saved['watch_codes']==sorted(watch)
                and saved['rule_sha256']==c.digest(pe.W_FILE)
                and now.replace(hour=14,minute=55,second=0,microsecond=0)<=datetime.fromisoformat(saved['captured_at'])<=now):
            return saved
        raise ValueError('当日W观测名单或来源与冻结记录不一致')
    states=status_at_submission(sorted(codes),day,folder)
    active=[dict(symbol=k[3:]+'.'+k[:2].upper()) for k in sorted(codes) if not states[k][1] and
            states[k][0]==facts[k]['close']]
    previous=dates[-1]
    tapes=market.bars(active,[previous,day],CAL,folder) if active else {}
    prices={k:None for k in codes};hits={};fresh=[]
    for stock in active:
        sym=stock['symbol'];k=code(sym)
        rows=tapes[sym]
        w,prices[k],liquid=verified_w(k,rows,history[k],dates,day,states[k][0],seen,feed,folder)
        if w['fresh_crossing']:fresh.append(pe.shape_key(k,w['double_bottom']))
        if w['matched'] and liquid and prices[k]<watch[k]['estimated_upper_limit']:
            b=w['double_bottom']
            hits[k]=dict(code=k,price=prices[k],amount=facts[k]['amount'],w={**{key:b[key] for key in (
                'left_day','right_day','right_confirmed_at','left_low','right_low','neckline','score','right_holds')},
                'volume_ratio':w['volume_ratio']})
    record=dict(as_of=day+' 14:55:00',captured_at=c.now().isoformat(),pool_sha256=roster_sha,rule_sha256=c.digest(pe.W_FILE),
                covered=sorted(codes),watch_codes=sorted(watch),prices=prices,hits=hits,fresh_crossings=sorted(fresh))
    c.save(path,record)
    return record


def contest_quote(k,day,reference,feed):
    folder=LIVE/day/'nominees'/k
    ref,unavailable=status_at_submission([k],day,folder)[k]
    if unavailable or ref!=reference:return None
    sym=k[3:]+'.'+k[:2].upper()
    rows=market.bars([{'symbol':sym}],[day],CAL,folder)[sym]
    left=market.canonical(rows,day,k,feed,folder,True)
    right=market.native(k,day,feed,folder)
    if [(b['code'],b['day']) for b in right]!=[(k,day+' '+tm) for tm in GRID]:
        raise ValueError(f'{k} {day} 缺完整比较报价')
    if left[-1]['close']!=right[-1]['close']:
        left=market.confirmed_secondary(k,day,right,folder)
    return left[-1]['close']


def decide(day,book,record,history,facts,dates,records,rates,feed,*,states=None):
    rule=dict(entry_policy=UNION['id'],entry_policy_sha256=c.digest(UNION_FILE))
    cash=dict(side='cash')
    if not facts or 2*record['positive_breadth']<record['scoreable']:
        return dict(**rule,order=cash,entry_route='cash',decision_reason='市场广度未达标')
    ranking=rank(facts,'strength',records)
    base=plan(book,day,True,ranking,facts,None,records,rates,risk=('confirm',))
    blocked=base.get('blocked_strength_after_stop')
    blocked_reason=None
    if blocked:
        rule['blocked_strength_after_stop']=blocked
        blocked_reason=f'{blocked["code"]} 已于{blocked["stop_day"]}止损卖出，取消本年度相对强势提名。'
    if states is not None and base['side']=='buy':
        k=base['code']
        if states[k]!=(facts[k]['close'],False):
            base=cash
    seen=known_crossings(day,dates)
    watch={}
    for k in facts:
        if states is not None and states[k]!=(facts[k]['close'],False):continue
        if k in records or plan(book,day,True,[k],facts,None,records,rates)['side']!='buy':continue
        symbol=k[3:]+'.'+k[:2].upper()
        row=screen(dict(symbol=symbol,name=k),history[k],dates,day,seen)
        if row['reason']=='watch_at_1455' or (row['reason']=='price_limit_precludes_entry' and
                row['minimum_signal_price']==row['estimated_upper_limit']):
            watch[k]=row
    recovered=recover_crossings(day,dates,watch,history,feed)
    seen.update(recovered)
    watch={k:v for k,v in watch.items() if (k,v['left_day'],v['right_day']) not in recovered}
    ready=any(k not in records and row['reason']=='watch_at_1455' for k,row in watch.items())
    if ready and c.now().strftime('%Y-%m-%d %H:%M:%S') < day+' 14:55:00':
        return dict(**rule,status='awaiting_w_cutoff',order={'side':'pending'},
                    baseline_proposal=base,watch=list(watch.values()),as_of=dates[-1],cutoff=day+' 14:55:00')
    if not ready:
        if base['side']=='buy':
            return dict(**rule,order=base,entry_route='baseline',selection_rank=ranking.index(base['code'])+1)
        return dict(**rule,order=cash,entry_route='cash',decision_reason=blocked_reason or '两路均无符合条件的候选。')
    obs=observe(day,dates,record['pool_sha256'],watch,history,facts,seen,feed)
    receipt=dict(observation_sha256=c.digest(LIVE/day/'observation.json'),as_of=obs['as_of'])
    w=w_nominee(book,day,True,obs['hits'],facts,records,rates)
    order,route,vote=arbitrate(base,w,facts,lambda k:obs['prices'][k] if k in obs['prices'] else contest_quote(k,day,facts[k]['close'],feed),
                               lambda k:downside([sector_bar(row) for row in history[k][-UNION['downside_sessions']:]]))
    reason=blocked_reason if blocked and route=='cash' else explain(vote)
    result=dict(**rule,**receipt,order=order,entry_route=route,vote=vote,decision_reason=reason,
                w_evidence=obs['hits'].get(w.get('code')))
    if 'baseline' in route:
        result['selection_rank']=ranking.index(order['code'])+1
    return result
