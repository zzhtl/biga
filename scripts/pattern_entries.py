"""W双底首次放量突破。"""
from math import ceil,isfinite
from statistics import mean
import baseline_storage as c
from retest_pattern import EPS,bar,prior_points

W_FILE=c.PROJECT/'resources/strategies/w_breakout.v1.json'
W_RULE=c.load(W_FILE)
A=W_RULE['double_bottom']

def _ema(closes,n):
    if len(closes)<n:return None
    avg=mean(closes[:n])
    for price in closes[n:]:avg+=(price-avg)*2/(n+1)
    return avg


def _momentum(points,i):
    closes=[p[3] for p in points[:i+1]]
    fast=_ema(closes,A['macd_fast']);slow=_ema(closes,A['macd_slow'])
    dif=fast-slow if slow is not None else None
    n=A['rsi_period']
    if len(closes)<=n:return dif,None
    changes=[b-a for a,b in zip(closes,closes[1:])]
    gain=mean(max(0,x) for x in changes[:n]);loss=mean(max(0,-x) for x in changes[:n])
    for x in changes[n:]:
        gain=(gain*(n-1)+max(0,x))/n
        loss=(loss*(n-1)+max(0,-x))/n
    return dif,100*gain/(gain+loss) if gain+loss else None


def _pivots(points):
    side=A['pivot_side']
    return [i for i in range(side,len(points)-side)
            if all(v[1]>=points[i][1]-EPS for v in points[i-side:i])
            and all(v[1]>points[i][1]+EPS for v in points[i+1:i+side+1])]


def confirmed_bottom(points,day,price,cutoff_low,*,structural=False):
    """旧研究用最后两个局部低点。W专用模式还须核实两段下跌各自的谷底。"""
    pivots=_pivots(points)
    forming=dict(confirmed=False,score=0,state='forming',pivot_count=len(pivots))
    if len(pivots)<2:return forming
    right=pivots[-1]
    if not structural:return _paired_bottom(points,day,price,cutoff_low,pivots[-2],right,len(pivots))
    for left in reversed(pivots[:-1]):
        if left<A['decline_lookback']:break
        b=_paired_bottom(points,day,price,cutoff_low,left,right,len(pivots))
        if b['state']=='structure_filter':continue
        peak=next(i for i in range(left-A['decline_lookback'],left) if points[i][0]==b['prior_peak_day'])
        neck=next(i for i in range(left+1,right) if points[i][0]==b['neckline_day'])
        if (min(v[1] for v in points[peak:left+1])<b['left_low']-EPS or
                min(v[1] for v in points[neck+1:right+1])<b['right_low']-EPS or
                min(v[1] for v in points[left:right+1])<b['floor']-EPS):
            continue
        # 左底选择仅依赖右底确认之前的结构。所选结构此后失效时不会回找更有利的旧底。
        return b
    return {**forming,'state':'no_structural_pair'}


def _paired_bottom(points,day,price,cutoff_low,left,right,count):
    side=A['pivot_side'];lookback=A['decline_lookback']
    result=dict(confirmed=False,score=0,state='forming',pivot_count=count)
    lo=points[left][1];hi=points[right][1]
    result.update(left_day=points[left][0],left_low=lo,right_day=points[right][0],right_low=hi,
                  right_confirmed_at=points[right+side][0],spacing=right-left,right_change=hi/lo-1)
    if left<lookback:return {**result,'state':'insufficient_decline_history'}
    peak_before=max(points[left-lookback:left],key=lambda p:p[2])
    decline=1-lo/peak_before[2]
    neckline=max(points[left+1:right],key=lambda p:p[2])
    floor=min(lo,hi)
    stop=round((ceil((floor-EPS)/A['tick'])-1)*A['tick'],2)
    result.update(decline=decline,prior_peak_day=peak_before[0],neckline=neckline[2],
                  neckline_day=neckline[0],floor=floor,stop=stop)
    if (decline+EPS<A['min_decline'] or right-left<A['min_spacing'] or
            abs(hi/lo-1)>A['max_bottom_difference']+EPS or neckline[2]<=max(lo,hi)+EPS):
        return {**result,'state':'structure_filter'}
    broken=next((p[0] for p in points[left+1:] if p[1]<floor-EPS),None)
    if broken or cutoff_low<floor-EPS:
        return {**result,'state':'invalidated','broken_at':broken or day+' 14:55'}
    dif1,rsi1=_momentum(points,left);dif2,rsi2=_momentum(points,right)
    lower=hi<lo-EPS
    macd=lower and dif1 is not None and dif2 is not None and dif2>dif1+EPS
    rsi=lower and rsi1 is not None and rsi2 is not None and rsi2>rsi1+EPS
    result.update(right_holds=not lower,macd_divergence=macd,rsi_divergence=rsi,
                  left_dif=dif1,right_dif=dif2,left_rsi=rsi1,right_rsi=rsi2,
                  score=int(not lower)+int(macd or rsi))
    if price<=neckline[2]+EPS:return {**result,'state':'below_neckline'}
    first=next((p[0] for p in points[right+side:] if p[3]>neckline[2]+EPS),None)
    return {**result,'state':'confirmed','confirmed':True,'first_breakout':first or day+' 14:55'}


def _visible_history(history,dates,day,price,reference,opening,cutoff_low):
    if not dates or dates!=sorted(set(dates)) or dates[-1]>=day:
        raise ValueError('形态历史日期必须早于尾盘截点')
    if not all(isfinite(v) and v>0 for v in (price,reference,opening,cutoff_low)) or cutoff_low>min(price,opening)+EPS:
        raise ValueError('无效的尾盘价格或盘中最低价')
    by_date={row['trade_date'].replace('-',''):row for row in history}
    dates=dates[-A['lookback']:]
    raw={d:by_date.get(d.replace('-','')) for d in dates}
    points=prior_points(dates,{d:bar(v) if v else None for d,v in raw.items()},reference)
    return dates,raw,points


def shape_key(code,bottom):
    return (code,bottom.get('left_day'),bottom.get('right_day'))


def observed_crossings(folder,dates):
    """仅复用过去冻结、实际已观察到的14:55突破，防止冲高收回后重复触发。"""
    seen=set()
    for d in dates:
        path=folder/d/'result.json'
        if path.is_file():
            record=c.load(path)
            if record['date']!=d or record['as_of']!=d+' 14:55:00':
                raise ValueError('W底历史观察截点不符 '+d)
            signals=record.get('pattern_signals',{})
            if signals.get('rule')==W_RULE['id']:
                seen.update(tuple(k) for k in signals.get('fresh_crossings',[]))
    return seen


def evaluate_w(code,history,dates,day,price,reference,opening,cutoff_low,current_volume,previous_volume,seen):
    """日线W底首破颈线，只用截止时刻的价格及同刻量，首破不放量也消耗这次机会。"""
    if not all(isfinite(v) and v>0 for v in (current_volume,previous_volume)):
        raise ValueError('缺少两天同刻的有效成交量')
    _,_,points=_visible_history(history,dates,day,price,reference,opening,cutoff_low)
    b=confirmed_bottom(points,day,price,cutoff_low,structural=True)
    key=shape_key(code,b)
    had_close=False
    valid=b['state'] in ('below_neckline','confirmed')
    if valid:
        had_close=any(t>=b['right_confirmed_at'] and close>b['neckline']+EPS for t,_,_,close in points)
    prior_break=had_close or key in seen
    fresh=b['confirmed'] and not prior_break and reference<=b['neckline']+EPS and price>b['neckline']+EPS
    up=price>reference
    ratio=current_volume/previous_volume
    return dict(rule=W_RULE['id'],double_bottom=b,reference_close=reference,price_change=price/reference-1,
                volume_ratio=ratio,cutoff_volume=current_volume,previous_cutoff_volume=previous_volume,
                previous_breakout=prior_break,fresh_crossing=fresh,expanding_volume=ratio>1,
                matched=fresh and up and ratio>1)
