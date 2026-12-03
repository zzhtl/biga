"""独立的盘前/盘中纸面计划。收盘后只结算在当天竞价前已落盘的意向。"""
from datetime import datetime
from functools import lru_cache
from math import expm1
from types import SimpleNamespace

from leader_swing import RULE, costs, factors, new_book, settle, stop_price
from leader_swing_data import AuctionVolume, CAL, DATA, OUT, c, code, record_dates, sector_bar
from baseline_storage import locked, ZZShare
import industry_leaders
import sector_pool_data as source
import leader_swing_dividends as dividends
from model_benchmark import ACTIVE_SPEC, paper_parameters as current

FORWARD = OUT/'forward'


def decision_reason(record):
    order = record['order']
    side = order['side']
    if side == 'buy':
        return record['exit_plan']['selection_reason']
    if side == 'hold':
        if record.get('exit_policy') == ACTIVE_SPEC['exit_policy']:
            period = record.get('ma_sessions')
            if period == 0:
                return '截至前收净浮盈低于3%，收盘未触发买入价下方6%的止损线。'
            if period in (5,10):
                return f'截至前收持仓处于{period}日均线档，尚未触发收盘下穿条件。'
            return '截至前收持仓尚未触发当日浮盈档位对应的退出条件。'
        return '已有单仓，尚未触发收盘止损、权益登记或到期退出条件。'
    if side == 'sell':
        reasons = {'stop':'触发收盘止损', 'expiry':'达到计划持仓期限', 'equity_record':'当日为权益登记日',
                   'trailing_stop':'触发移动止损','take_profit_ma5':'净浮盈达到3%且不足15%，收盘下穿5日均线','take_profit_ma10':'净浮盈达到15%，收盘下穿10日均线'}
        return reasons[order['reason']] + '，在收盘竞价尝试卖出。'
    if side == 'pending':
        return '等待当日14:55交易状态、价格及同刻成交量确认。'
    if side == 'missed':
        return '截至 14:57 没有冻结最终意向，已错过当日申报窗口。'
    if record.get('rejected_candidate'):
        return record['decision_reason']
    total = record.get('scoreable')
    positive = record.get('positive_breadth')
    if total == 0:
        return '池内没有可计算完整强势指标的股票，无法确认开仓条件。'
    if positive is not None and total and 2 * positive < total:
        return f'{total} 只可评股票中仅 {positive} 只近 20 日上涨，开仓至少需要 {(total+1)//2} 只。'
    if 'ranked_before_entry_filters' in record:
        return (f'相对强势初筛 {record["ranked_before_entry_filters"]} 只，经均线、预算和整手检查后无可买标的。'
                + record.get('decision_reason', ''))
    return record.get('decision_reason', '当日冻结的记录为现金，未保存逐项筛选原因。')


def position_with_plan(book, state):
    position = book['position']
    if position:
        entry = book['days'][position['date']]
        guide = entry['outcome'].get('exit_plan') or entry_guidance(entry,state,position['entry'])
        if 'entry_quantity' in position:
            stop=stop_price(position['entry'],position['entry_quantity'],position['quantity'])
            guide={**guide,'stop_loss_trigger':stop,
                   'stop_loss_reason':f'按转增后的股数换算，净浮盈低于3%时收盘价达到或低于{stop:.2f}元触发6%止损。'}
        return {**position, 'exit_plan':guide}


def selection_reason(record, selected):
    facts = record['features']
    pick_reason = (f'池内{record["positive_breadth"]}/{record["scoreable"]}只股票近20日上涨；'
                   f'该股20日、60日收益分别为{expm1(facts["month"]):+.2%}、{expm1(facts["trend"]):+.2%}。')
    route=record.get('entry_route','baseline').split('+')
    if 'baseline' in route and ('confirm' in selected['switches'] or selected['style']=='w'):
        average = f'{facts["ma10"]:.2f}元' if 'ma10' in facts else ''
        pick_reason += f'前收{facts["close"]:.2f}元高于10日均线{average}。'
    if 'baseline' in route and 'selection_rank' in record:
        style = {'pullback':'趋势回调','low_vol':'低波动'}.get(selected['style'],'相对强势')
        pick_reason += f'按{style}排序第{record["selection_rank"]}，为通过入场条件且预算可买的首选。'
    if 'w' in route:
        w=record['w_evidence'];b=w['w']
        pick_reason += (f'W左底{b["left_day"]}、右底{b["right_day"]}，14:55价{w["price"]:.2f}元'
                        f'首次突破颈线{b["neckline"]:.2f}元，同刻量比{b["volume_ratio"]:.4f}。')
    if 'vote' in record:
        from leader_swing_w_union import explain
        pick_reason += explain(record['vote'])
    if 'annual_selection' in record:
        from leader_swing_adaptive import describe
        pick_reason = describe(record['annual_selection']) + pick_reason
    if 'structure_confirmation' in record:
        s=record['structure_confirmation']
        pick_reason += (f"右底{s['right_day']}高于左底{s['left_day']}，前收突破颈线{s['neckline']:.2f}元，"
                        f"MA20为{s['ma20']:.2f}元且已高于5个交易日前。")
    return pick_reason


def entry_guidance(record, selected, fill=None):
    """按入场时冻结的波动和期限出具价位；收到模拟成交后只替换成本基础。"""
    order, facts = record['order'], record['features']
    entry = order['limit'] if fill is None else fill
    basis = '买入限价试算' if fill is None else '模拟成交价'
    pick_reason = selection_reason(record,selected)
    stop = stop_price(entry)
    return dict(price_basis=basis,entry_price=entry,selection_reason=pick_reason,stop_loss_trigger=stop,
                take_profit_reference=None,estimated_net_at_target=None,max_holding_sessions=None,planned_exit_date=None,
                take_profit_reason='每个收盘重新分档。净浮盈达到3%且不足15%看5日均线，达到15%看10日均线；前一有效收盘在线上或线上方，本次严格跌至当档均线下方触发退出。',
                stop_loss_reason=f'净浮盈低于3%时，收盘价达到或低于{stop:.2f}元触发6%止损。',
                holding_reason='持仓无固定期限，触发后从下一交易日收盘竞价尝试卖出，受阻继续占仓。')


def daily(code_, day, feed):
    sym = code_[3:]+'.'+code_[:2].upper()
    row = next((v for v in source.daily(day,feed) if v['ts_code']==sym), None)
    if row is None:
        raise ValueError(f'{day} {sym} 缺日线')
    return sector_bar(row)


def check_position(book, end, feed, switches):
    pos = book['position']
    if not pos:
        return
    new_exit = pos.get('exit_policy') == ACTIVE_SPEC['exit_policy']
    start = pos.get('checked_through',pos['date']) if new_exit else pos['date']
    if start >= end:
        return
    @lru_cache(None)
    def bar(k,d):
        return daily(k,d,feed)
    previous = pos['entry'] if start==pos['date'] else bar(pos['code'],start)['close']
    days = CAL[CAL.index(start)+1:CAL.index(end)+1]
    events = dividends.published_actions(pos['code'],days[0],end) if new_exit else {}
    for day in days:
        b = bar(pos['code'],day)
        if new_exit:
            from leader_swing_tiered import tiered_exit
            dividends.apply_dividend(book,day,previous,b['previous'],published=events.get(day,()))
            tiered_exit(pos,SimpleNamespace(bar=bar),day,costs(RULE['fees'],0.))
            pos['checked_through'] = day
        elif abs(b['previous']-previous) > .005001:
            raise ValueError(f'{day} {pos["code"]} 持仓权益变化待核，继续占仓')
        previous = b['close']


def stop_fills_before(book, day):
    return {record['order']['code']: d for d,record in sorted(book['days'].items())
            if d[:4]==day[:4] and d<day and record['status']=='settled'
            and record.get('outcome',{}).get('status')=='sold'
            and record['order'].get('reason')=='stop'}


def day_order(day, book, selected, feed):
    i = CAL.index(day)
    pos = book['position']
    if pos and pos.get('exit_policy') == ACTIVE_SPEC['exit_policy']:
        check_position(book,CAL[i-1],feed,selected['switches'])
        order = pos.get('exit_signal') or dict(side='hold',code=pos['code'])
        if order['side']=='sell':
            order={**order,'quantity':dividends.planned_sale_quantity(pos,day)}
        return dict(date=day,market_as_of=CAL[i-1],benchmark=ACTIVE_SPEC['id'],entry_policy=ACTIVE_SPEC['entry_policy'],
                    exit_policy=ACTIVE_SPEC['exit_policy'],exit_rule_sha256=ACTIVE_SPEC['exit_rule_sha256'],
                    ma_sessions=pos['tier_changes'][-1]['period'] if pos.get('tier_changes') else 0,
                    name=book['days'][pos['date']].get('name'),status='recorded',
                    order=order)
    folder = DATA/'leader-pool/preview'/day/industry_leaders.CURRENT['id']
    roster = folder/'pool.json'
    if not roster.is_file():
        industry_leaders.preview(day)
    if not roster.is_file():
        raise ValueError('预览未生成可核名单')
    pool = c.load(roster)
    if (pool['date'] != day or pool['market_as_of'] != CAL[i-1] or datetime.fromisoformat(pool['generated_at']) > c.now()
            or pool['pool_version'] != industry_leaders.CURRENT['id']
            or pool['rule_sha256'] != c.digest(industry_leaders.CURRENT_FILE)):
        raise ValueError('股票池版本、交易日或前收日期不符')
    members = {code(r['symbol']):r['name'] for r in pool['pool']}
    if day < ACTIVE_SPEC['effective_from']:
        raise ValueError('该交易日早于正式基准的生效日')
    history={k:[] for k in members}
    history_hashes = {}
    for t in CAL[i-60:i]:
        for r in source.daily(t,feed):
            k = code(r['ts_code'])
            if k in history:
                history[k].append(r)
        p = source.ROOT/'daily'/(t.replace('-','')+'.json.gz')
        history_hashes[t] = c.digest(p)
        if pool['sources']['daily_history'][str(p.relative_to(c.ROOT))] != history_hashes[t]:
            raise ValueError(f'{t} 信号历史与冻结名单使用的日线不符')
    if any(len(v)!=60 for v in history.values()):
        raise ValueError('60日特征窗口缺行情')
    facts = {k:v for k,rows in history.items() if (v:=factors([sector_bar(r) for r in rows])) is not None}
    # 盘后预览使用单独的公告快照，次日正式计划独立查询。
    record_start = CAL[i-1] if day > c.now().date().isoformat() else day
    records = record_dates(record_start,day)[day]
    if pos:
        raise ValueError('持仓缺少当前基准退出定义')
    from leader_swing_w_live import LIVE, decide, status_at_submission
    from leader_swing_adaptive import select_year, paper_filter
    annual_selection=select_year(int(day[:4]))
    now=c.now()
    if facts and day==now.date().isoformat() and now.strftime('%H:%M')<'14:55':
        return dict(date=day,market_as_of=CAL[i-1],benchmark=ACTIVE_SPEC['id'],entry_policy=ACTIVE_SPEC['entry_policy'],
                    annual_selection=annual_selection,pool_size=len(members),status='awaiting_w_cutoff',order=dict(side='pending'))
    states=status_at_submission(sorted(facts),day,LIVE/day/'eligibility') if facts and day==now.date().isoformat() else None
    record = dict(date=day, market_as_of=CAL[i-1], pool_sha256=c.digest(roster), pool_size=len(members),
                  scoreable=len(facts), positive_breadth=sum(v['month']>0 for v in facts.values()), status='recorded')
    record.update(benchmark=ACTIVE_SPEC['id'],exit_policy=ACTIVE_SPEC['exit_policy'],exit_rule_sha256=ACTIVE_SPEC['exit_rule_sha256'])
    entry_book = {**book,'strength_stop_fills':stop_fills_before(book,day)} if ACTIVE_SPEC.get('strength_stop_reentry') else book
    record.update(decide(day,entry_book,record,history,facts,CAL[i-60:i],records,costs(RULE['fees'],0.),feed,states=states))
    record=paper_filter(record,day,history,facts,CAL[i-60:i])
    order=record['order'];k=order.get('code')
    record.update(name=members.get(k),features=facts.get(k))
    if order['side']=='buy':
        record['exit_plan'] = entry_guidance(record,selected)
    return record


def paper(stage):
    from model_benchmark import entry
    return entry(stage)


def reference_paper(stage):
    """迁移回归用的冻结 Python 实现。"""
    state = current()
    if 'selection_sha256' not in state:
        raise ValueError('请先完成冻结模型的历史复核')
    with locked(FORWARD):
        path = FORWARD/'book.json'
        book = c.load(path) if path.is_file() else dict(**new_book(), days={}, selection_sha256=state['selection_sha256'])
        if book['selection_sha256'] != state['selection_sha256']:
            raise ValueError('纸面账户使用另一版模型')
        now = c.now()
        today = now.date().isoformat()
        preview=FORWARD/'w-previews'/(today+'.json')
        if stage != 'status':
            feed = ZZShare()
            try:
                for d,record in sorted(book['days'].items()):
                    if record['status'] != 'recorded' or d>today or (d==today and now.strftime('%H:%M')<'15:01'):
                        continue
                    if record['recorded_at'][:10]!=d or record['recorded_at'][11:16]>='14:57':
                        raise ValueError('缺少收盘竞价前的计划时间')
                    check_position(book,d,feed,state['switches'])
                    order = record['order']
                    if order['side'] in ('buy','sell'):
                        bar = daily(order['code'],d,feed)
                        volume = AuctionVolume()
                        try:
                            settlement = dividends.settle if record.get('exit_policy')==ACTIVE_SPEC['exit_policy'] else settle
                            outcome = settlement(book,d,order,bar,volume,costs(RULE['fees'],0.))
                        finally:
                            volume.close()
                    else:
                        outcome = dict(status=order['side'])
                    if outcome['status']=='bought':
                        if record.get('exit_policy')==ACTIVE_SPEC['exit_policy']:
                            book['position']['exit_policy'] = record['exit_policy']
                        outcome['exit_plan'] = entry_guidance(record,state,outcome['price'])
                    if outcome['status'] in ('unfilled','exit_blocked'):
                        if bar['paused'] or bar['st']:
                            why = '当日停牌或有 ST 标记'
                        elif bar['close'] <= 0:
                            why = '缺少有效收盘价'
                        elif outcome['volume'] is not None:
                            why = f'收盘分钟成交 {outcome["volume"]} 股，少于计划的 {order["quantity"]} 股'
                        elif order['side']=='sell':
                            why = '收盘价未高于跌停价'
                        elif bar['previous']!=order['reference']:
                            why = '当日参考前收与冻结计划不一致'
                        else:
                            why = f'收盘价未满足严格低于限价 {order["limit"]:.2f} 元及涨停价的成交条件'
                        outcome['reason'] = why
                    record.update(status='settled', outcome=outcome, reviewed_at=c.now().isoformat())
                    c.save(path,book)
                if stage=='preview':
                    if today in CAL and now.strftime('%H:%M') < '15:01':
                        raise ValueError('下一交易日预览需要本交易日收盘数据')
                    target = next((d for d in CAL if d > today), None)
                    if target is None:
                        raise ValueError('交易日历尚未覆盖下一交易日')
                    record = day_order(target, book, state, feed)
                    return dict(date=target, generated_at=c.now().isoformat(), paper_only=True, real_orders=0,
                                status='preview', record={**record, 'status':'preview', 'decision_reason':decision_reason(record)},
                                cash=round(book['cash'],2), position=position_with_plan(book,state), executable_quantity=0)
                if stage=='plan' and today not in book['days']:
                    if today not in CAL or now.strftime('%H:%M') >= '14:57':
                        raise ValueError('当前不在当天收盘竞价前的计划窗口')
                    record = day_order(today, book, state, feed)
                    at = c.now()
                    if at.date()!=now.date() or at.strftime('%H:%M')>='14:57':
                        raise ValueError('取数完成时已超过当天冻结时限')
                    if record['status']=='awaiting_w_cutoff':
                        c.save(preview,{**record,'prepared_at':at.isoformat()})
                    else:
                        record['recorded_at'] = at.isoformat()
                        book['days'][today] = record
                        c.save(path,book)
            finally:
                feed.session.close()
        today_record = book['days'].get(today)
        if today_record is None and preview.exists():
            today_record=c.load(preview)
            if c.now().strftime('%H:%M')>='14:57':
                today_record={**today_record,'status':'missed_cutoff','order':{'side':'missed'}}
        if today_record and today_record['order']['side']=='buy' and 'exit_plan' not in today_record:
            today_record = {**today_record, 'exit_plan':entry_guidance(today_record,state)}
        if today_record:
            today_record = {**today_record, 'decision_reason':decision_reason(today_record)}
        record_rule=(today_record or {}).get('entry_policy','leader-swing-risk-v1') if today_record else None
        return dict(rule=ACTIVE_SPEC['id'],paper_entry_rule=ACTIVE_SPEC['entry_policy'],recorded_entry_rule=record_rule,
                    paper_exit_rule=ACTIVE_SPEC['exit_policy'],
                    recorded_benchmark=(today_record or {}).get('benchmark',record_rule),
                    model=[state['style'],None], switches=state['switches'],
                    historical_gate_passed=state['historical_gate_passed'],
                    paper_only=True, cash=round(book['cash'],2), position=position_with_plan(book,state), recorded_days=len(book['days']),
                    realized_net=round(sum(r.get('outcome',{}).get('pnl',0.) for r in book['days'].values()),2),
                    today=today_record, book=str(path))
