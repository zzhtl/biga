"""冻结历史输入的兼容辅助函数；正式复算统一使用年度自适应基准。"""
from functools import partial
from hashlib import sha256
from unittest.mock import patch

import baseline_storage as c
import leader_swing as swing
from leader_swing_data import CAL, DATA, AuctionVolume, Market
from leader_swing_pit import market_inputs
from leader_swing_tiered import follow_position, simulate


QUARTER = DATA/'quarterly-2021-2023'


def replay_accounts(spec, replay):
    with patch.object(swing,'new_book',partial(swing.new_book,strength_stop_reentry=spec['strength_stop_reentry'])):
        return {cost:{'tiers':replay(extra)} for cost,extra in (
            ('base',0.),('stress',spec['stress_extra_per_side']))}


def check_sources(used, frozen):
    for key,value in used.items():
        if frozen.get(key)!=value:
            raise ValueError(f'回测使用的行情与冻结输入不符 {key}')


def early(year, spec, quarter, source):
    if (c.digest(QUARTER/'quarterly-pools.json')!=source['rosters_sha256'] or
            c.digest(QUARTER/'selected-daily.json')!=source['daily_sha256']):
        raise ValueError(f'{year} 季度名单或日线指纹不符')
    prices = {s:{d:quarter.market_row(b) for d,b in bars.items()}
              for s,bars in c.load(QUARTER/'selected-daily.json').items()}
    pools = {d:{**q,'pool':[s for s in q['pool'] if not s.get('unrestricted_bank')]}
             for d,q in c.load(QUARTER/'quarterly-pools.json')['pools'].items()}
    market = quarter.Market(year,pools,prices,quarter.caps_by_stock())
    tape = quarter.Tapes(prices)
    market.cutoff_prices = quarter.CutoffQuotes(tape)
    try:
        with patch.object(quarter.dividends,'OUT',QUARTER):
            accounts = replay_accounts(spec,lambda extra:quarter.run_account(
                market,quarter.Signals(market,tape),extra,tape))
        check_sources(tape.checks,source['quotes'])
    finally:
        tape.feed.session.close()
    return market.days,accounts


def registered(year, spec, source):
    market,hits,inputs = market_inputs(int(year),spec)
    inputs.update(daily_or_pool_sources=market.files,record_sources=market.record_sources)
    if inputs!={k:v for k,v in source.items() if k!='auction'}:
        raise ValueError(f'{year} 历史输入与冻结指纹不符')
    feed,volume = c.ZZShare(),AuctionVolume()
    try:
        accounts = replay_accounts(spec,lambda extra:simulate(market,hits,extra,volume))
        check_sources(volume.files,source['auction'])
        for cost,account in accounts.items():
            tiers = account['tiers']
            if tiers['summary']['pending']:
                extra = spec['stress_extra_per_side'] if cost=='stress' else 0.
                tiers['after_period'] = follow_position(tiers,market,extra,feed,volume,spec['exit_follow_through'])
    finally:
        feed.session.close()
        volume.close()
    return market.days,accounts


def archived_2026(spec, source):
    receipt = source['archive']
    archive = c.PROJECT/receipt['reference']
    roster_file = archive.with_name('rosters-2026.json')
    if (receipt['pool_rule_sha256']!=spec['pool_rule_sha256'] or
            c.digest(archive)!=receipt['sha256'] or c.digest(roster_file)!=receipt['rosters_sha256']):
        raise ValueError('原登记2026归档或龙头池指纹不符')
    input_file = archive.with_name('inputs-narrow-2026.json')
    if c.digest(input_file)!=source['inputs_sha256']:
        raise ValueError('原登记2026入场信号指纹不符')
    inputs = c.load(input_file)
    market = Market(2026,leader_rosters=c.load(roster_file)['days'])
    pool_sha = sha256(c.encoded(market.pool).encode()).hexdigest()
    if inputs['pool_sha256']!=pool_sha or inputs['daily_sources']!=market.files:
        raise ValueError('原登记2026归档日线或候选名单不符')
    for path,digest in inputs['proof']['minute_sources'].items():
        if c.digest(c.PROJECT/path)!=digest:
            raise ValueError(f'原登记2026分钟档案指纹不符 {path}')
    market.cutoff_prices = {tuple(k.split()):row['price'] for k,row in source['quotes'].items()}
    market.cutoff_state = {}
    for day,facts in market.facts.items():
        states = {}
        for k,f in facts.items():
            bar = market.bar(k,day)
            states[k] = dict(eligible=not (bar['st'] or bar['paused']) and bar['previous']==f['close'])
        market.cutoff_state[day] = states
    volume = AuctionVolume()
    try:
        accounts = replay_accounts(spec,lambda extra:simulate(market,inputs['hits'],extra,volume))
        check_sources(volume.files,source['auction'])
    finally:
        volume.close()
    return market.days,accounts


def run():
    from leader_swing_adaptive_backtest import run as active_backtest
    return active_backtest()
