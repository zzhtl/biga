"""用冻结行情重算唯一正式基准及其必要参考账户。"""
from copy import deepcopy
from hashlib import sha256
import sys
from unittest.mock import patch

import baseline_storage as c
from model_benchmark import FOLDER, definition


def run():
    from leader_swing_adaptive import POLICY, apply_order, select_year
    from leader_swing_adaptive_report import publish
    from recovery_confirmation import Features
    spec=definition();inputs=c.load(c.PROJECT/spec['source_inputs_reference'])
    if (c.digest(c.PROJECT/inputs['report'])!=inputs['report_sha256'] or
            c.digest(FOLDER/inputs['definition'])!=inputs['definition_sha256']):
        raise ValueError('历史行情输入与来源定义不符')
    # 复用已核验的数据适配和成交循环，不调用归档中的旧基准入口。
    sys.path.insert(0,str(c.PROJECT/inputs['archive']/'continuous'))
    import replay_continuous as replay
    source=c.load(c.PROJECT/inputs['report']);source_spec=c.load(FOLDER/inputs['definition'])
    calendar=source['calendar'];previous_calendar=list(replay.data.CAL);replay.data.CAL[:]=calendar
    manifest=c.load(c.PROJECT/POLICY['reference_manifest']);expected=c.load(FOLDER/'verification.json')['accounts']
    modes=dict(base=0.,stress=spec['stress_extra_per_side'])
    books={m:dict(book=replay.swing.new_book(strength_stop_reentry=True),nav=50000.,realized=0.) for m in modes}
    references={n:dict(book=replay.swing.new_book(strength_stop_reentry=True),nav=50000.,realized=0.) for n in ('baseline','structure')}
    payloads={};verified_references=0
    try:
        for year in sorted(spec['backtest_windows']):
            selection=select_year(int(year))
            with replay.season(year,source_spec,calendar,sources_folder=FOLDER/'replay-sources') as ctx,replay.correction(ctx,year):
                features=Features(ctx.market,calendar);original=replay.tiers.choose_entry
                def adaptive(book,day,market,hits,rates):
                    order,route=original(book,day,market,hits,rates)
                    was_buy=order['side']=='buy'
                    order,_,_=apply_order(order,day,features,selection)
                    return order,'adaptive_structure_rejected' if was_buy and order['side']=='cash' else route
                def structural(book,day,market,hits,rates):
                    order,route=original(book,day,market,hits,rates)
                    if order['side']=='buy' and not features.check(order['code'],day)[0]:return dict(side='cash'),'confirmation_rejected'
                    return order,route
                for name,state in references.items():
                    with patch.object(replay.tiers,'choose_entry',structural if name=='structure' else original):
                        account=replay.segment(ctx,0.,deepcopy(state['book']),state['nav'],state['realized'],spec['backtest_last_entry'])
                    ref=manifest['years'][year]['accounts'][name];file=c.PROJECT/ref['file']
                    frozen=c.load(file)
                    if c.digest(file)!=ref['sha256'] or any(account[k]!=frozen[k] for k in account):
                        raise ValueError(f'{year}年{name}参考账户复算不一致')
                    references[name]=dict(book=account['book'],nav=account['stats']['end_equity'],realized=account['cumulative_realized'])
                    verified_references+=1
                for mode,extra in modes.items():
                    state=books[mode]
                    with patch.object(replay.tiers,'choose_entry',adaptive):
                        account=replay.segment(ctx,extra,deepcopy(state['book']),state['nav'],state['realized'],spec['backtest_last_entry'])
                    key=f'{year}/{mode}.json';digest=sha256((c.encoded(account)+'\n').encode()).hexdigest()
                    if digest!=expected[key]:raise ValueError(f'{key}新基准复算与冻结账本不一致')
                    payloads[key]=account
                    books[mode]=dict(book=account['book'],nav=account['stats']['end_equity'],realized=account['cumulative_realized'])
                features.stock.cache_clear()
    finally:
        replay.data.CAL[:]=previous_calendar
    with c.locked(FOLDER):
        for key,account in payloads.items():c.save(FOLDER/key,account)
    return publish(backtest_verified_at=c.now().isoformat(),reference_accounts_verified=verified_references)
